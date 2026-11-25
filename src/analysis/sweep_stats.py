from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from envs import consts
from training.evaluation import conf_mat
from .classes import calculate_class_metrics
from .omnibus_test import seed_metrics, bootstrap_ci


def macro_f1(predictions: torch.Tensor, labels: torch.Tensor, mask: torch.Tensor) -> float:
    """Unweighted mean of the per-class F1 scores (a class that is never predicted counts as F1 = 0)."""
    class_f1 = calculate_class_metrics(conf_mat(predictions, labels, mask))["f1"]
    return torch.nan_to_num(class_f1, nan=0.0).mean().item()


def load_sweep_result(results_path: Path, labels: torch.Tensor, split_mask: torch.Tensor | None):
    """Return (hyperparameters, P, f1s).

    P:   (n_nodes, k_seeds) 0/1 array of correct predictions.
    f1s: (k_seeds,) array with the macro-F1 of each seed.
    """
    saved = torch.load(results_path, map_location="cpu", weights_only=False)
    predictions = [run["predictions"]["discrete"] for run in saved["results"]]

    mask = torch.ones_like(labels, dtype=torch.bool) if split_mask is None else split_mask

    correct = torch.stack([pred == labels for pred in predictions], dim=1)[mask]
    f1s = np.array([macro_f1(pred, labels, mask) for pred in predictions])

    return saved["hyperparameters"], correct.numpy(), f1s


def compute_config_stats(P: np.ndarray, f1s: np.ndarray, n_boot: int = consts.SWEEP_BOOTSTRAP_RESAMPLES) -> dict:
    """The numbers we compare across configurations, plus bootstrap CIs.

    - p_value:    Cochran's Q test. H0: every seed has the same accuracy.
    - acc_var:    variance of the per-seed accuracies (how much accuracy actually moves).
    - effect:     Q / (n * (k - 1)), a size-independent effect size for the seed effect.
    - f1:         mean macro-F1 across seeds, with the SD across seeds (how good the configuration is at all).
    """
    _, k = P.shape
    metrics = seed_metrics(P)
    ci = bootstrap_ci(P, n_boot=n_boot)

    return {
        "num_seeds": k,
        "acc_mean": metrics["acc_mean"],
        "p_value": stats.chi2.sf(metrics["q"], df=k - 1),
        "acc_var": metrics["acc_var"],
        "acc_var_low": ci.loc[0.025, "acc_var"],
        "acc_var_high": ci.loc[0.975, "acc_var"],
        "effect": metrics["q_norm"],
        "effect_low": ci.loc[0.025, "q_norm"],
        "effect_high": ci.loc[0.975, "q_norm"],
        "f1": f1s.mean(),
        "f1_sd": f1s.std(ddof=1),
        "flip_frac": metrics["flip_frac"],
    }


def _parameter_family(name: str) -> str:
    """'learning_rate_0.003' -> 'learning_rate', 'layer_4' -> 'layer'."""
    family = name.rsplit("_", 1)[0]
    if family not in consts.SWEEP_PARAMETERS:
        raise ValueError(
            f"Unknown sweep family '{family}' (from '{name}'). "
            f"Add it to consts.SWEEP_PARAMETERS."
        )
    return family


def collect_sweep_stats(
    data,
    results_dir: Path = consts.RESULTS_ROOT / "baseline",
    split: str | None = consts.SWEEP_SPLIT,
) -> pd.DataFrame:
    """Compute stats for every saved configuration that belongs to a known sweep family.

    One row per configuration, with columns: name, family, parameter, value, + compute_config_stats().
    """
    split_mask = None if split is None else getattr(data, f"{split}_mask").cpu()
    labels = data.y.cpu()

    rows = []
    for path in sorted(results_dir.glob("results_*.pt")):
        name = path.stem.removeprefix("results_")
        try:
            family = _parameter_family(name)
        except ValueError:
            continue  # e.g. dated baseline runs that are not part of a sweep

        hyperparameters, P, f1s = load_sweep_result(path, labels, split_mask)
        parameter = consts.SWEEP_PARAMETERS[family]

        rows.append({
            "name": name,
            "family": family,
            "parameter": parameter,
            "value": hyperparameters[parameter],
            **compute_config_stats(P, f1s),
        })

    if not rows:
        raise FileNotFoundError(f"No sweep results found in {results_dir}. Run scripts/multiple_run_configurations.py first.")

    return pd.DataFrame(rows).sort_values(["family", "value"]).reset_index(drop=True)
