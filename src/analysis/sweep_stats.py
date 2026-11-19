from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from envs import consts
from .omnibus_test import seed_metrics, bootstrap_ci


def load_correctness_matrix(results_path: Path, labels: torch.Tensor, split_mask: torch.Tensor | None):
    """Return (hyperparameters, P) where P is a (n_nodes, k_seeds) 0/1 array of correct predictions."""
    saved = torch.load(results_path, map_location="cpu", weights_only=False)

    correct = torch.stack(
        [run["predictions"]["discrete"] == labels for run in saved["results"]],
        dim=1
    )
    if split_mask is not None:
        correct = correct[split_mask]

    return saved["hyperparameters"], correct.numpy()


def compute_config_stats(P: np.ndarray, n_boot: int = consts.SWEEP_BOOTSTRAP_RESAMPLES) -> dict:
    """The three numbers we compare across configurations, plus bootstrap CIs.

    - p_value:    Cochran's Q test. H0: every seed has the same accuracy.
    - acc_var:    variance of the per-seed accuracies (how much accuracy actually moves).
    - effect:     Q / (n * (k - 1)), a size-independent effect size for the seed effect.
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

        hyperparameters, P = load_correctness_matrix(path, labels, split_mask)
        parameter = consts.SWEEP_PARAMETERS[family]

        rows.append({
            "name": name,
            "family": family,
            "parameter": parameter,
            "value": hyperparameters[parameter],
            **compute_config_stats(P),
        })

    if not rows:
        raise FileNotFoundError(f"No sweep results found in {results_dir}. Run scripts/multiple_run_configurations.py first.")

    return pd.DataFrame(rows).sort_values(["family", "value"]).reset_index(drop=True)
