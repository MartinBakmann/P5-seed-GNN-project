from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from envs import consts, ExperimentConfig


# stat column -> (short name, y-axis label, how to read it, has bootstrap CI columns)
SWEEP_STATS = {
    "p_value": (
        "p-value",
        "p-value (Cochran's Q, log scale)",
        "below red line = seeds give significantly different accuracy",
        False,
    ),
    "acc_var": (
        "Accuracy variance",
        "Variance of test accuracy across seeds",
        "higher = accuracy depends more on the seed",
        True,
    ),
    "effect": (
        "Effect size",
        "Seed effect size  Q / (n(k-1))",
        "higher = stronger seed effect",
        True,
    ),
}

# sweep family -> readable x-axis label
SWEEP_FAMILY_LABELS = {
    "channel": "Hidden channels (layer width)",
    "dropout": "Dropout rate",
    "layer": "Number of GCN layers",
    "learning_rate": "Learning rate",
}

# Families whose values double each step, so they are spaced evenly on a log2 axis
LOG2_X_FAMILIES = {"channel"}

DEFAULT_CONFIG = ExperimentConfig()


def _family_label(family: str) -> str:
    return SWEEP_FAMILY_LABELS.get(family, family.replace("_", " ").capitalize())


def plot_sweep_stat(sweep: pd.DataFrame, family: str, stat: str, ax=None, show_title: bool = True):
    """Universal plot: one statistic (y-axis) against one hyperparameter's values (x-axis).

    `sweep` is the DataFrame from analysis.collect_sweep_stats().
    The grey dotted line marks the value used in the default ExperimentConfig.
    """
    if stat not in SWEEP_STATS:
        raise ValueError(f"Unknown stat '{stat}'. Choose from {list(SWEEP_STATS)}")

    rows = sweep[sweep["family"] == family].sort_values("value")
    if rows.empty:
        raise ValueError(f"No configurations for family '{family}'. Available: {sweep['family'].unique().tolist()}")

    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 4.5))

    short_name, y_label, how_to_read, has_ci = SWEEP_STATS[stat]
    x = rows["value"].to_numpy()
    y = rows[stat].to_numpy()

    if has_ci:
        yerr = [y - rows[f"{stat}_low"].to_numpy(), rows[f"{stat}_high"].to_numpy() - y]
        ax.errorbar(x, y, yerr=yerr, marker="o", capsize=4, label="value (95% bootstrap CI)")
    else:
        ax.plot(x, y, marker="o")

    default_value = getattr(DEFAULT_CONFIG, rows["parameter"].iloc[0])
    ax.axvline(default_value, color="grey", linestyle=":", linewidth=1.2, label="default config")

    if stat == "p_value":
        ax.set_yscale("log")
        ax.axhline(consts.SWEEP_ALPHA, color="red", linestyle="--", linewidth=1, label=f"α = {consts.SWEEP_ALPHA}")
    else:
        ax.set_ylim(bottom=0)
        ax.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3))

    if family in LOG2_X_FAMILIES:
        ax.set_xscale("log", base=2)
        ax.minorticks_off()

    ax.set_xticks(x, labels=[f"{v:g}" for v in x])
    ax.set_xlabel(_family_label(family))
    ax.set_ylabel(y_label)
    ax.grid(linestyle="--", alpha=0.5)
    ax.legend(loc="best", fontsize=7)

    if show_title:
        ax.set_title(f"{short_name} vs. {_family_label(family)}\n({how_to_read})", fontsize=9)

    return ax


def plot_all_sweeps(sweep: pd.DataFrame, output_dir: Path | None = consts.FIGURES_ROOT / "sweeps", title_suffix: str = ""):
    """Run plot_sweep_stat for every (stat, family) combination.

    Saves one grid figure (rows = stats, columns = hyperparameters) plus one file per single plot,
    named '<stat>_vs_<hyperparameter>.pdf'.
    """
    families = list(dict.fromkeys(sweep["family"]))
    stats = list(SWEEP_STATS)

    grid, axes = plt.subplots(
        len(stats), len(families),
        figsize=(4.5 * len(families), 3.8 * len(stats)),
        squeeze=False,
    )
    for row, stat in enumerate(stats):
        for col, family in enumerate(families):
            plot_sweep_stat(sweep, family, stat, ax=axes[row][col])

    grid.suptitle(
        f"Seed effect across hyperparameter sweeps{title_suffix}\n"
        "Columns: which hyperparameter is varied (x-axis)  ·  Rows: which statistic is shown (y-axis)  ·  "
        "Every other hyperparameter is kept at its default",
        fontsize=11,
    )
    grid.tight_layout()

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        grid.savefig(output_dir / "sweep_grid.pdf", bbox_inches="tight")

        for stat in stats:
            for family in families:
                fig, ax = plt.subplots(figsize=(5.5, 4.5))
                plot_sweep_stat(sweep, family, stat, ax=ax)
                fig.tight_layout()
                fig.savefig(output_dir / f"{stat}_vs_{family}.pdf", bbox_inches="tight")
                plt.close(fig)

    return grid
