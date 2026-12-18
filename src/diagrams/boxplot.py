import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.ticker import PercentFormatter

from pathlib import Path

def plot_accuracy_boxplot(
    data,
    metric="test_accuracy",
    output_path=None,
    title="Accuracy Across Random Seeds",
    show_outliers=True,
):

    # ---------------------------------------------------------
    # 1. Validate and prepare input data
    # ---------------------------------------------------------

    # Handle output from run_seed_experiment()
    if isinstance(data, list):

        if not data:
            raise ValueError("data cannot be an empty list.")

        if metric not in data[0]:
            raise ValueError(
                f"Metric '{metric}' not found in run results. "
                f"Available metrics: {list(data[0].keys())}"
            )

        values = [result[metric] for result in data]

        plot_data = [values]

        labels = [
            metric.replace("_", " ").title()
        ]

    # ---------------------------------------------------------
    # 2. Validate accuracy values
    # ---------------------------------------------------------

    cleaned_data = []

    for values in plot_data:

        values = [value.item() if hasattr(value, "item") else value
        for value in values
        ]

        values = pd.to_numeric(
            pd.Series(values),
            errors="coerce",
        ).dropna()

        # Accuracy values must be between 0 and 1
        values = values[
            (values >= 0)
            & (values <= 1)
        ]

        if values.empty:
            raise ValueError(
                "No valid accuracy values found. "
                "Accuracy must be between 0 and 1."
            )

        cleaned_data.append(
            values.to_numpy()
        )

    # ---------------------------------------------------------
    # 3. Create the boxplot and violin plot
    # ---------------------------------------------------------

    fig, (ax_box, ax_violin) = plt.subplots(
        1, 2, figsize=(10, 5), sharey=True, layout="constrained"
    )

    box = ax_box.boxplot(
        cleaned_data,
        tick_labels=labels,
        showfliers=show_outliers,
    )
    ax_box.set_ylabel("Accuracy")
    ax_box.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax_box.set_title("Boxplot")

    ax_violin.violinplot(
        cleaned_data,
        showmedians=True,
        showextrema=True,
    )
    ax_violin.set_xticks(range(1, len(labels) + 1), labels)
    ax_violin.set_title("Violin plot")

    # Label the five-number summary using the actual accuracy data.
    # Put the median on the left to avoid crowding the quartile labels.
    for i, values in enumerate(cleaned_data, start=1):
        minimum, q1, median, q3, maximum = np.percentile(
            values, [0, 25, 50, 75, 100]
        )
        box_right = max(box["boxes"][i - 1].get_xdata())
        box_left = min(box["boxes"][i - 1].get_xdata())
        annotations = [
            ("Q1", q1, box_right, 24, -9),
            ("Median", median, box_left, -24, 0),
            ("Q3", q3, box_right, 24, 9),
        ]
        if show_outliers:
            annotations.extend([
                ("Min", minimum, i, 30, -3),
                ("Max", maximum, i, 30, 3),
            ])
        for name, value, x, dx, dy in annotations:
            ax_box.annotate(
                f"{name}: {value:.2%}",
                xy=(x, value),
                xytext=(dx, dy),
                textcoords="offset points",
                ha="left" if dx > 0 else "right",
                va="center",
                fontsize=9,
                arrowprops=dict(arrowstyle="->", lw=0.8, shrinkA=3, shrinkB=2),
            )

    # Leave space for the labels on either side of the box.
    ax_box.set_xlim(0.35, len(labels) + 0.65)

    fig.suptitle(title)
    for ax in (ax_box, ax_violin):
        ax.grid(axis="y", linestyle="--", alpha=0.5)

    # Save if a path was supplied
    if output_path:
        Path(output_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )
        fig.savefig(
            output_path,
            bbox_inches="tight",
            dpi=300,
        )

    return fig
