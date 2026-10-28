# pyright: reportArgumentType=false

import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from torch_geometric.utils import to_networkx
from pathlib import Path

def create_graph_layout(
    data,
    seed,
    k=0.04,
    iterations=100,
    compression=1.4
):
    G = to_networkx(
        data,
        to_undirected=True
    )

    pos = nx.spring_layout(
        G,
        seed=seed,
        k=k,
        iterations=iterations
    )

    for node, coordinates in pos.items():
        x, y = coordinates

        pos[node] = np.array([
            np.tanh(compression * x),
            np.tanh(compression * y)
        ])

    return G, pos

def plot_node_correctness(
    data,
    node_results,
    pos,
    output_path
):
    ...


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

    # Handle dictionary: label -> accuracy values
    elif isinstance(data, dict):

        if not data:
            raise ValueError("data cannot be an empty dictionary.")

        labels = list(data.keys())

        plot_data = list(data.values())

    # Handle DataFrame
    elif isinstance(data, pd.DataFrame):

        if metric not in data.columns:
            raise ValueError(
                f"Metric '{metric}' not found in DataFrame columns."
            )

        plot_data = [
            data[metric].tolist()
        ]

        labels = [
            metric.replace("_", " ").title()
        ]

    else:
        raise TypeError(
            "data must be a list of run results, "
            "a dictionary, or a pandas DataFrame."
        )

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
    # 3. Create the boxplot
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.boxplot(
        cleaned_data,
        tick_labels=labels,
        showfliers=show_outliers,
    )

    ax.set_ylabel("Accuracy")
    ax.set_title(title)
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