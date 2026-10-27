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
    node_results=None, #This parameter is currently not used in the function but is included for potential future use.
    pos=None, #This parameter is currently not used in the function but is included for potential future use.
    output_path="P5-seed-GNN-project/gcn_seed_project/figures/accuracy_boxplot.png", #TODO: Update the default output path to a more appropriate location, that might actually work :).
    title="Accuracy Distribution Across Seeds",
    figsize=(10, 6),
):
    """
    Plot the distribution of accuracy values across experimental
    configurations or seeds using a boxplot.

    Parameters
    ----------
    data : dict or pandas.DataFrame
        Accuracy values grouped by experimental configuration.

        Dictionary example:
        {
            "Seed 1": [0.85, 0.87, 0.86],
            "Seed 2": [0.83, 0.84, 0.82],
        }

        DataFrame example:
        pd.DataFrame({
            "Seed": ["Seed 1", "Seed 1", "Seed 2"],
            "Accuracy": [0.85, 0.87, 0.83],
        })

    node_results : pandas.DataFrame or dict, optional
        Optional node-level results. Currently not used.

    pos : optional
        Optional node layout positions. Currently not used.

    output_path : str or pathlib.Path
        File path where the boxplot will be saved.

    title : str
        Title of the plot.

    figsize : tuple
        Width and height of the figure in inches.

    Returns
    -------
    matplotlib.figure.Figure
        The generated figure.

    Raises
    ------
    ValueError
        If the input data is empty or contains no valid accuracy values.
    TypeError
        If the input data has an unsupported type.
    """

    # ---------------------------------------------------------
    # 1. Validate and prepare input data
    # ---------------------------------------------------------

    if data is None:
        raise ValueError("Input data cannot be None.")

    if isinstance(data, dict):

        if not data:
            raise ValueError("Input dictionary cannot be empty.")

        df = pd.DataFrame(
            [
                {
                    "Configuration": config,
                    "Accuracy": accuracy,
                }
                for config, values in data.items()
                for accuracy in values
            ]
        )

    elif isinstance(data, pd.DataFrame):

        if data.empty:
            raise ValueError("Input DataFrame cannot be empty.")

        # Support common column names.
        if "Accuracy" in data.columns:
            accuracy_col = "Accuracy"
        elif "accuracy" in data.columns:
            accuracy_col = "accuracy"
        else:
            raise ValueError(
                "DataFrame must contain an 'Accuracy' "
                "or 'accuracy' column."
            )

        # Find the configuration column.
        if "Seed" in data.columns:
            config_col = "Seed"
        elif "Configuration" in data.columns:
            config_col = "Configuration"
        elif "seed" in data.columns:
            config_col = "seed"
        elif "configuration" in data.columns:
            config_col = "configuration"
        else:
            raise ValueError(
                "DataFrame must contain a grouping column "
                "such as 'Seed' or 'Configuration'."
            )

        df = data[[config_col, accuracy_col]].copy()

        df.columns = ["Configuration", "Accuracy"]

    else:
        raise TypeError(
            "data must be a dictionary or pandas DataFrame."
        )

    # Convert accuracy to numeric and remove invalid values.
    df["Accuracy"] = pd.to_numeric(
        df["Accuracy"],
        errors="coerce",
    )

    df = df.dropna(subset=["Configuration", "Accuracy"])

    # Accuracy values must be between 0 and 1.
    df = df[
        (df["Accuracy"] >= 0)
        & (df["Accuracy"] <= 1)
    ]

    if df.empty:
        raise ValueError(
            "No valid accuracy values found. "
            "Accuracy must be between 0 and 1."
        )

    # ---------------------------------------------------------
    # 2. Prepare groups for the boxplot
    # ---------------------------------------------------------

    grouped = df.groupby(
        "Configuration",
        sort=False,
    )

    labels = list(grouped.groups.keys())

    accuracy_values = [
        group["Accuracy"].to_numpy()
        for _, group in grouped
    ]

    # ---------------------------------------------------------
    # 3. Create the boxplot
    # ---------------------------------------------------------

    fig, ax = plt.subplots(figsize=figsize)

    ax.boxplot(
        accuracy_values,
        labels=labels,
        patch_artist=True,
        showfliers=True,
        flierprops={
            "marker": "o",
            "markerfacecolor": "red",
            "markeredgecolor": "black",
            "markersize": 6,
            "alpha": 0.8,
        },
        medianprops={
            "color": "black",
            "linewidth": 2,
        },
        boxprops={
            "facecolor": "lightblue",
            "edgecolor": "black",
            "linewidth": 1.2,
        },
        whiskerprops={
            "color": "black",
            "linewidth": 1.2,
        },
        capprops={
            "color": "black",
            "linewidth": 1.2,
        },
    )

    # ---------------------------------------------------------
    # 4. Add labels and styling
    # ---------------------------------------------------------

    ax.set_xlabel(
        "Experimental Configuration / Seed",
        fontsize=12,
    )

    ax.set_ylabel(
        "Accuracy",
        fontsize=12,
    )

    ax.set_title(
        title,
        fontsize=14,
        fontweight="bold",
    )

    ax.set_ylim(0, 1)

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.6,
    )

    plt.xticks(
        rotation=30,
        ha="right",
    )

    plt.tight_layout()

    # ---------------------------------------------------------
    # 5. Save the figure
    # ---------------------------------------------------------

    output_path = Path(output_path)

    # Create parent directories if necessary.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight",
    )

    print(
        f"Accuracy boxplot saved to: {output_path}"
    )

    return fig
