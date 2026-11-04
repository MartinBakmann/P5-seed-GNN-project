import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pandas import DataFrame
from torch_geometric.utils import degree

from envs import consts
from training.dataset import load_planetoid

def plot_degree_accuracy():
    _, data = load_planetoid(consts.DATA_ROOT, consts.DATASETS["Cora"])

    results_path = consts.RESULTS_ROOT / "node_results.csv"
    if not results_path.exists():
        raise FileNotFoundError(
            f"No node results found at {results_path}. Run scripts/run_experiment.py first."
        )

    node_results: DataFrame = pd.read_csv(results_path)

    # Cora's edge_index stores both directions of every edge, so counting
    # source occurrences gives each node's number of neighbours.
    node_degrees = degree(
        data.edge_index[0],
        num_nodes=data.num_nodes
    ).int().cpu().numpy()

    node_results["degree"] = node_degrees[node_results["node_id"]]

    split_rows = node_results["split"] == consts.DEGREE_ACCURACY_SPLIT
    degree_accuracy = (
        node_results.loc[split_rows]
        .groupby("degree")["correct_rate"]
        .mean()
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    ax.plot(
        degree_accuracy.index,
        degree_accuracy.values,
        marker="o"
    )

    ax.set_xlabel("Node degree (number of neighbours)")
    ax.set_ylabel("Average per-node accuracy across seeds")
    ax.set_title(
        f"Cora {consts.DEGREE_ACCURACY_SPLIT.capitalize()}-Node Accuracy by Degree"
    )
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylim(bottom=0.0)
    ax.grid(alpha=0.3)

    fig.tight_layout()
