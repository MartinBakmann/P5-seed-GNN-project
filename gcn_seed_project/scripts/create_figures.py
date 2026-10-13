# pyright: reportAttributeAccessIssue=false
#! The above is made to ignore the attribute access warning from the linter
#! It is okay to ignore this, because the libs generate class attributes dynamically at runtime

import matplotlib.pyplot as plt
import matplotlib as mpl
import networkx as nx
import pandas as pd

from src.dataset import load_planetoid
from src.visualization import create_graph_layout

from src.config import (
    DATA_ROOT,
    RESULTS_ROOT,
    FIGURES_ROOT,
    DATASETS
)


dataset, data = load_planetoid(DATA_ROOT, DATASETS["Cora"])

try:
    node_results = pd.read_csv(
        RESULTS_ROOT / "node_results.csv"
    )
except FileNotFoundError as e:
    print(f"Failed to load node results:\n{e}")
    exit(1)


test_rows = node_results["split"] == "test"

test_nodes = node_results.loc[
    test_rows,
    "node_id"
].tolist()

test_rates = node_results.loc[
    test_rows,
    "correct_rate"
].to_numpy()


non_test_rows = node_results["split"] != "test"

non_test_nodes = node_results.loc[
    non_test_rows,
    "node_id"
].tolist()



G, pos = create_graph_layout(
    data,
    seed=42,
    k=0.15,
    iterations=100,
    compression=1.8
)



fig, ax = plt.subplots(
    figsize=(12, 10)
)


nx.draw_networkx_edges(
    G,
    pos,
    ax=ax,
    width=0.2,
    alpha=0.10
)


# Draw the non-test nodes (in grey)
nx.draw_networkx_nodes(
    G,
    pos,
    ax=ax,
    nodelist=non_test_nodes,
    node_size=7,
    node_color="lightgray",
    alpha=0.4
)

#  Draw the test nodes (coloured per the rate at witch they were correctly classified)
nx.draw_networkx_nodes(
    G,
    pos,
    ax=ax,
    nodelist=test_nodes,
    node_size=14,
    node_color=test_rates,
    cmap=plt.cm.RdYlGn,
    vmin=0.0,
    vmax=1.0
)


norm = mpl.colors.Normalize(
    vmin=0.0,
    vmax=1.0
)

sm = mpl.cm.ScalarMappable(
    norm=norm,
    cmap=plt.cm.RdYlGn
)


colorbar = fig.colorbar(
    sm,
    ax=ax,
    fraction=0.035,
    pad=0.02
)

colorbar.set_label(
    "Proportion of runs classified correctly"
)


ax.set_title(
    "Cora Test-Node Classification Stability Across Seeds"
)

ax.set_axis_off()

plt.tight_layout()


FIGURES_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

output_path = FIGURES_ROOT / "cora_node_stability.pdf"

fig.savefig(
    output_path,
    bbox_inches="tight"
)

print(f"Figure saved to: {output_path}")

plt.show()