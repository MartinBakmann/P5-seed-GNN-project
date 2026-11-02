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
