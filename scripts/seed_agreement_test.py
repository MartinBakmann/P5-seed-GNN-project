import matplotlib.pyplot as plt
import torch

from envs import consts
from analysis import calculate_seed_agreement_matrix
from diagrams import plot_seed_agreement_heatmap


dictionary = torch.load(
    consts.RESULTS_ROOT / "baseline/results_2026-11-11.pt",
    map_location="cpu",
    weights_only=False
)

results = dictionary["results"]

agreement_matrix = calculate_seed_agreement_matrix(
    results
)

seeds = [
    run_result["seed"]
    for run_result in results
]

plot_seed_agreement_heatmap(
    agreement_matrix,
    seeds
)

plt.show()