import matplotlib.pyplot as plt
import torch

from envs import consts
from analysis.classes import calculate_class_metrics_by_seed
from diagrams import plot_seed_class_heatmap

dictionary = torch.load(
    consts.RESULTS_ROOT / "baseline/results_2026-11-02.pt",
    map_location="cpu",
    weights_only=False
)

class_metrics = calculate_class_metrics_by_seed(
    dictionary["results"]
)

first_seed = list(class_metrics.keys())[0]
metrics = [
    key for key in class_metrics[first_seed]["class0"].keys()
        if key not in ["correct_count", "total_count", "raw_counts"]
]

for metric in metrics:
    plot_seed_class_heatmap(
        class_metrics,
        metric
    )
    plt.show()

    print(
        f"Seed {consts.LAYOUT_SEED} {metric}: {class_metrics[consts.LAYOUT_SEED]["class0"][f"{metric}"]}"
    )
    # break

print(class_metrics)
