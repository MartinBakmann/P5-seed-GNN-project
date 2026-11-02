import matplotlib.pyplot as plt
import torch

from src import cfg
from src.analysis.classes import calculate_class_metrics_by_seed
from src.diagrams import plot_seed_class_heatmap

dictionary = torch.load(
    cfg.RESULTS_ROOT / "baseline/results_2026-11-02.pt",
    map_location="cpu",
    weights_only=False
)

class_metrics = calculate_class_metrics_by_seed(
    dictionary["results"]
)

# print(class_metrics)

first_seed = list(class_metrics.keys())[0]
# Get all the relevant metrics
metrics = [
    key for key in class_metrics[first_seed]["class0"].keys()
        if key not in ["correct_count", "total_count", "raw_counts"]
]

for metric in metrics:
    plot_seed_class_heatmap( # Calls the function to create a heatmap
        class_metrics,
        metric
    )
    plt.show() # Shows the heatmap

    print(
        f"Seed {cfg.LAYOUT_SEED} {metric}: {class_metrics[cfg.LAYOUT_SEED]["class0"][f"{metric}"]}"
    )
    # break

print(class_metrics)
