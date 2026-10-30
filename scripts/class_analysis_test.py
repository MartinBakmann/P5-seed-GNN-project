import torch
import matplotlib.pyplot as plt
from gcn_seed_project import cfg, plot_seed_class_heatmap
from analysis.classes import calculate_class_metrics_by_seed

dictionary = torch.load(
    cfg.RESULTS_ROOT / "baseline/results_2026-10-29.pt",
    map_location="cpu",
    weights_only=False
)

class_metrics = calculate_class_metrics_by_seed(
    dictionary["results"]
)

print(class_metrics)

plot_seed_class_heatmap( # Calls the function to create a heatmap
    class_metrics
)

plt.show() # Shows the heatmap

print(
    f"Seed: {cfg.LAYOUT_SEED} - {class_metrics[cfg.LAYOUT_SEED]["class0"]["correct_percentage"]}%"
)