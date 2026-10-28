import torch
from gcn_seed_project import cfg
from analysis.classes import calculate_class_metrics_by_seed

dictionary = torch.load(
    cfg.RESULTS_ROOT / "baseline/results_2026-10-28.pt",
    map_location="cpu",
    weights_only=False
)

class_metrics = calculate_class_metrics_by_seed(
    dictionary["results"]
)

print(class_metrics)

print(
    f"Seed: {cfg.LAYOUT_SEED} - {class_metrics[cfg.LAYOUT_SEED]["class0"]["correct_percentage"]}%"
)