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

# Vis alle resultater
print(class_metrics)

# Hent procenten for klasse 0 ved seed 1
print(
    class_metrics[1]["class0"]["correct_percentage"]
)