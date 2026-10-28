import torch
import matplotlib.pyplot as plt

from gcn_seed_project import plot_accuracy_boxplot, cfg

data = torch.load(cfg.RESULTS_ROOT / "baseline/results_2026-10-28.pt")

fig = plot_accuracy_boxplot(
    data=data["results"],
    metric="test_accuracy",
    output_path=f"{cfg.FIGURES_ROOT}/test_accuracy_boxplot.png",
    title="Test Accuracy Across Random Seeds",
)

