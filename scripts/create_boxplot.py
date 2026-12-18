import torch

from envs import consts
from diagrams import plot_accuracy_boxplot

data = torch.load(consts.RESULTS_ROOT / "baseline/results_2026-12-03.pt")

fig = plot_accuracy_boxplot(
    data=data["results"],
    metric="test_accuracy",
    output_path=f"{consts.FIGURES_ROOT}/test_accuracy_boxplot.png",
    title="Test Accuracy Across Random Seeds",
)

