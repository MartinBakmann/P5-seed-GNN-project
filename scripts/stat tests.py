import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
import torch

from envs import consts
from analysis import calculate_class_metrics_by_seed


dictionary = torch.load(
    consts.RESULTS_ROOT / "baseline/results_2026-11-02.pt",
    map_location="cpu",
    weights_only=False
)

metric = "f1"
_, metrics = calculate_class_metrics_by_seed(dictionary["results"])
matrix = torch.stack([d[f"{metric}"] for d in metrics])

for class_idx in range(7):
    f1s = matrix[:, class_idx]
    
    stat, p_value = stats.shapiro(f1s)

    print(f"Class {class_idx} {metric} Normality p-value: {p_value:.4f} "
          f"({'Normal' if p_value > 0.05 else 'Non-normal'})"
    )

# res = stats.probplot(f1_class_a, plot=plt, rvalue=True)
# plt.show()


fig, ax = plt.subplots(2, 4, figsize=(14, 6))
ax = ax.flatten()

for class_idx in range(7):
    class_f1s = matrix[:, class_idx].numpy()

    # Plot a histogram or boxplot for this class
    ax[class_idx].hist(class_f1s, density=True, bins=5, edgecolor="black", alpha=0.7)
    mu, std = stats.norm.fit(class_f1s)


    xmin, xmax = ax[class_idx].get_xlim()
    x = np.linspace(xmin, xmax, 100)

    p = stats.norm.pdf(x, mu, std)

    ax[class_idx].plot(x, p, "r-", linewidth=2, label=f"N({mu:.2f}, {std:.2f}²)")
    ax[class_idx].set_title(f"Class {class_idx}")
    ax[class_idx].set_xlabel(f"{metric} Score")
    ax[class_idx].set_ylabel("Frequency")

# Hide/remove the 8th unused subplot slot
fig.delaxes(ax[7])

plt.tight_layout()
plt.show()

# hist, bin_edges = torch.histogram(f1_class_a, bins=7)
# plt.bar(bin_edges[:-1], hist.numpy(), width=torch.diff(bin_edges)
#         .numpy(), edgecolor="black")
# plt.title("Histogram from PyTorch Tensor")
# plt.xlabel("Value")
# plt.ylabel("Frequency")
# plt.show()
