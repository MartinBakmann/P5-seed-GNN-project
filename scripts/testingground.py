import torch
import pandas as pd
from training import loaders
from analysis import within_user_permutation, cochrans_q_test, pairwise_test, seed_metrics
from envs import consts
from scipy import stats

prediction_results = torch.load(consts.RESULTS_ROOT / "baseline/results_2026-12-03.pt")
dataset, data = loaders.load_planetoid(consts.DATA_ROOT, "Cora")

predictions = torch.stack([result["predictions"]["discrete"] == data.y for result in prediction_results["results"]], dim=1).numpy()



import matplotlib.pyplot as plt

permutation_result = within_user_permutation(predictions)

print(permutation_result)

plt.figure(figsize=(10, 5))

plt.hist(
    permutation_result.null_distribution,
    bins=50,
    color="steelblue",
    edgecolor="black",
    alpha=0.8,
    label="Permuted variances"
)

plt.axvline(
    permutation_result.statistic,
    color="red",
    linestyle="--",
    linewidth=2,
    label="Observed variance"
)

plt.xlabel("Variance of seed accuracies")
plt.ylabel("Frequency")
plt.title("Permutation Distribution of Seed Accuracy Variance")

plt.legend(title=f"p-value: {permutation_result.pvalue:.4f}")
plt.tight_layout()

plt.savefig("permutation_distribution.png", dpi=300)
plt.savefig("permutation_distribution.pdf")

plt.show()


res = cochrans_q_test(predictions)
_,k = predictions.shape
print(f"\n Cochran's Q (via friedmanchisquare): Q = {res.statistic:.2f}, df = {k - 1}, p = {res.pvalue:.3g}")

manual = seed_metrics(predictions)["q"]
builtin = stats.friedmanchisquare(*predictions.T).statistic
print(manual, builtin)  # should match to several decimals


n_nodes, k_seeds = predictions.shape
wide_df = pd.DataFrame(
    predictions,
    columns=[f"seed_{i}" for i in range(k_seeds)]
)
# pairwise_test(wide_df)
