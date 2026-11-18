import torch
import pandas as pd
from training import loaders
from analysis import within_user_permutation, cochrans_q_test, pairwise_test, seed_metrics
from envs import consts
from scipy import stats

prediction_results = torch.load(consts.RESULTS_ROOT / "baseline/results_2026-11-05.pt")
dataset, data = loaders.load_planetoid(consts.DATA_ROOT, "Cora")

predictions = torch.stack([result["predictions"]["discrete"] == data.y for result in prediction_results["results"]], dim=1).numpy()


print(f"{within_user_permutation(predictions)}")

res = cochrans_q_test(predictions)
_,k = predictions.shape
# print(f"\n Cochran's Q (via friedmanchisquare): Q = {res.statistic:.2f}, df = {k - 1}, p = {res.pvalue:.3g}")

manual = seed_metrics(predictions)["q"]
builtin = stats.friedmanchisquare(*predictions.T).statistic
print(manual, builtin)  # should match to several decimals


n_nodes, k_seeds = predictions.shape
wide_df = pd.DataFrame(
    predictions,
    columns=[f"seed_{i}" for i in range(k_seeds)]
)
# pairwise_test(wide_df)
