import torch
import pandas as pd
from training import loaders
from analysis import within_user_permutation, cochrans_q_test, pairwise_test
from envs import consts

prediction_results = torch.load(consts.RESULTS_ROOT / "baseline/results_2026-11-11.pt")
dataset, data = loaders.load_planetoid(consts.DATA_ROOT, "Cora")

#predictions_matrix = torch.stack([result["predictions"]["discrete"]== data.y for result in prediction_results["results"]], dim=0).numpy()



Matrix_is_cool = torch.stack([result["predictions"]["discrete"] == data.y for result in prediction_results["results"]], dim=1).numpy()

n_nodes, k_seeds = Matrix_is_cool.shape
wide_df = pd.DataFrame(
    Matrix_is_cool, 
    columns=[f"seed_{i}" for i in range(k_seeds)]
)

print(f"\n Permutation test says {within_user_permutation(Matrix_is_cool)}")
res = cochrans_q_test(Matrix_is_cool)
_,k = Matrix_is_cool.shape
print(f"\n Cochran's Q (via friedmanchisquare): Q = {res.statistic:.2f}, df = {k - 1}, p = {res.pvalue:.3g}")
pairwise_test(wide_df)