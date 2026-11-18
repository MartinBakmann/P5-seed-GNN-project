import torch
from training import loaders
from analysis import seed_metrics, bootstrap_ci
from envs import consts

for i in range(2, 5):
    prediction_results = torch.load(consts.RESULTS_ROOT / f"baseline/results_layer_{i} (1).pt")
    dataset, data = loaders.load_planetoid(consts.DATA_ROOT, "Cora")

    predictions = torch.stack([result["predictions"]["discrete"] == data.y for result in prediction_results["results"]], dim=1).numpy()
    _,k = predictions.shape
    manual = seed_metrics(predictions)["q"]
    n = bootstrap_ci(predictions)

    print(f"\n\n===== {i} Layers =====")
    print(f"Point estimate:\nPoint:\t{manual / (k - 1)}\nCI (95%):\n{n["q"] / (k - 1)}\n")
    print(f"CI metrics:\n{n}")

