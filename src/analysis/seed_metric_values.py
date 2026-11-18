from torch import Tensor
import torch

def get_seed_metric_values(
        results: list[dict],
        metric: str
) -> tuple[list[int], Tensor]:
    if not results:
        raise ValueError("No results found")

    if metric not in results[0]:
        raise ValueError(
            f"Metric '{metric}' not foound in run results. "
            f"Available metrics: {list(results[0].keys())}"
        )

    seeds = [
        run_result["seed"]
        for run_result in results
    ]

    # accuracies are stored as 0-d tensors, so float() unwraps them (and also accepts plain numbers)
    values = torch.tensor([
        float(run_result[metric])
        for run_result in results
    ])

    return seeds, values