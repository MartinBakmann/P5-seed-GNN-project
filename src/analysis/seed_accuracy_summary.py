from typing import Any
import torch

from envs.consts import SEED_ACCURACY_METRIC
from .seed_metric_values import get_seed_metric_values

def summarize_seed_accuracy(
        results: list[dict],
        metric: str = SEED_ACCURACY_METRIC
) -> dict[str, Any]:
    _, values = get_seed_metric_values(results, metric)

    if len(values) < 2:
        raise ValueError(f"At least 2 seeds are needed to measure spread")

    # sample stats (correction = 1), because the seeds we ran are a sample of all possible seeds
    sd = torch.std(values, correction = 1)
    variance = torch.var(values, correction = 1)

    # torch.median return the lower of the two middle values for an even count, quantile interpolates
    median = torch.quantile(values, 0.5)
    q1 = torch.quantile(values, 0.25)
    q3 = torch.quantile(values, 0.75)

    return {
        "metric": metric,
        "num_seeds": len(values),
        "mean": values.mean().item(),
        "median": median.item(),
        "sd": sd.item(),
        "variance": variance.item(),
        "min": values.min().item(),
        "max": values.max().item(),
        "range": (values.max() - values.min()).item(),
        "q1": q1.item(),
        "q3": q3.item(),
        "iqr": (q3 - q1).item()
    }