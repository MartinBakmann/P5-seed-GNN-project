from typing import Any
import math
import torch
from scipy import stats

from envs.consts import SEED_ACCURACY_METRIC, CONFIDENCE_LEVEL
from .seed_metric_values import get_seed_metric_values

def calculate_accuracy_confidence_interval(
    results: list[dict],
    metric: str = SEED_ACCURACY_METRIC,
    confidence_level: float = CONFIDENCE_LEVEL
) -> dict[str, Any]:
    if not 0 < confidence_level < 1:
        raise ValueError(f"Confidence_level must be between 0 and 1, but got {confidence_level}")

    _, values = get_seed_metric_values(results, metric)

    num_seeds = len(values)
    if num_seeds < 2:
        raise ValueError(f"At least 2 seeds are needed for a confidence interval, but got {num_seeds}")

    mean = values.mean().item()
    standard_error = torch.std(values, correction = 1).item() / math.sqrt(num_seeds)

    # t-distribution instead of the normal distribution, since the population SD is unknown
    # and the number of seeds can be small. Two-sided, so half of the remaining probability on each side.
    degrees_of_freedom = num_seeds - 1
    two_sided_quantile = (1 + confidence_level) / 2
    t_critical = stats.t.ppf(two_sided_quantile, degrees_of_freedom)

    margin_of_error = t_critical * standard_error

    return {
        "metric": metric,
        "num_seeds": num_seeds,
        "confidence_level": confidence_level,
        "mean": mean,
        "standard_error": standard_error,
        "margin_of_error": margin_of_error,
        "lower": mean - margin_of_error,
        "upper": mean + margin_of_error,
    }