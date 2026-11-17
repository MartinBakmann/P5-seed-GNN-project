from typing import Any
import torch

from envs.consts import SEED_ACCURACY_METRIC, OUTLIER_IQR_MULTIPLIER
from .seed_metric_values import get_seed_metric_values

def detect_accuracy_outliers(
    results: list[dict],
    metric: str = SEED_ACCURACY_METRIC,
    iqr_multiplier: float = OUTLIER_IQR_MULTIPLIER
) -> dict[str, Any]:
    seeds, values = get_seed_metric_values(results, metric)

    q1 = torch.quantile(values, 0.25).item()
    q3 = torch.quantile(values, 0.75).item()
    iqr = q3 - q1

    # anything further than iqr_multiplier * IQR outside the middle 50% is flagged
    lower_fence = q1 - iqr_multiplier * iqr
    upper_fence = q3 + iqr_multiplier * iqr

    outliers = []
    for seed, value in zip(seeds, values.tolist()):
        if value < lower_fence:
            outliers.append({
                "seed": seed,
                "value": value,
                "reason": "below IQR fence"
            })
        if value > upper_fence:
            outliers.append({
                "seed": seed,
                "value": value,
                "reason": "above IQR fence"
            })

    return {
        "metric": metric,
        "rule": f"Q1 - {iqr_multiplier}*IQR / Q3 + {iqr_multiplier}*IQR",
        "lower_fence": lower_fence,
        "upper_fence": upper_fence,
        "outliers": outliers
    }
