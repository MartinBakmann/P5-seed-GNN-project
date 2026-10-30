from typing import Dict, Any
import torch


def calculate_class_metrics_by_seed(results: Dict[Any, Any]):

    metrics_by_seed = {}

    for run_result in results:
        seed = run_result["seed"]
        confusion_matrix = torch.as_tensor(
            run_result["confusion_matrix"]
        )

        if confusion_matrix.ndim != 2:
            raise ValueError(
                f"Confusion matrix for seed {seed} is not 2D"
            )

        if confusion_matrix.shape[0] != confusion_matrix.shape[1]:
            raise ValueError(
                f"Confusion matrix for seed {seed} is uneven"
            )

        num_classes = confusion_matrix.shape[0]
        metrics_by_seed[seed] = {}

        for class_idx in range(num_classes):
            correct_count = int(
                confusion_matrix[class_idx, class_idx].item()
            )

            total_count = int(
                confusion_matrix[class_idx, :].sum().item()
            )

            correct_percentage = (
                correct_count / total_count * 100
                if total_count > 0
                else float("nan")
            )

            metrics_by_seed[seed][f"class{class_idx}"] = {
                "correct_count": correct_count,
                "total_count": total_count,
                "correct_percentage": correct_percentage
            }

    return metrics_by_seed

