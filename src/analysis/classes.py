from typing import Any
from torch import Tensor
import torch


def calculate_class_metrics_by_seed(results: dict):
    metrics_by_seed = {}
    all_metrics_list = []

    for run_result in results:
        seed = run_result["seed"]
        confusion_matrix = torch.as_tensor(
            run_result["confusion_matrix"]
        )

        # Validation
        if confusion_matrix.ndim != 2:
            raise ValueError(f"Confusion matrix for seed {seed} is not 2D")

        if confusion_matrix.shape[0] != confusion_matrix.shape[1]:
            raise ValueError(f"Confusion matrix for seed {seed} is uneven")

        all_metrics = calculate_class_metrics(confusion_matrix)
        all_metrics_list.append(all_metrics)

        num_classes = confusion_matrix.shape[0]
        metrics_by_seed[seed] = {}
        for class_idx in range(num_classes):
            # Regular matrics (directly-stored tensors)
            metrics_by_seed[seed][f"class{class_idx}"] = {
                metric_name: values[class_idx]
                for metric_name, values in all_metrics.items()
                if metric_name != "raw_counts"
            }

            # Raw counts (nested dict[str, tensor])
            metrics_by_seed[seed][f"class{class_idx}"]["raw_counts"] = {
                sub_key: (  # key
                    sub_val[class_idx] # Get the value from the tensor
                    if isinstance(sub_val, Tensor) and sub_val.ndim > 0  # Sanity (because sum_cm is not a tensor)
                    else sub_val
                )
                for sub_key, sub_val in all_metrics["raw_counts"].items()
            }

        # Old
        # for class_idx in range(num_classes):
        #     metrics_by_seed[seed][f"class{class_idx}"] =\
        #         calculate_class_metrics(confusion_matrix, class_idx)

    return metrics_by_seed, all_metrics_list

# For reference:
# Python list slicing: [start:stop:step]. So, [cls:] = all elements starting from index cls.
    # Defaults: start=0, stop=len, step=1
# Tensor slicing: Tensors are multidimensional, so each dimension gets its own start:stop:step numbers.
    # [:2, 1:3] = [0:2:1, 1:3:1] for a 2nd-order tensor (a matrix)
    # [cls, :] = [cls:len:1 , 1:len:1] = "take every entry(1:len:1) of the cls'th row(cls:len:1)"
# Note on metrics (from Lecture 7 slides):
    # Precision: how many of the items the model predicted as class3 were actually class3
    # Recall (Sensitivity): how many of the actual class3 instances in the dataset the model managed to find
    # Specificity: When the true class is some other class, how often does the classifier pick some other class (doesn't matter if the other class is correct)
    # F1: "harmonic mean" of precision and recall.
def calculate_class_metrics(cm: Tensor) -> dict[str, Tensor | dict[str, Tensor]]:
    sum_cm = cm.sum()

    # Shape: [num_classes]
    sum_row = cm.sum(dim=1)      # number of times this class actually occurred
    sum_col = cm.sum(dim=0)      # number of times this class was picked by the classifier

    #Shape: [num_classes]
    tp = cm.diag()   # cm[cls, cls]       # true positive: model classified correctly
    tn = sum_cm - sum_row - sum_col + tp    # model correctly identified that the node was some other class
    fn = sum_row - tp       # model guessed some other class, when it should have guessed this class
    fp = sum_col - tp       # model guessed this class, when it should have guessed some other class

    # Vectorized (doing once on the entire matrix at once,
        # so we do not pass the same matrix to the same function
        # over and over again)
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    cls_acc = (tp + tn) / (tp + tn + fp + fn)#; total_cm_acc += cls_acc
    specificity = tn / (tn + fp)
    f1 = 2 * precision * recall / (precision + recall)

    return {
        "precision": precision,
        "recall": recall,           # Previously "correct_percentage"
        "f1": f1,
        "accuracy": cls_acc,
        "specificity": specificity,
        "correct_count": tp,
        "total_count": sum_row,
        "raw_counts": {  # Maybe useful later, idk
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "sum_cm": sum_cm,
            "sum_row": sum_row,
            "sum_col": sum_col
        },
    }

def save_class_metrics_per_seed(
    metrics_by_seed: dict,
    path: str
) -> None:

    torch.save(metrics_by_seed, path)

def calculate_class_spread(
    metrics_by_seed: dict,
    metric: str = "recall"
) -> dict[str, Any]:

    spread_by_class = {}

    # Get all classes from the first seed
    first_seed = next(iter(metrics_by_seed))
    classes = metrics_by_seed[first_seed].keys()

    for class_no in classes:

        # Collect the metric across all seeds
        values = torch.stack([
            metrics_by_seed[seed][class_no][metric]
            for seed in metrics_by_seed
        ]).float()

        # Calculate spread
        sd = torch.std(values, correction=0)
        value_range = torch.max(values) - torch.min(values)

        q1 = torch.quantile(values, 0.25)
        q3 = torch.quantile(values, 0.75)
        iqr = q3 - q1

        spread_by_class[class_no] = {
            metric: {
                "sd": sd.item(),
                "range": value_range.item(),
                "iqr": iqr.item()
            }
        }

    return spread_by_class


def save_class_spread(
    spread_by_class: dict,
    path: str
) -> None:

    torch.save(spread_by_class, path)
