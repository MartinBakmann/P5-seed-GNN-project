from typing import Any
from torch import Tensor
import torch


def calculate_class_metrics_by_seed(results: dict) -> dict[str, Any]:
    metrics_by_seed = {}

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

        num_classes = confusion_matrix.shape[0]
        metrics_by_seed[seed] = {}

        for class_idx in range(num_classes):
            metrics_by_seed[seed][f"class{class_idx}"] =\
                calculate_class_metrics(confusion_matrix, class_idx)

    return metrics_by_seed

# For reference:
# Python list slicing: [start:stop:step]. So, [cls:] = all elements starting from index cls.
    # Defaults: start=0, stop=len, step=1
# Tensor slicing: Tensors are multidimensional, so each dimension gets its own start:stop:step numbers.
    # [:2, 1:3] = [0:2:1, 1:3:1] for a 2nd-order tensor (a matrix)
    # [cls, :] = [cls:len:1 , 1:len:1] = "take every entry(1:len:1) of the cls'th row(cls:len:1)"
def calculate_class_metrics(cm: Tensor, cls) -> dict[str, Any]:
    sum_cm = cm.sum()

    sum_row = cm[cls, :].sum()      # number of times this class actually occurred
    sum_col = cm[:, cls].sum()      # number of times this class was picked by the classifier

    tp = cm[cls, cls]       # true positive: model classified correctly
    tn = sum_cm - sum_row - sum_col + tp    # model correctly identified that the node was some other class
    fn = sum_row - tp       # model guessed some other class, when it should have guessed this class
    fp = sum_col - tp       # model guessed this class, when it should have guessed some other class

    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    cls_acc = (tp + tn) / (tp + tn + fp + fn)#; total_cm_acc += cls_acc
    specificity = tn / (tn + fp)
    f1 = 2 * precision * recall / (precision + recall)

    return {
        "precision": precision,
        "recall": recall,           # Previously "correct_percentage"
        "f1": f1,
        "cls_acc": cls_acc,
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
        }
    }
