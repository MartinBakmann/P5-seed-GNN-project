import datetime
import time
from typing import Dict, Any

import pandas as pd
from pathlib import Path
import numpy as np
import torch
from torch import nn

from .consts import MODELS_ROOT, RESULTS_ROOT


def save_run_results(run_results, path):
    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    dataframe = pd.DataFrame(run_results)

    dataframe.to_csv(path, index=False)

def save_node_results(
    data,
    correct_counts,
    correct_rates,
    path
):
    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    splits = np.full(
        data.num_nodes,
        "unassigned",
        dtype=object
    )

    splits[data.train_mask.cpu().numpy()] = "train"
    splits[data.val_mask.cpu().numpy()] = "validation"
    splits[data.test_mask.cpu().numpy()] = "test"

    node_df = pd.DataFrame({
        "node_id": range(data.num_nodes),
        "true_class": data.y.cpu().numpy(),
        "split": splits,
        "correct_count": correct_counts.cpu().numpy(),
        "correct_rate": correct_rates.cpu().numpy()
    })

    node_df.to_csv(path, index=False)

    return node_df

def save_model(model: nn.Module, name: str):
    Path(MODELS_ROOT).mkdir(
        parents=True,
        exist_ok=True
    )
    torch.save(model.state_dict(), MODELS_ROOT / f"{name}.pt")


# cfg.hyperparameters: {},
# path_to_model: path,
# metrics: { best_epoch, best_train_loss, best_val_loss, general_acc, etc }
# predictions: Tensor,
# confusion matrix: Tensor,
def save_seed_result(run_result: Dict[str, Any]):
    Path(RESULTS_ROOT / "baseline").mkdir(
        parents=True,
        exist_ok=True
    )
    torch.save(run_result, RESULTS_ROOT / f"baseline/results_{datetime.date.fromtimestamp(time.time())}.pt")
