
# import matplotlib.pyplot as plt
# import matplotlib as mpl
# import networkx as nx
import pandas as pd
import torch
import torch_geometric

from gcn_seed_project import (
    loaders,
    # PATHS,
    cfg,
    GCN
)
from gcn_seed_project.evaluation import *

def get_predictions():
    model = GCN(
        in_channels = dataset.num_node_features,
        hidden_channels = cfg.HIDDEN_CHANNELS,
        out_channels = dataset.num_classes,
        dropout = cfg.DROPOUT,
    )

    model.load_state_dict(torch.load(cfg.MODELS_ROOT / "best_model.pt", weights_only=True))
    return predict(model, data)


def main():
    predictions = get_predictions()
    print(conf_mat(predictions, data.y, data.val_mask))
    print(accuracy(predictions, data.y, data.val_mask).item())


if __name__ == "__main__":
    dataset, data = loaders.load_planetoid(cfg.DATA_ROOT, cfg.DATASETS["Cora"])
    main()
