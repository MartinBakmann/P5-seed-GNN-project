
# Expose the dataset module as an alias (this will likely be changed later, as we define more loaders/a loader class
from . import dataset as loaders
from . import consts as cfg

from .experiment import run_seed_experiment
from .results import save_node_results, save_model

from .diagrams import plot_degree_accuracy, plot_seed_class_heatmap
from .visualization import create_graph_layout, plot_accuracy_boxplot

from .model import GCN


# Example of how to group things, if we feel like we want to do that
HYPER = {
    "lr": cfg.LEARNING_RATE,
    "dropout": cfg.DROPOUT,
    "hidden_channels": cfg.HIDDEN_CHANNELS,
    "max_epochs": cfg.MAX_EPOCHS,
}

PATHS = {
    "data": cfg.DATA_ROOT,
    "res": cfg.RESULTS_ROOT,
    "figs": cfg.FIGURES_ROOT,
    "models": cfg.MODELS_ROOT,
}

# What is imported when using "all" (the '*'-character)
__all__ = [
    "loaders",
    "run_seed_experiment",
    "save_node_results",
    "create_graph_layout",
    "plot_degree_accuracy",
    "plot_seed_class_heatmap",

    "GCN",

    "DATASETS",

    "PATHS",
    "HYPER",

    "DATA_ROOT",
    "RESULTS_ROOT",
    "FIGURES_ROOT",

    "HIDDEN_CHANNELS",
    "DROPOUT",
    "LEARNING_RATE",
    "MAX_EPOCHS",

    "NUM_SEEDS",
]