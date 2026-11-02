from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_ROOT = PROJECT_ROOT / "results"
FIGURES_ROOT = PROJECT_ROOT / "figures"
MODELS_ROOT = PROJECT_ROOT / "models"
DATA_ROOT = PROJECT_ROOT / "data"

DATASETS = {        # Useful, because not all datasets use the same API
	"Cora": "Cora",
	"CiteSeer": "CiteSeer",
	"PubMed": "PubMed",
    "other dataset": "APi name thing"
}

PATHS = {
    "data": DATA_ROOT,
    "res": RESULTS_ROOT,
    "figs": FIGURES_ROOT,
    "models": MODELS_ROOT,
}

HIDDEN_CHANNELS = 32
DROPOUT = 0.5
LEARNING_RATE = 0.01
LAYERS = 3

MAX_EPOCHS = 1000
NUM_SEEDS = 50

LAYOUT_SEED = 42

DEGREE_ACCURACY_SPLIT = "test"

HYPER = {
    "lr": LEARNING_RATE,
    "dropout": DROPOUT,
    "hidden_channels": HIDDEN_CHANNELS,
    "max_epochs": MAX_EPOCHS,
    "layers": LAYERS
}
