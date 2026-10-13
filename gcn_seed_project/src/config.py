from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_ROOT = PROJECT_ROOT / "results"
FIGURES_ROOT = PROJECT_ROOT / "figures"

DATA_ROOT = PROJECT_ROOT / "data"
DATASET_NAME = "Cora" #Cora/CiteSeer/PubMed

HIDDEN_CHANNELS = 32
DROPOUT = 0.5
LEARNING_RATE = 0.01

MAX_EPOCHS = 1000
NUM_SEEDS = 50

LAYOUT_SEED = 42