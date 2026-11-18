from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RESULTS_ROOT = PROJECT_ROOT / "results"
FIGURES_ROOT = PROJECT_ROOT / "figures"
MODELS_ROOT = PROJECT_ROOT / "models"
DATA_ROOT = PROJECT_ROOT / "data"

DATASETS = {
	"Cora": "Cora",
	"CiteSeer": "CiteSeer",
	"PubMed": "PubMed",
    "other dataset": "API name thing"
}

LAYOUT_SEED = 42

NUM_VARIATIONS = 5

DEVICE: torch.device

DEGREE_ACCURACY_SPLIT = "test"

SEED_ACCURACY_METRIC = "test_accuracy"
CONFIDENCE_LEVEL = 0.95
OUTLIER_IQR_MULTIPLIER = 1.5    # Tukey's fences; the same rule matplotlib boxplots use for fliers