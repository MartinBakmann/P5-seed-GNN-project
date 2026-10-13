# pyright: reportAttributeAccessIssue=false
#! The above is made to ignore the attibute access warning from the linter
#! It is okay to ignore this, because the libs generate class attributes dynamically at runtime

# Libs
from src.dataset import load_cora

# Own modules
from src.experiment import run_seed_experiment
from src.results import save_node_results

from src.config import (
    DATA_ROOT,
    HIDDEN_CHANNELS,
    DROPOUT,
    LEARNING_RATE,
    MAX_EPOCHS,
    NUM_SEEDS,
    RESULTS_ROOT
)


def main():

    dataset, data = load_cora(DATA_ROOT)

    print("=== Cora Dataset ===")
    print(f"Nodes: {data.num_nodes}")
    print(f"Edges: {data.num_edges}")
    print(f"Node features: {data.num_node_features}")
    print(f"Classes: {dataset.num_classes}")

    print()
    print("=== Tensor Shapes ===")
    print(f"x: {data.x.shape}")
    print(f"edge_index: {data.edge_index.shape}")
    print(f"y: {data.y.shape}")

    print()
    print("=== Dataset Split ===")
    print(f"Training nodes: {data.train_mask.sum().item()}")
    print(f"Validation nodes: {data.val_mask.sum().item()}")
    print(f"Test nodes: {data.test_mask.sum().item()}")

    seeds = range(NUM_SEEDS)

    run_results, correct_counts, correct_rates = run_seed_experiment(
        dataset=dataset,
        data=data,
        seeds=seeds,
        hidden_channels=HIDDEN_CHANNELS,
        dropout=DROPOUT,
        learning_rate=LEARNING_RATE,
        max_epochs=MAX_EPOCHS
    )

    node_df = save_node_results(
        data=data,
        correct_counts=correct_counts,
        correct_rates=correct_rates,
        path=RESULTS_ROOT / "node_results.csv"
    )

    print()
    print("=== Results ===")
    for result in run_results:
        print(f"Seed: {result["seed"]} | Best Epoch: {result["best_epoch"]} | Val: {result["val_accuracy"]:0.4f} | Test: {result["test_accuracy"]:0.4f}")

    print()
    print(correct_rates.shape)
    print(correct_rates.min())
    print(correct_rates.max()) 

    test_rates = correct_rates[data.test_mask]
    print(test_rates.mean())

    print()
    print(node_df.head())
    print(node_df.shape)

if __name__ == "__main__":
    main()
