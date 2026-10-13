# pyright: reportAttributeAccessIssue=false
#! The above is made to ignore the attibute access warning from the linter
#! It is okay to ignore this, because the libs generate class attributes dynamically at runtime

# Libs
import src.dataset as loaders

# Own modules
from src.experiment import run_seed_experiment
from src.results import save_node_results

from src.config import (
      DATA_ROOT
    , HIDDEN_CHANNELS
    , DROPOUT
    , LEARNING_RATE
    , MAX_EPOCHS
    , NUM_SEEDS
    , RESULTS_ROOT
    , DATASETS
)


def main():

    dataset, data = loaders.load_planetoid(DATA_ROOT, DATASETS["Cora"])

    print("=== Cora Dataset ===")
    print(f"Nodes: {data.num_nodes}")
    print(f"Edges: {data.num_edges}")
    print(f"Node features: {data.num_node_features}")
    print(f"Classes: {dataset.num_classes}\n")

    print("=== Tensor Shapes ===")
    print(f"x: {data.x.shape}")
    print(f"edge_index: {data.edge_index.shape}")
    print(f"y: {data.y.shape}\n")

    print("=== Dataset Split ===")
    print(f"Training nodes: {data.train_mask.sum().item()}")
    print(f"Validation nodes: {data.val_mask.sum().item()}")
    print(f"Test nodes: {data.test_mask.sum().item()}\n")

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

    print("=== Results ===")
    for result in run_results:
        print(f"Seed: {result["seed"]} | Best Epoch: {result["best_epoch"]} | Acc: {result["val_accuracy"]:0.4f} | Test: {result["test_accuracy"]:0.4f}")
    print()

    print(f"Shape/size of results: {correct_rates.shape}")  # Number of entries/nodes
    print(f"Minimum rate: {correct_rates.min().item()}")            # The rate at whitch a specific (the worst) node was correctly classified
    print(f"Max rate: {correct_rates.max().item()}")

    test_rates = correct_rates[data.test_mask]
    print(f"Mean hit-rate: {test_rates.mean().item()}\n")             # Mean of the average. The average test-accuracy.

    print(node_df.head())
    print(node_df.shape)

if __name__ == "__main__":
    main()
