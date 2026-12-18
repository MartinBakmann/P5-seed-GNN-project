from envs import consts, ExperimentConfig
import torch
from training import (
    loaders,
    save_node_results,
    run_seed_experiment
)


def main():
    consts.DEVICE = torch.device("cpu")
    cfg = ExperimentConfig(num_seeds=300)
    dataset, data = loaders.load_planetoid(consts.DATA_ROOT, cfg.dataset)

    print(f"=== {cfg.dataset.capitalize()} Dataset ===")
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

    print("=== Hyperparameters ===")
    print(cfg.to_dict())
    print()


    seeds = range(consts.LAYOUT_SEED, consts.LAYOUT_SEED + cfg.num_seeds)


    run_results, correct_counts, correct_rates = run_seed_experiment(
        dataset=dataset,
        data=data,
        seeds=seeds,
        cfg=cfg
    )

    node_df = save_node_results(
        data=data,
        correct_counts=correct_counts,
        correct_rates=correct_rates,
        path=consts.RESULTS_ROOT / "node_results.csv"
    )

    print()
    print("=== Results ===")
    for result in run_results:
        print(f"Seed: {result["seed"]} | Best Epoch: {result["best_epoch"]} | Acc: {result["val_accuracy"]:0.4f} | Test: {result["test_accuracy"]:0.4f}")
    print()

    print(f"Shape/size of results: {correct_rates.shape}")  # Number of entries/nodes
    print(f"Minimum rate: {correct_rates.min().item()}")            # The rate at which a specific (the worst) node was correctly classified
    print(f"Max rate: {correct_rates.max().item()}")

    test_rates = correct_rates[data.test_mask]
    print(f"Mean hit-rate: {test_rates.mean().item()}\n")             # Mean of the average. The average test-accuracy.

    print(node_df.head())
    print(node_df.shape)

    print(run_results[0]["confusion_matrix"])

if __name__ == "__main__":
    main()

