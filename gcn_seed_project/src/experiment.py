import torch

from .model import GCN
from .seed import set_seed
from .training import train_model
from .evaluation import predict, accuracy

def run_seed_experiment(
    dataset,
    data,
    seeds,
    hidden_channels,
    dropout,
    learning_rate,
    max_epochs
):
    run_results = []

    correct_counts = torch.zeros(
        data.num_nodes,
        dtype=torch.int32
    )

    for seed in seeds:
        set_seed(seed)

        model = GCN(
            in_channels = dataset.num_node_features,
            hidden_channels = hidden_channels,
            out_channels = dataset.num_classes,
            dropout = dropout
        )

        training_result = train_model(
            model,
            data,
            learning_rate=learning_rate,
            max_epochs=max_epochs
        )

        predictions = predict(model, data)

        train_acc = accuracy(
            predictions,
            data.y,
            data.train_mask
        )

        val_acc = accuracy(
            predictions,
            data.y,
            data.val_mask
        )

        test_acc = accuracy(
            predictions,
            data.y,
            data.test_mask
        )

        correct = predictions == data.y
        correct.int()
        correct_counts += correct.int()

        run_result = {
            "seed": seed,
            "best_epoch": training_result["best_epoch"],
            "best_train_loss": training_result["best_train_loss"],
            "best_val_loss": training_result["best_val_loss"],
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "test_accuracy": test_acc
        }

        run_results.append(run_result)

    correct_rates = correct_counts.float() / len(seeds)

    return run_results, correct_counts, correct_rates