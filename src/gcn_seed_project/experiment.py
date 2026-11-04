import torch

from .model import GCN
from .results import save_seed_result
from .seed import set_seed
from .training import train_model
from .evaluation import predict, global_accuracy, conf_mat
from .consts import HYPER

def run_seed_experiment(
    dataset,
    data,
    seeds: range,       # Maybe update/delete typehint if relevant
    hidden_channels: int,
    dropout: float,
    learning_rate: float,
    max_epochs: int,
    layers: int
):
    run_results = []

    correct_counts = torch.zeros(
        data.num_nodes,
        dtype=torch.int32
    )

    for seed in seeds:
        set_seed(seed)
        print(f"Training on seed {seed}")

        model = GCN(
            in_channels = dataset.num_node_features,
            hidden_channels = hidden_channels,
            out_channels = dataset.num_classes,
            dropout = dropout,
            layers = layers
        )

        training_result = train_model(
            model,
            data,
            learning_rate=learning_rate,
            max_epochs=max_epochs
        )

        _, predictions = predict(model, data)  # ignore raw scores

        # TODO: Evaluation function API (for the different types of evaluations/metrics we want to keep track of/calculate)
        train_acc = global_accuracy(
            predictions,
            data.y,             # data.y is the correct classifications (labels)
            data.train_mask
        )

        val_acc = global_accuracy(
            predictions,
            data.y,
            data.val_mask
        )

        test_acc = global_accuracy(
            predictions,
            data.y,
            data.test_mask
        )

        correct = predictions == data.y     # Which nodes were correctly classified
        correct.int()
        correct_counts += correct.int()     # How many times a specific node was correctly classified (across all runs)
        # Correct_counts is a 2-tensor/matrix

        val_confusion = conf_mat(predictions, data.y, data.test_mask)

        run_result = {
            "seed": seed,
            "best_epoch": training_result["best_epoch"],
            "best_train_loss": training_result["best_train_loss"],
            "best_val_loss": training_result["best_val_loss"],
            "train_accuracy": train_acc,
            "val_accuracy": val_acc,
            "test_accuracy": test_acc,
            "confusion_matrix": val_confusion,
            "predictions": predictions.cpu()
        }

        run_results.append(run_result)

    save_seed_result({
        "hyperparameters": HYPER,
        "results": run_results
    })

    # Average correct classification
    correct_rates = correct_counts.float() / len(seeds)

    return run_results, correct_counts, correct_rates#, best_model