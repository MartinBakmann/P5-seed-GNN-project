import torch
from rich.progress import Progress, TextColumn, BarColumn, MofNCompleteColumn, TaskProgressColumn, \
    SpinnerColumn, TimeRemainingColumn

from envs import ExperimentConfig, consts
from .model import GCN
from .results import save_seed_result
from .set_seed import set_seed
from .train_model import train_model
from .evaluation import predict, global_accuracy, conf_mat


def run_seed_experiment(
    dataset,
    data,
    seeds: range,       # Maybe update/delete typehint if relevant
    cfg: ExperimentConfig,
    transient_progress: bool = False,
):
    run_results = []

    correct_counts = torch.zeros(
        data.num_nodes,
        dtype=torch.int32,
        device=consts.DEVICE
    )

    with Progress(
        TextColumn("[progress.description]{task.description}"),# type: ignore
        MofNCompleteColumn(),       # type: ignore
        SpinnerColumn(),            # type: ignore
        BarColumn(),                # type: ignore
        TaskProgressColumn(),       # type: ignore
        TimeRemainingColumn(elapsed_when_finished=True), # type: ignore
        transient=transient_progress,    # Enable to remove bar after finished
        refresh_per_second=5  # Also sets rate for inner loop
    ) as progress:
        task = progress.add_task("Training seed:", total=len(seeds))

        for seed in seeds:
            set_seed(seed)
            # print(f"Training on seed {seed}")

            model = GCN(
                in_channels = dataset.num_node_features,
                hidden_channels = cfg.hidden_channels,
                out_channels = dataset.num_classes,
                dropout = cfg.dropout,
                layers = cfg.layers
            ).to(consts.DEVICE)

            training_result = train_model(
                model,
                data,
                learning_rate=cfg.learning_rate,
                max_epochs=cfg.max_epochs
            )

            raw_predictions, predictions = predict(model, data)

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

                "predictions": {
                    "raw": raw_predictions.cpu(),
                    "discrete": predictions.cpu(),
                },
                "model": {k: v.cpu() for k, v in model.state_dict().items()},

                "train_accuracy": train_acc,
                "val_accuracy": val_acc,
                "test_accuracy": test_acc,
                "confusion_matrix": val_confusion
            }

            run_results.append(run_result)
            progress.advance(task)

    save_seed_result(
        run_result={
        "dataset": cfg.dataset,
        "hyperparameters": cfg.to_dict(),
        "results": run_results
        },
        name=cfg.name
    )

    # Average correct classification
    correct_rates = correct_counts.float() / len(seeds)

    return run_results, correct_counts, correct_rates