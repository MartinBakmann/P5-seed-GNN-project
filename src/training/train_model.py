# pyright: reportArgumentType=false

import torch
import torch.nn as nn
import copy
from rich.progress import Progress, TextColumn, BarColumn, MofNCompleteColumn, TaskProgressColumn, \
    SpinnerColumn, TimeRemainingColumn


def train_model(
    model: nn.Module,
    data,
    learning_rate,
    max_epochs
):

    best_val_loss = float("inf")
    best_train_loss = None
    best_epoch = None
    best_model_state = None

    loss_function = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    with Progress(
        TextColumn("[progress.description]{task.description}"),# type: ignore
        MofNCompleteColumn(),       # type: ignore
        SpinnerColumn(),            # type: ignore
        BarColumn(),                # type: ignore
        TaskProgressColumn(),       # type: ignore
        TimeRemainingColumn(elapsed_when_finished=True),    # type: ignore
        transient=True,
    ) as progress:
        task = progress.add_task("[blue]Epoch:", total=max_epochs)

        for epoch in range(max_epochs):

            # ----- Training -----
            model.train()

            optimizer.zero_grad()

            prediction = model(
                data.x,
                data.edge_index
            )

            current_loss = loss_function(
                prediction[data.train_mask],
                data.y[data.train_mask]
            )

            current_loss.backward()

            optimizer.step()


            # ----- Validation -----
            model.eval()

            with torch.no_grad():
                validation_output = model(
                    data.x,
                    data.edge_index
                )

                val_loss = loss_function(
                    validation_output[data.val_mask],
                    data.y[data.val_mask]
                )

                val_loss_value = val_loss.item()

                if val_loss_value < best_val_loss:

                    best_model_state = copy.deepcopy(
                        model.state_dict()
                    )

                    best_val_loss = val_loss_value
                    best_train_loss = current_loss.item()
                    best_epoch = epoch

            progress.update(task, advance=1)

    # torch is mad, because Mapping and dict are different. It des not really matter, it works regardless (hence the warning suppresion at the top)
    model.load_state_dict(best_model_state) # When done with training, load the best weights. These weights are the ones used during evaluations.

    return {
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_train_loss": best_train_loss
    }