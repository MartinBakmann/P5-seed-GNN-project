import numpy as np
import dataclasses

import torch
from rich.progress import Progress, TextColumn, BarColumn, MofNCompleteColumn, TaskProgressColumn, \
    SpinnerColumn, TimeRemainingColumn

from envs import ExperimentConfig, consts

from training import run_named_experiment, set_seed


def config_experiment():
    # make run configurations

    consts.DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using {consts.DEVICE}")

    set_seed(0, deterministic=True) # Set cublas thing
    # exit(0)

    # Using linear spaced to define number of runs.
    # Alternatively arrange if we want start,stop,step
    base_cfg = ExperimentConfig(num_seeds=200)

    # If we want to do more "fair" sampling of variables, we could use "Latin Hypercube Sampling"
        # https://en.wikipedia.org/wiki/Latin_hypercube_sampling
    # We should probably also add weight-decay to Adam optimiser, and have that be a variable

    dropout_cfgs = [dataclasses.replace(base_cfg, dropout=val, name=f"dropout_{val:.2f}")
                            for val in np.linspace(.2, .8, consts.NUM_VARIATIONS)]

    learning_rate_cfgs = [dataclasses.replace(base_cfg, learning_rate=val, name=f"learning_rate_{val:.3f}")
                            for val in np.linspace(.001, .01, consts.NUM_VARIATIONS)]

    layer_cfgs = [dataclasses.replace(base_cfg, layers=val, name=f"layer_{val}")
                            for val in range(2, 7)] # Only three, because more layers would over-smooth

    channel_cfgs = [dataclasses.replace(base_cfg, hidden_channels=val, name=f"channel_{val}")
                            for val in [16, 32, 64, 128, 256]]

    all_cfgs = dropout_cfgs + learning_rate_cfgs + layer_cfgs + channel_cfgs


    with Progress(
        TextColumn("[progress.description]{task.description}"),  # type: ignore
        MofNCompleteColumn(),  # type: ignore
        SpinnerColumn(),  # type: ignore
        BarColumn(),  # type: ignore
        TaskProgressColumn(),  # type: ignore
        TimeRemainingColumn(elapsed_when_finished=True),  # type: ignore
        refresh_per_second=5  # Also sets rate for inner loop
    ) as progress:
        task = progress.add_task("Running experiment:", total=len(all_cfgs))

        for cfg in all_cfgs:
            run_named_experiment(cfg, True)

            progress.advance(task)


if __name__ == "__main__":
    config_experiment()
