from envs import consts, ExperimentConfig
from training import (
    loaders,
    save_node_results,
    run_seed_experiment
)


def run_named_experiment(cfg: ExperimentConfig, print_name: bool=False):
    dataset, data = loaders.load_planetoid(consts.DATA_ROOT, cfg.dataset)
    data = data.to(consts.DEVICE)

    if print_name:
        print(f"Experiment: {cfg.name}")
        print(f"Hyperparameters:\n\t{cfg.to_dict()}\n")

    seeds = range(consts.LAYOUT_SEED, consts.LAYOUT_SEED + cfg.num_seeds)

    run_results, correct_counts, correct_rates = run_seed_experiment(
        dataset=dataset,
        data=data,
        seeds=seeds,
        cfg=cfg,
        transient_progress= not print_name, # Delete inner progressbars when done
            # not, since if we do not print the names, we do want to be transient
    )

    save_node_results(
        data=data,
        correct_counts=correct_counts.cpu(),
        correct_rates=correct_rates.cpu(),
        path=consts.RESULTS_ROOT / f"node_results_{cfg.name}.csv"
    )
