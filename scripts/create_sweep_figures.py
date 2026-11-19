import matplotlib.pyplot as plt

from analysis import collect_sweep_stats
from diagrams import plot_all_sweeps
from envs import consts
from training import loaders


_, data = loaders.load_planetoid(consts.DATA_ROOT, consts.DATASETS["Cora"])

sweep = collect_sweep_stats(data, split=consts.SWEEP_SPLIT)

print(sweep.drop(columns=["parameter"]).round(5).to_string(index=False))
sweep.to_csv(consts.RESULTS_ROOT / "sweep_stats.csv", index=False)

plot_all_sweeps(sweep, title_suffix=f" ({consts.SWEEP_SPLIT} nodes)")
print(f"\nFigures saved to: {consts.FIGURES_ROOT / 'sweeps'}")

plt.show()
