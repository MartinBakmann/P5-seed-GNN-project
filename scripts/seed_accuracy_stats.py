import torch

from envs import consts
from analysis import (
    summarize_seed_accuracy,
    calculate_accuracy_confidence_interval,
    detect_accuracy_outliers
)

# result files are named "results_YYYY-MM-DD.pt", so sorting by name puts the newest last
result_files = sorted((consts.RESULTS_ROOT / "baseline").glob("results_*.pt"))
if not result_files:
    print("No baseline results found. Run scripts/run_experiement.py first.")
    exit(1)

results_path = result_files[-1]
dictionary = torch.load(
    results_path,
    map_location = "cpu",
    weights_only = False
)
results = dictionary["results"]

print(f"Loaded: {results_path.name}")
print(f"Hyperparameters: {dictionary['hyperparameters']}\n")

summary = summarize_seed_accuracy(results)
print(f"=== Summary of {summary['metric']} across {summary['num_seeds']} seeds ===")
for key in ["mean", "median", "sd", "variance", "min", "max", "range", "q1", "q3", "iqr"]:
    print(f"{key:>9}: {summary[key]:.4f}")
print()

interval = calculate_accuracy_confidence_interval(results)
print(f"=== {interval['confidence_level']:.0%} confidence interval for the mean ===")
print(f"[{interval['lower']:.4f}, {interval['upper']:.4f}] (mean {interval['mean']:.4f} ± {interval['margin_of_error']:.4f})\n")

outlier_report = detect_accuracy_outliers(results)
print(f"=== Outliers ({outlier_report['rule']}) ===")
print(f"Fences: [{outlier_report['lower_fence']:.4f}, {outlier_report['upper_fence']:.4f}]")
if not outlier_report["outliers"]:
    print("No outlier seeds")
for outlier in outlier_report["outliers"]:
    print(f"Seed {outlier['seed']}: {outlier[outlier_report['metric']]:.4f} ({outlier['reason']})")