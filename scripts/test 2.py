import numpy as np
import torch

import matplotlib.pyplot as plt
import scipy.stats as stats

from envs import consts
from analysis import calculate_class_metrics_by_seed

dictionary = torch.load(
    consts.RESULTS_ROOT / "baseline/results_2026-11-05.pt",
    map_location="cpu",
    weights_only=False
)

# metric = "f1"
_, metrics = calculate_class_metrics_by_seed(dictionary["results"])
# seed_data_list = torch.cat([d[f"{metric}"] for d in metrics]).numpy()

# Assume `seed_data_list` is your list of dictionaries, one per seed
class_idx = 0

# Extract correct counts and total counts across all seeds
corrects    = np.array([seed['correct_count'][class_idx].item() for seed in metrics])
totals      = np.array([seed['total_count'][class_idx].item() for seed in metrics])
proportions = corrects / totals

print("Proportions across seeds:\n", proportions)
print("Mean proportion:", np.mean(proportions))
print("Standard deviation across seeds:", np.std(proportions))

# Theoretical binomial variance for a single trial with mean p
p_mean = np.mean(proportions)
n_avg = np.mean(totals)
theoretical_std = np.sqrt((p_mean * (1 - p_mean)) / n_avg)
print("Theoretical Binomial Std (sampling noise):", theoretical_std)

# If empirical std is significantly larger than theoretical_std, 
# the variance is due to training instability/seed differences, not just sampling noise!





f1_scores = np.array([seed['f1'][class_idx].item() for seed in metrics])

# Fit a Beta distribution parameters (alpha, beta, loc, scale)
# Note: Beta expects data strictly in (0, 1). If scores are exactly 0 or 1, clip slightly.
clipped_scores = np.clip(f1_scores, 1e-5, 1 - 1e-5)
alpha, beta_param, loc, scale = stats.beta.fit(clipped_scores, floc=0, fscale=1)

print(f"Fitted Beta Distribution -> Alpha: {alpha:.3f}, Beta: {beta_param:.3f}")

# Plotting the empirical data vs the fitted Beta distribution
fig, ax = plt.subplots(figsize=(8, 5))

# Plot histogram of actual seed values
ax.hist(f1_scores, bins=10, density=True, alpha=0.6, color='skyblue', label='Seed F1 Scores')

# Plot fitted Beta PDF curve
x = np.linspace(0, 1, 200)
pdf_fitted = stats.beta.pdf(x, alpha, beta_param, loc=loc, scale=scale)
ax.plot(x, pdf_fitted, 'r-', lw=2, label=f'Fitted Beta (alpha={alpha:.2f}, beta={beta_param:.2f})')

ax.set_title(f'Beta Distribution Fit for Class {class_idx} F1-Score Across Seeds')
ax.set_xlabel('F1 Score')
ax.set_ylabel('Density')
ax.legend()
plt.show()