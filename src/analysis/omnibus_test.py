import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from torch import Tensor


def var_of_seed_acc(*samples, axis):
    """Permutation statistic: variance of the per-seed means (location effect)."""
    means = np.stack([np.mean(s, axis=axis) for s in samples])
    return np.var(means, axis=0)

def within_user_permutation(M, n_resamples=9999, seed=0):
    """Shuffle seed labels within each user.
    permutation_type='samples' permutes values across the k samples (seeds)
    separately for each observation index (user) -- exactly the paired null.
    
    The idea is to shuffle the values accross seeds. If the mean is the same for all seeds, then the variance of the means should be small.
    If the mean do not depende on the seed, then the variance of the means should change too much if we mix the values across seeds. 
    If the variance of the means is too high, then we can reject the null hypothesis that the mean is the same for all seeds.

    The test computes the variance of the means of the seeds, and then compares 
    it to the distribution of variances obtained by permuting the seed labels within each user,
    counting how many times the permuted variance is greater than or equal to the observed variance.

    
    """
    return stats.permutation_test(
        tuple(M.T), var_of_seed_acc,
        permutation_type="samples", vectorized=True,
        n_resamples=n_resamples, alternative="greater",
        batch=200, rng=seed,
    )

def cochrans_q_test(M):
    """Cochran's Q test for binary outcomes across k related samples (seeds).
    
    M is a 2D array where rows are users and columns are seeds, with binary values (0/1).
    """
    return stats.friedmanchisquare(*M.T)

# Explicit version of the Cochran Q test (https://en.wikipedia.org/wiki/Cochran%27s_Q_test#Description)
def seed_metrics(P):
    """P: (n_nodes, k_seeds) array of 0/1 correctness."""
    P = P.astype(float)
    n, k = P.shape
    C = P.sum(0)          # correct per seed
    R = P.sum(1)          # correct per node
    T = P.sum()
    denom = k * T - (R ** 2).sum()
    q = (k - 1) * (k * (C ** 2).sum() - T ** 2) / denom if denom > 0 else 0.0
    acc = C / n
    return {
        "q": q,
        "q_norm": q / (n * (k - 1)),
        "acc_var": acc.var(ddof=1),
        "acc_mean": acc.mean(),
        "flip_frac": np.mean((R > 0) & (R < k)),
        # TODO: df (so we can say Q / df = 3.5 (3.5 times more than can be explained with random noise))
    }

# Bootstrapping confidence interval, so we can do stuff (and to compare configs better)
def bootstrap_ci(P, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    k = P.shape[1]
    boots = [seed_metrics(P[:, rng.integers(0, k, k)]) for _ in range(n_boot)]
    df = pd.DataFrame(boots)
    return df.quantile([0.025, 0.975])


def pairwise_test(wide):
    # Post-hoc: exact McNemar = binomial test on discordant pairs
    # The idea is to test all possible pairs of seeds. 
    # For each pair, we count the number of users that hit only in 
    # seed A and the number of users that hit only in seed B.
    # We care about the holm-adjusted p-values, because we are doing multiple comparisons.
    rows = []
    for a, b in combinations(wide.columns, 2):
        only_a = int(((wide[a] == 1) & (wide[b] == 0)).sum())
        only_b = int(((wide[a] == 0) & (wide[b] == 1)).sum())
        p = stats.binomtest(only_a, only_a + only_b, 0.5).pvalue if only_a + only_b else 1.0
        rows.append((a, b, wide[a].mean() - wide[b].mean(), only_a, only_b, p))
    post = pd.DataFrame(rows, columns=["seed_a", "seed_b", "hit_rate_diff", "a_only", "b_only", "p"])
    post["p_holm"] = holm(post["p"])
    print("\nPairwise exact McNemar (Holm):")
    print(post.sort_values("p_holm").round(4).to_string(index=False))

    # Per-user instability
    row = wide.values.astype(int).sum(axis=1)
    n, k = wide.values.shape
    print(f"\nUsers that flip between hit and miss across seeds: {np.mean((row > 0) & (row < k)):.1%}")


def holm(p):
    """Holm step-down adjustment.
    We need to adjust p-values for multiple comparisons, otherwise just by chance 
    we will find some significant differences. 
    
    The Holm method is a step-down procedure that controls the family-wise error rate.
    The idea is to sort the p-values, multiply each by the number of remaining hypotheses, 
    and then take the cumulative maximum. Finally, we reorder to match the original order of p-values.
    
    Wikipedia: https://en.wikipedia.org/wiki/Holm%E2%80%93Bonferroni_method explains it well.
    It is focus on what to accept or reject, not on the adjusted p-values themselves. 
    But it is easy to go from the acceptance criteria to the adjusted p-values. 
    As the acceptance is p <= alpha / (m - i + 1), we can multiply both sides by (m - i + 1) to get p * (m - i + 1) <= alpha.
    Just by multiplying the p-values by (m - i + 1) we get the adjusted p-values.
    """
    p = np.asarray(p)
    order = np.argsort(p)
    adj = np.maximum.accumulate((len(p) - np.arange(len(p))) * p[order])
    out = np.empty_like(adj)
    out[order] = np.minimum(adj, 1.0)
    return out




#Input:
#list of vectors of hit/miss across nodes and seeds

#tag element alle og udregn ACC/GNS
    #beregn variance af gennemsnit for hver seed
    #V_0 = variansen af gennemsnit for hver seed


#Mix hver række hele vejen ned
#Udregn ACC for blandingen
#beregn variance af gennemsnit for hver seed
#V_P = variansen af gennemsnit for hver seed

    #V_0......... V_P 

#Sammenlig V_0 med alle V_P
    #Hvis V_P >= V_0, så er det et hit
    #Hit's/antal permutations = p-value


