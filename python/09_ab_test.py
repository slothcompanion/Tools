# %% Plan: sample size before you launch
import numpy as np
import pandas as pd
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import (
    proportion_effectsize,
    proportions_ztest,
    confint_proportions_2indep,
)
from scipy import stats

effect = proportion_effectsize(0.11, 0.10)  # detect a 1-point lift from 10%
n = NormalIndPower().solve_power(effect, alpha=0.05, power=0.8, ratio=1)
print(f"Need about {np.ceil(n):.0f} users per arm")

# %% Check randomization: sample ratio mismatch (SRM)
ab = pd.read_csv("data/ab_test.csv")
counts = ab["variant"].value_counts().sort_index()
print("SRM chi-square p =", round(stats.chisquare(counts).pvalue, 3), "(want > 0.01)")

# %% Analyze conversion: lift, test and confidence interval
g = ab.groupby("variant")["converted"].agg(["sum", "count", "mean"])
z, p = proportions_ztest(g["sum"][["B", "A"]], g["count"][["B", "A"]])
lo, hi = confint_proportions_2indep(
    g.loc["B", "sum"], g.loc["B", "count"], g.loc["A", "sum"], g.loc["A", "count"]
)
lift = g.loc["B", "mean"] - g.loc["A", "mean"]
print(g.round(4))
print(f"Lift {lift:+.2%} (95% CI {lo:+.2%} to {hi:+.2%}), p = {p:.4f}")

# %% Revenue per user: Welch t-test plus bootstrap CI (skewed metric)
a, b = (ab.loc[ab["variant"] == v, "revenue"].to_numpy() for v in "AB")
print("Welch:", stats.ttest_ind(b, a, equal_var=False))
rng = np.random.default_rng(2026)
boot = [
    rng.choice(b, len(b)).mean() - rng.choice(a, len(a)).mean() for _ in range(2000)
]
print("Bootstrap 95% CI:", np.round(np.percentile(boot, [2.5, 97.5]), 3))

# %% Bayesian read-out: probability B beats A (Beta-Binomial)
draws_a = rng.beta(
    1 + g.loc["A", "sum"], 1 + g.loc["A", "count"] - g.loc["A", "sum"], 100_000
)
draws_b = rng.beta(
    1 + g.loc["B", "sum"], 1 + g.loc["B", "count"] - g.loc["B", "sum"], 100_000
)
print(f"P(B > A) = {(draws_b > draws_a).mean():.3f}")
