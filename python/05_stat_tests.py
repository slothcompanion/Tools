# %% Setup
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.proportion import proportions_ztest

cust = pd.read_csv("data/customers_clean.csv")
ab = pd.read_csv("data/ab_test.csv")
spend = cust["monthly_spend"]

# %% Continuous outcome: 2 groups, 3+ groups, paired
a, b = (cust.loc[cust["channel"] == c, "nps"] for c in ["Web", "Sales"])
print("Welch t:", stats.ttest_ind(a, b, equal_var=False))
print("Wilcoxon rank-sum:", stats.mannwhitneyu(a, b))
groups = [g["nps"] for _, g in cust.groupby("region")]
print("ANOVA:", stats.f_oneway(*groups))
print("Kruskal-Wallis:", stats.kruskal(*groups))
before = np.random.default_rng(1).normal(42, 4, 50)
after = before - 1.5
print("Paired t:", stats.ttest_rel(before, after))
print("Wilcoxon signed-rank:", stats.wilcoxon(before, after))

# %% Categorical and proportions
tab = pd.crosstab(cust["segment"], cust["churned"])
chi2, p, dof, _ = stats.chi2_contingency(tab)
print(f"Chi-square: chi2={chi2:.2f} p={p:.4f}")
print(
    "Fisher (2x2):", stats.fisher_exact(pd.crosstab(cust["treatment"], cust["churned"]))
)
conv = ab.groupby("variant")["converted"].agg(["sum", "count"])
print("Two-proportion z:", proportions_ztest(conv["sum"], conv["count"]))

# %% Correlation
print("Pearson:", stats.pearsonr(cust["support_tickets"], cust["nps"]))
print("Spearman:", stats.spearmanr(cust["support_tickets"], cust["nps"]))

# %% Regression family: linear, robust/quantile, logistic, count
print(smf.ols("nps ~ support_tickets + tenure_months", cust).fit().params)
print(
    smf.quantreg("monthly_spend ~ support_tickets + C(segment)", cust)
    .fit(q=0.5)
    .params.round(2)
)
logit = smf.logit("churned ~ tenure_months + support_tickets + nps", cust).fit(disp=0)
print("Odds ratios:", np.exp(logit.params).round(3).to_dict())
pois = smf.glm("support_tickets ~ C(segment)", cust, family=sm.families.Poisson()).fit()
nb = smf.negativebinomial("support_tickets ~ C(segment)", cust).fit(disp=0)
print("Poisson vs NB AIC:", round(pois.aic, 1), round(nb.aic, 1))

# %% Nested data: mixed-effects model and GEE (customers within regions)
# Region variance is near zero in this data (a convergence warning is expected),
# which tells you a plain regression would do. Keep the model when groups differ.
import warnings

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    mixed = smf.mixedlm("nps ~ support_tickets", cust, groups=cust["region"]).fit()
print(mixed.params.round(3))
gee = smf.gee(
    "churned ~ support_tickets", "region", cust, family=sm.families.Binomial()
).fit()
print(gee.params.round(3))

# %% Many comparisons: adjust p-values
from statsmodels.stats.multitest import multipletests

pvals = [0.01, 0.04, 0.03, 0.20]
print("Holm-adjusted:", multipletests(pvals, method="holm")[1].round(3))
