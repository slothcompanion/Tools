# %% Randomized retention offer: average effect first
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

cust = pd.read_csv("data/customers_clean.csv")
ate = (
    cust.loc[cust.treatment == 1, "churned"].mean()
    - cust.loc[cust.treatment == 0, "churned"].mean()
)
print(f"Average effect of the offer on churn: {ate:+.3f}")

# %% T-learner: one model per arm, uplift = difference in predicted churn
X_cols = ["tenure_months", "monthly_spend", "support_tickets", "nps"]
tr, te = train_test_split(cust, test_size=0.5, random_state=2026)


def fit(d):  # swap in gradient boosting when effects are strongly nonlinear
    return LogisticRegression(max_iter=2000).fit(d[X_cols], d["churned"])


m1, m0 = fit(tr[tr.treatment == 1]), fit(tr[tr.treatment == 0])
te = te.assign(
    uplift=m1.predict_proba(te[X_cols])[:, 1] - m0.predict_proba(te[X_cols])[:, 1]
)

# %% Validate on held-out data: observed effect by predicted-uplift tercile
te["group"] = pd.qcut(te["uplift"], 3, labels=["Most helped", "Middle", "Least helped"])
obs = te.groupby(["group", "treatment"], observed=True)["churned"].mean().unstack()
print((obs[1] - obs[0]).rename("observed_effect").round(3))

# %% Policy: target only customers whose predicted churn drops enough
target = te["uplift"] < -0.05
print(
    f"Target {target.mean():.0%} of customers; "
    f"mean predicted uplift there {te.loc[target, 'uplift'].mean():+.3f}"
)
# For heterogeneous effects with confidence intervals, use EconML:
# from econml.dml import CausalForestDML  (pip install econml)
