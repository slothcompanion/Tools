# %% Fit a model to audit
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

cust = pd.read_csv("data/customers_clean.csv")
X = pd.get_dummies(
    cust[["tenure_months", "support_tickets", "nps", "channel"]],
    drop_first=True,
    dtype=float,
)
X_tr, X_te, y_tr, y_te, g_tr, g_te = train_test_split(
    X, cust["churned"], cust["region"], test_size=0.3, random_state=2026
)
p = LogisticRegression(max_iter=1000).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
flag = p >= np.quantile(p, 0.8)

# %% Group fairness: selection rate, error rates and AUC by group
audit = pd.DataFrame({"g": g_te.to_numpy(), "y": y_te.to_numpy(), "p": p, "flag": flag})


def by_group(d):
    return pd.Series(
        {
            "n": len(d),
            "selection_rate": d["flag"].mean(),
            "tpr": d.loc[d.y == 1, "flag"].mean(),  # equal opportunity
            "fpr": d.loc[d.y == 0, "flag"].mean(),
            "auc": roc_auc_score(d["y"], d["p"]),
        }
    )


report = audit.groupby("g")[["y", "p", "flag"]].apply(by_group)
report["disparate_impact"] = report["selection_rate"] / report["selection_rate"].max()
print(report.round(3))
print("Flag groups with disparate impact below 0.8 (four-fifths rule) for review.")

# %% Privacy: k-anonymity check before sharing a table
quasi = ["segment", "region", "channel"]
sizes = cust.groupby(quasi).size()
print(f"Smallest group: {sizes.min()} rows; groups below k=10: {(sizes < 10).sum()}")

# %% Model card stub: document intended use, data, metrics and limits
card = {
    "model": "churn_logistic_v1",
    "owner": "analytics",
    "intended_use": "Rank customers for retention outreach; not for pricing or credit.",
    "training_data": "customers_clean.csv",
    "test_auc": round(roc_auc_score(y_te, p), 3),
    "fairness_checked_by": "region",
    "review_date": "2027-03-31",
}
print(card)
