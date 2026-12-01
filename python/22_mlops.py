# %% Train, version and save a model with its metadata
import hashlib, json, datetime as dt
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

cust = pd.read_csv("data/customers_clean.csv")
feats = ["tenure_months", "support_tickets", "nps"]
train = cust.sample(frac=0.7, random_state=2026)
live = cust.drop(train.index)
model = LogisticRegression(max_iter=1000).fit(train[feats], train["churned"])
data_hash = hashlib.sha256(pd.util.hash_pandas_object(train).values).hexdigest()[:12]
meta = {
    "version": "1.0.0",
    "trained": dt.date.today().isoformat(),
    "features": feats,
    "data_hash": data_hash,
    "auc_holdout": round(
        roc_auc_score(live["churned"], model.predict_proba(live[feats])[:, 1]), 3
    ),
}
joblib.dump(model, "models/churn_v1.joblib")
json.dump(meta, open("models/churn_v1.json", "w"), indent=2)
print(meta)


# %% Monitor drift: population stability index (PSI) per feature
def psi(expected, actual, bins=10):
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


shifted = live.assign(support_tickets=live["support_tickets"] + 1)  # simulate drift
for f in feats:
    print(
        f"{f:16s} PSI now {psi(train[f], live[f]):.3f}  "
        f"after shift {psi(train[f], shifted[f]):.3f}"
    )
print("Rule of thumb: < 0.1 stable, 0.1-0.25 watch, > 0.25 retrain or investigate")

# %% Tests and orchestration
# Run the unit tests with:  pytest -q python/tests
# Orchestration: python run_all.py runs every script in order (see the project root).
