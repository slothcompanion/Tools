# %% Isolation forest on multivariate customer behavior
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

cust = pd.read_csv("data/customers_clean.csv")
X = np.column_stack(
    [np.log(cust["monthly_spend"]), cust["support_tickets"], cust["nps"]]
)
iso = IsolationForest(contamination=0.01, random_state=2026).fit(X)
cust["anomaly_score"] = -iso.score_samples(X)  # higher = more unusual
cust["is_anomaly"] = iso.predict(X) == -1
print(
    cust.nlargest(5, "anomaly_score")[
        ["customer_id", "segment", "monthly_spend", "support_tickets", "nps"]
    ]
)

# %% Time-series anomalies: rolling median and MAD (robust z-score)
proc = pd.read_csv("data/process_daily.csv", parse_dates=["date"])
proc["rate"] = proc["defects"] / proc["units"]
# Trailing window: each day is judged only against the 28 days before it
past = proc["rate"].shift(1).rolling(28, min_periods=14)
med = past.median()
mad = past.apply(lambda w: np.median(np.abs(w - np.median(w))), raw=True)
proc["robust_z"] = 0.6745 * (proc["rate"] - med) / mad
print(proc.loc[proc["robust_z"].abs() > 3, ["date", "rate", "robust_z"]].round(3))
