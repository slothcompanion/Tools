# %% Kaplan-Meier: retention curves by channel
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import multivariate_logrank_test

cust = pd.read_csv("data/customers_clean.csv")
km = KaplanMeierFitter()
for ch, d in cust.groupby("channel"):
    km.fit(d["time_months"], d["event"], label=ch)
    print(f"{ch:8s} retained at 12 months: {km.predict(12):.3f}")
lr = multivariate_logrank_test(cust["time_months"], cust["channel"], cust["event"])
print(f"Log-rank p = {lr.p_value:.4g}")

# %% Cox proportional hazards: which factors speed up churn?
dat = pd.get_dummies(
    cust[
        ["time_months", "event", "support_tickets", "nps", "tenure_months", "channel"]
    ],
    columns=["channel"],
    drop_first=True,
    dtype=float,
)
cph = CoxPHFitter().fit(dat, duration_col="time_months", event_col="event")
print(
    cph.summary[["exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].round(
        3
    )
)

# %% Check the proportional hazards assumption
cph.check_assumptions(dat, p_value_threshold=0.01, show_plots=False)
