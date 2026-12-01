"""Create the synthetic datasets used by every R and Python module.

Run once from the project root:  python generate_data.py
All files are written to ./data and are shared by the R and Python code,
so both languages analyze exactly the same numbers.
"""

from pathlib import Path
import numpy as np
import pandas as pd

rng = np.random.default_rng(2026)
out = Path("data")
out.mkdir(exist_ok=True)

# 1. Customers: churn, drivers, survival, segmentation, uplift ----------------
n = 5000
seg = rng.choice(["Consumer", "SMB", "Enterprise"], n, p=[0.6, 0.3, 0.1])
region = rng.choice(["West", "Central", "East", "South"], n)
channel = rng.choice(["Web", "Partner", "Sales"], n, p=[0.5, 0.3, 0.2])
tenure = rng.integers(1, 72, n)
base_spend = {"Consumer": 40, "SMB": 220, "Enterprise": 1400}
spend = np.array([base_spend[s] for s in seg]) * rng.lognormal(0, 0.35, n)
tickets = rng.poisson(1.2 + 0.8 * (seg == "Enterprise"), n)
nps = np.clip(rng.normal(32 - 6 * tickets, 25), -100, 100).round()
treatment = rng.integers(0, 2, n)  # randomized retention offer
lin = (
    -1.2
    - 0.03 * tenure
    + 0.35 * tickets
    - 0.012 * nps
    + 0.4 * (channel == "Web")
    - 0.5 * (seg == "Enterprise")
    - treatment * (0.2 + 0.6 * (tickets >= 2))
)  # offer helps unhappy customers most
p_churn = 1 / (1 + np.exp(-lin))
churned = rng.binomial(1, p_churn)
# time to churn in months (Weibull), censored at 24 months of follow-up
scale = 40 * np.exp(-1.2 * (p_churn - p_churn.mean()))
t_event = scale * rng.weibull(1.3, n)
event = ((t_event <= 24) & (churned == 1)).astype(int)
time = np.where(event == 1, t_event, 24).round(2)
signup = pd.Timestamp("2022-01-01") + pd.to_timedelta(rng.integers(0, 1400, n), "D")
# inject a few data quality problems for the data-quality module
spend[rng.choice(n, 25, replace=False)] = np.nan
spend[rng.choice(n, 5, replace=False)] = -1
customers = pd.DataFrame(
    {
        "customer_id": [f"C{i:05d}" for i in range(1, n + 1)],
        "segment": seg,
        "region": region,
        "channel": channel,
        "signup_date": signup.date,
        "tenure_months": tenure,
        "monthly_spend": spend.round(2),
        "support_tickets": tickets,
        "nps": nps.astype(int),
        "treatment": treatment,
        "churned": churned,
        "time_months": time,
        "event": event,
    }
)
customers = pd.concat([customers, customers.iloc[[10, 20, 30]]])  # duplicates
customers.to_csv(out / "customers.csv", index=False)

# 2. Monthly revenue by region: trends and forecasting -------------------------
months = pd.date_range("2019-01-01", "2026-10-01", freq="MS")
rows = []
for r, lvl in {"West": 1200, "Central": 800, "East": 1000, "South": 650}.items():
    t = np.arange(len(months))
    season = 1 + 0.12 * np.sin(2 * np.pi * (t % 12) / 12)
    y = lvl * (1.006**t) * season * rng.lognormal(0, 0.04, len(t))
    rows.append(
        pd.DataFrame({"month": months.date, "region": r, "revenue_k": y.round(1)})
    )
pd.concat(rows).to_csv(out / "revenue_monthly.csv", index=False)

# 3. Daily process data: control charts and anomaly detection ------------------
days = pd.date_range("2026-01-01", periods=180, freq="D")
units = rng.integers(400, 600, len(days))
rate = np.full(len(days), 0.03)
rate[120:135] = 0.055  # a real shift
defects = rng.binomial(units, rate)
pd.DataFrame(
    {
        "date": days.date,
        "units": units,
        "defects": defects,
        "cycle_minutes": rng.normal(42, 4, len(days)).round(1),
    }
).to_csv(out / "process_daily.csv", index=False)

# 4. A/B test --------------------------------------------------------------------
m = 8000
variant = rng.choice(["A", "B"], m)
conv = rng.binomial(1, np.where(variant == "B", 0.118, 0.100))
rev = np.where(conv == 1, rng.gamma(2, 30, m), 0).round(2)
pd.DataFrame(
    {"user_id": range(1, m + 1), "variant": variant, "converted": conv, "revenue": rev}
).to_csv(out / "ab_test.csv", index=False)

# 5. Panel for difference-in-differences and synthetic control -------------------
units_ = [f"Store{i:02d}" for i in range(1, 31)]
periods = np.arange(1, 25)
fe = rng.normal(100, 15, len(units_))
rows = []
for i, u in enumerate(units_):
    treated = int(i < 10)
    for t in periods:
        post = int(t >= 13)
        y = fe[i] + 1.5 * t + 8 * treated * post + rng.normal(0, 2.5)
        rows.append((u, t, treated, post, round(y, 2)))
pd.DataFrame(rows, columns=["unit", "period", "treated", "post", "sales"]).to_csv(
    out / "panel_stores.csv", index=False
)

# 6. Regression discontinuity: program eligibility at score >= 60 ----------------
k = 3000
score = rng.uniform(20, 100, k)
got = (score >= 60).astype(int)
outcome = 50 + 0.4 * score + 6 * got + rng.normal(0, 5, k)
pd.DataFrame(
    {"score": score.round(2), "eligible": got, "outcome": outcome.round(2)}
).to_csv(out / "rdd.csv", index=False)

# 7. Support ticket text -----------------------------------------------------------
topics = {
    "billing": [
        "charged twice on my invoice",
        "refund for the billing error",
        "invoice amount is wrong",
        "payment failed and card was charged",
    ],
    "access": [
        "cannot log in after password reset",
        "account locked out again",
        "two factor code never arrives",
        "login page keeps timing out",
    ],
    "performance": [
        "dashboard is very slow to load",
        "report export takes forever",
        "app crashes when filtering data",
        "queries time out on large files",
    ],
    "feature": [
        "please add a dark mode",
        "would love an API for exports",
        "request: schedule reports by email",
        "need a mobile app version",
    ],
}
recs = []
for i in range(600):
    cat = rng.choice(list(topics))
    txt = rng.choice(topics[cat])
    extra = rng.choice(
        ["", " this is urgent", " thanks for the help", " still waiting on a reply"]
    )
    recs.append((i + 1, cat, txt + extra))
pd.DataFrame(recs, columns=["ticket_id", "category", "text"]).to_csv(
    out / "tickets.csv", index=False
)

# 8. Kanban export: flow metrics -------------------------------------------------------
items = 220
created = pd.Timestamp("2026-03-02") + pd.to_timedelta(rng.integers(0, 200, items), "D")
wait = rng.gamma(2, 3, items).round()
work = rng.gamma(2, 2.5, items).round() + 1
started = created + pd.to_timedelta(wait, "D")
done = started + pd.to_timedelta(work, "D")
done = pd.Series(done).where(done < pd.Timestamp("2026-10-15"))
pd.DataFrame(
    {
        "item_id": range(1, items + 1),
        "type": rng.choice(["Request", "Model", "Dashboard", "Defect"], items),
        "created": created.date,
        "started": started.date,
        "done": pd.to_datetime(done).dt.date,
        "active_days": work.astype(int),
    }
).to_csv(out / "kanban.csv", index=False)

# 9. Use-case portfolio ------------------------------------------------------------------
pd.DataFrame(
    {
        "use_case": [
            "Churn early warning",
            "Pricing elasticity",
            "Forecast automation",
            "Ticket triage with LLM",
            "Workforce planning",
            "Fraud screening",
            "Marketing mix model",
            "Self-serve KPI layer",
        ],
        "business_value": [8, 13, 5, 8, 3, 13, 8, 5],
        "time_criticality": [8, 5, 3, 5, 2, 8, 3, 5],
        "risk_reduction": [5, 3, 5, 3, 2, 13, 2, 8],
        "job_size": [5, 8, 3, 3, 5, 13, 8, 3],
        "cost_k": [180, 320, 90, 120, 150, 600, 280, 110],
        "benefit_k": [900, 1400, 260, 380, 200, 2600, 700, 350],
        "p_success": [0.7, 0.5, 0.9, 0.6, 0.8, 0.5, 0.4, 0.85],
    }
).to_csv(out / "portfolio.csv", index=False)
print("Wrote:", sorted(p.name for p in out.glob("*.csv")))
