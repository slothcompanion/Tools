# %% KPI summary by segment
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

cust = pd.read_csv("data/customers_clean.csv")
kpis = (
    cust.groupby("segment")
    .agg(
        customers=("customer_id", "count"),
        avg_spend=("monthly_spend", "mean"),
        median_spend=("monthly_spend", "median"),
        churn_rate=("churned", "mean"),
        avg_nps=("nps", "mean"),
    )
    .round(3)
    .sort_values("avg_spend", ascending=False)
)
print(kpis)

# %% Period-over-period growth and CAGR
rev = pd.read_csv("data/revenue_monthly.csv", parse_dates=["month"])
total = rev.groupby("month", as_index=False)["revenue_k"].sum()
total["yoy_pct"] = total["revenue_k"].pct_change(12) * 100
total["rolling_3m"] = total["revenue_k"].rolling(3).mean()
years = (total["month"].iloc[-1] - total["month"].iloc[0]).days / 365.25
cagr = (total["revenue_k"].iloc[-1] / total["revenue_k"].iloc[0]) ** (1 / years) - 1
print(total.tail(3).round(1))
print(f"CAGR: {cagr:.1%}")

# %% Trend chart with one message in the title
fig, ax = plt.subplots(figsize=(8, 4))
for region, d in rev.groupby("region"):
    ax.plot(d["month"], d["revenue_k"], label=region, linewidth=1.2)
ax.set_title("West leads revenue; all regions grow about 6% a year")
ax.set_ylabel("Revenue ($k)")
ax.legend(frameon=False, ncol=4)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("output/revenue_trend.png", dpi=150)
