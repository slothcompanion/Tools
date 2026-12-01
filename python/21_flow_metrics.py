# %% Flow metrics from a Kanban export
import numpy as np
import pandas as pd

kb = pd.read_csv("data/kanban.csv", parse_dates=["created", "started", "done"])
done = kb.dropna(subset=["done"]).copy()
done["lead_time"] = (done["done"] - done["created"]).dt.days
done["cycle_time"] = (done["done"] - done["started"]).dt.days
done["flow_eff"] = done["active_days"] / done["lead_time"].clip(lower=1)
print(
    done[["lead_time", "cycle_time", "flow_eff"]]
    .describe(percentiles=[0.5, 0.85])
    .round(2)
)
print(done.groupby("type")["lead_time"].quantile(0.85).rename("lead_time_p85"))

# %% Weekly throughput and WIP, and a Little's Law check
weeks = pd.date_range(kb["created"].min(), "2026-10-12", freq="W-MON")
thru = done.set_index("done").resample("W-MON")["item_id"].count()
wip = pd.Series(
    [
        ((kb["started"] <= w) & ((kb["done"] > w) | kb["done"].isna())).sum()
        for w in weeks
    ],
    index=weeks,
)
print(
    f"Avg WIP {wip.mean():.1f}, avg throughput {thru.mean():.1f}/week -> "
    f"Little's Law cycle time {7 * wip.mean() / thru.mean():.1f} days "
    f"(observed {done['cycle_time'].mean():.1f})"
)

# %% Monte Carlo forecast: when will the next 30 items be done?
rng = np.random.default_rng(2026)
hist = thru[-12:].to_numpy()  # last 12 weeks of throughput
weeks_needed = []
for _ in range(10_000):
    total, w = 0, 0
    while total < 30:
        total += rng.choice(hist)
        w += 1
    weeks_needed.append(w)
print(
    "Weeks to finish 30 items (50% / 85% / 95%):",
    np.percentile(weeks_needed, [50, 85, 95]),
)
