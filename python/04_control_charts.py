# %% p-chart: is the defect rate in control?
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

proc = pd.read_csv("data/process_daily.csv", parse_dates=["date"])
proc["p"] = proc["defects"] / proc["units"]
baseline = proc.iloc[:60]  # phase I: set limits on stable data
p_bar = baseline["defects"].sum() / baseline["units"].sum()
se = np.sqrt(p_bar * (1 - p_bar) / proc["units"])
proc["ucl"], proc["lcl"] = p_bar + 3 * se, (p_bar - 3 * se).clip(lower=0)
proc["out"] = (proc["p"] > proc["ucl"]) | (proc["p"] < proc["lcl"])

# %% Western Electric rule 2: eight points in a row on one side of the center
side = np.sign(proc["p"] - p_bar)
run = side.groupby((side != side.shift()).cumsum()).cumcount() + 1
proc["run8"] = run >= 8
print(
    proc.loc[proc["out"] | proc["run8"], ["date", "p", "ucl", "out", "run8"]].head(10)
)

# %% Individuals (XmR) chart for a continuous measure
x = proc["cycle_minutes"]
mr_bar = x.diff().abs().mean()
center = x.mean()
ucl, lcl = center + 2.66 * mr_bar, center - 2.66 * mr_bar
print(
    f"XmR: center={center:.1f} limits=({lcl:.1f}, {ucl:.1f}); "
    f"{((x > ucl) | (x < lcl)).sum()} points outside"
)

# %% Plot
fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(proc["date"], proc["p"], marker=".", lw=0.8)
ax.plot(proc["date"], proc["ucl"], "r--", lw=0.8)
ax.axhline(p_bar, color="grey", lw=0.8)
ax.scatter(
    proc.loc[proc["out"], "date"], proc.loc[proc["out"], "p"], color="red", zorder=3
)
ax.set_title("Defect rate shifted up in May: special cause, investigate")
fig.tight_layout()
fig.savefig("output/p_chart.png", dpi=150)
