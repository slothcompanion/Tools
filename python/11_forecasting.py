# %% Prepare a monthly series and hold out the last 12 months
import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import AutoARIMA, AutoETS, SeasonalNaive

rev = pd.read_csv("data/revenue_monthly.csv", parse_dates=["month"])
df = rev.rename(columns={"region": "unique_id", "month": "ds", "revenue_k": "y"})
cutoff = df["ds"].max() - pd.DateOffset(months=12)
train, test = df[df["ds"] <= cutoff], df[df["ds"] > cutoff]

# %% Fit benchmark, ETS and ARIMA for every region at once
sf = StatsForecast(
    models=[
        SeasonalNaive(season_length=12),
        AutoETS(season_length=12),
        AutoARIMA(season_length=12),
    ],
    freq="MS",
)
fc = sf.forecast(df=train, h=12, level=[80, 95])
scored = test.merge(fc, on=["unique_id", "ds"])


# %% Accuracy: MASE against the seasonal naive (below 1 beats the benchmark)
def mase(y, yhat, y_train, m=12):
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    return np.mean(np.abs(y - yhat)) / scale


rows = []
for uid, g in scored.groupby("unique_id"):
    ytr = train.loc[train["unique_id"] == uid, "y"].to_numpy()
    for m in ["SeasonalNaive", "AutoETS", "AutoARIMA"]:
        rows.append((uid, m, mase(g["y"].to_numpy(), g[m].to_numpy(), ytr)))
acc = pd.DataFrame(rows, columns=["region", "model", "MASE"])
print(acc.pivot(index="region", columns="model", values="MASE").round(2))

# %% Refit the winning model on all data and forecast 12 months ahead
final = StatsForecast(models=[AutoETS(season_length=12)], freq="MS")
ahead = final.forecast(df=df, h=12, level=[80])
print(
    ahead.groupby("unique_id")[["AutoETS", "AutoETS-lo-80", "AutoETS-hi-80"]]
    .sum()
    .round(0)
)
