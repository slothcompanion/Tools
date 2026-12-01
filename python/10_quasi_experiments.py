# %% Difference-in-differences with unit and period fixed effects
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from linearmodels.panel import PanelOLS

panel = pd.read_csv("data/panel_stores.csv")
panel["treat_post"] = panel["treated"] * panel["post"]
twfe = PanelOLS.from_formula(
    "sales ~ treat_post + EntityEffects + TimeEffects",
    panel.set_index(["unit", "period"]),
)
res = twfe.fit(cov_type="clustered", cluster_entity=True)
print(
    f"DiD effect: {res.params['treat_post']:.2f} "
    f"(SE {res.std_errors['treat_post']:.2f})"
)

# %% Event study: check pre-trends (leads should be near zero)
# Bin the end points (-6 = six or more periods before, 5 = five or more after)
panel["rel"] = np.where(panel["treated"] == 1, (panel["period"] - 13).clip(-6, 5), -99)
for k in range(-6, 6):
    if k != -1:  # -1 is the reference period
        panel[f"e{k + 6}"] = (panel["rel"] == k).astype(int)
terms = " + ".join(c for c in panel.columns if c.startswith("e") and c[1:].isdigit())
es = smf.ols(f"sales ~ {terms} + C(unit) + C(period)", panel).fit(
    cov_type="cluster", cov_kwds={"groups": pd.factorize(panel["unit"])[0]}
)
print(
    es.params.filter(regex=r"^e\d+$").rename(lambda c: f"k={int(c[1:]) - 6}").round(2)
)

# %% Matching: nearest-neighbor on the propensity score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors

cust = pd.read_csv("data/customers_clean.csv")
cust["web"] = (cust["channel"] == "Web").astype(int)  # "treatment": web signup
X = cust[["tenure_months", "support_tickets", "nps"]]
cust["ps"] = (
    LogisticRegression(max_iter=1000).fit(X, cust["web"]).predict_proba(X)[:, 1]
)
t, c = cust[cust["web"] == 1], cust[cust["web"] == 0]
idx = NearestNeighbors(n_neighbors=1).fit(c[["ps"]]).kneighbors(t[["ps"]])[1].ravel()
att = t["churned"].mean() - c.iloc[idx]["churned"].mean()
print(f"ATT of web signup on churn: {att:+.3f}")

# %% Regression discontinuity: local linear fit around the cutoff
rdd = pd.read_csv("data/rdd.csv")
h = 10  # bandwidth; test several in practice
local = rdd[(rdd["score"] - 60).abs() <= h].assign(x=lambda d: d["score"] - 60)
local["w"] = 1 - local["x"].abs() / h  # triangular kernel
rd = smf.wls("outcome ~ eligible * x", local, weights=local["w"]).fit(cov_type="HC1")
print(f"RDD jump at 60: {rd.params['eligible']:.2f} (SE {rd.bse['eligible']:.2f})")

# %% Synthetic control: weights on control stores that match the pre-period
from scipy.optimize import minimize

wide = panel.pivot(index="period", columns="unit", values="sales")
treated_y = wide[[u for u in wide if panel.query("unit == @u")["treated"].iat[0]]].mean(
    axis=1
)
donors = wide[[u for u in wide if panel.query("unit == @u")["treated"].iat[0] == 0]]
pre = wide.index < 13
loss = lambda w: np.sum((treated_y[pre] - donors[pre] @ w) ** 2)
k = donors.shape[1]
w = minimize(
    loss,
    np.full(k, 1 / k),
    bounds=[(0, 1)] * k,
    constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
).x
gap = treated_y - donors @ w
print(f"Synthetic control effect (post-period mean gap): {gap[~pre].mean():.2f}")
