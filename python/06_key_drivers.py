# %% Key-driver regression: what moves NPS?
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

cust = pd.read_csv("data/customers_clean.csv")
cust["log_spend"] = np.log(cust["monthly_spend"])
model = smf.ols(
    "nps ~ support_tickets + tenure_months + log_spend + C(segment) + C(channel)",
    data=cust,
).fit(cov_type="HC3")
print(model.summary().tables[1])

# %% Standardized coefficients rank drivers on one scale
num = ["support_tickets", "tenure_months", "log_spend"]
z = cust.copy()
z[num + ["nps"]] = (z[num + ["nps"]] - z[num + ["nps"]].mean()) / z[num + ["nps"]].std()
std_fit = smf.ols("nps ~ " + " + ".join(num), data=z).fit()
drivers = (
    std_fit.params.drop("Intercept")
    .rename("std_beta")
    .to_frame()
    .assign(abs_beta=lambda d: d["std_beta"].abs())
    .sort_values("abs_beta", ascending=False)
)
print(drivers.round(3))

# %% Diagnostics: multicollinearity and residual checks
from statsmodels.stats.outliers_influence import variance_inflation_factor as vif

X = model.model.exog
print(
    {
        n: round(vif(X, i), 2)
        for i, n in enumerate(model.model.exog_names)
        if n != "Intercept"
    }
)
resid = model.resid
print(f"Residual mean {resid.mean():.2f}; skew {resid.skew():.2f}")

# %% Logistic driver model for churn, reported as odds ratios with CIs
logit = smf.logit(
    "churned ~ support_tickets + tenure_months + nps + C(channel)", data=cust
).fit(disp=0)
ors = np.exp(pd.concat([logit.params, logit.conf_int()], axis=1))
ors.columns = ["odds_ratio", "ci_low", "ci_high"]
print(ors.round(3))
