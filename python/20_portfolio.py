# %% Score the use-case portfolio: WSJF, ROI and expected value
import numpy as np
import pandas as pd

pf = pd.read_csv("data/portfolio.csv")
pf["cost_of_delay"] = (
    pf["business_value"] + pf["time_criticality"] + pf["risk_reduction"]
)
pf["wsjf"] = pf["cost_of_delay"] / pf["job_size"]
pf["roi"] = (pf["benefit_k"] - pf["cost_k"]) / pf["cost_k"]
pf["expected_net_k"] = pf["p_success"] * pf["benefit_k"] - pf["cost_k"]
ranked = pf.sort_values("wsjf", ascending=False)
print(ranked[["use_case", "wsjf", "roi", "expected_net_k"]].round(2))

# %% Value vs. effort quadrants for the portfolio review
pf["quadrant"] = np.select(
    [
        (pf.expected_net_k >= pf.expected_net_k.median())
        & (pf.job_size <= pf.job_size.median()),
        pf.expected_net_k >= pf.expected_net_k.median(),
        pf.job_size <= pf.job_size.median(),
    ],
    ["Quick win", "Big bet", "Fill-in"],
    default="Deprioritize",
)
print(pf[["use_case", "quadrant"]])

# %% Monte Carlo on benefits: chance each use case pays back
rng = np.random.default_rng(2026)
sims = rng.binomial(1, pf["p_success"].to_numpy(), (10_000, len(pf))) * rng.normal(
    pf["benefit_k"], pf["benefit_k"] * 0.25, (10_000, len(pf))
)
pf["p_payback"] = (sims > pf["cost_k"].to_numpy()).mean(axis=0)
print(pf[["use_case", "p_payback"]].round(2))
