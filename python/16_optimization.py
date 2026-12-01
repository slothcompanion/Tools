# %% Problem: fund use cases to maximize expected net value within budget and staff
import numpy as np
import pandas as pd
from scipy.optimize import LinearConstraint, milp

pf = pd.read_csv("data/portfolio.csv")
pf["net_value"] = pf["benefit_k"] * pf["p_success"] - pf["cost_k"]
budget_k, max_projects = 900, 4


# %% Integer program: x_i = 1 if use case i is funded (scipy's HiGHS solver)
# Same model in PuLP or OR-Tools: add binary vars, an objective and two constraints.
def solve(budget, max_n):
    n = len(pf)
    cons = LinearConstraint(np.vstack([pf["cost_k"], np.ones(n)]), ub=[budget, max_n])
    res = milp(
        c=-pf["net_value"].to_numpy(),  # milp minimizes, so negate
        constraints=cons,
        integrality=np.ones(n),
        bounds=(0, 1),
    )
    return np.round(res.x).astype(int), -res.fun


x, value = solve(budget_k, max_projects)
pf["fund"] = x
print(f"Expected net value ($k): {value:.0f}")
print(pf.loc[pf.fund == 1, ["use_case", "cost_k", "net_value"]].round(0))

# %% Sensitivity: how does the answer change with the budget?
for b in [600, 900, 1200, 1500]:
    xb, vb = solve(b, max_projects)
    print(
        f"budget {b:>5}: net value {vb:6.0f}  funded: {', '.join(pf.use_case[xb == 1])}"
    )
