# ---- Problem: fund use cases to maximize expected net value within budget and staff ----
library(tidyverse)
library(ompr)
library(ompr.roi)
library(ROI.plugin.glpk)

pf <- read_csv("data/portfolio.csv", show_col_types = FALSE) |>
  mutate(net_value = benefit_k * p_success - cost_k)

# ---- Integer program: x_i = 1 if use case i is funded (GLPK solver) ----
solve_portfolio <- function(budget, max_n) {
  n <- nrow(pf); v <- pf$net_value; cost <- pf$cost_k
  MIPModel() |>
    add_variable(x[i], i = 1:n, type = "binary") |>
    set_objective(sum_over(v[i] * x[i], i = 1:n), "max") |>
    add_constraint(sum_over(cost[i] * x[i], i = 1:n) <= budget) |>
    add_constraint(sum_over(x[i], i = 1:n) <= max_n) |>
    solve_model(with_ROI(solver = "glpk"))
}
res <- solve_portfolio(budget = 900, max_n = 4)
cat("Expected net value ($k):", round(objective_value(res)), "\n")
chosen <- get_solution(res, x[i]) |> filter(value > 0.5) |> pull(i)
pf[chosen, c("use_case", "cost_k", "net_value")]

# ---- Sensitivity: how does the answer change with the budget? ----
for (b in c(600, 900, 1200, 1500)) {
  r <- solve_portfolio(b, 4)
  picks <- get_solution(r, x[i]) |> filter(value > 0.5) |> pull(i)
  cat(sprintf("budget %5d: net value %6.0f  funded: %s\n", b, objective_value(r),
              paste(pf$use_case[picks], collapse = ", ")))
}
