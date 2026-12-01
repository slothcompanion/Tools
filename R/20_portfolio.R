# ---- Score the use-case portfolio: WSJF, ROI and expected value ----
library(tidyverse)
pf <- read_csv("data/portfolio.csv", show_col_types = FALSE) |>
  mutate(cost_of_delay = business_value + time_criticality + risk_reduction,
         wsjf = cost_of_delay / job_size,
         roi = (benefit_k - cost_k) / cost_k,
         expected_net_k = p_success * benefit_k - cost_k)
pf |> arrange(desc(wsjf)) |> select(use_case, wsjf, roi, expected_net_k)

# ---- Value vs. effort quadrants for the portfolio review ----
pf <- pf |>
  mutate(high_value = expected_net_k >= median(expected_net_k),
         small = job_size <= median(job_size),
         quadrant = case_when(high_value & small ~ "Quick win",
                              high_value ~ "Big bet",
                              small ~ "Fill-in",
                              .default = "Deprioritize"))
select(pf, use_case, quadrant)

# ---- Monte Carlo on benefits: chance each use case pays back ----
set.seed(2026)
pf$p_payback <- pmap_dbl(pf, function(p_success, benefit_k, cost_k, ...) {
  sims <- rbinom(1e4, 1, p_success) * rnorm(1e4, benefit_k, 0.25 * benefit_k)
  mean(sims > cost_k)
})
select(pf, use_case, p_payback)
