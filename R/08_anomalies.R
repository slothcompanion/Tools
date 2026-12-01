# ---- Isolation forest on multivariate customer behavior ----
library(tidyverse)
library(isotree)

cust <- read_csv("data/customers_clean.csv", show_col_types = FALSE)
X <- cust |> transmute(log_spend = log(monthly_spend), support_tickets, nps)
iso <- isolation.forest(X, ntrees = 200, seed = 2026)
cust$anomaly_score <- predict(iso, X)            # higher = more unusual
cust$is_anomaly <- cust$anomaly_score >= quantile(cust$anomaly_score, 0.99)
cust |> slice_max(anomaly_score, n = 5) |>
  select(customer_id, segment, monthly_spend, support_tickets, nps)

# ---- Time-series anomalies: rolling median and MAD (robust z-score) ----
proc <- read_csv("data/process_daily.csv", show_col_types = FALSE) |>
  mutate(rate = defects / units)
# Trailing window: each day is judged only against the 28 days before it
past <- function(f) slider::slide_dbl(lag(proc$rate), f, .before = 27,
                                      .complete = FALSE)
med <- past(~ if (sum(!is.na(.x)) >= 14) median(.x, na.rm = TRUE) else NA)
mad_ <- past(~ if (sum(!is.na(.x)) >= 14) mad(.x, constant = 1, na.rm = TRUE) else NA)
proc |>
  mutate(robust_z = 0.6745 * (rate - med) / mad_) |>
  filter(abs(robust_z) > 3) |>
  select(date, rate, robust_z)
