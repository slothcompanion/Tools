# ---- Train, version and save a model with its metadata ----
library(tidyverse)
library(vetiver)
library(pins)

cust <- read_csv("data/customers_clean.csv", show_col_types = FALSE)
set.seed(2026)
train <- slice_sample(cust, prop = 0.7)
live <- anti_join(cust, train, by = "customer_id")
model <- glm(churned ~ tenure_months + support_tickets + nps,
             family = binomial, data = train)
v <- vetiver_model(model, "churn_glm",
                   metadata = list(data_hash = digest::digest(train),
                                   trained = as.character(Sys.Date())))
board <- board_folder("models", versioned = TRUE)
vetiver_pin_write(board, v)                   # every write is a new version
pin_versions(board, "churn_glm")
# vetiver_api(v) or vetiver_deploy_rsconnect(board, "churn_glm") to serve it

# ---- Monitor drift: population stability index (PSI) per feature ----
psi <- function(expected, actual, bins = 10) {
  edges <- unique(quantile(expected, seq(0, 1, length.out = bins + 1)))
  e <- table(cut(expected, edges, include.lowest = TRUE)) / length(expected)
  a <- table(cut(pmin(pmax(actual, min(edges)), max(edges)), edges,
                 include.lowest = TRUE)) / length(actual)
  e <- pmax(as.numeric(e), 1e-6); a <- pmax(as.numeric(a), 1e-6)
  sum((a - e) * log(a / e))
}
shifted <- mutate(live, support_tickets = support_tickets + 1)  # simulate drift
for (f in c("tenure_months", "support_tickets", "nps")) {
  cat(sprintf("%-16s PSI now %.3f  after shift %.3f\n", f,
              psi(train[[f]], live[[f]]), psi(train[[f]], shifted[[f]])))
}
cat("Rule of thumb: < 0.1 stable, 0.1-0.25 watch, > 0.25 retrain or investigate\n")

# ---- Tests and orchestration ----
# R: testthat::test_dir("R/tests/testthat")
# Orchestration: targets::tar_make() runs the pipeline in _targets.R and skips
# any step whose code and inputs have not changed.
