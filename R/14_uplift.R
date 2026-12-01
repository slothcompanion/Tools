# ---- Randomized retention offer: average effect first ----
library(tidyverse)
cust <- read_csv("data/customers_clean.csv", show_col_types = FALSE)
with(cust, mean(churned[treatment == 1]) - mean(churned[treatment == 0]))

# ---- T-learner: one model per arm, uplift = difference in predicted churn ----
set.seed(2026)
idx <- sample(nrow(cust), nrow(cust) / 2)
tr <- cust[idx, ]; te <- cust[-idx, ]
f <- churned ~ tenure_months + monthly_spend + support_tickets + nps
m1 <- glm(f, family = binomial, data = filter(tr, treatment == 1))
m0 <- glm(f, family = binomial, data = filter(tr, treatment == 0))
te$uplift <- predict(m1, te, type = "response") - predict(m0, te, type = "response")

# ---- Validate on held-out data: observed effect by predicted-uplift tercile ----
te |>
  mutate(group = factor(ntile(uplift, 3), labels = c("Most helped", "Middle",
                                                     "Least helped"))) |>
  group_by(group) |>
  summarise(observed_effect = mean(churned[treatment == 1]) -
                              mean(churned[treatment == 0]))

# ---- Policy: target only customers whose predicted churn drops enough ----
target <- te$uplift < -0.05
cat(sprintf("Target %.0f%% of customers; mean predicted uplift there %+.3f\n",
            100 * mean(target), mean(te$uplift[target])))
# Honest heterogeneous effects with confidence intervals: causal forest
library(grf)
X <- as.matrix(cust[, c("tenure_months", "monthly_spend", "support_tickets", "nps")])
cf <- causal_forest(X, cust$churned, cust$treatment, seed = 2026)
average_treatment_effect(cf)                  # estimate and standard error
