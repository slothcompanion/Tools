# ---- Fit a model to audit ----
library(tidyverse)
library(yardstick)

cust <- read_csv("data/customers_clean.csv", show_col_types = FALSE)
set.seed(2026)
idx <- sample(nrow(cust), 0.7 * nrow(cust))
tr <- cust[idx, ]; te <- cust[-idx, ]
m <- glm(churned ~ tenure_months + support_tickets + nps + channel,
         family = binomial, data = tr)
te <- te |> mutate(p = predict(m, te, type = "response"),
                   flag = p >= quantile(p, 0.8))

# ---- Group fairness: selection rate, error rates and AUC by group ----
report <- te |>
  group_by(region) |>
  summarise(n = n(),
            selection_rate = mean(flag),
            tpr = mean(flag[churned == 1]),           # equal opportunity
            fpr = mean(flag[churned == 0]),
            auc = roc_auc_vec(factor(churned, levels = c(1, 0)), p)) |>
  mutate(disparate_impact = selection_rate / max(selection_rate))
print(report)
cat("Flag groups with disparate impact below 0.8 (four-fifths rule) for review.\n")

# ---- Privacy: k-anonymity check before sharing a table ----
sizes <- count(cust, segment, region, channel)
cat(sprintf("Smallest group: %d rows; groups below k=10: %d\n",
            min(sizes$n), sum(sizes$n < 10)))

# ---- Model card stub: document intended use, data, metrics and limits ----
card <- list(model = "churn_glm_v1", owner = "analytics",
             intended_use = "Rank customers for retention outreach; not for pricing.",
             training_data = "customers_clean.csv",
             test_auc = round(roc_auc_vec(factor(te$churned, levels = c(1, 0)),
                                          te$p), 3),
             fairness_checked_by = "region", review_date = "2027-03-31")
str(card)
