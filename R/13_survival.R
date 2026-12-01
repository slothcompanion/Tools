# ---- Kaplan-Meier: retention curves by channel ----
library(tidyverse)
library(survival)

cust <- read_csv("data/customers_clean.csv", show_col_types = FALSE)
km <- survfit(Surv(time_months, event) ~ channel, data = cust)
summary(km, times = 12)                       # retention at 12 months
survdiff(Surv(time_months, event) ~ channel, data = cust)   # log-rank test

# ---- Cox proportional hazards: which factors speed up churn? ----
cox <- coxph(Surv(time_months, event) ~ support_tickets + nps + tenure_months +
               channel, data = cust)
broom::tidy(cox, exponentiate = TRUE, conf.int = TRUE)

# ---- Check the proportional hazards assumption ----
cox.zph(cox)                                  # small p-values flag violations
# plot(km, col = 1:3) or survminer::ggsurvplot(km) for the curves
