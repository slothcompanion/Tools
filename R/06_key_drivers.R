# ---- Key-driver regression: what moves NPS? ----
library(tidyverse)
library(broom)

cust <- read_csv("data/customers_clean.csv", show_col_types = FALSE) |>
  mutate(log_spend = log(monthly_spend))
model <- lm(nps ~ support_tickets + tenure_months + log_spend + segment + channel,
            data = cust)
# Robust (HC3) standard errors, as in the Python version
lmtest::coeftest(model, vcov = sandwich::vcovHC(model, type = "HC3"))

# ---- Standardized coefficients rank drivers on one scale ----
num <- c("support_tickets", "tenure_months", "log_spend")
z <- cust |> mutate(across(all_of(c(num, "nps")), ~ as.numeric(scale(.x))))
lm(reformulate(num, "nps"), data = z) |>
  tidy() |>
  filter(term != "(Intercept)") |>
  transmute(term, std_beta = estimate) |>
  arrange(desc(abs(std_beta)))

# ---- Diagnostics: multicollinearity and residual checks ----
car::vif(model)                  # GVIF for factors; above ~5 deserves a look
cat(sprintf("Residual mean %.2f\n", mean(resid(model))))
# plot(model) shows residuals vs fitted, Q-Q, scale-location and leverage

# ---- Logistic driver model for churn, reported as odds ratios with CIs ----
glm(churned ~ support_tickets + tenure_months + nps + channel,
    family = binomial, data = cust) |>
  tidy(exponentiate = TRUE, conf.int = TRUE) |>
  select(term, odds_ratio = estimate, ci_low = conf.low, ci_high = conf.high)
