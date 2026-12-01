# ---- Difference-in-differences with unit and period fixed effects ----
library(tidyverse)
library(fixest)

panel <- read_csv("data/panel_stores.csv", show_col_types = FALSE) |>
  mutate(treat_post = treated * post)
did <- feols(sales ~ treat_post | unit + period, data = panel, cluster = ~unit)
summary(did)

# ---- Event study: check pre-trends (leads should be near zero) ----
# Bin the end points (-6 = six or more periods before, 5 = five or more after)
panel <- panel |>
  mutate(rel = if_else(treated == 1, pmin(pmax(period - 13, -6), 5), -99))
es <- feols(sales ~ i(rel, ref = c(-1, -99)) | unit + period,
            data = panel, cluster = ~unit)
round(coef(es), 2)
iplot(es)                                   # coefficient plot with 95% CIs

# ---- Matching: nearest-neighbor on the propensity score ----
library(MatchIt)
cust <- read_csv("data/customers_clean.csv", show_col_types = FALSE) |>
  mutate(web = as.integer(channel == "Web"))
m <- matchit(web ~ tenure_months + support_tickets + nps, data = cust,
             method = "nearest", distance = "glm", replace = TRUE)
summary(m)$sum.matched[, "Std. Mean Diff."]  # balance: want |SMD| < 0.1
md <- match.data(m)
att <- coef(lm(churned ~ web, data = md, weights = weights))["web"]
cat(sprintf("ATT of web signup on churn: %+.3f\n", att))

# ---- Regression discontinuity: local linear fit around the cutoff ----
library(rdrobust)
rdd <- read_csv("data/rdd.csv", show_col_types = FALSE)
summary(rdrobust(rdd$outcome, rdd$score, c = 60))   # data-driven bandwidth
# Same manual fit as the Python version (bandwidth 10, triangular kernel):
loc <- rdd |> mutate(x = score - 60) |> filter(abs(x) <= 10) |>
  mutate(w = 1 - abs(x) / 10)
coef(lm(outcome ~ eligible * x, data = loc, weights = w))["eligible"]

# ---- Synthetic control: weights on control stores that match the pre-period ----
# Packages such as tidysynth or Synth add predictors and placebo tests.
wide <- panel |> select(unit, period, sales) |>
  pivot_wider(names_from = unit, values_from = sales) |> arrange(period)
tr_units <- unique(panel$unit[panel$treated == 1])
treated_y <- rowMeans(wide[, tr_units])
donors <- as.matrix(wide[, setdiff(names(wide), c("period", tr_units))])
pre <- wide$period < 13
softmax <- function(z) exp(z) / sum(exp(z))      # keeps weights >= 0, sum 1
loss <- function(z) sum((treated_y[pre] - donors[pre, ] %*% softmax(z))^2)
w <- softmax(optim(rep(0, ncol(donors)), loss, method = "BFGS")$par)
gap <- treated_y - donors %*% w
cat(sprintf("Synthetic control effect (post-period mean gap): %.2f\n",
            mean(gap[!pre])))
