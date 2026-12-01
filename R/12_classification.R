# ---- Split data (stratified) and define preprocessing ----
library(tidyverse)
library(tidymodels)

cust <- read_csv("data/customers_clean.csv", show_col_types = FALSE) |>
  mutate(churned = factor(churned, levels = c(1, 0)))   # event level first
set.seed(2026)
split <- initial_split(cust, prop = 0.75, strata = churned)
rec <- recipe(churned ~ tenure_months + monthly_spend + support_tickets + nps +
                segment + region + channel, data = training(split)) |>
  step_normalize(all_numeric_predictors()) |>
  step_dummy(all_nominal_predictors())

# ---- Compare a simple baseline with gradient boosting using 5-fold CV ----
wfs <- list(
  logistic = workflow(rec, logistic_reg()),
  xgboost = workflow(rec, boost_tree(trees = 300, tree_depth = 3, learn_rate = 0.05,
                                     sample_size = 0.8) |>
                       set_engine("xgboost") |> set_mode("classification"))
)
folds <- vfold_cv(training(split), v = 5, strata = churned)
map(wfs, \(wf) fit_resamples(wf, folds, metrics = metric_set(roc_auc))) |>
  map_dfr(collect_metrics, .id = "model")

# ---- Evaluate the chosen model once on the untouched test set ----
final <- last_fit(wfs$logistic, split, metrics = metric_set(roc_auc, brier_class))
collect_metrics(final)
preds <- collect_predictions(final)
thr <- quantile(preds$.pred_1, 0.8)                     # act on the riskiest 20%
preds |>
  mutate(flag = factor(if_else(.pred_1 >= thr, 1, 0), levels = c(1, 0))) |>
  conf_mat(churned, flag) |>
  summary()

# ---- Lift and gains table: how much better than random targeting? ----
base_rate <- mean(preds$churned == "1")
preds |>
  mutate(decile = ntile(.pred_1, 10)) |>
  group_by(decile) |>
  summarise(n = n(), rate = mean(churned == "1")) |>
  arrange(desc(decile)) |>
  mutate(lift = rate / base_rate,
         cum_capture = cumsum(rate * n) / sum(preds$churned == "1"))

# ---- Explain: permutation importance on the test set ----
library(vip)
fitted_wf <- extract_workflow(final)
predictors <- c("tenure_months", "monthly_spend", "support_tickets", "nps",
                "segment", "region", "channel")
vi_permute(fitted_wf, feature_names = predictors, train = testing(split),
           target = "churned",
           metric = "roc_auc", event_level = "first", nsim = 10,
           pred_wrapper = function(object, newdata)
             predict(object, newdata, type = "prob")$.pred_1) |>
  arrange(desc(Importance))
