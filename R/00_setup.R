# ---- Install packages (run once) ----
# In RStudio: open the .Rproj in the project root, then run this block once.
pkgs <- c(
  "tidyverse", "janitor", "pointblank", "broom", "car", "qcc", "quantreg",
  "MASS", "lme4", "geepack", "pwr", "isotree", "rpart", "rpart.plot",
  "tidymodels", "xgboost", "vip", "fable", "feasts", "tsibble", "survival",
  "fixest", "MatchIt", "rdrobust", "grf", "ompr", "ompr.roi",
  "ROI.plugin.glpk", "simmer", "tidytext", "topicmodels", "textrecipes",
  "glmnet", "ellmer", "vetiver", "pins", "digest", "targets", "testthat",
  "renv", "quarto", "slider", "lubridate", "lmtest", "sandwich"
)
missing <- setdiff(pkgs, rownames(installed.packages()))
if (length(missing)) install.packages(missing)
# renv::init() then renv::snapshot() pins exact versions for colleagues

# ---- Check the environment ----
cat("R", R.version$major, ".", R.version$minor, "\n", sep = "")
for (p in pkgs) {
  ok <- requireNamespace(p, quietly = TRUE)
  ver <- if (ok) as.character(packageVersion(p)) else "missing"
  cat(sprintf("  %-3s %-16s %s\n", if (ok) "ok" else "--", p, ver))
}

# ---- Project conventions used by every script ----
# Working directory = project root (an RStudio project does this for you)
dir.create("output", showWarnings = FALSE)
set.seed(2026)                 # set seeds so results are reproducible
print(list.files("data", pattern = "\\.csv$"))
