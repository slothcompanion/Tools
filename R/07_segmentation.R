# ---- Prepare features (scale them so no variable dominates distance) ----
library(tidyverse)
library(cluster)
library(rpart)

cust <- read_csv("data/customers_clean.csv", show_col_types = FALSE)
features <- c("tenure_months", "monthly_spend", "support_tickets", "nps")
X <- cust |>
  transmute(tenure_months, log_spend = log(monthly_spend), support_tickets, nps) |>
  scale()

# ---- Choose k with the silhouette score, then fit k-means ----
set.seed(2026)
idx <- sample(nrow(X), 2000)                     # silhouette on a sample is faster
d <- dist(X[idx, ])
sil <- map_dbl(2:6, function(k) {
  km <- kmeans(X, centers = k, nstart = 10)
  mean(silhouette(km$cluster[idx], d)[, "sil_width"])
})
print(setNames(round(sil, 3), 2:6))
k_best <- (2:6)[which.max(sil)]
cust$cluster <- kmeans(X, centers = k_best, nstart = 10)$cluster
cust |> group_by(cluster) |>
  summarise(across(all_of(c(features, "churned")), mean), n = n())

# ---- Decision tree: readable rules; each leaf "value" is that group's churn rate ----
tree <- rpart(churned ~ tenure_months + monthly_spend + support_tickets + nps,
              data = cust, method = "anova",
              control = rpart.control(maxdepth = 3, minbucket = 150, cp = 0))
print(tree, digits = 2)
# rpart.plot::rpart.plot(tree) draws it
