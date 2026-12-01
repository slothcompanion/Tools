# ---- Classification and forecast error metrics ----
precision <- function(tp, fp) tp / (tp + fp)
recall    <- function(tp, fn) tp / (tp + fn)
f1        <- function(p, r) 2 * p * r / (p + r)
rmse      <- function(y, yhat) sqrt(mean((y - yhat)^2))
mae       <- function(y, yhat) mean(abs(y - yhat))
mape      <- function(y, yhat) 100 * mean(abs((y - yhat) / y))  # not near 0
mase      <- function(y, yhat, y_train, m = 1) {   # m = seasonal period
  mae(y, yhat) / mean(abs(diff(y_train, lag = m)))
}
auc <- function(y, score) {   # P(random positive outranks random negative)
  pos <- score[y == 1]; neg <- score[y == 0]
  mean(outer(pos, neg, ">") + 0.5 * outer(pos, neg, "=="))
}
lift_top_decile <- function(y, score) {
  top <- score >= quantile(score, 0.9)
  mean(y[top]) / mean(y)
}
p <- precision(80, 20); r <- recall(80, 40)
cat(sprintf("precision=%.2f recall=%.2f F1=%.2f\n", p, r, f1(p, r)))
cat("AUC:", auc(c(0, 0, 1, 1, 1), c(0.1, 0.4, 0.35, 0.8, 0.9)), "\n")

# ---- Uncertainty and sample size ----
ci_proportion <- function(x, n, z = 1.96) {
  p <- x / n; half <- z * sqrt(p * (1 - p) / n)
  c(lower = p - half, upper = p + half)
}
n_per_arm <- function(sigma, delta) ceiling(16 * sigma^2 / delta^2)  # Lehr
n_per_arm_prop <- function(p_base, lift) {
  p2 <- p_base + lift
  sigma2 <- (p_base * (1 - p_base) + p2 * (1 - p2)) / 2
  ceiling(16 * sigma2 / lift^2)
}
print(round(ci_proportion(120, 1000), 3))
cat("n per arm (sd 20, detect 2):", n_per_arm(20, 2), "\n")
cat("n per arm (10% -> 11%):", n_per_arm_prop(0.10, 0.01), "\n")

# ---- Decision, value and growth metrics ----
did <- function(t_pre, t_post, c_pre, c_post) (t_post - t_pre) - (c_post - c_pre)
expected_value <- function(p, v) sum(p * v)
roi  <- function(benefit, cost) (benefit - cost) / cost
cagr <- function(start, end, years) (end / start)^(1 / years) - 1
churn_rate <- function(separations, avg_count) separations / avg_count
wsjf <- function(value, time_crit, risk_red, size) {
  (value + time_crit + risk_red) / size
}
flow_efficiency <- function(active_days, lead_days) active_days / lead_days
cat("DiD:", did(100, 112, 98, 102), " EV:", expected_value(c(.6, .4), c(500, -200)),
    "\n")
cat(sprintf("ROI: %.0f%%  CAGR: %.1f%%  Churn: %.1f%%\n",
            100 * roi(900, 180), 100 * cagr(100, 150, 4), 100 * churn_rate(18, 240)))
cat(sprintf("WSJF: %.1f  Flow efficiency: %.0f%%\n",
            wsjf(8, 8, 5, 5), 100 * flow_efficiency(4, 15)))
