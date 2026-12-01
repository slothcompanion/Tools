# ---- Monte Carlo: range of outcomes for a project's net value ----
set.seed(2026)
n <- 1e5
rtri <- function(n, a, c, b) {             # triangular(min a, mode c, max b)
  u <- runif(n); f <- (c - a) / (b - a)
  ifelse(u < f, a + sqrt(u * (b - a) * (c - a)),
         b - sqrt((1 - u) * (b - a) * (b - c)))
}
adoption <- rbeta(n, 4, 3)
value_per_user <- rtri(n, 80, 120, 200)
net <- adoption * 10000 * value_per_user - rnorm(n, 600000, 80000)
cat(sprintf("Mean net value $%s; P(loss) = %.1f%%\n",
            format(round(mean(net)), big.mark = ","), 100 * mean(net < 0)))
round(quantile(net, c(0.05, 0.5, 0.95)), -3)

# ---- Discrete-event simulation: analyst queue with 3 analysts ----
library(simmer)
run_queue <- function(staff, rate_per_day = 1.1) {
  req <- trajectory() |>
    seize("analyst") |>
    timeout(function() rexp(1, 1 / 2.5)) |>      # days of work per request
    release("analyst")
  env <- simmer() |>
    add_resource("analyst", staff) |>
    add_generator("request", req, function() rexp(1, rate_per_day)) |>
    run(until = 365)
  arr <- get_mon_arrivals(env)
  arr$end_time - arr$start_time - arr$activity_time   # waiting time
}
for (s in 3:4) {
  w <- run_queue(s)
  cat(sprintf("%d analysts: mean wait %.1f days, 90th pct %.1f days\n",
              s, mean(w), quantile(w, 0.9)))
}
