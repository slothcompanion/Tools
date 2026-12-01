# ---- Plan: sample size before you launch ----
library(tidyverse)
library(pwr)

h <- ES.h(0.11, 0.10)                        # detect a 1-point lift from 10%
pwr.2p.test(h = h, sig.level = 0.05, power = 0.80)   # n per arm

# ---- Check randomization: sample ratio mismatch (SRM) ----
ab <- read_csv("data/ab_test.csv", show_col_types = FALSE)
counts <- table(ab$variant)
chisq.test(counts)$p.value                   # want > 0.01

# ---- Analyze conversion: lift, test and confidence interval ----
g <- ab |> group_by(variant) |>
  summarise(x = sum(converted), n = n(), rate = x / n)
print(g)
res <- prop.test(x = rev(g$x), n = rev(g$n), correct = FALSE)   # B minus A
cat(sprintf("Lift %+.2f%% (95%% CI %+.2f%% to %+.2f%%), p = %.4f\n",
            100 * diff(g$rate), 100 * res$conf.int[1], 100 * res$conf.int[2],
            res$p.value))

# ---- Revenue per user: Welch t-test plus bootstrap CI (skewed metric) ----
a <- ab$revenue[ab$variant == "A"]; b <- ab$revenue[ab$variant == "B"]
t.test(b, a)
set.seed(2026)
boot <- replicate(2000, mean(sample(b, replace = TRUE)) -
                        mean(sample(a, replace = TRUE)))
round(quantile(boot, c(0.025, 0.975)), 3)

# ---- Bayesian read-out: probability B beats A (Beta-Binomial) ----
draws_a <- rbeta(1e5, 1 + g$x[1], 1 + g$n[1] - g$x[1])
draws_b <- rbeta(1e5, 1 + g$x[2], 1 + g$n[2] - g$x[2])
cat(sprintf("P(B > A) = %.3f\n", mean(draws_b > draws_a)))
