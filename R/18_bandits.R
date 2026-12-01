# ---- Thompson sampling: allocate traffic among 3 offers as evidence accrues ----
set.seed(2026)
true_rate <- c(0.040, 0.052, 0.047)          # unknown in practice
wins <- losses <- rep(1, 3)                  # Beta(1, 1) priors
choices <- integer(20000)
for (t in seq_along(choices)) {
  arm <- which.max(rbeta(3, wins, losses))   # sample, pick the best draw
  reward <- runif(1) < true_rate[arm]
  wins[arm] <- wins[arm] + reward
  losses[arm] <- losses[arm] + 1 - reward
  choices[t] <- arm
}
round(wins / (wins + losses), 4)             # posterior means
round(tabulate(tail(choices, 5000), 3) / 5000, 3)   # traffic share, last 5,000

# ---- Regret versus always showing the best offer ----
regret <- cumsum(max(true_rate) - true_rate[choices])
cat(sprintf("Cumulative regret: %.1f conversions lost over 20,000 visits\n",
            tail(regret, 1)))

# ---- Simple policy tree alternative: assign treatment where estimated uplift < 0 ----
# policytree::policy_tree() learns a shallow, explainable treatment rule from
# doubly robust scores of a grf causal forest (see 14_uplift.R):
# Gamma <- grf::double_robust_scores(cf)
# tree  <- policytree::policy_tree(X, Gamma, depth = 2); print(tree)
