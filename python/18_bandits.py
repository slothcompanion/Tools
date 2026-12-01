# %% Thompson sampling: allocate traffic among 3 offers as evidence accrues
import numpy as np

rng = np.random.default_rng(2026)
true_rate = np.array([0.040, 0.052, 0.047])  # unknown in practice
wins, losses = np.ones(3), np.ones(3)  # Beta(1, 1) priors
choices = []
for t in range(20_000):
    arm = int(np.argmax(rng.beta(wins, losses)))  # sample, pick the best draw
    reward = rng.random() < true_rate[arm]
    wins[arm] += reward
    losses[arm] += 1 - reward
    choices.append(arm)
share = np.bincount(choices[-5000:], minlength=3) / 5000
print("Posterior means:", (wins / (wins + losses)).round(4))
print("Traffic share in last 5,000:", share.round(3))

# %% Regret versus always showing the best offer
regret = np.cumsum(true_rate.max() - true_rate[np.array(choices)])
print(f"Cumulative regret: {regret[-1]:.1f} conversions lost over 20,000 visits")

# %% Simple policy tree alternative: assign treatment where estimated uplift < 0
# See 14_uplift.py: rank customers by predicted uplift and treat the top group.
