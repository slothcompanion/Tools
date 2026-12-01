# %% Monte Carlo: range of outcomes for a project's net value
import numpy as np
import simpy

rng = np.random.default_rng(2026)
n = 100_000
adoption = rng.beta(4, 3, n)  # share of users who adopt
value_per_user = rng.triangular(80, 120, 200, n)  # $ per adopting user per year
users = 10_000
cost = rng.normal(600_000, 80_000, n)
net = adoption * users * value_per_user - cost
print(f"Mean net value ${net.mean():,.0f}; P(loss) = {(net < 0).mean():.1%}")
print("5th / 50th / 95th percentiles:", np.percentile(net, [5, 50, 95]).round(-3))


# %% Discrete-event simulation: analyst queue with 3 analysts
def request(env, analysts, waits):
    arrive = env.now
    with analysts.request() as slot:
        yield slot
        waits.append(env.now - arrive)
        yield env.timeout(rng.exponential(2.5))  # days of work per request


def arrivals(env, analysts, waits, rate_per_day):
    while True:
        yield env.timeout(rng.exponential(1 / rate_per_day))
        env.process(request(env, analysts, waits))


for staff in [3, 4]:
    env, waits = simpy.Environment(), []
    analysts = simpy.Resource(env, capacity=staff)
    env.process(arrivals(env, analysts, waits, rate_per_day=1.1))
    env.run(until=365)
    print(
        f"{staff} analysts: mean wait {np.mean(waits):.1f} days, "
        f"90th pct {np.percentile(waits, 90):.1f} days"
    )
