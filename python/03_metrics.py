# %% Classification and forecast error metrics
import numpy as np


def precision(tp, fp):
    return tp / (tp + fp)


def recall(tp, fn):
    return tp / (tp + fn)


def f1(p, r):
    return 2 * p * r / (p + r)


def rmse(y, yhat):
    return float(np.sqrt(np.mean((np.asarray(y) - yhat) ** 2)))


def mae(y, yhat):
    return float(np.mean(np.abs(np.asarray(y) - yhat)))


def mape(y, yhat):  # avoid when y can be near zero
    y = np.asarray(y, float)
    return float(100 * np.mean(np.abs((y - yhat) / y)))


def mase(y, yhat, y_train, m=1):  # m = seasonal period of the naive benchmark
    y_train = np.asarray(y_train)
    return mae(y, yhat) / np.mean(np.abs(y_train[m:] - y_train[:-m]))


def auc(y, score):  # P(random positive outranks random negative), ties count half
    y, s = np.asarray(y), np.asarray(score)
    pos, neg = s[y == 1], s[y == 0]
    return float(
        ((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum())
        / (len(pos) * len(neg))
    )


def lift_top_decile(y, score):
    y, s = np.asarray(y), np.asarray(score)
    top = s >= np.quantile(s, 0.9)
    return y[top].mean() / y.mean()


p, r = precision(80, 20), recall(80, 40)
print(f"precision={p:.2f} recall={r:.2f} F1={f1(p, r):.2f}")
print("AUC:", auc([0, 0, 1, 1, 1], [0.1, 0.4, 0.35, 0.8, 0.9]))


# %% Uncertainty and sample size
def ci_proportion(successes, n, z=1.96):
    p = successes / n
    half = z * np.sqrt(p * (1 - p) / n)
    return p - half, p + half


def n_per_arm(sigma, delta):  # Lehr's rule: alpha = .05, power = .80
    return int(np.ceil(16 * sigma**2 / delta**2))


def n_per_arm_prop(p_base, lift):  # same rule for conversion rates
    p2 = p_base + lift
    sigma2 = (p_base * (1 - p_base) + p2 * (1 - p2)) / 2
    return int(np.ceil(16 * sigma2 / lift**2))


print("95% CI:", np.round(ci_proportion(120, 1000), 3))
print("n per arm (sd 20, detect 2):", n_per_arm(20, 2))
print("n per arm (10% -> 11%):", n_per_arm_prop(0.10, 0.01))


# %% Decision, value and growth metrics
def did(t_pre, t_post, c_pre, c_post):
    return (t_post - t_pre) - (c_post - c_pre)


def expected_value(probs, values):
    return float(np.dot(probs, values))


def roi(benefit, cost):
    return (benefit - cost) / cost


def cagr(start, end, years):
    return (end / start) ** (1 / years) - 1


def churn_rate(separations, avg_count):
    return separations / avg_count


def wsjf(value, time_crit, risk_red, size):
    return (value + time_crit + risk_red) / size


def flow_efficiency(active_days, lead_days):
    return active_days / lead_days


print("DiD:", did(100, 112, 98, 102))
print("EV:", expected_value([0.6, 0.4], [500, -200]))
print(f"ROI: {roi(900, 180):.0%}  CAGR: {cagr(100, 150, 4):.1%}")
print(
    f"Churn: {churn_rate(18, 240):.1%}  WSJF: {wsjf(8, 8, 5, 5):.1f}"
    f"  Flow efficiency: {flow_efficiency(4, 15):.0%}"
)
