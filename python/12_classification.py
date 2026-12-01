# %% Split data (stratified) and define preprocessing
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, classification_report, brier_score_loss
from xgboost import XGBClassifier

cust = pd.read_csv("data/customers_clean.csv")
num = ["tenure_months", "monthly_spend", "support_tickets", "nps"]
cat = ["segment", "region", "channel"]
X, y = cust[num + cat], cust["churned"]
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=2026
)
prep = ColumnTransformer(
    [
        ("num", StandardScaler(), num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
    ]
)

# %% Compare a simple baseline with gradient boosting using 5-fold CV
models = {
    "logistic": Pipeline([("prep", prep), ("m", LogisticRegression(max_iter=1000))]),
    "xgboost": Pipeline(
        [
            ("prep", prep),
            (
                "m",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.8,
                    eval_metric="logloss",
                    random_state=2026,
                ),
            ),
        ]
    ),
}
for name, pipe in models.items():
    cv = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="roc_auc")
    print(f"{name:9s} CV AUC {cv.mean():.3f} ± {cv.std():.3f}")

# %% Evaluate the chosen model once on the untouched test set
best = models["logistic"].fit(X_tr, y_tr)  # pick the simpler model if CV ties
p = best.predict_proba(X_te)[:, 1]
print(f"Test AUC {roc_auc_score(y_te, p):.3f}; Brier {brier_score_loss(y_te, p):.3f}")
thr = np.quantile(p, 0.8)  # act on the riskiest 20%
print(classification_report(y_te, (p >= thr).astype(int), digits=3))

# %% Lift and gains table: how much better than random targeting?
gains = pd.DataFrame({"y": y_te.to_numpy(), "p": p})
gains["decile"] = pd.qcut(gains["p"].rank(method="first"), 10, labels=False)
table = (
    gains.groupby("decile")["y"]
    .agg(["count", "mean"])
    .sort_index(ascending=False)
    .assign(
        lift=lambda d: d["mean"] / gains["y"].mean(),
        cum_capture=lambda d: (d["mean"] * d["count"]).cumsum() / gains["y"].sum(),
    )
)
print(table.round(3))

# %% Explain: permutation importance on the test set
from sklearn.inspection import permutation_importance

imp = permutation_importance(
    best, X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=2026
)
print(
    pd.Series(imp.importances_mean, index=num + cat)
    .sort_values(ascending=False)
    .round(4)
)
