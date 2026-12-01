# %% Prepare features (scale them so no variable dominates distance)
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor, export_text

cust = pd.read_csv("data/customers_clean.csv")
features = ["tenure_months", "monthly_spend", "support_tickets", "nps"]
X = StandardScaler().fit_transform(
    np.column_stack(
        [
            cust["tenure_months"],
            np.log(cust["monthly_spend"]),
            cust["support_tickets"],
            cust["nps"],
        ]
    )
)

# %% Choose k with the silhouette score, then fit k-means
scores = {
    k: silhouette_score(
        X,
        KMeans(k, n_init=10, random_state=2026).fit_predict(X),
        sample_size=2000,
        random_state=2026,
    )
    for k in range(2, 7)
}
print({k: round(v, 3) for k, v in scores.items()})
k_best = max(scores, key=scores.get)
cust["cluster"] = KMeans(k_best, n_init=10, random_state=2026).fit_predict(X)
print(cust.groupby("cluster")[features + ["churned"]].mean().round(2))

# %% Decision tree: readable rules; each leaf "value" is that group's churn rate
tree = DecisionTreeRegressor(max_depth=3, min_samples_leaf=150, random_state=2026)
tree.fit(cust[features], cust["churned"])
print(export_text(tree, feature_names=features, decimals=2))
