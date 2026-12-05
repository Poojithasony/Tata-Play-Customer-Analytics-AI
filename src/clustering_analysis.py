import os
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score


# 1. Load clean subscriber data
subscribers = pd.read_csv(
    "data/clean/subscribers_clean.csv"
)

print("Subscriber data shape:", subscribers.shape)


# 2. Select the three clustering features
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = subscribers[features].copy()


# 3. Standardise the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)


# 4. Test K values from 2 to 8
results = []

for k in range(2, 9):

    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": inertia,
        "Silhouette Score": silhouette
    })


# 5. Display results
results_df = pd.DataFrame(results)

print("\nK-MEANS CLUSTER EVALUATION")
print(results_df.round(3).to_string(index=False))


# 6. Save evaluation results
os.makedirs("outputs", exist_ok=True)

results_df.to_csv(
    "outputs/kmeans_evaluation.csv",
    index=False
)

print("\nSaved: outputs/kmeans_evaluation.csv")