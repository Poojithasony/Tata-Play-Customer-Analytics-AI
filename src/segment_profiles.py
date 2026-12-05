import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans


# 1. Load clean subscriber data
subscribers = pd.read_csv(
    "data/clean/subscribers_clean.csv"
)

# 2. Select clustering features
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = subscribers[features].copy()

# 3. Standardise features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Fit KMeans with K=4
kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = kmeans.fit_predict(X_scaled)

# 5. Profile each segment
profile = subscribers.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).reset_index()

profile["churn_rate"] = profile["churn_rate"] * 100

print("\nSEGMENT PROFILES")
print(profile.round(2).to_string(index=False))


# 6. Assign a new subscriber manually
new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

new_scaled = scaler.transform(new_subscriber[features])

# Calculate Euclidean distance to every centroid
distances = np.linalg.norm(
    kmeans.cluster_centers_ - new_scaled,
    axis=1
)

nearest_cluster = np.argmin(distances)

# Confirm using KMeans predict
predicted_cluster = kmeans.predict(new_scaled)[0]

print("\nNEW SUBSCRIBER ASSIGNMENT")
for cluster_id, distance in enumerate(distances):
    print(f"Cluster {cluster_id}: distance = {distance:.4f}")

print("Nearest cluster (manual):", nearest_cluster)
print("KMeans prediction:", predicted_cluster)
print("Assignment agrees:", nearest_cluster == predicted_cluster)

# 7. Assign business names to clusters
segment_names = {
    0: "Regular Viewers",
    1: "Established Subscribers",
    2: "Premium",
    3: "At-Risk"
}

subscribers["segment_name"] = (
    subscribers["segment_id"].map(segment_names)
)

# 8. Save required segment file
segments = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments.to_csv(
    "outputs/segments.csv",
    index=False
)

print("\nSEGMENT FILE SAVED")
print("Rows:", len(segments))
print(segments["segment_name"].value_counts())
print("Saved: outputs/segments.csv")