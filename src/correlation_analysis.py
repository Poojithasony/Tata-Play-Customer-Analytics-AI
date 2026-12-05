import pandas as pd

# 1. Load clean subscriber data
subscribers = pd.read_csv(
    "data/clean/subscribers_clean.csv"
)

# 2. Select viewing-related features
features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

# 3. Calculate correlation matrix
correlation_matrix = subscribers[features].corr()

print("\nCORRELATION MATRIX")
print(correlation_matrix.round(3))

# 4. Find pairs with absolute correlation above 0.9
print("\nHIGHLY CORRELATED FEATURE PAIRS (|r| > 0.9)")

for i in range(len(features)):
    for j in range(i + 1, len(features)):
        correlation = correlation_matrix.iloc[i, j]

        if abs(correlation) > 0.9:
            print(
                f"{features[i]} - {features[j]}: "
                f"{correlation:.3f}"
            )