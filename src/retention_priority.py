import pandas as pd
import joblib

# Load saved models and output files
ridge_model = joblib.load("outputs/ridge_recharge_model.joblib")

test_scores = pd.read_csv("outputs/test_scores.csv")
subscribers = pd.read_csv("data/clean/subscribers_clean.csv")
segments = pd.read_csv("outputs/segments.csv")

# Select the seven regression features
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

# Get the 480 test subscribers and their features
test_data = test_scores.merge(
    subscribers,
    on="subscriber_id",
    how="left",
    suffixes=("", "_actual")
)

if "churned_actual" in test_data.columns:
    test_data["churned"] = test_data["churned_actual"]

# Predict next-cycle recharge amount
test_data["predicted_next_recharge_inr"] = ridge_model.predict(
    test_data[features]
)

# Calculate expected revenue at risk
test_data["revenue_at_risk_inr"] = (
    test_data["churn_probability"]
    * test_data["predicted_next_recharge_inr"]
)

# Add segment names
test_data = test_data.merge(
    segments[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left"
)

# Select the highest-priority 15 subscribers
priority = test_data.sort_values(
    "revenue_at_risk_inr",
    ascending=False
).head(15)

# Select required output columns
priority = priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# Save the retention priority list
priority.to_csv(
    "outputs/retention_priority.csv",
    index=False
)

# Display results
print("TOP 15 RETENTION PRIORITIES")
print(priority.to_string(index=False))

print("\nTOTAL EXPECTED REVENUE AT RISK:")
print(round(priority["revenue_at_risk_inr"].sum(), 2))

print("\nACTUAL CHURNERS IN TOP 15:")
print(priority["churned"].sum())

print("\nSaved: outputs/retention_priority.csv")