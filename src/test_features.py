import pandas as pd
from features import build_feature_table

subscribers = pd.read_csv("data/clean/subscribers_clean.csv")
recharges = pd.read_csv("data/clean/recharges_clean.csv")

features = build_feature_table(subscribers, recharges)

print("Feature table shape:", features.shape)

print("\nRecharge feature totals:")
print(features[["n_success_6m", "n_failed_6m"]].sum())

print("\nMissing recency values:")
print(features["recency_days"].isna().sum())