
import pandas as pd
from pathlib import Path

# File paths
RAW_DIR = Path("data/raw")
CLEAN_DIR = Path("data/clean")

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# Load raw datasets
subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
recharges = pd.read_csv(RAW_DIR / "recharges.csv")
plans = pd.read_csv(RAW_DIR / "plans.csv")


# -----------------------------------------
# 1. CLEAN SUBSCRIBERS
# -----------------------------------------

# Remove exact duplicate rows
subscribers = subscribers.drop_duplicates().copy()

# Standardise city names
city_mapping = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad"
}

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .map(city_mapping)
    .fillna(subscribers["city"].str.strip().str.title())
)

# Standardise auto-renew values
renew_mapping = {
    "y": "Yes",
    "yes": "Yes",
    "n": "No",
    "no": "No"
}

subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .str.strip()
    .str.lower()
    .map(renew_mapping)
)

# Convert invalid ages to missing values
subscribers["age"] = pd.to_numeric(
    subscribers["age"], errors="coerce"
)

subscribers.loc[
    ~subscribers["age"].between(10, 100),
    "age"
] = pd.NA

# Save cleaned subscribers
subscribers.to_csv(
    CLEAN_DIR / "subscribers_clean.csv",
    index=False
)


# -----------------------------------------
# 2. CLEAN RECHARGES
# -----------------------------------------

# Remove exact duplicate rows
recharges = recharges.drop_duplicates().copy()

# Remove rows with unknown subscriber IDs
valid_subscriber_ids = set(subscribers["subscriber_id"])

recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscriber_ids)
].copy()

# Standardise status
recharges["status"] = (
    recharges["status"].str.strip().str.lower()
)

# Convert recharge amounts to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)

# Rebuild invalid amounts using subscriber monthly recharge
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

invalid_amounts = recharges["amount_inr"].isna()

recharges.loc[invalid_amounts, "amount_inr"] = (
    recharges.loc[invalid_amounts, "subscriber_id"]
    .map(monthly_amounts)
)

# Parse recharge dates
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"], errors="coerce"
)

# Save cleaned recharges
recharges.to_csv(
    CLEAN_DIR / "recharges_clean.csv",
    index=False
)


# -----------------------------------------
# 3. SAVE PLANS UNCHANGED
# -----------------------------------------

plans.to_csv(
    CLEAN_DIR / "plans.csv",
    index=False
)


# -----------------------------------------
# 4. CLEANING SUMMARY
# -----------------------------------------

print("CLEANING COMPLETED")

print("\nSubscribers:")
print("Rows:", len(subscribers))
print("Unique IDs:", subscribers["subscriber_id"].nunique())
print("\nCity counts:")
print(subscribers["city"].value_counts())
print("\nAuto-renew counts:")
print(subscribers["auto_renew"].value_counts())
print("\nMissing values:")
print(subscribers[["age", "payment_mode"]].isna().sum())
print("Churned subscribers:", subscribers["churned"].sum())

print("\nRecharges:")
print("Rows:", len(recharges))
print("\nStatus counts:")
print(recharges["status"].value_counts())
print("Missing recharge amounts:", recharges["amount_inr"].isna().sum())
print(
    "Successful recharge revenue:",
    recharges.loc[
        recharges["status"] == "success", "amount_inr"
    ].sum()
)

print("\nCleaned files saved in:", CLEAN_DIR)
