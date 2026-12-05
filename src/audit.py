
import pandas as pd

# Load raw datasets
subscribers = pd.read_csv("data/raw/subscribers.csv")
recharges = pd.read_csv("data/raw/recharges.csv")

def audit_dataset(df, name):
    print(f"\n{'=' * 50}")
    print(f"DATA AUDIT: {name}")
    print(f"{'=' * 50}")

    print("\nDataset shape:")
    print(df.shape)

    print("\nColumn data types:")
    print(df.dtypes)

    print("\nMissing values:")
    missing = pd.DataFrame({
        "Missing Count": df.isna().sum(),
        "Missing Percentage": (df.isna().mean() * 100).round(2)
    })
    print(missing)

    print("\nExact duplicate rows:")
    print(df.duplicated().sum())


# Audit both datasets
audit_dataset(subscribers, "Subscribers")
audit_dataset(recharges, "Recharges")


print("\n========== ADDITIONAL DATA QUALITY CHECKS ==========")

print("\nSUBSCRIBERS")
print("Unique subscriber IDs:", subscribers["subscriber_id"].nunique())
print("City spellings:", sorted(subscribers["city"].dropna().unique()))
print("Auto-renew spellings:", sorted(subscribers["auto_renew"].dropna().unique()))
print(
    "Age outside 10–100:",
    ((subscribers["age"] < 10) | (subscribers["age"] > 100)).sum()
)

print("\nRECHARGES")
print("Unique recharge IDs:", recharges["recharge_id"].nunique())
print("Status spellings:", sorted(recharges["status"].dropna().unique()))

numeric_amounts = pd.to_numeric(recharges["amount_inr"], errors="coerce")
print("Amounts not convertible to numbers:", numeric_amounts.isna().sum())

unknown_subscribers = ~recharges["subscriber_id"].isin(
    subscribers["subscriber_id"]
)
print("Recharge rows with unknown subscriber IDs:", unknown_subscribers.sum())


import shutil
from pathlib import Path

project_folder = Path(
    r"C:\Users\DELL\Downloads\Tata_Play_Retention_Copilot"
)

zip_path = Path(
    r"C:\Users\DELL\Downloads\Tata_Play_Retention_Copilot_Final"
)

if not project_folder.exists():
    raise FileNotFoundError(f"Folder not found: {project_folder}")

shutil.make_archive(
    str(zip_path),
    "zip",
    root_dir=project_folder.parent,
    base_dir=project_folder.name
)

print("ZIP created successfully!")
print(f"Location: {zip_path}.zip")