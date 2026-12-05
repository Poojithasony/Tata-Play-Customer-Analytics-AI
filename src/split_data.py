import pandas as pd
from sklearn.model_selection import train_test_split
from features import build_feature_table

# Load cleaned data
subscribers = pd.read_csv("data/clean/subscribers_clean.csv")
recharges = pd.read_csv("data/clean/recharges_clean.csv")

# Build modelling table
df = build_feature_table(subscribers, recharges)

# Target
y = df["churned"]
X = df.drop(columns=["churned"])

# First: hold out 20% as the final test set
X_remaining, X_test, y_remaining, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Second: split remaining 80% into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_remaining, y_remaining,
    test_size=0.25,
    stratify=y_remaining,
    random_state=42
)

# Display split results
for name, X_set, y_set in [
    ("Training", X_train, y_train),
    ("Validation", X_val, y_val),
    ("Test", X_test, y_test)
]:
    print(f"\n{name} set")
    print("Rows:", len(X_set))
    print("Churners:", int(y_set.sum()))
    print("Non-churners:", int((y_set == 0).sum()))

print("\nTotal rows:", len(X_train) + len(X_val) + len(X_test))