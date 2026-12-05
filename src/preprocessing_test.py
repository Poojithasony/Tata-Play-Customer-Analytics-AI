import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

from features import build_feature_table

# Load and prepare data
subscribers = pd.read_csv("data/clean/subscribers_clean.csv")
recharges = pd.read_csv("data/clean/recharges_clean.csv")

df = build_feature_table(subscribers, recharges)

numeric_features = [
    "tenure_months", "age", "add_on_count",
    "monthly_recharge_inr", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d",
    "n_success_6m", "n_failed_6m", "recency_days"
]

categorical_features = [
    "city", "plan_id", "payment_mode", "auto_renew"
]

X = df[numeric_features + categorical_features]
y = df["churned"]

# Split data
X_remaining, X_test, y_remaining, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_remaining, y_remaining,
    test_size=0.25, stratify=y_remaining, random_state=42
)

# Preprocessing pipelines
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_features),
    ("cat", categorical_pipeline, categorical_features)
])

# Fit ONLY on training data
X_train_transformed = preprocessor.fit_transform(X_train)

# Transform validation and test data without refitting
X_val_transformed = preprocessor.transform(X_val)
X_test_transformed = preprocessor.transform(X_test)

# Check results
print("Training transformed shape:", X_train_transformed.shape)
print("Validation transformed shape:", X_val_transformed.shape)
print("Test transformed shape:", X_test_transformed.shape)

print("\nMedian age learned by imputer:")
print(preprocessor.named_transformers_["num"]
      .named_steps["imputer"].statistics_[1])

print("\nScaler mean for tenure_months:")
print(preprocessor.named_transformers_["num"]
      .named_steps["scaler"].mean_[0])

print("\nFull-data mean for tenure_months:")
print(df["tenure_months"].mean())

print("\nMissing values after transformation:")
print(pd.isna(X_train_transformed).sum())