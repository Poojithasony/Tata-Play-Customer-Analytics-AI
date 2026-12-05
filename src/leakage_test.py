import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

from features import build_feature_table

# Load data
subscribers = pd.read_csv("data/clean/subscribers_clean.csv")
recharges = pd.read_csv("data/clean/recharges_clean.csv")

df = build_feature_table(subscribers, recharges)

# Define legitimate features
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

leakage_numeric = numeric_features + ["next_cycle_recharge_inr"]
leakage_categorical = categorical_features + ["closure_request_logged"]

y = df["churned"]

# Same split as Part B
X_remaining, X_test, y_remaining, y_test = train_test_split(
    df.drop(columns=["churned"]),
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_remaining,
    y_remaining,
    test_size=0.25,
    stratify=y_remaining,
    random_state=42
)


def evaluate_model(numeric_cols, categorical_cols, label):
    """Train and evaluate a random forest with the supplied features."""

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_cols),
        ("cat", categorical_pipeline, categorical_cols)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_val)

    print(f"\n{label}")
    print("Accuracy:", round(accuracy_score(y_val, predictions), 3))
    print("Churn F1:", round(f1_score(y_val, predictions), 3))


# Experiment 1: Incorrectly include leakage columns
evaluate_model(
    leakage_numeric,
    leakage_categorical,
    "WITH DATA LEAKAGE"
)

# Experiment 2: Use only legitimate features
evaluate_model(
    numeric_features,
    categorical_features,
    "WITHOUT DATA LEAKAGE"
)