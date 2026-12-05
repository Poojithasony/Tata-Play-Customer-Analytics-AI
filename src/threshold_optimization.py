import pandas as pd
import numpy as np

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import confusion_matrix

from features import build_feature_table


# 1. Load and prepare data
subscribers = pd.read_csv("data/clean/subscribers_clean.csv")
recharges = pd.read_csv("data/clean/recharges_clean.csv")

df = build_feature_table(subscribers, recharges)

X = df.drop(columns=["churned"])
y = df["churned"]


# 2. Reproduce the same split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20,
    stratify=y, random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train, test_size=0.25,
    stratify=y_train, random_state=42
)


# 3. Define features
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


# 4. Preprocessing
preprocessor = ColumnTransformer([
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]), numeric_features),

    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ]), categorical_features)
])


# 5. Cross-validation
cv = StratifiedKFold(
    n_splits=5, shuffle=True, random_state=42
)


# 6. Tune Logistic Regression
logistic_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])

logistic_search = GridSearchCV(
    logistic_pipeline,
    {"model__C": [0.01, 0.1, 1, 10, 100]},
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

logistic_search.fit(X_train, y_train)


# 7. Tune Random Forest
rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

rf_search = GridSearchCV(
    rf_pipeline,
    {
        "model__n_estimators": [50, 100, 150],
        "model__max_depth": [3, 4, 5, 6, 8],
        "model__max_features": [3, 4, 5]
    },
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

rf_search.fit(X_train, y_train)


# 8. Calculate business cost on validation data
thresholds = np.round(np.arange(0.10, 0.901, 0.05), 2)

def evaluate_thresholds(name, model):
    probabilities = model.predict_proba(X_val)[:, 1]
    results = []

    for threshold in thresholds:
        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_val, predictions, labels=[0, 1]
        ).ravel()

        cost = (1200 * fn) + (300 * fp)

        results.append({
            "Model": name,
            "Threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "Precision": tp / (tp + fp) if tp + fp else 0,
            "Recall": tp / (tp + fn) if tp + fn else 0,
            "F1": (
                2 * tp / (2 * tp + fp + fn)
                if (2 * tp + fp + fn) else 0
            ),
            "Cost_INR": cost
        })

    results_df = pd.DataFrame(results)

    best = results_df.loc[results_df["Cost_INR"].idxmin()]

    print(f"\n{name}")
    print(results_df.round(3).to_string(index=False))
    print("\nBest threshold:")
    print(best.to_string())

    return best


logistic_best = evaluate_thresholds(
    "Logistic Regression", logistic_search.best_estimator_
)

rf_best = evaluate_thresholds(
    "Random Forest", rf_search.best_estimator_
)


# 9. Business cost benchmarks
print("\nBUSINESS COST BENCHMARKS")
print("No retention offers:", 103 * 1200)
print("Offer all validation subscribers:", 377 * 300)