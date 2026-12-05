import pandas as pd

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

from features import build_feature_table


# 1. Load data
subscribers = pd.read_csv("data/clean/subscribers_clean.csv")
recharges = pd.read_csv("data/clean/recharges_clean.csv")

df = build_feature_table(subscribers, recharges)

X = df.drop(columns=["churned"])
y = df["churned"]


# 2. Reproduce the same train/validation/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train, y_train,
    test_size=0.25,
    stratify=y_train,
    random_state=42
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
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# 5. Cross-validation setup
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 6. Logistic Regression tuning
logistic_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression(max_iter=1000, random_state=42))
])

logistic_grid = {
    "model__C": [0.01, 0.1, 1, 10, 100]
}

logistic_search = GridSearchCV(
    logistic_pipeline,
    logistic_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

logistic_search.fit(X_train, y_train)


# 7. Random Forest tuning
rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

rf_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

rf_search = GridSearchCV(
    rf_pipeline,
    rf_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

rf_search.fit(X_train, y_train)


# 8. Display results
print("\nLOGISTIC REGRESSION")
print("Best parameters:", logistic_search.best_params_)
print("Best CV F1:", round(logistic_search.best_score_, 3))

logistic_std = logistic_search.cv_results_["std_test_score"][
    logistic_search.best_index_
]
print("CV F1 standard deviation:", round(logistic_std, 3))


print("\nRANDOM FOREST")
print("Best parameters:", rf_search.best_params_)
print("Best CV F1:", round(rf_search.best_score_, 3))

rf_std = rf_search.cv_results_["std_test_score"][
    rf_search.best_index_
]
print("CV F1 standard deviation:", round(rf_std, 3))