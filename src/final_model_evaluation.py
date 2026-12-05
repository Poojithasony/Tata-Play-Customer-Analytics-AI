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
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

from features import build_feature_table


# 1. Load data
subscribers = pd.read_csv("data/clean/subscribers_clean.csv")
recharges = pd.read_csv("data/clean/recharges_clean.csv")

df = build_feature_table(subscribers, recharges)

X = df.drop(columns=["churned"])
y = df["churned"]


# 2. Reproduce the same split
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


# 5. Tune Random Forest using training data only
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(random_state=42))
])

param_grid = {
    "model__n_estimators": [50, 100, 150],
    "model__max_depth": [3, 4, 5, 6, 8],
    "model__max_features": [3, 4, 5]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    pipeline,
    param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

search.fit(X_train, y_train)

best_model = search.best_estimator_

print("Best parameters:", search.best_params_)


# 6. Confirm threshold on validation data
val_probabilities = best_model.predict_proba(X_val)[:, 1]

threshold = 0.30
val_predictions = (val_probabilities >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_val, val_predictions, labels=[0, 1]
).ravel()

validation_cost = (1200 * fn) + (300 * fp)

print("\nVALIDATION CHECK")
print("Threshold:", threshold)
print("Validation cost:", validation_cost)


# 7. Evaluate test data once
test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (test_probabilities >= threshold).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test, test_predictions, labels=[0, 1]
).ravel()

test_cost = (1200 * fn) + (300 * fp)

print("\nFINAL TEST RESULTS")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print("Accuracy:", round(accuracy_score(y_test, test_predictions), 3))
print("Precision:", round(precision_score(y_test, test_predictions), 3))
print("Recall:", round(recall_score(y_test, test_predictions), 3))
print("F1:", round(f1_score(y_test, test_predictions), 3))
print("Business cost (INR):", test_cost)

print("\nBUSINESS BENCHMARKS")
print("No offers:", 103 * 1200)
print("Offer all:", 377 * 300)

import os
import joblib

# 1. Feature importance
feature_names = best_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importances = best_model.named_steps[
    "model"
].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values("Importance", ascending=False)

print("\nTOP 5 FEATURE IMPORTANCES")
print(importance_df.head(5).to_string(index=False))


# 2. Create output folders
os.makedirs("outputs", exist_ok=True)


# 3. Save model
joblib.dump(best_model, "outputs/churn_model.joblib")

print("\nModel saved successfully.")


# 4. Save test predictions
test_scores = pd.DataFrame({
    "subscriber_id": df.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": test_probabilities,
    "churned": y_test.values
})

test_scores.to_csv(
    "outputs/test_scores.csv",
    index=False
)

print("Test predictions saved successfully.")
print("Test score rows:", len(test_scores))


# 5. Reload and verify model
loaded_model = joblib.load("outputs/churn_model.joblib")

reloaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

print(
    "Reload verification:",
    (test_probabilities == reloaded_probabilities).all()
)