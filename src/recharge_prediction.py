import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error


# 1. Load clean subscriber data
df = pd.read_csv("data/clean/subscribers_clean.csv")

# 2. Keep only subscribers who have not churned
df = df[df["churned"] == 0].copy()

# 3. Define seven predictor features
features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

# 4. Remove rows with missing target values
df = df.dropna(subset=[target])

X = df[features]
y = df[target]

print("Dataset shape:", df.shape)

# 5. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))


# 6. Define alpha values
alpha_values = [
    0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100
]

# 7. Linear Regression
linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

linear_pipeline.fit(X_train, y_train)

# 8. Ridge with GridSearchCV
ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

ridge_grid = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

ridge_grid.fit(X_train, y_train)

best_ridge = ridge_grid.best_estimator_

# 9. Lasso with GridSearchCV
lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

lasso_grid = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)

lasso_grid.fit(X_train, y_train)

best_lasso = lasso_grid.best_estimator_


# 10. Evaluate all three models
models = {
    "Linear Regression": linear_pipeline,
    "Ridge": best_ridge,
    "Lasso": best_lasso
}

print("\nREGRESSION MODEL RESULTS")

for name, model in models.items():

    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)
    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    print(f"\n{name}")
    print("R2:", round(r2, 4))
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))


# 11. Report regularisation parameters
print("\nBEST RIDGE ALPHA:", ridge_grid.best_params_)
print("RIDGE CV R2:", round(ridge_grid.best_score_, 4))

print("\nBEST LASSO ALPHA:", lasso_grid.best_params_)
print("LASSO CV R2:", round(lasso_grid.best_score_, 4))


# 12. Report Lasso coefficients
lasso_coefficients = pd.Series(
    best_lasso.named_steps["model"].coef_,
    index=features
)

print("\nLASSO COEFFICIENTS")
print(lasso_coefficients.round(4))

print("\nFEATURES WITH EXACTLY ZERO COEFFICIENTS")
print(lasso_coefficients[lasso_coefficients == 0].index.tolist())

import joblib

joblib.dump(best_ridge, "outputs/ridge_recharge_model.joblib")
print("Best Ridge model saved successfully.")