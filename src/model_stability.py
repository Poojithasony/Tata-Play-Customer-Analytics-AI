import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge

df = pd.read_csv("data/clean/subscribers_clean.csv")
df = df[df["churned"] == 0].dropna(
    subset=["next_cycle_recharge_inr"]
).copy()

features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

X = df[features]
y = df["next_cycle_recharge_inr"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

linear_coefficients = []
ridge_coefficients = []

for seed in range(5):
    X_sample = X_train.sample(frac=0.8, random_state=seed)
    y_sample = y_train.loc[X_sample.index]

    linear_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    ridge_model = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    linear_model.fit(X_sample, y_sample)
    ridge_model.fit(X_sample, y_sample)

    feature_index = features.index("hours_watched_per_week")

    linear_coefficients.append(
        linear_model.named_steps["model"].coef_[feature_index]
    )

    ridge_coefficients.append(
        ridge_model.named_steps["model"].coef_[feature_index]
    )

print("LINEAR REGRESSION COEFFICIENTS:")
print(linear_coefficients)

print("\nRIDGE REGRESSION COEFFICIENTS:")
print(ridge_coefficients)

print("\nCOEFFICIENT STANDARD DEVIATION")
print("Linear Regression:", np.std(linear_coefficients))
print("Ridge Regression:", np.std(ridge_coefficients))