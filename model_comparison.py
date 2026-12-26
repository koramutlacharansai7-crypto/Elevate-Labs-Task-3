import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load cleaned dataset
df = pd.read_csv("data/cleaned_housing.csv")

features = [
    "median_income",
    "housing_median_age",
    "total_rooms",
    "total_bedrooms",
    "population",
    "households",
    "latitude",
    "longitude"
]

# Use the same rows to test both models
X_train, X_test, y_train, y_test = train_test_split(
    df[features],
    df["median_house_value"],
    test_size=0.2,
    random_state=42
)

results = []

for name, columns in [
    ("Simple Linear Regression", ["median_income"]),
    ("Multiple Linear Regression", features)
]:
    model = LinearRegression()
    model.fit(X_train[columns], y_train)
    predictions = model.predict(X_test[columns])

    results.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, predictions),
        "MSE": mean_squared_error(y_test, predictions),
        "R2 Score": r2_score(y_test, predictions)
    })

# Display and save results
comparison = pd.DataFrame(results)
print(comparison.round(4).to_string(index=False))

comparison.to_csv("model_comparison.csv", index=False)
print("\nResults saved to model_comparison.csv")
