import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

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

X = df[features]
y = df["median_house_value"]

# Use the same train/test split as before
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Pair each feature with its coefficient
coefficients = pd.Series(model.coef_, index=features)
print("Feature Coefficients:")
print(coefficients.round(2))

# Plot and save the coefficients
Path("screenshots").mkdir(exist_ok=True)

plt.figure(figsize=(10, 6))
coefficients.plot(kind="barh")
plt.axvline(0, color="black", linewidth=1)
plt.xlabel("Coefficient")
plt.ylabel("Feature")
plt.title("Multiple Linear Regression Coefficients")
plt.tight_layout()
plt.savefig("screenshots/coefficient_analysis.png", dpi=300)
plt.show()

print("\nGraph saved to screenshots/coefficient_analysis.png")