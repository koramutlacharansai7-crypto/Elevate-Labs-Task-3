import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from pathlib import Path

# Load cleaned dataset
df = pd.read_csv("data/cleaned_housing.csv")

X = df[['median_income']]
y = df['median_house_value']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Create screenshots folder
Path("screenshots").mkdir(exist_ok=True)

# Plot actual values
plt.figure(figsize=(10, 6))
plt.scatter(
    X_test['median_income'],
    y_test,
    alpha=0.3,
    label="Actual House Prices"
)

# Plot regression line
plt.plot(
    X_test['median_income'],
    y_pred,
    color="red",
    linewidth=2,
    label="Regression Line"
)

plt.xlabel("Median Income")
plt.ylabel("Median House Value")
plt.title("Simple Linear Regression")
plt.legend()
plt.grid(True)

# Save graph
plt.savefig(
    "screenshots/simple_regression.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Regression graph saved successfully.")
