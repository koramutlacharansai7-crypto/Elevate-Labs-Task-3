import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

# Load cleaned dataset
df = pd.read_csv("data/cleaned_housing.csv")

# Independent and dependent variables
X = df[['median_income']]
y = df['median_house_value']

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Create and train the model
model = LinearRegression()
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Simple Linear Regression Results")
print("MAE:", mae)
print("MSE:", mse)
print("R2 Score:", r2)
print("Coefficient:", model.coef_[0])
print("Intercept:", model.intercept_)