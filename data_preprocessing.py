import pandas as pd

# Load dataset
df = pd.read_csv("data/housing.csv")

# Check missing values
print("Missing values before cleaning:")
print(df.isnull().sum())

# Remove duplicate rows
df = df.drop_duplicates()

# Remove rows with missing values
df = df.dropna()

# Check missing values after cleaning
print("\nMissing values after cleaning:")
print(df.isnull().sum())

# Save cleaned dataset
df.to_csv("data/cleaned_housing.csv", index=False)

print("\nFinal dataset shape:", df.shape)
print("Data preprocessing completed!")