import pandas as pd
import os

# Create data folder
os.makedirs("data", exist_ok=True)

# Download California Housing dataset
url = "https://raw.githubusercontent.com/ageron/handson-ml/master/datasets/housing/housing.csv"

df = pd.read_csv(url)

# Save dataset
df.to_csv("data/housing.csv", index=False)

print("Dataset downloaded successfully!")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())