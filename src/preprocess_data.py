import os
import pandas as pd

print("PREPROCESSING DATA")

os.makedirs("data/processed", exist_ok=True)

input_path = "data/raw/iris.csv"
output_path = "data/processed/iris.csv"

df = pd.read_csv(input_path)


df = df.drop_duplicates()

df = df.dropna()

df.columns = [col.strip().lower().replace(" ", "_") for col in df.columns]

df.to_csv(output_path, index=False)

print(f"✅ Processed data saved to {output_path}")
print(f"Shape: {df.shape}")