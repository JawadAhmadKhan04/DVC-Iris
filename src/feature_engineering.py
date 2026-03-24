import os
import pandas as pd

print("FEATURE ENGINEERING")

os.makedirs("data/features", exist_ok=True)

import yaml

with open("model_params.yaml") as f:
    params = yaml.safe_load(f)

use_sepal_ratio = params["features"]["use_sepal_ratio"]
use_petal_ratio = params["features"]["use_petal_ratio"]

input_path = "data/processed/iris.csv"
output_path = "data/features/iris.csv"

df = pd.read_csv(input_path)


if use_sepal_ratio:
    df["sepal_ratio"] = df["sepal_length_(cm)"] / df["sepal_width_(cm)"]

if use_petal_ratio:
    df["petal_ratio"] = df["petal_length_(cm)"] / df["petal_width_(cm)"]

df["total_size"] = (
    df["sepal_length_(cm)"]
    + df["sepal_width_(cm)"]
    + df["petal_length_(cm)"]
    + df["petal_width_(cm)"]
)

df.to_csv(output_path, index=False)

print(f"✅ Features saved to {output_path}")
print(f"New shape: {df.shape}")