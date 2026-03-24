import os
import pandas as pd
import pickle
import yaml

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("🤖 TRAINING MODEL")

os.makedirs("models", exist_ok=True)
os.makedirs("data/metrics", exist_ok=True)

with open("model_params.yaml") as f:
    params = yaml.safe_load(f)

test_size = params["data"]["test_size"]
random_state = params["data"]["random_state"]
max_iter = params["train"]["max_iter"]

df = pd.read_csv("data/features/iris.csv")

X = df.drop(columns=["target"])
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_state
)

model = LogisticRegression(max_iter=max_iter)
model.fit(X_train, y_train)

preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)

model_path = "models/iris_model.pkl"
with open(model_path, "wb") as f:
    pickle.dump(model, f)

metrics_path = "data/metrics/iris_metrics.json"
with open(metrics_path, "w") as f:
    f.write(f'{{"accuracy": {acc}}}')

print(f"✅ Model saved to {model_path}")
print(f"📊 Accuracy: {acc}")