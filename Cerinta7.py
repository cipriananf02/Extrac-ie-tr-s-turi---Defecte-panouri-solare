import pandas as pd
import numpy as np
import os

from sklearn.linear_model import Perceptron
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

DATA = "output/cerinta4/trasaturi.csv"
TOP_DIR = "output/cerinta5"

df = pd.read_csv(DATA)

top_features = set()

for file in os.listdir(TOP_DIR):
    if file.startswith("top_") and file.endswith(".csv"):
        tmp = pd.read_csv(os.path.join(TOP_DIR, file), index_col=0)

        for feat in tmp.index:
            if isinstance(feat, str) and feat in df.columns:
                top_features.add(feat)

top_features = sorted(list(top_features))

print("\nTrasaturi selectate:")
for f in top_features:
    print(" ", f)

X = df[top_features].replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.mean())

y = df["class"].astype("category").cat.codes.values

Xtr, Xte, ytr, yte = train_test_split(
    X.values, y, test_size=0.3, random_state=42
)

model = Pipeline([
    ("scaler", StandardScaler()),
    ("perc", Perceptron(max_iter=5000, tol=1e-5))
])

model.fit(Xtr, ytr)

acc = model.score(Xte, yte)

print(f"\nAcuratete Perceptron: {acc:.4f}\n")

with open("output/cerinta7_rezultat.txt", "w") as f:
    f.write(f"Acuratete Perceptron = {acc:.4f}")
