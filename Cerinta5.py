import pandas as pd
import numpy as np
import os

DATA = "output/cerinta4/trasaturi.csv"
OUT = "output/cerinta5"
TOP_N = 8

os.makedirs(OUT, exist_ok=True)
df = pd.read_csv(DATA)
features = df.columns.drop("class")

global_mean = df[features].replace([np.inf, -np.inf], np.nan).mean()

print("\n===== TOP TRASATURI PE CLASA =====\n")

top_features_per_class = {}

for cls in df["class"].unique():
    cls_df = df[df["class"] == cls]

    cls_mean = cls_df[features].replace(
        [np.inf, -np.inf], np.nan
    ).mean()

    importance = (cls_mean - global_mean).abs()
    importance = importance.sort_values(ascending=False)

    top = importance.head(TOP_N)

    top_features_per_class[cls] = list(top.index)

    print(f"\nClasa: {cls}")
    for name, val in top.items():
        print(f"  {name:25s} -> {val:.4f}")

    top.to_csv(f"{OUT}/top_{cls}.csv")

pd.Series(top_features_per_class).to_csv(f"{OUT}/top_trasaturi_pe_clase.csv")
