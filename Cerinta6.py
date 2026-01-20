import pandas as pd
import matplotlib.pyplot as plt
import os

SRC = "output/cerinta5/Medii.csv"
OUT = "output/cerinta6"
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(SRC, index_col=0)

for col in df.columns:
    plt.figure()
    df[col].plot(kind="bar")
    plt.ylabel(col)
    plt.tight_layout()
    plt.savefig(f"{OUT}/{col}.png")
    plt.close()