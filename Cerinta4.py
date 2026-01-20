import os
import cv2
import numpy as np
import pandas as pd
from skimage.feature import graycomatrix, graycoprops

SRC = "Ferestre"
OUT = "output/cerinta4"
os.makedirs(OUT, exist_ok=True)

def fractal_dimension(img):
    img = img < img.mean()
    sizes = 2 ** np.arange(1, 6)
    counts = []

    for s in sizes:
        if img.shape[0] // s == 0 or img.shape[1] // s == 0:
            counts.append(0)
            continue

        S = cv2.resize(
            img.astype(np.uint8),
            (img.shape[1] // s, img.shape[0] // s),
            interpolation=cv2.INTER_NEAREST
        )
        counts.append(np.sum(S))

    counts = np.array(counts)

    if np.any(counts == 0):
        return np.inf

    return -np.polyfit(np.log(sizes), np.log(counts), 1)[0]

def lacunarity(img):
    return np.var(img) / (np.mean(img)**2 + 1e-6)

rows = []

for cls in os.listdir(SRC):
    for img_name in os.listdir(f"{SRC}/{cls}"):
        img = cv2.imread(f"{SRC}/{cls}/{img_name}")
        if img is None:
            continue

        r, g, b = cv2.split(img)
        row = {"class": cls}

        for ch, n in zip([r, g, b], ["R", "G", "B"]):
            glcm = graycomatrix(ch, [1], [0], 256, normed=True)
            row[f"FD_{n}"] = fractal_dimension(ch)
            row[f"Lac_{n}"] = lacunarity(ch)
            row[f"Contrast_{n}"] = graycoprops(glcm, "contrast")[0, 0]
            row[f"Energy_{n}"] = graycoprops(glcm, "energy")[0, 0]
            row[f"Homogeneity_{n}"] = graycoprops(glcm, "homogeneity")[0, 0]
            row[f"Entropy_{n}"] = -np.sum(glcm * np.log(glcm + 1e-10))
            row[f"Variance_{n}"] = np.var(ch)

        rows.append(row)

pd.DataFrame(rows).to_csv(f"{OUT}/Trasaturi.csv", index=False)