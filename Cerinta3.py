import os
import cv2
import matplotlib.pyplot as plt

SRC = "Ferestre"
OUT = "output/cerinta3"
os.makedirs(OUT, exist_ok=True)

for cls in os.listdir(SRC):
    imgs = os.listdir(f"{SRC}/{cls}")
    if len(imgs) == 0:
        continue

    img = cv2.imread(f"{SRC}/{cls}/{imgs[0]}")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    r, g, b = cv2.split(img_rgb)

    plt.figure(figsize=(10, 3))

    plt.subplot(1, 4, 1)
    plt.imshow(img_rgb)
    plt.title("Original")
    plt.axis("off")

    plt.subplot(1, 4, 2)
    plt.imshow(r, cmap="gray")
    plt.title("Canal R")
    plt.axis("off")

    plt.subplot(1, 4, 3)
    plt.imshow(g, cmap="gray")
    plt.title("Canal G")
    plt.axis("off")

    plt.subplot(1, 4, 4)
    plt.imshow(b, cmap="gray")
    plt.title("Canal B")
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(f"{OUT}/{cls}_RGB_exemplu.png")
    plt.close()