import os
import cv2

PATCH = 128
SRC = "Baza_imagini"
DST = "Ferestre"

os.makedirs(DST, exist_ok=True)

for cls in os.listdir(SRC):
    os.makedirs(f"{DST}/{cls}", exist_ok=True)

    for img_name in os.listdir(f"{SRC}/{cls}"):
        img = cv2.imread(f"{SRC}/{cls}/{img_name}")
        if img is None:
            continue

        h, w, _ = img.shape

        # regiune de interes: zona centrală
        cx, cy = w // 2, h // 2
        roi = img[
            cy - PATCH//2 : cy + PATCH//2,
            cx - PATCH//2 : cx + PATCH//2
        ]

        if roi.shape[0] == PATCH and roi.shape[1] == PATCH:
            cv2.imwrite(
                f"{DST}/{cls}/{cls}_{img_name}",
                roi
            )