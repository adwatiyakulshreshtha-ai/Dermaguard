"""Create a tiny HAM10000-shaped synthetic dataset for smoke-testing the pipeline.

Not for real training — it only lets you check that every command runs before
the real data arrives.

    python scripts/make_synthetic_data.py --out data/synthetic --n 20
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CLASSES = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
COLORS = {  # rough lesion hue per class so a model can learn something
    "akiec": (150, 80, 70), "bcc": (170, 120, 130), "bkl": (120, 90, 60), "df": (140, 100, 80),
    "mel": (50, 35, 40), "nv": (100, 65, 45), "vasc": (170, 40, 60),
}


def lesion(rng: np.random.Generator, cls: str, h: int = 450, w: int = 600) -> np.ndarray:
    skin = np.array([195, 150, 130]) + rng.integers(-15, 15, 3)
    img = np.full((h, w, 3), skin, np.uint8)
    img = cv2.add(img, rng.integers(0, 18, (h, w, 3), dtype=np.uint8))
    center = (int(w / 2 + rng.integers(-60, 60)), int(h / 2 + rng.integers(-40, 40)))
    axes = (int(rng.integers(60, 150)), int(rng.integers(50, 120)))
    cv2.ellipse(img, center, axes, float(rng.integers(0, 180)), 0, 360, COLORS[cls], -1)
    for _ in range(30):  # texture
        p = (int(center[0] + rng.integers(-axes[0], axes[0])), int(center[1] + rng.integers(-axes[1], axes[1])))
        cv2.circle(img, p, int(rng.integers(2, 6)), tuple(int(c * 0.7) for c in COLORS[cls]), -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


def degrade(img: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "blur":
        return cv2.GaussianBlur(img, (31, 31), 12)
    if kind == "dark":
        return (img * 0.18).astype(np.uint8)
    if kind == "glare":
        out = img.copy()
        for _ in range(6):
            c = (int(rng.integers(100, 500)), int(rng.integers(80, 370)))
            cv2.circle(out, c, int(rng.integers(30, 60)), (255, 255, 255), -1)
        return out
    if kind == "hair":
        out = img.copy()
        for _ in range(60):
            p1 = (int(rng.integers(0, 600)), int(rng.integers(0, 450)))
            p2 = (p1[0] + int(rng.integers(-250, 250)), p1[1] + int(rng.integers(-250, 250)))
            cv2.line(out, p1, p2, (25, 20, 15), 3)
        return out
    return img


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/synthetic")
    ap.add_argument("--n", type=int, default=20, help="images per class per split")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    root = Path(args.out)
    for split, n in (("train", args.n), ("val", max(4, args.n // 2))):
        (root / split / "images").mkdir(parents=True, exist_ok=True)
        rows = []
        for cls in CLASSES:
            for i in range(n):
                image_id = f"SYN_{split}_{cls}_{i:04d}"
                img = lesion(rng, cls)
                if split == "val" and i < 4:
                    img = degrade(img, ("blur", "dark", "glare", "hair")[i], rng)
                cv2.imwrite(str(root / split / "images" / f"{image_id}.jpg"), img[..., ::-1])
                age = float(rng.integers(55, 85) if cls in ("mel", "bcc", "akiec") else rng.integers(15, 60))
                rows.append({"lesion_id": f"L_{split}_{cls}_{i // 2}", "image_id": image_id, "dx": cls,
                             "age": age if i % 7 else None, "sex": ("male", "female")[i % 2],
                             "localization": ("back", "face", "lower extremity", "trunk")[i % 4]})
        pd.DataFrame(rows).to_csv(root / split / "metadata.csv", index=False)
    print(f"Synthetic dataset written to {root}")


if __name__ == "__main__":
    main()
