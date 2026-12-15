"""Dataset discovery and PyTorch datasets for HAM10000.

Two layouts are supported so the code works with however the organisers
package the data:

1. Metadata CSV (the official HAM10000 format) with at least ``image_id`` and
   ``dx`` columns, plus a directory tree containing ``<image_id>.jpg`` files
   (searched recursively).
2. Class-per-folder layout: ``root/<dx>/<anything>.jpg``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from .constants import CLASS_TO_IDX, CLASSES

log = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

_CSV_ID_COLUMNS = ("image_id", "image", "id", "filename", "file")
_CSV_LABEL_COLUMNS = ("dx", "label", "diagnosis", "class")


META_FIELDS = ("age", "sex", "localization")


@dataclass
class Sample:
    image_id: str
    path: Path
    label: int | None  # None when labels are not available (test set)
    meta: dict[str, Any] = field(default_factory=dict)
    group: str | None = None  # lesion_id, used to avoid leakage in CV splits


def _index_images(root: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for p in root.rglob("*"):
        if p.suffix.lower() in IMAGE_EXTS and p.is_file():
            index.setdefault(p.stem, p)
    return index


def _pick_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str | None:
    lower = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in lower:
            return lower[cand]
    return None


def _from_csv(images_dir: Path, csv_path: Path) -> list[Sample]:
    df = pd.read_csv(csv_path)
    id_col = _pick_column(df, _CSV_ID_COLUMNS)
    if id_col is None:
        raise ValueError(f"{csv_path} has no image id column; expected one of {_CSV_ID_COLUMNS}")
    label_col = _pick_column(df, _CSV_LABEL_COLUMNS)

    # One-hot CSVs (ISIC 2018 style: image, MEL, NV, ...) are also accepted.
    onehot_cols = None
    if label_col is None:
        upper = {c.upper(): c for c in df.columns}
        if all(c.upper() in upper for c in CLASSES):
            onehot_cols = [upper[c.upper()] for c in CLASSES]

    index = _index_images(images_dir)
    meta_cols = {f: _pick_column(df, (f,)) for f in META_FIELDS}
    group_col = _pick_column(df, ("lesion_id",))
    samples: list[Sample] = []
    missing = 0
    for row in df.itertuples(index=False):
        image_id = str(getattr(row, id_col))
        stem = Path(image_id).stem
        path = index.get(stem)
        if path is None:
            missing += 1
            continue
        label: int | None = None
        if label_col is not None:
            dx = str(getattr(row, label_col)).strip().lower()
            if dx not in CLASS_TO_IDX:
                raise ValueError(f"Unknown label '{dx}' for {image_id}")
            label = CLASS_TO_IDX[dx]
        elif onehot_cols is not None:
            label = int(np.argmax([float(getattr(row, c)) for c in onehot_cols]))
        meta = {f: getattr(row, c) for f, c in meta_cols.items() if c is not None}
        group = str(getattr(row, group_col)) if group_col else None
        samples.append(Sample(stem, path, label, meta, group))
    if missing:
        log.warning("%d rows in %s had no matching image under %s", missing, csv_path, images_dir)
    return samples


def _from_folders(root: Path) -> list[Sample]:
    samples: list[Sample] = []
    for cls in CLASSES:
        cls_dir = next((d for d in root.iterdir() if d.is_dir() and d.name.lower() == cls), None)
        if cls_dir is None:
            continue
        for p in sorted(cls_dir.rglob("*")):
            if p.suffix.lower() in IMAGE_EXTS:
                samples.append(Sample(p.stem, p, CLASS_TO_IDX[cls]))
    return samples


def discover_samples(images_dir: str | Path, csv_path: str | Path | None = None) -> list[Sample]:
    """Return labelled (or unlabelled) samples from either supported layout."""
    root = Path(images_dir)
    if not root.exists():
        raise FileNotFoundError(root)
    if csv_path:
        samples = _from_csv(root, Path(csv_path))
    else:
        samples = _from_folders(root)
        if not samples:  # Unlabelled flat folder.
            samples = [Sample(p.stem, p, None) for p in sorted(_index_images(root).values())]
    if not samples:
        raise RuntimeError(f"No images found under {root}")
    log.info("Discovered %d images under %s", len(samples), root)
    return samples


def class_counts(samples: list[Sample]) -> np.ndarray:
    counts = np.zeros(len(CLASSES), dtype=np.int64)
    for s in samples:
        if s.label is not None:
            counts[s.label] += 1
    return counts


def load_rgb(path: str | Path) -> np.ndarray:
    """Load an image as an RGB uint8 numpy array."""
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"))


try:  # torch is only needed for training / inference.
    import torch
    from torch.utils.data import Dataset

    class LesionDataset(Dataset):
        def __init__(self, samples: list[Sample], transform=None, preprocess=None):
            self.samples = samples
            self.transform = transform
            self.preprocess = preprocess

        def __len__(self) -> int:
            return len(self.samples)

        def __getitem__(self, idx: int):
            s = self.samples[idx]
            img = load_rgb(s.path)
            if self.preprocess is not None:
                img = self.preprocess(img)
            image = Image.fromarray(img)
            tensor = self.transform(image) if self.transform else torch.from_numpy(img)
            label = -1 if s.label is None else s.label
            return tensor, label, idx

except ImportError:  # pragma: no cover
    LesionDataset = None  # type: ignore[assignment]
