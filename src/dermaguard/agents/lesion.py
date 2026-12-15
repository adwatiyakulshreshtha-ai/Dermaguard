"""Lesion Analysis Agent (A3).

Segments the lesion and measures the dermoscopic ABC(D) cues clinicians use:

* **A**symmetry   – mask overlap after flipping about both principal axes.
* **B**order      – compactness (perimeter² / 4π·area) and solidity (area / convex hull).
* **C**olour      – number of the six dermoscopic colours present (white, red,
                    light-brown, dark-brown, blue-grey, black) and Lab colour spread.
* **D**iameter    – equivalent diameter relative to the field of view.

These are turned into a *suspicion score* in [0, 1]. When a
:class:`LesionModel` has been fitted on the training set, the score is a
logistic-regression probability of a malignant/pre-malignant lesion given
these features (data-driven weights); otherwise a transparent ABC heuristic is
used. *Reliability flags* tell downstream agents when the measurement itself
should not be trusted (segmentation failure, lesion cut off by the frame,
poor lesion/skin contrast, heavy hair).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..config import LesionConfig
from .base import Agent, AgentReport
from .quality import hair_mask

FEATURES = ("asymmetry", "compactness", "solidity", "color_std", "n_colors", "contrast", "diameter_frac")

# Reference dermoscopic colours (RGB), after Seidenari et al.
_REF_COLORS = {
    "white": (255, 255, 255),
    "red": (204, 51, 51),
    "light-brown": (153, 102, 51),
    "dark-brown": (51, 0, 0),
    "blue-grey": (51, 102, 153),
    "black": (0, 0, 0),
}
_REF_ARR = np.array(list(_REF_COLORS.values()), dtype=np.float32)


def _fov_mask(val: np.ndarray) -> np.ndarray:
    """Field of view = everything except dark regions connected to the image border (dermoscope ring)."""
    dark = (val < 35).astype(np.uint8)
    n, labels = cv2.connectedComponents(dark)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    border = border[border != 0]
    vignette = np.isin(labels, border)
    fov = ~vignette
    if fov.mean() < 0.2:
        fov = np.ones_like(fov, dtype=bool)
    return fov


def _largest_central_component(mask: np.ndarray) -> np.ndarray | None:
    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1:
        return None
    h, w = mask.shape
    sigma = 0.35 * math.hypot(h, w)
    best, best_score = None, -1.0
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        cx, cy = cents[i]
        d2 = (cx - w / 2) ** 2 + (cy - h / 2) ** 2
        score = area * math.exp(-d2 / (2 * sigma**2))
        if score > best_score:
            best, best_score = i, score
    comp = (labels == best).astype(np.uint8)
    # Fill holes by redrawing the outer contour.
    contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(comp)
    cv2.drawContours(filled, contours, -1, 1, thickness=-1)
    return filled


def segment(rgb: np.ndarray, work_width: int = 256) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, float]:
    """Return (resized hair-free image, lesion mask or None, field-of-view mask, hair fraction)."""
    h, w = rgb.shape[:2]
    scale = work_width / w
    img = cv2.resize(rgb, (work_width, max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    hm = hair_mask(img)
    hair_frac = float((hm > 0).mean())
    if hair_frac > 0.002:
        img = cv2.inpaint(img, cv2.dilate(hm, np.ones((3, 3), np.uint8)), 3, cv2.INPAINT_TELEA)
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    L = cv2.GaussianBlur(lab[..., 0], (7, 7), 0)
    fov = _fov_mask(cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 2])
    vals = L[fov].reshape(-1, 1)
    thr, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    raw = ((L < thr) & fov).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, k)
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, k, iterations=2)
    return img, _largest_central_component(raw), fov, hair_frac


def _asymmetry(mask: np.ndarray) -> float:
    m = cv2.moments(mask, binaryImage=True)
    area = m["m00"]
    cx, cy = m["m10"] / area, m["m01"] / area
    theta = 0.5 * math.degrees(math.atan2(2 * m["mu11"], m["mu20"] - m["mu02"]))
    s = int(2 * max(mask.shape)) + 2
    M = cv2.getRotationMatrix2D((cx, cy), theta, 1.0)
    M[0, 2] += s / 2 - cx
    M[1, 2] += s / 2 - cy
    aligned = cv2.warpAffine(mask, M, (s, s), flags=cv2.INTER_NEAREST)
    a = aligned.sum()
    if a == 0:
        return float("nan")
    scores = [np.logical_xor(aligned, cv2.flip(aligned, f)).sum() / (2 * a) for f in (0, 1)]
    return float(np.mean(scores))


def measure(rgb: np.ndarray, cfg: LesionConfig | None = None) -> dict[str, Any]:
    """Raw lesion measurements (no model applied). Safe to run in a worker process."""
    cfg = cfg or LesionConfig()
    img, mask, fov, hair_frac = segment(rgb, cfg.work_width)
    flags: list[str] = []
    feats = {f: float("nan") for f in FEATURES}
    out: dict[str, Any] = {"features": feats, "flags": flags, "hair_frac": round(hair_frac, 4), "area_frac": 0.0}
    if hair_frac > 0.10:
        flags.append("hair_heavy")

    fov_area = max(int(fov.sum()), 1)
    if mask is None or mask.sum() < cfg.min_area_frac * fov_area:
        flags.append("segmentation_failed")
        return out
    area = float(mask.sum())
    area_frac = area / fov_area
    out["area_frac"] = round(area_frac, 4)
    if area_frac > cfg.max_area_frac:
        flags.append("lesion_fills_frame")

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnt = max(contours, key=cv2.contourArea)
    perim = cv2.arcLength(cnt, True)
    hull_area = cv2.contourArea(cv2.convexHull(cnt))
    pts = cnt[:, 0, :]
    h, w = mask.shape
    edge = (pts[:, 0] <= 2) | (pts[:, 1] <= 2) | (pts[:, 0] >= w - 3) | (pts[:, 1] >= h - 3)
    fov_edge = ~fov[np.clip(pts[:, 1], 0, h - 1), np.clip(pts[:, 0], 0, w - 1)]
    touch = float((edge | fov_edge).mean())
    if touch > cfg.border_touch_max:
        flags.append("lesion_cut_off_by_frame")

    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
    les = mask.astype(bool)
    ring = cv2.dilate(mask, np.ones((15, 15), np.uint8)).astype(bool) & ~les & fov
    skin = ring if ring.sum() > 50 else (~les & fov)
    contrast = float(np.linalg.norm(lab[les].mean(0) - lab[skin].mean(0))) if skin.any() else float("nan")
    if contrast < cfg.min_contrast:
        flags.append("low_lesion_contrast")

    px = img[les].astype(np.float32)
    if len(px) > 4000:
        px = px[np.random.default_rng(0).choice(len(px), 4000, replace=False)]
    d = np.linalg.norm(px[:, None, :] - _REF_ARR[None], axis=2)
    nearest = d.argmin(1)
    close = d.min(1) < 90
    fracs = np.bincount(nearest[close], minlength=len(_REF_ARR)) / max(len(px), 1)
    present = [name for name, f in zip(_REF_COLORS, fracs) if f >= 0.05]

    feats.update(
        asymmetry=_asymmetry(mask),
        compactness=float(perim**2 / (4 * math.pi * area)),
        solidity=float(min(1.0, area / max(hull_area, 1.0))),
        color_std=float(lab[les].std(0).mean()),
        n_colors=float(len(present)),
        contrast=contrast,
        diameter_frac=float(math.sqrt(4 * area / math.pi) / w),
    )
    out["colors_present"] = present
    return out


class LesionModel:
    """Logistic regression P(malignant | ABC features), fitted on the training set."""

    def __init__(self, mean, std, coef, intercept):
        self.mean, self.std = np.asarray(mean), np.asarray(std)
        self.coef, self.intercept = np.asarray(coef), float(intercept)

    @classmethod
    def fit(cls, X: np.ndarray, y_high_risk: np.ndarray) -> "LesionModel":
        from sklearn.linear_model import LogisticRegression

        ok = ~np.isnan(X).any(1)
        X, y = X[ok], y_high_risk[ok]
        mean, std = X.mean(0), X.std(0) + 1e-6
        lr = LogisticRegression(class_weight="balanced", C=1.0, max_iter=2000).fit((X - mean) / std, y)
        return cls(mean, std, lr.coef_[0], lr.intercept_[0])

    def score(self, feats: dict[str, float]) -> float | None:
        x = np.array([feats[f] for f in FEATURES], dtype=float)
        if np.isnan(x).any():
            return None
        z = float(((x - self.mean) / self.std) @ self.coef + self.intercept)
        return 1 / (1 + math.exp(-z))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"features": FEATURES, "mean": self.mean.tolist(), "std": self.std.tolist(),
                                          "coef": self.coef.tolist(), "intercept": self.intercept}, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "LesionModel":
        d = json.loads(Path(path).read_text())
        return cls(d["mean"], d["std"], d["coef"], d["intercept"])

    def explain(self) -> dict[str, float]:
        """Standardised weight per feature: positive = pushes towards malignant."""
        return {f: round(float(c), 3) for f, c in zip(FEATURES, self.coef)}


def heuristic_suspicion(f: dict[str, float]) -> float | None:
    if any(math.isnan(f[k]) for k in ("asymmetry", "compactness", "n_colors")):
        return None
    a = min(f["asymmetry"] / 0.35, 1.0)
    b = min(max(f["compactness"] - 1.0, 0.0) / 1.5, 1.0)
    c = min(max(f["n_colors"] - 1.0, 0.0) / 3.0, 1.0)
    return 0.4 * a + 0.3 * b + 0.3 * c


class LesionAnalysisAgent(Agent):
    name = "lesion_analysis_agent"
    role = "Measure asymmetry, border irregularity and colour variation; score suspicion."

    def __init__(self, config: LesionConfig | None = None, model: LesionModel | None = None):
        self.cfg = config or LesionConfig()
        self.model = model

    def report_from_measurement(self, m: dict[str, Any]) -> AgentReport:
        f = m["features"]
        susp = self.model.score(f) if self.model else heuristic_suspicion(f)
        flags = list(m["flags"])
        reliable = not ({"segmentation_failed", "lesion_cut_off_by_frame", "low_lesion_contrast"} & set(flags))
        reasons: list[str] = []
        if susp is None:
            label = "UNDETERMINED"
            reasons.append("Lesion could not be segmented reliably; no ABC evidence available.")
        else:
            label = "SUSPICIOUS" if susp >= self.cfg.suspicion_threshold else "NOT SUSPICIOUS"
            reasons.append(
                f"Asymmetry {f['asymmetry']:.2f}, border compactness {f['compactness']:.2f} "
                f"(1.0 = perfect circle), solidity {f['solidity']:.2f}."
            )
            cols = m.get("colors_present") or []
            reasons.append(f"{int(f['n_colors'])} dermoscopic colour(s) present" + (f": {', '.join(cols)}." if cols else "."))
            reasons.append(f"Suspicion score {susp:.2f} → {label}.")
        if flags:
            reasons.append("Reliability flags: " + ", ".join(flags) + ".")
        return AgentReport(
            agent=self.name,
            summary=f"{label}" + (f" ({susp:.2f})" if susp is not None else ""),
            reasons=reasons,
            data={
                "label": label,
                "suspicion": None if susp is None else round(susp, 4),
                "features": {k: (None if math.isnan(v) else round(v, 4)) for k, v in f.items()},
                "colors_present": m.get("colors_present", []),
                "reliability_flags": flags,
                "reliable": reliable,
                "area_frac": m.get("area_frac"),
                "method": "logistic-model" if self.model else "ABC-heuristic",
            },
        )

    def assess(self, rgb: np.ndarray) -> AgentReport:
        return self.report_from_measurement(measure(rgb, self.cfg))
