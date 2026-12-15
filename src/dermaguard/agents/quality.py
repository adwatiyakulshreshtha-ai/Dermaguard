"""Image Quality Agent.

Assesses whether a dermoscopic image is fit for automated diagnosis. Each
check is a classical, interpretable computer-vision measurement so every
verdict can be justified with a number and a sentence:

=============  ===================================================  ==================================
Check          Measurement                                          Why it matters
=============  ===================================================  ==================================
Blur           Variance of Laplacian on the central field           Out-of-focus images hide pigment
                                                                    network / borders used for diagnosis.
Illumination   Mean brightness (HSV V) over the lit field of view   Under/over-exposure removes colour cues
                                                                    (e.g. blue-white veil in melanoma).
Contrast       Std-dev of grey levels in the field of view          Washed-out images lose structure.
Glare          Fraction of near-white, low-saturation pixels        Specular reflections (no gel / polarised
                                                                    light) mask lesion surface.
Obstruction    Fraction covered by thin dark structures (hair),     Hair, ruler marks and ink occlude the
               found with a morphological black-hat filter          lesion and confuse CNNs.
Vignetting     Fraction of black pixels at the image border         Dermoscope ring reduces usable area;
                                                                    informational only.
=============  ===================================================  ==================================

Thresholds live in :class:`~dermaguard.config.QualityConfig` and can be
re-derived from the training data with ``dermaguard calibrate-quality``
(percentile-based), so the rules are grounded in the dataset distribution
rather than guessed.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..config import QualityConfig
from ..constants import QualityStatus
from .base import Agent, AgentReport

_WORK_WIDTH = 512
_WEIGHTS = {"blur": 0.30, "illumination": 0.20, "contrast": 0.10, "glare": 0.20, "obstruction": 0.20}


@dataclass
class QualityMetrics:
    blur: float
    brightness: float
    contrast: float
    glare: float
    hair: float
    border_dark: float

    def as_dict(self) -> dict[str, float]:
        return {k: round(float(v), 4) for k, v in self.__dict__.items()}


def _resize(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    if w == _WORK_WIDTH:
        return img
    scale = _WORK_WIDTH / w
    return cv2.resize(img, (_WORK_WIDTH, max(1, round(h * scale))), interpolation=cv2.INTER_AREA)


def _central(img: np.ndarray, frac: float = 0.6) -> np.ndarray:
    h, w = img.shape[:2]
    dh, dw = int(h * (1 - frac) / 2), int(w * (1 - frac) / 2)
    return img[dh : h - dh, dw : w - dw]


def hair_mask(rgb: np.ndarray) -> np.ndarray:
    """Binary mask of hair-like structures (DullRazor-style black-hat)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (17, 17))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, mask = cv2.threshold(blackhat, 12, 255, cv2.THRESH_BINARY)
    # Remove isolated specks; hair is elongated and connected.
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return mask


def remove_hair(rgb: np.ndarray) -> np.ndarray:
    """Inpaint hair so the Diagnosis Agent sees an unobstructed lesion."""
    small = _resize(rgb)
    mask = hair_mask(small)
    mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    return cv2.inpaint(rgb, mask, 3, cv2.INPAINT_TELEA)


def compute_metrics(rgb: np.ndarray) -> QualityMetrics:
    img = _resize(rgb)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]

    # Field of view = pixels not part of the black dermoscope ring.
    fov = val > 25
    if fov.mean() < 0.05:  # Essentially a black frame.
        fov = np.ones_like(fov, dtype=bool)

    h, w = gray.shape
    border = np.ones_like(gray, dtype=bool)
    border[h // 8 : h - h // 8, w // 8 : w - w // 8] = False
    border_dark = float((val[border] <= 25).mean())

    blur = float(cv2.Laplacian(_central(gray), cv2.CV_64F).var())
    brightness = float(val[fov].mean())
    contrast = float(gray[fov].std())
    glare = float(((val > 240) & (sat < 30) & fov).sum() / max(fov.sum(), 1))
    hair = float((hair_mask(img) > 0)[fov].mean())

    return QualityMetrics(blur, brightness, contrast, glare, hair, border_dark)


def _grade_higher_better(value: float, warn: float, fail: float) -> tuple[float, QualityStatus]:
    if value >= warn:
        return 1.0, QualityStatus.PASS
    if value <= fail:
        return 0.0, QualityStatus.FAIL
    return (value - fail) / (warn - fail), QualityStatus.WARN


def _grade_lower_better(value: float, warn: float, fail: float) -> tuple[float, QualityStatus]:
    if value <= warn:
        return 1.0, QualityStatus.PASS
    if value >= fail:
        return 0.0, QualityStatus.FAIL
    return (fail - value) / (fail - warn), QualityStatus.WARN


class ImageQualityAgent(Agent):
    name = "image_quality_agent"
    role = "Decide whether the image is reliable enough for automated diagnosis."

    def __init__(self, config: QualityConfig | None = None):
        self.cfg = config or QualityConfig()

    def assess(self, rgb: np.ndarray) -> AgentReport:
        c = self.cfg
        m = compute_metrics(rgb)
        checks: dict[str, tuple[float, QualityStatus]] = {}
        reasons: list[str] = []

        checks["blur"] = _grade_higher_better(m.blur, c.blur_warn, c.blur_fail)
        if checks["blur"][1] is not QualityStatus.PASS:
            reasons.append(
                f"Image is {'blurred' if checks['blur'][1] is QualityStatus.FAIL else 'slightly soft'} "
                f"(sharpness {m.blur:.1f}; expected ≥ {c.blur_warn:.0f})."
            )

        if m.brightness < c.dark_warn:
            checks["illumination"] = _grade_higher_better(m.brightness, c.dark_warn, c.dark_fail)
            reasons.append(f"Under-exposed (mean brightness {m.brightness:.0f}/255).")
        elif m.brightness > c.bright_warn:
            checks["illumination"] = _grade_lower_better(m.brightness, c.bright_warn, c.bright_fail)
            reasons.append(f"Over-exposed (mean brightness {m.brightness:.0f}/255).")
        else:
            checks["illumination"] = (1.0, QualityStatus.PASS)

        checks["contrast"] = _grade_higher_better(m.contrast, c.contrast_warn, c.contrast_fail)
        if checks["contrast"][1] is not QualityStatus.PASS:
            reasons.append(f"Low contrast (grey-level std {m.contrast:.1f}).")

        checks["glare"] = _grade_lower_better(m.glare, c.glare_warn, c.glare_fail)
        if checks["glare"][1] is not QualityStatus.PASS:
            reasons.append(f"Specular glare covers {m.glare:.1%} of the field of view.")

        checks["obstruction"] = _grade_lower_better(m.hair, c.hair_warn, c.hair_fail)
        if checks["obstruction"][1] is not QualityStatus.PASS:
            reasons.append(f"Hair / markings obstruct {m.hair:.1%} of the field of view.")

        if m.border_dark > c.border_dark_warn:
            reasons.append(f"Strong dermoscope vignetting ({m.border_dark:.0%} of border is black).")

        score = 100.0 * sum(_WEIGHTS[k] * checks[k][0] for k in _WEIGHTS)
        statuses = {k: v[1] for k, v in checks.items()}
        if QualityStatus.FAIL in statuses.values() or score < c.score_fail:
            status = QualityStatus.FAIL
        elif QualityStatus.WARN in statuses.values() or score < c.score_warn:
            status = QualityStatus.WARN
        else:
            status = QualityStatus.PASS

        if not reasons:
            reasons.append("Sharp, evenly lit, unobstructed image.")

        return AgentReport(
            agent=self.name,
            summary=f"Quality {status.value} (score {score:.0f}/100)",
            reasons=reasons,
            data={
                "status": status.value,
                "score": round(score, 1),
                "checks": {k: v.value for k, v in statuses.items()},
                "metrics": m.as_dict(),
                "hair_obstruction": statuses["obstruction"] is not QualityStatus.PASS,
            },
        )


def calibrate_thresholds(metrics: list[QualityMetrics], base: QualityConfig | None = None) -> QualityConfig:
    """Derive thresholds from the distribution of metrics on (mostly good) training images.

    The training set is curated clinical data, so an image is only *failed*
    when it is clearly worse than almost all of it: for "higher is better"
    metrics, fail below half the 1st percentile and warn below the 1st
    percentile; for "lower is better" metrics, warn above the 95th/90th and
    fail above the 99th/98th percentile. Physical limits are kept as
    floors/ceilings so a degenerate dataset cannot make the rules absurd.
    """
    cfg = QualityConfig(**(base.__dict__ if base else {}))
    arr = {k: np.array([getattr(m, k) for m in metrics]) for k in QualityMetrics.__annotations__}

    def p(key: str, q: float) -> float:
        return float(np.percentile(arr[key], q))

    cfg.blur_fail, cfg.blur_warn = max(0.5 * p("blur", 1), 2.0), max(p("blur", 1), 4.0)
    cfg.dark_fail, cfg.dark_warn = max(0.7 * p("brightness", 0.5), 25.0), max(p("brightness", 1), 45.0)
    cfg.bright_fail, cfg.bright_warn = min(p("brightness", 99.5) + 10, 250.0), min(p("brightness", 99), 240.0)
    cfg.contrast_fail, cfg.contrast_warn = max(0.5 * p("contrast", 1), 4.0), max(p("contrast", 1), 8.0)
    cfg.glare_warn, cfg.glare_fail = min(max(p("glare", 95), 0.01), 0.05), min(max(p("glare", 99), 0.03), 0.15)
    cfg.hair_warn, cfg.hair_fail = min(p("hair", 90), 0.08), min(p("hair", 98), 0.20)
    # Keep warn strictly inside fail.
    cfg.blur_warn = max(cfg.blur_warn, cfg.blur_fail + 1)
    cfg.dark_warn = max(cfg.dark_warn, cfg.dark_fail + 1)
    cfg.bright_warn = min(cfg.bright_warn, cfg.bright_fail - 1)
    cfg.contrast_warn = max(cfg.contrast_warn, cfg.contrast_fail + 1)
    cfg.glare_fail = max(cfg.glare_fail, cfg.glare_warn + 1e-3)
    cfg.hair_fail = max(cfg.hair_fail, cfg.hair_warn + 1e-3)
    return cfg
