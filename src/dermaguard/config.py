"""Typed configuration loaded from YAML, with sensible defaults."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass
class QualityConfig:
    # Blur: variance of the Laplacian on a 512px-wide grayscale image.
    blur_fail: float = 5.0
    blur_warn: float = 10.0
    # Illumination: mean brightness (0-255) of the image.
    dark_fail: float = 40.0
    dark_warn: float = 70.0
    bright_fail: float = 245.0
    bright_warn: float = 228.0
    # Contrast: std-dev of grayscale intensities.
    contrast_fail: float = 6.0
    contrast_warn: float = 12.0
    # Glare: fraction of pixels that are near-saturated and colourless.
    glare_fail: float = 0.08
    glare_warn: float = 0.03
    # Obstruction: fraction of pixels covered by hair-like thin dark structures.
    hair_fail: float = 0.12
    hair_warn: float = 0.05
    # Vignetting / dermoscope ring: fraction of very dark pixels at the border.
    border_dark_warn: float = 0.55
    # Score below which the image is considered unusable.
    score_fail: float = 45.0
    score_warn: float = 70.0


@dataclass
class ModelConfig:
    backbone: str = "tf_efficientnet_b3.ns_jft_in1k"
    pretrained: bool = True
    image_size: int = 300
    dropout: float = 0.3


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    num_workers: int = 4
    seed: int = 42
    # "weighted_loss", "weighted_sampler" or "none"
    imbalance_strategy: str = "weighted_loss"
    early_stopping_patience: int = 4
    amp: bool = True
    hair_removal: bool = False


@dataclass
class LesionConfig:
    work_width: int = 256
    min_area_frac: float = 0.01      # smaller → segmentation failed
    max_area_frac: float = 0.85      # larger → lesion fills the frame
    border_touch_max: float = 0.20   # fraction of contour on the image edge
    min_contrast: float = 8.0        # ΔE lesion vs skin
    suspicion_threshold: float = 0.50


@dataclass
class ContextConfig:
    smoothing: float = 1.0
    high_risk_ratio: float = 1.5     # context risk ≥ 1.5× base rate → HIGH
    low_risk_ratio: float = 0.7


@dataclass
class SafetyConfig:
    high_risk_prob: float = 0.30          # P(mel+bcc+akiec) that forbids auto-triage
    min_confidence: float = 0.60          # below → uncertain
    max_entropy: float = 0.60
    lesion_conflict: float = 0.70         # benign call but lesion suspicion ≥ this
    context_conflict_prob: float = 0.15   # benign call, high-risk context and P(high-risk) ≥ this
    quality_fail_refer_prob: float = 0.60 # bad image but very suspicious → refer, not re-image


@dataclass
class FusionConfig:
    enabled: bool = True
    folds: int = 5
    c_grid: tuple = (0.03, 0.1, 0.3, 1.0, 3.0)
    class_weights: tuple = ("none", "balanced")


@dataclass
class Config:
    quality: QualityConfig = field(default_factory=QualityConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    lesion: LesionConfig = field(default_factory=LesionConfig)
    context: ContextConfig = field(default_factory=ContextConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    tta: bool = True
    tta_views: int = 8

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _merge(dc: Any, overrides: dict[str, Any]) -> Any:
    valid = {f.name: f for f in fields(dc)}
    for key, value in (overrides or {}).items():
        if key not in valid:
            raise KeyError(f"Unknown config key '{key}' for {type(dc).__name__}")
        current = getattr(dc, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(dc, key, value)
    return dc


def load_config(paths: str | Path | list[str | Path] | None = None) -> Config:
    """Load defaults, then apply each YAML file in order (later files win)."""
    cfg = Config()
    if paths is None:
        return cfg
    for path in [paths] if isinstance(paths, (str, Path)) else paths:
        with open(path, encoding="utf-8") as fh:
            _merge(cfg, yaml.safe_load(fh) or {})
    return cfg
