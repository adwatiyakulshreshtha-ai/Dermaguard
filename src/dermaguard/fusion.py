"""Evidence fusion: a stacked multinomial logistic regression over all agent outputs.

Inputs per image
    * log CNN-ensemble probabilities (7)      — Diagnosis Agent
    * log context posterior (7)               — Context Agent
    * standardised ABC features (7) + suspicion + missing indicator — Lesion Agent
    * quality score / 100                     — Image Quality Agent

The model is selected by grouped, stratified k-fold cross-validation on the
labelled validation set, scored by 0.5·accuracy + 0.5·macro-F1 (the two metrics
the panel uses). Out-of-fold predictions are kept so the validation report is
honest (each image is predicted by a model that never saw it). If fusion does
not beat the CNN alone in CV, it is disabled and the CNN is used.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

from .agents.lesion import FEATURES
from .config import FusionConfig
from .constants import CLASSES

log = logging.getLogger(__name__)


def build_features(cnn: np.ndarray, ctx: np.ndarray, lesion: np.ndarray, susp: np.ndarray, qscore: np.ndarray,
                   lesion_mean: np.ndarray, lesion_std: np.ndarray) -> np.ndarray:
    lesion = np.asarray(lesion, dtype=float)
    miss = np.isnan(lesion).any(1, keepdims=True).astype(float)
    z = np.nan_to_num((lesion - lesion_mean) / lesion_std, nan=0.0)
    s = np.nan_to_num(np.asarray(susp, dtype=float), nan=0.5)[:, None]
    return np.hstack([np.log(np.clip(cnn, 1e-6, 1)), np.log(np.clip(ctx, 1e-6, 1)), z, s, miss,
                      np.asarray(qscore, dtype=float)[:, None] / 100.0])


def score(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    acc = accuracy_score(y, pred)
    mf1 = f1_score(y, pred, average="macro", labels=list(range(len(CLASSES))), zero_division=0)
    return {"accuracy": round(float(acc), 4), "macro_f1": round(float(mf1), 4), "objective": round(float(0.5 * acc + 0.5 * mf1), 4)}


@dataclass
class FusionModel:
    model: Any = None
    lesion_mean: np.ndarray | None = None
    lesion_std: np.ndarray | None = None
    use: bool = False
    params: dict[str, Any] = field(default_factory=dict)
    cv: dict[str, Any] = field(default_factory=dict)

    def features(self, cnn, ctx, lesion, susp, qscore) -> np.ndarray:
        return build_features(cnn, ctx, lesion, susp, qscore, self.lesion_mean, self.lesion_std)

    def predict_proba(self, cnn, ctx, lesion, susp, qscore) -> np.ndarray:
        cnn = np.atleast_2d(cnn)
        if not self.use or self.model is None:
            return cnn
        return self.model.predict_proba(self.features(cnn, np.atleast_2d(ctx), np.atleast_2d(lesion),
                                                      np.atleast_1d(susp), np.atleast_1d(qscore)))

    def save(self, path: str | Path) -> None:
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "FusionModel":
        return joblib.load(path)


def _splits(y, groups, folds, seed=0):
    if groups is not None and len(set(groups)) >= folds:
        return list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups))
    return list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def fit_fusion(cnn, ctx, lesion, susp, qscore, y, groups=None, cfg: FusionConfig | None = None):
    """Return (FusionModel, out-of-fold probabilities)."""
    cfg = cfg or FusionConfig()
    y = np.asarray(y)
    lesion = np.asarray(lesion, dtype=float)
    mean = np.nanmean(lesion, 0)
    std = np.nanstd(lesion, 0) + 1e-6
    X = build_features(cnn, ctx, lesion, susp, qscore, mean, std)
    splits = _splits(y, groups, cfg.folds)

    baseline = score(y, cnn.argmax(1))
    log.info("CNN-only on validation: %s", baseline)
    best = None
    for cw in cfg.class_weights:
        for C in cfg.c_grid:
            oof = np.zeros((len(y), len(CLASSES)))
            for tr, va in splits:
                m = LogisticRegression(C=C, class_weight=None if cw == "none" else cw, max_iter=3000)
                m.fit(X[tr], y[tr])
                proba = np.zeros((len(va), len(CLASSES)))
                proba[:, m.classes_] = m.predict_proba(X[va])
                oof[va] = proba
            s = score(y, oof.argmax(1))
            log.info("fusion C=%s class_weight=%s → %s", C, cw, s)
            if best is None or s["objective"] > best[0]["objective"]:
                best = (s, C, cw, oof)
    s, C, cw, oof = best
    use = cfg.enabled and s["objective"] > baseline["objective"]
    final = LogisticRegression(C=C, class_weight=None if cw == "none" else cw, max_iter=3000).fit(X, y)
    fm = FusionModel(final, mean, std, use, {"C": C, "class_weight": cw, "features": _feature_names()},
                     {"cnn_only": baseline, "fusion_oof": s, "folds": cfg.folds})
    log.info("Selected fusion C=%s class_weight=%s: %s (CNN-only %s) → %s", C, cw, s, baseline,
             "ENABLED" if use else "disabled (no gain)")
    return fm, (oof if use else np.asarray(cnn))


def _feature_names() -> list[str]:
    return ([f"log_cnn_{c}" for c in CLASSES] + [f"log_ctx_{c}" for c in CLASSES] + [f"lesion_{f}" for f in FEATURES]
            + ["lesion_suspicion", "lesion_missing", "quality_score"])
