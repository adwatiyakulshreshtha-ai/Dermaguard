"""Reasoning / Context Agent (A4).

Uses patient metadata — age, sex and lesion location — as clinical context.
The agent learns, from the *training* metadata only, how often each lesion
type occurs for each age band, sex and body site (a smoothed naive-Bayes
model). For a new case it returns:

* a context posterior over the 7 classes (used by the Coordinator for fusion),
* a risk indicator (LOW / MODERATE / HIGH) — the context-implied probability
  of a malignant/pre-malignant lesion relative to the base rate,
* human-readable evidence (e.g. "age 60–75: 34 % malignant vs 19 % overall"),
* missing-field flags. Missing or unknown fields are simply left out of the
  calculation, never imputed, so the agent degrades gracefully.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..config import ContextConfig
from ..constants import CLASSES, HIGH_RISK_CLASSES
from .base import Agent, AgentReport

AGE_BANDS = ((0, 30, "<30"), (30, 45, "30–44"), (45, 60, "45–59"), (60, 75, "60–74"), (75, 200, "75+"))
_HR_IDX = [CLASSES.index(c) for c in HIGH_RISK_CLASSES]
_UNKNOWN = {"", "unknown", "nan", "none", "null", "na", "n/a"}


def normalise_meta(meta: dict[str, Any] | None) -> dict[str, str | None]:
    """Map raw metadata to categorical values; None means missing."""
    meta = meta or {}
    out: dict[str, str | None] = {"age": None, "sex": None, "localization": None}
    age = meta.get("age")
    try:
        age_f = float(age)
        if not math.isnan(age_f) and 0 < age_f < 120:
            out["age"] = next(lbl for lo, hi, lbl in AGE_BANDS if lo <= age_f < hi)
    except (TypeError, ValueError):
        pass
    sex = str(meta.get("sex", "")).strip().lower()
    if sex in ("male", "m"):
        out["sex"] = "male"
    elif sex in ("female", "f"):
        out["sex"] = "female"
    loc = str(meta.get("localization", "")).strip().lower()
    if loc not in _UNKNOWN:
        out["localization"] = loc
    return out


class ContextModel:
    def __init__(self, prior: list[float], tables: dict[str, dict[str, list[float]]], counts: dict[str, dict[str, list[int]]]):
        self.prior = np.asarray(prior)
        self.tables = {f: {v: np.asarray(p) for v, p in t.items()} for f, t in tables.items()}
        self.counts = counts

    @classmethod
    def fit(cls, metas: list[dict[str, Any]], labels: list[int], smoothing: float = 1.0) -> "ContextModel":
        k = len(CLASSES)
        y = np.asarray(labels)
        class_n = np.bincount(y, minlength=k).astype(float)
        prior = (class_n + smoothing) / (class_n.sum() + smoothing * k)
        norm = [normalise_meta(m) for m in metas]
        tables: dict[str, dict[str, list[float]]] = {}
        counts: dict[str, dict[str, list[int]]] = {}
        for f in ("age", "sex", "localization"):
            values = sorted({n[f] for n in norm if n[f] is not None})
            cnt = {v: np.zeros(k) for v in values}
            for n, lab in zip(norm, y):
                if n[f] is not None:
                    cnt[n[f]][lab] += 1
            totals = np.sum(list(cnt.values()), axis=0) if cnt else np.zeros(k)
            nv = max(len(values), 1)
            tables[f] = {v: ((c + smoothing) / (totals + smoothing * nv)).tolist() for v, c in cnt.items()}
            counts[f] = {v: c.astype(int).tolist() for v, c in cnt.items()}
        return cls(prior.tolist(), tables, counts)

    def posterior(self, meta: dict[str, Any]) -> tuple[np.ndarray, list[str], list[str]]:
        n = normalise_meta(meta)
        logp = np.log(self.prior)
        used, missing = [], []
        for f, v in n.items():
            if v is None:
                missing.append(f)
            elif v not in self.tables.get(f, {}):
                missing.append(f"{f} (unseen value '{v}')")
            else:
                logp = logp + np.log(self.tables[f][v])
                used.append(f)
        p = np.exp(logp - logp.max())
        return p / p.sum(), used, missing

    def group_rate(self, field: str, value: str) -> tuple[float, int]:
        c = np.asarray(self.counts[field][value])
        return float(c[_HR_IDX].sum() / max(c.sum(), 1)), int(c.sum())

    @property
    def base_rate(self) -> float:
        return float(self.prior[_HR_IDX].sum())

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"classes": CLASSES, "prior": self.prior.tolist(),
                                          "tables": {f: {v: p.tolist() for v, p in t.items()} for f, t in self.tables.items()},
                                          "counts": self.counts}, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "ContextModel":
        d = json.loads(Path(path).read_text())
        return cls(d["prior"], d["tables"], d["counts"])


class ReasoningContextAgent(Agent):
    name = "context_agent"
    role = "Use age, sex and lesion site as clinical context; flag missing fields."

    def __init__(self, config: ContextConfig | None = None, model: ContextModel | None = None):
        self.cfg = config or ContextConfig()
        self.model = model

    def assess(self, meta: dict[str, Any] | None) -> AgentReport:
        norm = normalise_meta(meta)
        if self.model is None:
            missing = [f for f, v in norm.items() if v is None]
            return AgentReport(self.name, "Context model not fitted", ["No context model available; context ignored."],
                               {"posterior": {c: round(1 / len(CLASSES), 4) for c in CLASSES}, "risk_indicator": "UNKNOWN",
                                "risk_ratio": None, "high_risk_probability": None, "missing_fields": missing,
                                "used_fields": [], "normalised": norm})
        post, used, missing = self.model.posterior(meta or {})
        hr = float(post[_HR_IDX].sum())
        ratio = hr / max(self.model.base_rate, 1e-6)
        if not used:
            risk = "UNKNOWN"
        elif ratio >= self.cfg.high_risk_ratio:
            risk = "HIGH"
        elif ratio <= self.cfg.low_risk_ratio:
            risk = "LOW"
        else:
            risk = "MODERATE"

        reasons = []
        for f in used:
            v = norm[f]
            rate, n = self.model.group_rate(f, v)
            label = {"age": f"Age band {v}", "sex": f"Sex {v}", "localization": f"Site '{v}'"}[f]
            reasons.append(f"{label}: {rate:.0%} of {n} training lesions were malignant/pre-malignant "
                           f"(overall {self.model.base_rate:.0%}).")
        top = int(np.argmax(post))
        reasons.append(f"Context alone favours {CLASSES[top]} ({post[top]:.0%}); "
                       f"malignant probability {hr:.0%} = {ratio:.1f}× base rate → {risk} risk.")
        if missing:
            reasons.append("Missing fields: " + ", ".join(missing) + " (excluded, not imputed).")
        return AgentReport(
            agent=self.name,
            summary=f"Context risk {risk}" + (f" ({ratio:.1f}× base)" if used else ""),
            reasons=reasons,
            data={
                "posterior": {c: round(float(p), 4) for c, p in zip(CLASSES, post)},
                "risk_indicator": risk,
                "risk_ratio": round(ratio, 3),
                "high_risk_probability": round(hr, 4),
                "missing_fields": missing,
                "used_fields": used,
                "normalised": norm,
            },
        )
