"""Six-agent pipeline: batch extraction, artifact handling and per-case decisions.

    image ─► A1 Image Quality ─┐
          ─► A3 Lesion Analysis ┤
          ─► A2 Diagnosis ──────┼─► fusion ─► A5 Safety ─► A6 Coordinator ─► label + decision
    meta  ─► A4 Context ────────┘
"""

from __future__ import annotations

import logging
import pickle
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .agents.base import AgentReport
from .agents.context import ContextModel, ReasoningContextAgent
from .agents.coordinator import CoordinatorAgent
from .agents.lesion import FEATURES, LesionAnalysisAgent, LesionModel, measure
from .agents.quality import ImageQualityAgent
from .agents.safety import SafetyAgent
from .config import Config
from .constants import CLASSES
from .data import Sample, load_rgb
from .fusion import FusionModel

log = logging.getLogger(__name__)


# ----------------------------------------------------------------- artifacts
@dataclass
class Artifacts:
    context: ContextModel | None = None
    lesion: LesionModel | None = None
    fusion: FusionModel | None = None

    @classmethod
    def load(cls, folder: str | Path | None) -> "Artifacts":
        a = cls()
        if not folder:
            return a
        d = Path(folder)
        if (d / "context_model.json").exists():
            a.context = ContextModel.load(d / "context_model.json")
        if (d / "lesion_model.json").exists():
            a.lesion = LesionModel.load(d / "lesion_model.json")
        if (d / "fusion_model.joblib").exists():
            a.fusion = FusionModel.load(d / "fusion_model.joblib")
        log.info("Artifacts from %s: context=%s lesion=%s fusion=%s", d, a.context is not None,
                 a.lesion is not None, None if a.fusion is None else ("on" if a.fusion.use else "off"))
        return a

    def save(self, folder: str | Path) -> None:
        d = Path(folder)
        d.mkdir(parents=True, exist_ok=True)
        if self.context:
            self.context.save(d / "context_model.json")
        if self.lesion:
            self.lesion.save(d / "lesion_model.json")
        if self.fusion:
            self.fusion.save(d / "fusion_model.joblib")


# ------------------------------------------------------- image-level workers
_W: dict[str, Any] = {}


def _init(qcfg, lcfg) -> None:
    _W["q"] = ImageQualityAgent(qcfg)
    _W["lcfg"] = lcfg


def _analyse(path: str) -> tuple[AgentReport, dict[str, Any]]:
    rgb = load_rgb(path)
    return _W["q"].assess(rgb), measure(rgb, _W["lcfg"])


def _lesion_only(path: str) -> dict[str, Any]:
    return measure(load_rgb(path), _W["lcfg"])


def _pool_map(fn, paths, cfg: Config, workers: int):
    if workers <= 1:
        _init(cfg.quality, cfg.lesion)
        return [fn(p) for p in paths]
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(cfg.quality, cfg.lesion)) as ex:
        return list(ex.map(fn, paths, chunksize=16))


def lesion_measurements(samples: list[Sample], cfg: Config, workers: int = 2) -> list[dict[str, Any]]:
    return _pool_map(_lesion_only, [str(s.path) for s in samples], cfg, workers)


# ------------------------------------------------------------- extraction
@dataclass
class CaseSet:
    samples: list[Sample]
    quality: list[AgentReport]
    lesion_raw: list[dict[str, Any]]
    cnn_members: np.ndarray  # (M, N, 7)
    member_names: list[str]

    @property
    def cnn(self) -> np.ndarray:
        return self.cnn_members.mean(0)

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as fh:
            pickle.dump(self, fh)

    @staticmethod
    def load(path: str | Path) -> "CaseSet":
        with open(path, "rb") as fh:
            return pickle.load(fh)


def extract(samples: list[Sample], cfg: Config, diagnosis, workers: int = 2, batch_size: int = 32) -> CaseSet:
    log.info("A1 + A3: quality and lesion analysis on %d images", len(samples))
    res = _pool_map(_analyse, [str(s.path) for s in samples], cfg, workers)
    log.info("A2: diagnosis ensemble (%d member(s)) on %d images", len(diagnosis.members), len(samples))
    members = diagnosis.predict_samples_members(samples, batch_size=batch_size, num_workers=workers)
    return CaseSet(samples, [r[0] for r in res], [r[1] for r in res], members, [m.name for m in diagnosis.members])


# --------------------------------------------------------------- decisions
def evidence_arrays(cs: CaseSet, artifacts: Artifacts, cfg: Config):
    lesion_agent = LesionAnalysisAgent(cfg.lesion, artifacts.lesion)
    ctx_agent = ReasoningContextAgent(cfg.context, artifacts.context)
    l_reports = [lesion_agent.report_from_measurement(m) for m in cs.lesion_raw]
    c_reports = [ctx_agent.assess(s.meta) for s in cs.samples]
    lesion_X = np.array([[m["features"][f] for f in FEATURES] for m in cs.lesion_raw], dtype=float)
    susp = np.array([np.nan if r.data["suspicion"] is None else r.data["suspicion"] for r in l_reports])
    ctx = np.array([[r.data["posterior"][c] for c in CLASSES] for r in c_reports])
    qscore = np.array([r.data["score"] for r in cs.quality], dtype=float)
    return l_reports, c_reports, lesion_X, susp, ctx, qscore


def decide(cs: CaseSet, artifacts: Artifacts, cfg: Config, fused_override: np.ndarray | None = None
           ) -> tuple[list[dict[str, Any]], np.ndarray]:
    from .agents.diagnosis import build_report

    l_reports, c_reports, lesion_X, susp, ctx, qscore = evidence_arrays(cs, artifacts, cfg)
    cnn = cs.cnn
    fusion_used = fused_override is not None or bool(artifacts.fusion and artifacts.fusion.use)
    if fused_override is not None:
        fused = fused_override
    elif artifacts.fusion is not None:
        fused = artifacts.fusion.predict_proba(cnn, ctx, lesion_X, susp, qscore)
    else:
        fused = cnn
    safety, coord = SafetyAgent(cfg.safety), CoordinatorAgent()
    cases = []
    for i, s in enumerate(cs.samples):
        q = cs.quality[i]
        d = build_report(cnn[i], cs.cnn_members[:, i], cs.member_names)
        sf = safety.review(q, d, l_reports[i], c_reports[i], fused[i])
        k = coord.decide(q, d, l_reports[i], c_reports[i], sf, fused[i], fusion_used)
        cases.append({
            "image_id": s.image_id,
            "true_label": CLASSES[s.label] if s.label is not None else None,
            "quality": q.to_dict(), "diagnosis": d.to_dict(), "lesion": l_reports[i].to_dict(),
            "context": c_reports[i].to_dict(), "safety": sf.to_dict(), "coordinator": k.to_dict(),
            "path": str(s.path),
        })
    return cases, fused


# ------------------------------------------------------------ single image
class DermaGuard:
    """End-to-end six-agent pipeline for one image (CLI `predict`, demo app)."""

    def __init__(self, cfg: Config, checkpoints=None, artifacts: str | Path | None = None, device: str | None = None):
        self.cfg = cfg
        self.artifacts = Artifacts.load(artifacts)
        self.quality = ImageQualityAgent(cfg.quality)
        self.lesion = LesionAnalysisAgent(cfg.lesion, self.artifacts.lesion)
        self.context = ReasoningContextAgent(cfg.context, self.artifacts.context)
        self.safety = SafetyAgent(cfg.safety)
        self.coordinator = CoordinatorAgent()
        self.diagnosis = None
        if checkpoints:
            from .agents.diagnosis import DiagnosisAgent

            self.diagnosis = DiagnosisAgent(checkpoints, device=device, tta=cfg.tta, tta_views=cfg.tta_views)

    def run(self, image, meta: dict[str, Any] | None = None, image_id: str | None = None) -> dict[str, Any]:
        if isinstance(image, (str, Path)):
            image_id = image_id or Path(image).stem
            rgb = load_rgb(image)
        else:
            rgb = image
        q = self.quality.assess(rgb)
        raw = measure(rgb, self.cfg.lesion)
        l = self.lesion.report_from_measurement(raw)
        c = self.context.assess(meta)
        out = {"image_id": image_id or "image", "quality": q.to_dict(), "lesion": l.to_dict(), "context": c.to_dict()}
        if self.diagnosis is None:
            return out
        members = self.diagnosis.predict_array_members(rgb)
        d = self.diagnosis.report(members.mean(0), members)
        fusion = self.artifacts.fusion
        feats = np.array([[raw["features"][f] for f in FEATURES]], dtype=float)
        susp = np.array([np.nan if l.data["suspicion"] is None else l.data["suspicion"]])
        ctx = np.array([[c.data["posterior"][k] for k in CLASSES]])
        fused = (fusion.predict_proba(members.mean(0)[None], ctx, feats, susp, np.array([q.data["score"]]))[0]
                 if fusion is not None else members.mean(0))
        used = bool(fusion and fusion.use)
        sf = self.safety.review(q, d, l, c, fused)
        k = self.coordinator.decide(q, d, l, c, sf, fused, used)
        out.update(diagnosis=d.to_dict(), safety=sf.to_dict(), coordinator=k.to_dict())
        return out
