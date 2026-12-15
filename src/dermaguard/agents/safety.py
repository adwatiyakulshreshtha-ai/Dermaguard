"""Safety Agent (A5).

Reviews the evidence from every other agent *and* the Coordinator's fused
candidate diagnosis, looking for conflicts or conditions under which an
automatic decision would be unsafe. Each trigger has a code, a severity and a
justification:

severity ``refer``   – veto AUTO_TRIAGE; a specialist must review.
severity ``reimage`` – the evidence cannot be trusted because of the image.
severity ``info``    – recorded for transparency, does not block.

=====================  ==========================================================
Trigger                Condition
=====================  ==========================================================
QUALITY_FAIL           Image Quality Agent failed the image (refer instead of
                       re-image when malignancy probability is very high)
HIGH_RISK_PROBABILITY  P(mel)+P(bcc)+P(akiec) ≥ threshold
UNCERTAIN_DIAGNOSIS    low confidence or high entropy (re-image if quality is
                       marginal, otherwise refer)
MODEL_DISAGREEMENT     the CNN ensemble members, or the CNN and the fused
                       decision, disagree on the top class
LESION_CONFLICT        benign call but Lesion Agent suspicion is high
CONTEXT_CONFLICT       benign call, HIGH context risk and non-trivial malignancy
LESION_UNRELIABLE      ABC measurement unreliable (info)
MISSING_CONTEXT        metadata missing (info)
=====================  ==========================================================
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..config import SafetyConfig
from ..constants import CLASSES, HIGH_RISK_CLASSES
from .base import Agent, AgentReport

_HR_IDX = [CLASSES.index(c) for c in HIGH_RISK_CLASSES]


def norm_entropy(p: np.ndarray) -> float:
    q = np.clip(p, 1e-12, 1)
    return float(-(q * np.log(q)).sum() / np.log(len(q)))


class SafetyAgent(Agent):
    name = "safety_agent"
    role = "Detect conflicts and veto unsafe automatic decisions."

    def __init__(self, config: SafetyConfig | None = None):
        self.cfg = config or SafetyConfig()

    def review(
        self,
        quality: AgentReport,
        diagnosis: AgentReport,
        lesion: AgentReport,
        context: AgentReport,
        fused_probs: np.ndarray,
    ) -> AgentReport:
        c = self.cfg
        p = np.asarray(fused_probs, dtype=float)
        top = int(p.argmax())
        label, conf = CLASSES[top], float(p[top])
        hr = float(p[_HR_IDX].sum())
        ent = norm_entropy(p)
        benign = label not in HIGH_RISK_CLASSES
        q_status = quality.data["status"]
        triggers: list[dict[str, Any]] = []

        def add(code: str, severity: str, msg: str) -> None:
            triggers.append({"code": code, "severity": severity, "justification": msg})

        if q_status == "FAIL":
            if hr >= c.quality_fail_refer_prob:
                add("QUALITY_FAIL", "refer", f"Image failed QC but malignancy probability is {hr:.0%}; "
                                             "refer rather than delay with a re-take.")
            else:
                add("QUALITY_FAIL", "reimage", "Image failed QC: " + "; ".join(quality.reasons))
        if hr >= c.high_risk_prob:
            add("HIGH_RISK_PROBABILITY", "refer", f"Malignant/pre-malignant probability {hr:.0%} ≥ {c.high_risk_prob:.0%}.")
        if conf < c.min_confidence or ent > c.max_entropy:
            sev = "reimage" if q_status == "WARN" else "refer"
            add("UNCERTAIN_DIAGNOSIS", sev, f"Confidence {conf:.0%} (min {c.min_confidence:.0%}), entropy {ent:.2f} "
                                            f"(max {c.max_entropy:.2f})" + ("; image quality marginal." if sev == "reimage" else "."))
        cnn_top = diagnosis.data["predicted_class"]
        member_tops = diagnosis.data.get("member_predictions") or []
        if cnn_top != label:
            add("MODEL_DISAGREEMENT", "refer", f"Image model says {cnn_top} but fused evidence says {label}.")
        elif len(set(member_tops)) > 1:
            add("MODEL_DISAGREEMENT", "refer", f"Ensemble members disagree: {', '.join(member_tops)}.")
        susp = lesion.data.get("suspicion")
        if benign and susp is not None and susp >= c.lesion_conflict and lesion.data.get("reliable"):
            add("LESION_CONFLICT", "refer", f"Benign call ({label}) but lesion ABC suspicion is {susp:.2f}.")
        if benign and context.data.get("risk_indicator") == "HIGH" and hr >= c.context_conflict_prob:
            add("CONTEXT_CONFLICT", "refer", f"Benign call but patient context is HIGH risk and malignancy probability is {hr:.0%}.")
        if not lesion.data.get("reliable", True):
            add("LESION_UNRELIABLE", "info", "Lesion measurements unreliable: " + ", ".join(lesion.data.get("reliability_flags", [])))
        if context.data.get("missing_fields"):
            add("MISSING_CONTEXT", "info", "Missing metadata: " + ", ".join(context.data["missing_fields"]))

        blocking = [t for t in triggers if t["severity"] != "info"]
        flag = bool(blocking)
        return AgentReport(
            agent=self.name,
            summary="SAFETY FLAG" if flag else "CLEAR",
            reasons=[f"[{t['code']}] {t['justification']}" for t in triggers] or ["No conflicts; automatic decision permitted."],
            data={
                "safety_flag": flag,
                "veto_auto_triage": flag,
                "triggers": triggers,
                "high_risk_probability": round(hr, 4),
                "confidence": round(conf, 4),
                "entropy": round(ent, 4),
            },
        )
