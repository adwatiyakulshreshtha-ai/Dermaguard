"""Coordinator Agent (A6) and evidence fusion.

The Coordinator receives every agent's report and applies a documented policy.

**Step 1 – evidence fusion (final label).** A multinomial logistic-regression
"stacker" combines: the CNN ensemble's log-probabilities (A2), the context
posterior (A4), the ABC lesion features and suspicion (A3) and the quality
score (A1). It is fitted on the labelled validation set with cross-validation
(see :mod:`dermaguard.fusion`) and is only used if it beats the CNN alone; if
no fitted fusion model is available, the CNN ensemble is used as is.

**Step 2 – safety review** by the Safety Agent (A5) of the fused candidate.

**Step 3 – decision policy** (first match wins):

1. ``QUALITY_FAIL`` trigger → RE_IMAGE (or REFER when malignancy is very likely).
2. any ``refer`` trigger → REFER.
3. any ``reimage`` trigger → RE_IMAGE.
4. otherwise → AUTO_TRIAGE.

Every image always gets a predicted label *and* a decision.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..constants import CLASS_NAMES, CLASSES, Decision
from .base import Agent, AgentReport


class CoordinatorAgent(Agent):
    name = "coordinator_agent"
    role = "Fuse all agent outputs and apply the documented decision policy."

    def decide(
        self,
        quality: AgentReport,
        diagnosis: AgentReport,
        lesion: AgentReport,
        context: AgentReport,
        safety: AgentReport,
        fused_probs: np.ndarray,
        fusion_used: bool,
    ) -> AgentReport:
        p = np.asarray(fused_probs, dtype=float)
        top = int(p.argmax())
        label, conf = CLASSES[top], float(p[top])
        triggers = safety.data["triggers"]
        sev = {t["code"]: t["severity"] for t in triggers}

        if "QUALITY_FAIL" in sev:
            decision = Decision.REFER if sev["QUALITY_FAIL"] == "refer" else Decision.RE_IMAGE
            rule = "Rule 1: image failed quality control"
        elif any(t["severity"] == "refer" for t in triggers):
            decision, rule = Decision.REFER, "Rule 2: safety veto"
        elif any(t["severity"] == "reimage" for t in triggers):
            decision, rule = Decision.RE_IMAGE, "Rule 3: uncertain prediction on a marginal image"
        else:
            decision, rule = Decision.AUTO_TRIAGE, "Rule 4: reliable evidence, no safety triggers"

        trace = [
            f"A1 Image Quality: {quality.data['status']} (score {quality.data['score']:.0f})",
            f"A2 Diagnosis: {diagnosis.data['predicted_class']} • {diagnosis.data['confidence']:.2f}",
            f"A3 Lesion Analysis: {lesion.summary}",
            f"A4 Context: {context.data['risk_indicator']} risk",
            f"A5 Safety: {safety.summary}",
            f"A6 Coordinator: {label} • {conf:.2f} → {decision.value}",
        ]
        agree = {
            "diagnosis_agrees_with_final": diagnosis.data["predicted_class"] == label,
            "lesion_agrees": (lesion.data["label"] == "SUSPICIOUS") == (label in ("mel", "bcc", "akiec"))
            if lesion.data["label"] != "UNDETERMINED" else None,
            "context_top": max(context.data["posterior"], key=context.data["posterior"].get),
        }
        reasons = [
            f"Final label: {CLASS_NAMES[label]} ({label}) with {conf:.0%} fused confidence"
            + (" (fusion of image, lesion and context evidence)." if fusion_used else " (image model only)."),
            f"Decision {decision.value} — {rule}"
            + (" (" + ", ".join(t["code"] for t in triggers if t["severity"] != "info") + ")." if triggers else "."),
        ]
        reasons += [r for r in safety.reasons if not r.startswith("No conflicts")]
        return AgentReport(
            agent=self.name,
            summary=f"{decision.value}",
            reasons=reasons,
            data={
                "final_label": label,
                "final_confidence": round(conf, 4),
                "final_probabilities": {c: round(float(v), 4) for c, v in zip(CLASSES, p)},
                "decision": decision.value,
                "rule": rule,
                "fusion_used": fusion_used,
                "agreement": agree,
                "trace": trace,
            },
        )


def cards(case: dict[str, Any]) -> list[dict[str, str]]:
    """Compact A1–A6 panel (as in the brief) for demos and the HTML report."""
    q, d, l, c, s, k = (case[a] for a in ("quality", "diagnosis", "lesion", "context", "safety", "coordinator"))
    q_note = {"PASS": "Image is usable", "WARN": "Usable, minor issues", "FAIL": "Image inadequate"}[q["data"]["status"]]
    l_lab = l["data"]["label"]
    c_risk = c["data"]["risk_indicator"]
    a34 = "SUSPICIOUS" if (l_lab == "SUSPICIOUS" or c_risk == "HIGH") else ("UNDETERMINED" if l_lab == "UNDETERMINED" else "NOT SUSPICIOUS")
    a34_note = f"ABC {l['data']['suspicion'] if l['data']['suspicion'] is not None else '—'} · context {c_risk.lower()}"
    s_codes = [t["code"] for t in s["data"]["triggers"] if t["severity"] != "info"]
    return [
        {"id": "A1", "title": q["data"]["status"], "note": q_note},
        {"id": "A2", "title": f"{d['data']['predicted_class']} • {d['data']['confidence']:.2f}",
         "note": f"Model predicts {CLASS_NAMES[d['data']['predicted_class']].split(' /')[0].lower()}"},
        {"id": "A3 + A4", "title": a34, "note": a34_note},
        {"id": "A5", "title": s["summary"], "note": ", ".join(s_codes).replace("_", " ").lower() or "No conflict"},
        {"id": "A6", "title": k["data"]["decision"],
         "note": f"Final: {k['data']['final_label']} • {k['data']['final_confidence']:.2f}"},
    ]
