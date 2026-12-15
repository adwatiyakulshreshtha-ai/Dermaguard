"""HTML result card for one DermaGuard case (used by the Colab / Gradio demo).

``render_case(case, image_path, gradcam_path)`` takes the dict returned by
``DermaGuard.run`` (or one item of ``dermaguard predict --json``) and returns a
self-contained HTML snippet. Images are embedded as base64, so the HTML works
inside Gradio, Jupyter or a saved .html file without serving local files.
"""

from __future__ import annotations

import base64
import html
import mimetypes
from pathlib import Path
from typing import Any

from .constants import CLASS_NAMES, CLASSES, HIGH_RISK_CLASSES

__all__ = ["render_case", "render_cases"]

_DECISION_STYLE = {
    "AUTO_TRIAGE": ("#16a34a", "#dcfce7", "Auto-triage",
                    "Evidence is reliable and no safety trigger fired."),
    "REFER": ("#dc2626", "#fee2e2", "Refer to a dermatologist",
              "A safety check fired: a clinician should review this lesion."),
    "RE_IMAGE": ("#d97706", "#fef3c7", "Retake the photo",
                 "The image is not good enough for a reliable assessment."),
}
_STATUS_COLOR = {"PASS": "#16a34a", "WARN": "#d97706", "FAIL": "#dc2626",
                 "SUSPICIOUS": "#dc2626", "NOT SUSPICIOUS": "#16a34a", "UNDETERMINED": "#6b7280",
                 "HIGH": "#dc2626", "MODERATE": "#d97706", "LOW": "#16a34a", "UNKNOWN": "#6b7280"}


def _e(x: Any) -> str:
    return html.escape("" if x is None else str(x))


def _img_tag(path: str | Path | None, alt: str) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    mime = mimetypes.guess_type(p.name)[0] or "image/jpeg"
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return (f'<figure style="margin:0;flex:1;min-width:180px;max-width:300px">'
            f'<img src="data:{mime};base64,{b64}" alt="{_e(alt)}" '
            f'style="width:100%;border-radius:10px;display:block;border:1px solid #e5e7eb"/>'
            f'<figcaption style="font-size:12px;color:#6b7280;text-align:center;margin-top:4px">{_e(alt)}</figcaption>'
            f'</figure>')


def _card(agent_id: str, title: str, value: str, note: str, color: str = "#111827") -> str:
    return (f'<div style="flex:1;min-width:140px;border:1px solid #e5e7eb;border-radius:10px;padding:10px 12px;background:#fff">'
            f'<div style="font-size:11px;color:#6b7280;letter-spacing:.04em">{_e(agent_id)} · {_e(title)}</div>'
            f'<div style="font-weight:700;font-size:15px;color:{color};margin:3px 0">{_e(value)}</div>'
            f'<div style="font-size:12px;color:#374151">{_e(note)}</div></div>')


def _prob_bars(probs: dict[str, float]) -> str:
    rows = []
    for c in sorted(CLASSES, key=lambda k: -float(probs.get(k, 0.0))):
        p = float(probs.get(c, 0.0))
        bar = "#dc2626" if c in HIGH_RISK_CLASSES else "#2563eb"
        rows.append(
            f'<div style="display:flex;align-items:center;gap:8px;font-size:12px;margin:2px 0">'
            f'<span style="width:190px;color:#374151">{_e(CLASS_NAMES[c])} ({c})</span>'
            f'<span style="flex:1;background:#f3f4f6;border-radius:4px;height:10px;overflow:hidden">'
            f'<span style="display:block;height:100%;width:{p * 100:.1f}%;background:{bar}"></span></span>'
            f'<span style="width:44px;text-align:right;color:#111827">{p:.0%}</span></div>')
    return "".join(rows)


def _agent_cards(case: dict[str, Any]) -> str:
    q, l, c = case.get("quality", {}), case.get("lesion", {}), case.get("context", {})
    d, s, k = case.get("diagnosis"), case.get("safety"), case.get("coordinator")
    qd, ld, cd = q.get("data", {}), l.get("data", {}), c.get("data", {})
    out = []

    q_status = qd.get("status", "—")
    q_note = {"PASS": "Image is usable", "WARN": "Usable, minor issues",
              "FAIL": "Image inadequate"}.get(q_status, "")
    if qd.get("score") is not None:
        q_note += f" · score {float(qd['score']):.0f}"
    out.append(_card("A1", "Image quality", q_status, q_note, _STATUS_COLOR.get(q_status, "#111827")))

    if d:
        dd = d.get("data", {})
        cls = dd.get("predicted_class", "—")
        out.append(_card("A2", "Diagnosis (image)", f"{cls} · {float(dd.get('confidence', 0)):.0%}",
                         CLASS_NAMES.get(cls, ""), "#dc2626" if cls in HIGH_RISK_CLASSES else "#111827"))

    l_lab = ld.get("label", "—")
    susp = ld.get("suspicion")
    feats = ld.get("features", {}) or {}
    l_bits = []
    if susp is not None:
        l_bits.append(f"suspicion {float(susp):.2f}")
    if feats.get("asymmetry") is not None:
        l_bits.append(f"asymmetry {float(feats['asymmetry']):.2f}")
    if feats.get("diameter_frac") is not None:
        l_bits.append(f"diameter {float(feats['diameter_frac']):.0%} of frame")
    out.append(_card("A3", "Lesion analysis", l_lab, " · ".join(l_bits) or l.get("summary", ""),
                     _STATUS_COLOR.get(l_lab, "#111827")))

    risk = cd.get("risk_indicator", "—")
    missing = cd.get("missing_fields") or []
    c_note = ("missing: " + ", ".join(missing)) if missing else "age, sex and site used"
    out.append(_card("A4", "Patient context", f"{risk} risk", c_note, _STATUS_COLOR.get(risk, "#111827")))

    if s:
        sd = s.get("data", {})
        codes = [t["code"] for t in sd.get("triggers", []) if t.get("severity") != "info"]
        out.append(_card("A5", "Safety", "SAFETY FLAG" if sd.get("safety_flag") else "CLEAR",
                         ", ".join(codes).replace("_", " ").lower() or "No conflicts",
                         "#dc2626" if sd.get("safety_flag") else "#16a34a"))
    if k:
        kd = k.get("data", {})
        out.append(_card("A6", "Coordinator", kd.get("decision", "—"),
                         f"Final: {kd.get('final_label', '—')} · {float(kd.get('final_confidence', 0)):.0%}",
                         _DECISION_STYLE.get(kd.get("decision"), ("#111827",))[0]))
    return f'<div style="display:flex;flex-wrap:wrap;gap:8px;margin:12px 0">{"".join(out)}</div>'


def render_case(case: dict[str, Any], image_path: str | Path | None = None,
                gradcam_path: str | Path | None = None) -> str:
    """Return an HTML card summarising one DermaGuard result."""
    k = case.get("coordinator")
    if k:
        kd = k.get("data", {})
        decision = kd.get("decision", "")
        label = kd.get("final_label", "")
        conf = float(kd.get("final_confidence", 0.0))
        probs = kd.get("final_probabilities") or {}
        reasons = k.get("reasons", [])
    else:  # no diagnosis model loaded: only A1, A3 and A4 ran
        decision, label, conf, probs = "", "", 0.0, {}
        reasons = [r for a in ("quality", "lesion", "context") for r in case.get(a, {}).get("reasons", [])]

    color, bg, headline, sub = _DECISION_STYLE.get(decision, ("#374151", "#f3f4f6", "Partial result",
                                                              "Diagnosis model not loaded."))
    risk_tag = ""
    if label:
        risk_tag = ('<span style="background:#fee2e2;color:#b91c1c;border-radius:999px;padding:2px 8px;font-size:12px;margin-left:6px">'
                    'malignant / pre-malignant</span>' if label in HIGH_RISK_CLASSES else
                    '<span style="background:#dcfce7;color:#15803d;border-radius:999px;padding:2px 8px;font-size:12px;margin-left:6px">'
                    'benign type</span>')

    images = _img_tag(image_path, "Uploaded photo") + _img_tag(gradcam_path, "Grad-CAM: where the model looked")
    header = (f'<div style="background:{bg};border-left:5px solid {color};border-radius:10px;padding:12px 14px">'
              f'<div style="font-size:12px;color:#6b7280">{_e(case.get("image_id", ""))}</div>'
              f'<div style="font-size:20px;font-weight:800;color:{color}">{_e(headline)}</div>'
              f'<div style="font-size:13px;color:#374151">{_e(sub)}</div>'
              + (f'<div style="margin-top:6px;font-size:15px;color:#111827"><b>{_e(CLASS_NAMES.get(label, label))}</b> '
                 f'({_e(label)}) · {conf:.0%} confidence{risk_tag}</div>' if label else "")
              + '</div>')

    body = [header]
    if images:
        body.append(f'<div style="display:flex;flex-wrap:wrap;gap:12px;margin-top:12px">{images}</div>')
    body.append(_agent_cards(case))
    if probs:
        body.append('<div style="margin-top:6px"><div style="font-weight:700;font-size:13px;margin-bottom:4px">'
                    'Fused class probabilities</div>' + _prob_bars(probs) + '</div>')
    if reasons:
        items = "".join(f'<li style="margin:2px 0">{_e(r)}</li>' for r in reasons)
        body.append('<details open style="margin-top:10px"><summary style="font-weight:700;font-size:13px;cursor:pointer">'
                    f'Why this decision</summary><ul style="font-size:12px;color:#374151;padding-left:18px;margin:6px 0">{items}</ul></details>')
    body.append('<div style="font-size:11px;color:#9ca3af;margin-top:8px">Research prototype, not a medical diagnosis. '
                'Always consult a qualified dermatologist.</div>')

    return ('<div style="font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;color:#111827;'
            'border:1px solid #e5e7eb;border-radius:14px;padding:14px;margin:12px 0;background:#fafafa">'
            + "".join(body) + '</div>')


def render_cases(items: list[tuple[dict[str, Any], str | Path | None, str | Path | None]]) -> str:
    """Render several ``(case, image_path, gradcam_path)`` tuples one after another."""
    return "".join(render_case(c, i, g) for c, i, g in items)
