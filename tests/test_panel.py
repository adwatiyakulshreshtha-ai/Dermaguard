from dermaguard.panel import render_case


def _case(decision="REFER", label="mel"):
    return {
        "image_id": "demo",
        "quality": {"agent": "quality", "summary": "PASS", "reasons": [], "data": {"status": "PASS", "score": 92.0}},
        "lesion": {"agent": "lesion", "summary": "SUSPICIOUS", "reasons": [],
                   "data": {"label": "SUSPICIOUS", "suspicion": 0.81, "features": {"asymmetry": 0.3, "diameter_frac": 0.4}}},
        "context": {"agent": "context", "summary": "HIGH", "reasons": [], "data": {"risk_indicator": "HIGH", "missing_fields": []}},
        "diagnosis": {"agent": "diagnosis", "summary": "", "reasons": [], "data": {"predicted_class": label, "confidence": 0.7}},
        "safety": {"agent": "safety", "summary": "SAFETY FLAG", "reasons": [],
                   "data": {"safety_flag": True, "triggers": [{"code": "HIGH_RISK_PROBABILITY", "severity": "refer", "justification": "x"}]}},
        "coordinator": {"agent": "coordinator", "summary": decision, "reasons": ["Decision <REFER>"],
                        "data": {"decision": decision, "final_label": label, "final_confidence": 0.7,
                                 "final_probabilities": {"mel": 0.7, "nv": 0.3}}},
    }


def test_render_case_full():
    out = render_case(_case(), image_path=None, gradcam_path="does/not/exist.jpg")
    assert "Refer to a dermatologist" in out and "Melanoma" in out
    assert "&lt;REFER&gt;" in out  # reasons are HTML-escaped


def test_render_case_without_diagnosis():
    c = _case()
    for k in ("diagnosis", "safety", "coordinator"):
        c.pop(k)
    assert "Partial result" in render_case(c)
