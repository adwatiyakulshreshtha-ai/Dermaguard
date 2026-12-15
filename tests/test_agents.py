import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest

from dermaguard.agents.base import AgentReport
from dermaguard.agents.quality import ImageQualityAgent, remove_hair
from dermaguard.config import load_config
from dermaguard.constants import CLASSES

_spec = importlib.util.spec_from_file_location(
    "synth", Path(__file__).resolve().parents[1] / "scripts" / "make_synthetic_data.py"
)
synth = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(synth)


@pytest.fixture
def rng():
    return np.random.default_rng(1)


@pytest.fixture
def good(rng):
    return synth.lesion(rng, "nv")


def test_good_image_passes(good):
    r = ImageQualityAgent().assess(good)
    assert r.data["status"] == "PASS", r.reasons
    assert r.data["score"] >= 90


@pytest.mark.parametrize("kind,check", [("blur", "blur"), ("dark", "illumination"),
                                        ("glare", "glare"), ("hair", "obstruction")])
def test_degradations_detected(good, rng, kind, check):
    r = ImageQualityAgent().assess(synth.degrade(good, kind, rng))
    assert r.data["checks"][check] != "PASS", (kind, r.data)
    assert r.data["status"] != "PASS"
    assert any(r.reasons)


def test_hair_removal_reduces_obstruction(good, rng):
    hairy = synth.degrade(good, "hair", rng)
    agent = ImageQualityAgent()
    before = agent.assess(hairy).data["metrics"]["hair"]
    after = agent.assess(remove_hair(hairy)).data["metrics"]["hair"]
    assert after < before * 0.5


def _rep(agent, **data):
    return AgentReport(agent, "", ["reason"], data)


def _probs(d):
    p = np.array([d.get(c, 0.0) for c in CLASSES], dtype=float)
    return p / p.sum()


def _run(q="PASS", probs=None, members=None, susp=0.2, risk="MODERATE", reliable=True):
    from dermaguard.agents.coordinator import CoordinatorAgent
    from dermaguard.agents.diagnosis import build_report
    from dermaguard.agents.safety import SafetyAgent

    p = _probs(probs)
    d = build_report(p, None, [])
    if members:
        d.data["member_predictions"] = members
    quality = _rep("q", status=q, score=90.0)
    lesion = _rep("l", label="SUSPICIOUS" if susp >= 0.5 else "NOT SUSPICIOUS", suspicion=susp,
                  reliable=reliable, reliability_flags=[])
    context = _rep("c", risk_indicator=risk, missing_fields=[], posterior={c: 1 / 7 for c in CLASSES})
    s = SafetyAgent().review(quality, d, lesion, context, p)
    return CoordinatorAgent().decide(quality, d, lesion, context, s, p, False).data["decision"]


@pytest.mark.parametrize("kw,expected", [
    (dict(q="FAIL", probs={"nv": 0.99, "mel": 0.01}), "RE_IMAGE"),
    (dict(q="FAIL", probs={"mel": 0.8, "nv": 0.2}), "REFER"),
    (dict(probs={"nv": 0.6, "mel": 0.4}), "REFER"),
    (dict(q="WARN", probs={"nv": 0.5, "bkl": 0.4, "df": 0.1}), "RE_IMAGE"),
    (dict(probs={"nv": 0.5, "bkl": 0.4, "df": 0.1}), "REFER"),
    (dict(probs={"nv": 0.95, "bkl": 0.04, "mel": 0.01}), "AUTO_TRIAGE"),
    (dict(probs={"nv": 0.95, "bkl": 0.04, "mel": 0.01}, susp=0.9), "REFER"),
    (dict(probs={"nv": 0.80, "mel": 0.18, "bkl": 0.02}, risk="HIGH"), "REFER"),
    (dict(probs={"nv": 0.95, "bkl": 0.05}, members=["nv", "bkl"]), "REFER"),
])
def test_decision_policy(kw, expected):
    assert _run(**kw) == expected


def test_lesion_agent_measures_abc(good, rng):
    from dermaguard.agents.lesion import LesionAnalysisAgent

    r = LesionAnalysisAgent().assess(good)
    assert r.data["label"] in ("SUSPICIOUS", "NOT SUSPICIOUS")
    f = r.data["features"]
    assert 0 <= f["asymmetry"] < 0.5 and f["compactness"] >= 1.0 and 0 < f["solidity"] <= 1.0


def test_context_model_handles_missing():
    from dermaguard.agents.context import ContextModel, ReasoningContextAgent

    metas = [{"age": 70, "sex": "male", "localization": "back"}] * 10 + [{"age": 20, "sex": "female", "localization": "face"}] * 10
    labels = [CLASSES.index("mel")] * 10 + [CLASSES.index("nv")] * 10
    agent = ReasoningContextAgent(model=ContextModel.fit(metas, labels))
    old = agent.assess({"age": 72, "sex": "male", "localization": "back"}).data
    young = agent.assess({"age": 22, "sex": None, "localization": "unknown"}).data
    assert old["risk_indicator"] == "HIGH"
    assert young["risk_indicator"] == "LOW" and set(young["missing_fields"]) == {"sex", "localization"}
    assert agent.assess({}).data["risk_indicator"] == "UNKNOWN"


def test_fusion_improves_on_informative_context():
    from dermaguard.fusion import fit_fusion

    r = np.random.default_rng(0)
    y = r.integers(0, 7, 400)
    cnn = np.full((400, 7), 0.1); cnn[np.arange(400), (y + (r.random(400) < 0.4)) % 7] += 0.5
    cnn /= cnn.sum(1, keepdims=True)
    ctx = np.full((400, 7), 0.05); ctx[np.arange(400), y] += 0.6
    ctx /= ctx.sum(1, keepdims=True)
    les = r.normal(size=(400, 7))
    fm, oof = fit_fusion(cnn, ctx, les, np.full(400, 0.5), np.full(400, 90.0), y)
    assert fm.use and (oof.argmax(1) == y).mean() > (cnn.argmax(1) == y).mean()


def test_config_layering(tmp_path):
    f = tmp_path / "a.yaml"
    f.write_text("model:\n  image_size: 128\nsafety:\n  high_risk_prob: 0.2\n")
    cfg = load_config([str(f)])
    assert cfg.model.image_size == 128 and cfg.safety.high_risk_prob == 0.2
    bad = tmp_path / "b.yaml"
    bad.write_text("model:\n  nope: 1\n")
    with pytest.raises(KeyError):
        load_config(str(bad))
