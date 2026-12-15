"""Metrics, the Level 2 report, submission CSV and the A1–A6 demo page."""

from __future__ import annotations

import base64
import html
import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from . import __version__
from .agents.base import AgentReport
from .agents.coordinator import cards
from .constants import CLASS_TO_IDX, CLASSES, HIGH_RISK_CLASSES

log = logging.getLogger(__name__)

def classification_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict[str, Any]:
    y_pred = probs.argmax(1)
    labels = list(range(len(CLASSES)))
    m: dict[str, Any] = {
        "n": int(len(y_true)),
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", labels=labels, zero_division=0),
        "cohen_kappa": cohen_kappa_score(y_true, y_pred),
    }
    try:
        present = np.unique(y_true)
        if len(present) == len(CLASSES):
            m["macro_auc_ovr"] = roc_auc_score(y_true, probs, multi_class="ovr", average="macro")
    except ValueError:
        pass
    rep = classification_report(
        y_true, y_pred, labels=labels, target_names=list(CLASSES), output_dict=True, zero_division=0
    )
    m["per_class"] = {
        c: {k: round(float(rep[c][k]), 4) for k in ("precision", "recall", "f1-score", "support")}
        for c in CLASSES
    }
    m["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    # Binary view clinicians care about: is a malignant lesion flagged as malignant?
    hr_idx = [CLASSES.index(c) for c in HIGH_RISK_CLASSES]
    true_hr = np.isin(y_true, hr_idx)
    pred_hr = np.isin(y_pred, hr_idx)
    m["malignant_sensitivity"] = float(pred_hr[true_hr].mean()) if true_hr.any() else None
    m["malignant_specificity"] = float((~pred_hr[~true_hr]).mean()) if (~true_hr).any() else None
    mel = CLASSES.index("mel")
    m["melanoma_recall"] = float((y_pred[y_true == mel] == mel).mean()) if (y_true == mel).any() else None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}


def quality_summary(reports: list[AgentReport]) -> dict[str, Any]:
    statuses = Counter(r.data["status"] for r in reports)
    check_fails: Counter = Counter()
    check_warns: Counter = Counter()
    for r in reports:
        for check, st in r.data["checks"].items():
            if st == "FAIL":
                check_fails[check] += 1
            elif st == "WARN":
                check_warns[check] += 1
    metrics = pd.DataFrame([r.data["metrics"] for r in reports])
    scores = np.array([r.data["score"] for r in reports])
    n = len(reports)
    return {
        "n": n,
        "status_counts": {s: statuses.get(s, 0) for s in ("PASS", "WARN", "FAIL")},
        "status_rates": {s: round(statuses.get(s, 0) / n, 4) for s in ("PASS", "WARN", "FAIL")},
        "mean_score": round(float(scores.mean()), 2),
        "failing_checks": dict(check_fails.most_common()),
        "warning_checks": dict(check_warns.most_common()),
        "metric_percentiles": {
            col: {f"p{q}": round(float(np.percentile(metrics[col], q)), 4) for q in (5, 50, 95)}
            for col in metrics.columns
        },
    }


def _plot_confusion(cm: list[list[int]], path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover
        return
    cm_arr = np.array(cm, dtype=float)
    norm = cm_arr / np.maximum(cm_arr.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Diagnosis Agent — row-normalised confusion matrix")
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{int(cm_arr[i, j])}", ha="center", va="center",
                    color="white" if norm[i, j] > 0.5 else "black", fontsize=8)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)



# ------------------------------------------------------------ case tables
def cases_table(cases: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for c in cases:
        q, d, l, x, s, k = (c[a]["data"] for a in ("quality", "diagnosis", "lesion", "context", "safety", "coordinator"))
        rows.append({
            "image_id": c["image_id"],
            "true_label": c["true_label"],
            "prediction": k["final_label"],
            "decision": k["decision"],
            "final_confidence": k["final_confidence"],
            "rule": k["rule"],
            "a1_quality": q["status"], "a1_score": q["score"],
            "a1_reasons": " | ".join(c["quality"]["reasons"]),
            "a2_cnn_label": d["predicted_class"], "a2_cnn_conf": d["confidence"],
            "a2_members": "/".join(d.get("member_predictions") or []),
            "a3_lesion": l["label"], "a3_suspicion": l["suspicion"],
            "a3_flags": ",".join(l["reliability_flags"]),
            "a4_risk": x["risk_indicator"], "a4_missing": ",".join(x["missing_fields"]),
            "a5_flag": s["safety_flag"],
            "a5_triggers": ",".join(t["code"] for t in s["triggers"] if t["severity"] != "info"),
            "high_risk_probability": s["high_risk_probability"],
            **{f"p_{cl}": v for cl, v in k["final_probabilities"].items()},
            "rationale": " | ".join(c["coordinator"]["reasons"]),
        })
    return pd.DataFrame(rows)


def class_wise_errors(y_true: list[str], y_pred: list[str]) -> list[dict[str, Any]]:
    out = []
    for cl in CLASSES:
        idx = [i for i, t in enumerate(y_true) if t == cl]
        if not idx:
            continue
        wrong = Counter(y_pred[i] for i in idx if y_pred[i] != cl)
        out.append({"class": cl, "support": len(idx), "correct": len(idx) - sum(wrong.values()),
                    "errors": sum(wrong.values()), "error_rate": round(sum(wrong.values()) / len(idx), 4),
                    "confused_with": dict(wrong.most_common(3))})
    return out


def decision_summary(df: pd.DataFrame) -> dict[str, Any]:
    dec = df["decision"]
    out: dict[str, Any] = {
        "AUTO_TRIAGE": int((dec == "AUTO_TRIAGE").sum()),
        "REFER": int((dec == "REFER").sum()),
        "RE_IMAGE": int((dec == "RE_IMAGE").sum()),
        "by_rule": df["rule"].value_counts().to_dict(),
        "safety_triggers": dict(Counter(t for ts in df["a5_triggers"] if ts for t in ts.split(","))),
        "a2_vs_a6_disagreements": int((df["a2_cnn_label"] != df["prediction"]).sum()),
        "a3_suspicious": int((df["a3_lesion"] == "SUSPICIOUS").sum()),
        "a4_risk": df["a4_risk"].value_counts().to_dict(),
    }
    if df["true_label"].notna().all():
        auto = dec == "AUTO_TRIAGE"
        ok = df["prediction"] == df["true_label"]
        out["correct_auto_triage"] = int((auto & ok).sum())
        out["incorrect_auto_triage"] = int((auto & ~ok).sum())
        out["auto_triage_precision"] = round(float((auto & ok).sum() / max(auto.sum(), 1)), 4)
        hr = df["true_label"].isin(HIGH_RISK_CLASSES)
        out["malignant_auto_triaged"] = int((auto & hr).sum())
        out["malignant_referred_or_reimaged"] = round(float((~auto[hr]).mean()), 4) if hr.any() else None
        out["accuracy_by_decision"] = {d: round(float(ok[dec == d].mean()), 4) for d in ("AUTO_TRIAGE", "REFER", "RE_IMAGE") if (dec == d).any()}
    return out


# ----------------------------------------------------------------- report
def build_report(cases: list[dict[str, Any]], fused: np.ndarray, cnn: np.ndarray, out_dir: str | Path,
                 title: str, team: str | None = None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df = cases_table(cases)
    df.to_csv(out / "cases.csv", index=False)
    df[["image_id", "prediction", "decision"]].to_csv(out / "submission.csv", index=False)
    with open(out / "cases.jsonl", "w") as fh:
        for c in cases:
            fh.write(json.dumps({k: v for k, v in c.items() if k != "path"}, default=str) + "\n")

    q_reports = [AgentReport(**{k: c["quality"][k] for k in ("agent", "summary", "reasons", "data")}) for c in cases]
    summary: dict[str, Any] = {
        "title": title, "team": team, "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "system_version": __version__, "n_images": len(cases),
        "quality": quality_summary(q_reports), "decisions": decision_summary(df), **(extra or {}),
    }
    labelled = df["true_label"].notna().all()
    if labelled:
        y = np.array([CLASS_TO_IDX[t] for t in df["true_label"]])
        summary["classification"] = classification_metrics(y, fused)
        summary["cnn_only"] = {k: v for k, v in classification_metrics(y, cnn).items()
                               if k in ("accuracy", "balanced_accuracy", "macro_f1")}
        summary["class_wise_errors"] = class_wise_errors(list(df["true_label"]), list(df["prediction"]))
        _plot_confusion(summary["classification"]["confusion_matrix"], out / "confusion_matrix.png")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out / "report.md").write_text(render_markdown(summary))
    write_demo_html(cases, out / "demo.html", title)
    log.info("Report written to %s", out)
    return summary


def render_markdown(s: dict[str, Any]) -> str:
    L = [f"# {s['title']}", "", f"Generated {s['generated_at']} · {s['n_images']} images · team: {s.get('team') or '—'}", ""]
    d = s["decisions"]
    if "classification" in s:
        c = s["classification"]
        L += ["## Headline metrics (final A6 labels)", "", "| Metric | Value |", "|---|---|"]
        for k in ("accuracy", "macro_f1", "balanced_accuracy", "weighted_f1", "macro_auc_ovr", "cohen_kappa", "melanoma_recall"):
            if c.get(k) is not None:
                L.append(f"| {k.replace('_', ' ')} | {c[k]:.4f} |")
        L += [f"| correct AUTO_TRIAGE | {d['correct_auto_triage']} |", f"| incorrect AUTO_TRIAGE | {d['incorrect_auto_triage']} |",
              f"| REFER | {d['REFER']} |", f"| RE_IMAGE | {d['RE_IMAGE']} |", ""]
        co = s.get("cnn_only")
        if co:
            L += [f"Image model alone (A2): accuracy {co['accuracy']:.4f}, macro-F1 {co['macro_f1']:.4f} → "
                  f"after fusion (A6): accuracy {c['accuracy']:.4f}, macro-F1 {c['macro_f1']:.4f}.", ""]
        L += ["## Confusion matrix (rows = true, columns = predicted)", "",
              "| | " + " | ".join(CLASSES) + " |", "|---" * (len(CLASSES) + 1) + "|"]
        for cl, row in zip(CLASSES, c["confusion_matrix"]):
            L.append(f"| **{cl}** | " + " | ".join(str(v) for v in row) + " |")
        L += ["", "## Class-wise errors", "", "| Class | Support | Correct | Errors | Error rate | Most confused with |", "|---|---|---|---|---|---|"]
        for e in s["class_wise_errors"]:
            conf = ", ".join(f"{k} ({v})" for k, v in e["confused_with"].items()) or "—"
            L.append(f"| {e['class']} | {e['support']} | {e['correct']} | {e['errors']} | {e['error_rate']:.1%} | {conf} |")
        L += ["", "| Class | Precision | Recall | F1 |", "|---|---|---|---|"]
        for cl, v in c["per_class"].items():
            L.append(f"| {cl} | {v['precision']:.3f} | {v['recall']:.3f} | {v['f1-score']:.3f} |")
    L += ["", "## Triage decisions", "",
          f"AUTO_TRIAGE {d['AUTO_TRIAGE']} · REFER {d['REFER']} · RE_IMAGE {d['RE_IMAGE']}", ""]
    if "malignant_auto_triaged" in d:
        L.append(f"Malignant/pre-malignant lesions auto-triaged: {d['malignant_auto_triaged']} "
                 f"(referred or re-imaged: {d['malignant_referred_or_reimaged']:.1%}). "
                 f"Accuracy by decision: {d['accuracy_by_decision']}.")
    L += ["", "## How the agents shaped the decisions", "",
          "Decision rules fired: " + ", ".join(f"{k}: {v}" for k, v in d["by_rule"].items()),
          "", "Safety triggers (A5): " + (", ".join(f"{k}: {v}" for k, v in d["safety_triggers"].items()) or "none"),
          "", f"A2 vs A6 label changes after fusion: {d['a2_vs_a6_disagreements']} · "
              f"A3 suspicious lesions: {d['a3_suspicious']} · A4 context risk: {d['a4_risk']}"]
    q = s["quality"]
    L += ["", "## Image quality (A1)", "", f"PASS {q['status_counts']['PASS']} · WARN {q['status_counts']['WARN']} · "
          f"FAIL {q['status_counts']['FAIL']}; failing checks: {q['failing_checks']}"]
    if "fusion_cv" in s:
        L += ["", "## Fusion model (A6) cross-validation", "", f"{s['fusion_cv']}"]
    return "\n".join(L) + "\n"


# ------------------------------------------------------------- demo page
_COLORS = {"PASS": "#1d7a46", "WARN": "#a26a00", "FAIL": "#a12a2a", "AUTO_TRIAGE": "#1d7a46", "REFER": "#a12a2a",
           "RE_IMAGE": "#a26a00", "SAFETY FLAG": "#a12a2a", "CLEAR": "#1d7a46", "SUSPICIOUS": "#a12a2a",
           "NOT SUSPICIOUS": "#1d7a46", "UNDETERMINED": "#555"}


def _thumb(path: str, size: int = 150) -> str:
    try:
        import cv2

        img = cv2.imread(path)
        h, w = img.shape[:2]
        img = cv2.resize(img, (size, int(h * size / w)))
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return "data:image/jpeg;base64," + base64.b64encode(buf).decode()
    except Exception:  # pragma: no cover
        return ""


def write_demo_html(cases: list[dict[str, Any]], path: str | Path, title: str, per_decision: int = 6) -> None:
    pick: list[dict[str, Any]] = []
    for dec in ("AUTO_TRIAGE", "REFER", "RE_IMAGE"):
        pick += [c for c in cases if c["coordinator"]["data"]["decision"] == dec][:per_decision]
    rows = []
    for c in pick:
        tl = c["true_label"]
        head = f"<b>{html.escape(c['image_id'])}</b>" + (f" · true: {tl}" if tl else "")
        cs = "".join(
            f"<div class='card'><div class='id'>{k['id']}</div>"
            f"<div class='t' style='color:{_COLORS.get(k['title'], '#e8e8e8')}'>{html.escape(k['title'])}</div>"
            f"<div class='n'>{html.escape(k['note'])}</div></div>" for k in cards(c))
        reasons = "".join(f"<li>{html.escape(r)}</li>" for r in c["coordinator"]["reasons"])
        rows.append(f"<section><div class='img'><img src='{_thumb(c['path'])}'><div>{head}</div></div>"
                    f"<div class='right'><div class='cards'>{cs}</div><ul>{reasons}</ul></div></section>")
    page = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>{html.escape(title)}</title><style>
body{{font-family:system-ui,sans-serif;background:#f4f4f2;color:#222;margin:24px}}
section{{display:flex;gap:16px;background:#fff;border-radius:10px;padding:14px;margin-bottom:14px;box-shadow:0 1px 3px #0001}}
.img img{{border-radius:6px;display:block;margin-bottom:6px}} .img{{width:160px;font-size:12px}}
.right{{flex:1}} .cards{{display:flex;gap:8px}}
.card{{flex:1;background:#2b2b2b;color:#e8e8e8;border-radius:8px;padding:10px;min-height:86px}}
.id{{font-size:11px;opacity:.7}} .t{{font-weight:700;font-size:15px;margin:8px 0 6px;filter:brightness(1.6)}} .n{{font-size:12px;opacity:.85}}
ul{{font-size:12px;color:#444;margin:10px 0 0 18px}}</style></head><body>
<h2>{html.escape(title)}</h2><p>A1 Image Quality · A2 Diagnosis · A3 Lesion Analysis + A4 Context · A5 Safety · A6 Coordinator</p>
{''.join(rows)}</body></html>"""
    Path(path).write_text(page, encoding="utf-8")
