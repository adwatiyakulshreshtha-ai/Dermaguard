"""Submit the Level 1 summary to the organisers' API.

The endpoint and payload schema are shared in the event WhatsApp group, so
everything here is configurable:

* ``--url`` / ``DERMAGUARD_API_URL``      endpoint
* ``--token`` / ``DERMAGUARD_API_TOKEN``  sent as ``Authorization: Bearer <token>``
* ``--header KEY=VALUE``                   any extra header (e.g. ``x-api-key=...``)
* ``--field KEY=VALUE``                    extra top-level fields (team_id, member names …)
* ``--flat``                               send a flat dict of headline numbers
                                           instead of the full summary
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import requests

log = logging.getLogger(__name__)


def flat_payload(summary: dict[str, Any]) -> dict[str, Any]:
    c = summary.get("classification", {})
    q = summary["quality"]
    out = {
        "team": summary.get("team"),
        "n_images": summary["n_images"],
        "accuracy": c.get("accuracy"),
        "balanced_accuracy": c.get("balanced_accuracy"),
        "macro_f1": c.get("macro_f1"),
        "weighted_f1": c.get("weighted_f1"),
        "macro_auc": c.get("macro_auc_ovr"),
        "melanoma_recall": c.get("melanoma_recall"),
        "quality_pass": q["status_counts"]["PASS"],
        "quality_warn": q["status_counts"]["WARN"],
        "quality_fail": q["status_counts"]["FAIL"],
        "quality_mean_score": q["mean_score"],
        "quality_top_issues": list(q["failing_checks"]) or list(q["warning_checks"]),
    }
    if c.get("per_class"):
        out["per_class_recall"] = {k: v["recall"] for k, v in c["per_class"].items()}
    return out


def _kv(pairs: list[str] | None) -> dict[str, str]:
    result = {}
    for p in pairs or []:
        if "=" not in p:
            raise ValueError(f"Expected KEY=VALUE, got '{p}'")
        k, v = p.split("=", 1)
        result[k.strip()] = v.strip()
    return result


def submit(
    summary_path: str | Path,
    url: str | None = None,
    token: str | None = None,
    headers: list[str] | None = None,
    fields: list[str] | None = None,
    flat: bool = False,
    dry_run: bool = False,
    timeout: float = 30.0,
) -> dict[str, Any]:
    summary = json.loads(Path(summary_path).read_text())
    payload = flat_payload(summary) if flat else summary
    payload.update(_kv(fields))

    url = url or os.environ.get("DERMAGUARD_API_URL")
    token = token or os.environ.get("DERMAGUARD_API_TOKEN")
    hdrs = {"Content-Type": "application/json", **_kv(headers)}
    if token:
        hdrs["Authorization"] = f"Bearer {token}"

    if dry_run or not url:
        if not url:
            log.warning("No API URL given (--url or DERMAGUARD_API_URL); printing payload only.")
        print(json.dumps(payload, indent=2, default=str))
        return {"dry_run": True, "payload": payload}

    log.info("POST %s", url)
    resp = requests.post(url, json=payload, headers=hdrs, timeout=timeout)
    log.info("Response %s: %s", resp.status_code, resp.text[:500])
    resp.raise_for_status()
    try:
        return resp.json()
    except ValueError:
        return {"status_code": resp.status_code, "text": resp.text}


def submit_csv(
    csv_path: str | Path,
    url: str | None = None,
    token: str | None = None,
    headers: list[str] | None = None,
    fields: list[str] | None = None,
    file_field: str = "file",
    dry_run: bool = False,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Upload the final submission CSV as multipart/form-data."""
    url = url or os.environ.get("DERMAGUARD_API_URL")
    token = token or os.environ.get("DERMAGUARD_API_TOKEN")
    hdrs = _kv(headers)
    if token:
        hdrs["Authorization"] = f"Bearer {token}"
    data = _kv(fields)
    path = Path(csv_path)
    n = sum(1 for _ in open(path)) - 1
    if dry_run or not url:
        print(f"[dry-run] would POST {path} ({n} rows) to {url or '<no url>'} as field '{file_field}' with fields {data}")
        return {"dry_run": True}
    with open(path, "rb") as fh:
        resp = requests.post(url, files={file_field: (path.name, fh, "text/csv")}, data=data, headers=hdrs, timeout=timeout)
    log.info("Response %s: %s", resp.status_code, resp.text[:500])
    resp.raise_for_status()
    try:
        return resp.json()
    except ValueError:
        return {"status_code": resp.status_code, "text": resp.text}
