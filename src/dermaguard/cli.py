"""Command-line interface: ``dermaguard <command> ...`` (or ``python -m dermaguard``)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import yaml

from .config import load_config
from .data import discover_samples

log = logging.getLogger("dermaguard")


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", datefmt="%H:%M:%S", force=True)
    for noisy in ("httpx", "timm", "huggingface_hub", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


# ---------------------------------------------------------------- commands
def cmd_calibrate(args) -> None:
    import random

    from .agents.quality import calibrate_thresholds, compute_metrics
    from .data import load_rgb
    from .pipeline import _pool_map

    cfg = load_config(args.config)
    samples = discover_samples(args.images, args.csv)
    random.Random(0).shuffle(samples)
    samples = samples[: args.limit]
    log.info("Computing quality metrics on %d images", len(samples))
    metrics = _pool_map(_quality_metrics, [str(s.path) for s in samples], cfg, args.workers)
    q = calibrate_thresholds(metrics, cfg.quality)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(yaml.safe_dump({"quality": asdict(q)}, sort_keys=False))
    print(yaml.safe_dump({"quality": asdict(q)}, sort_keys=False))


def _quality_metrics(path: str):
    from .agents.quality import compute_metrics
    from .data import load_rgb

    return compute_metrics(load_rgb(path))


def cmd_train(args) -> None:
    from .train import holdout_split, train

    cfg = load_config(args.config)
    for key in ("epochs", "batch_size", "lr", "num_workers"):
        if getattr(args, key) is not None:
            setattr(cfg.train, key, getattr(args, key))
    if args.backbone:
        cfg.model.backbone = args.backbone
    if args.image_size:
        cfg.model.image_size = args.image_size
    samples = discover_samples(args.images, args.csv)
    if args.val_images:
        tr, va = samples, discover_samples(args.val_images, args.val_csv)
    else:
        tr, va = holdout_split(samples, args.csv, args.holdout, cfg.train.seed)
    print(f"Checkpoint: {train(cfg, tr, va, args.out, device=args.device)}")


def _diagnosis(args, cfg):
    from .agents.diagnosis import DiagnosisAgent

    return DiagnosisAgent(args.checkpoint, device=args.device, tta=cfg.tta, tta_views=cfg.tta_views)


def _extract_cached(samples, cfg, args, cache: Path):
    from .pipeline import CaseSet, extract

    if cache.exists() and not args.no_cache:
        cs = CaseSet.load(cache)
        if [s.image_id for s in cs.samples] == [s.image_id for s in samples]:
            log.info("Loaded cached agent outputs from %s", cache)
            cs.samples = samples
            return cs
    cs = extract(samples, cfg, _diagnosis(args, cfg), workers=args.workers, batch_size=args.batch_size)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cs.save(cache)
    return cs


def cmd_fit(args) -> None:
    """Fit the Context, Lesion and fusion models; write an honest (out-of-fold) validation report."""
    from .agents.context import ContextModel
    from .agents.lesion import FEATURES, LesionModel
    from .constants import CLASSES, HIGH_RISK_CLASSES
    from .evaluate import build_report
    from .fusion import fit_fusion
    from .pipeline import Artifacts, decide, evidence_arrays, lesion_measurements

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    train = discover_samples(args.train_images, args.train_csv)
    val = discover_samples(args.val_images, args.val_csv)
    art = Artifacts()

    log.info("A4: fitting context model on %d training records", len(train))
    art.context = ContextModel.fit([s.meta for s in train], [s.label for s in train], cfg.context.smoothing)

    rng = np.random.default_rng(0)
    sub = [train[i] for i in rng.permutation(len(train))[: args.lesion_limit]]
    log.info("A3: measuring ABC features on %d training images", len(sub))
    raw = lesion_measurements(sub, cfg, args.workers)
    X = np.array([[m["features"][f] for f in FEATURES] for m in raw], dtype=float)
    y_hr = np.array([CLASSES[s.label] in HIGH_RISK_CLASSES for s in sub], dtype=int)
    art.lesion = LesionModel.fit(X, y_hr)
    log.info("A3 lesion model weights (standardised): %s", art.lesion.explain())

    cs = _extract_cached(val, cfg, args, out / "cache_val.pkl")
    _, _, lesion_X, susp, ctx, qscore = evidence_arrays(cs, art, cfg)
    y = np.array([s.label for s in val])
    groups = [s.group for s in val] if all(s.group for s in val) else None
    art.fusion, oof = fit_fusion(cs.cnn, ctx, lesion_X, susp, qscore, y, groups, cfg.fusion)
    art.save(out)
    (out / "config_used.yaml").write_text(yaml.safe_dump(cfg.to_dict(), sort_keys=False))

    cases, fused = decide(cs, art, cfg, fused_override=oof if art.fusion.use else None)
    s = build_report(cases, fused, cs.cnn, out / "validation_report", "DermaGuard — validation (out-of-fold)",
                     team=args.team, extra={"fusion_cv": art.fusion.cv, "fusion_params": art.fusion.params,
                                            "lesion_weights": art.lesion.explain(), "members": cs.member_names})
    print((out / "validation_report" / "report.md").read_text())
    print(f"\nArtifacts saved to {out}")


def cmd_evaluate(args) -> None:
    from .evaluate import build_report
    from .pipeline import Artifacts, decide

    cfg = load_config(args.config)
    samples = discover_samples(args.images, args.csv)
    cs = _extract_cached(samples, cfg, args, Path(args.out) / "cache.pkl")
    cases, fused = decide(cs, Artifacts.load(args.artifacts), cfg)
    build_report(cases, fused, cs.cnn, args.out, args.title, team=args.team)
    print((Path(args.out) / "report.md").read_text())


def cmd_predict_test(args) -> None:
    """Hidden test set → submission.csv (image_id, prediction, decision) + full traces."""
    import pandas as pd

    from .constants import CLASSES, Decision
    from .evaluate import build_report
    from .pipeline import Artifacts, decide

    cfg = load_config(args.config)
    samples = discover_samples(args.images, args.csv)
    for s in samples:  # never use labels of the hidden set, even if present
        s.label = None
    cs = _extract_cached(samples, cfg, args, Path(args.out) / "cache_test.pkl")
    cases, fused = decide(cs, Artifacts.load(args.artifacts), cfg)
    build_report(cases, fused, cs.cnn, args.out, "DermaGuard — hidden test predictions", team=args.team)
    sub = pd.read_csv(Path(args.out) / "submission.csv")
    problems = []
    if sub["image_id"].duplicated().any():
        problems.append(f"{sub['image_id'].duplicated().sum()} duplicate ids")
    if not sub["prediction"].isin(CLASSES).all():
        problems.append("invalid class codes")
    if not sub["decision"].isin([d.value for d in Decision]).all():
        problems.append("invalid decisions")
    if args.expected_ids:
        exp = pd.read_csv(args.expected_ids)
        col = next(c for c in exp.columns if c.lower() in ("image_id", "image", "id"))
        missing = set(exp[col].astype(str).map(lambda x: Path(x).stem)) - set(sub["image_id"])
        if missing:
            problems.append(f"{len(missing)} expected ids missing, e.g. {sorted(missing)[:3]}")
    print(f"\nsubmission.csv: {len(sub)} rows · predictions {sub['prediction'].value_counts().to_dict()} · "
          f"decisions {sub['decision'].value_counts().to_dict()}")
    print("VALIDATION: " + ("OK ✅" if not problems else "PROBLEMS ❌ " + "; ".join(problems)))
    print(f"File: {Path(args.out) / 'submission.csv'}")


def cmd_predict(args) -> None:
    from .agents.coordinator import cards
    from .pipeline import DermaGuard

    cfg = load_config(args.config)
    guard = DermaGuard(cfg, args.checkpoint, args.artifacts, device=args.device)
    meta = {k: v for k, v in (("age", args.age), ("sex", args.sex), ("localization", args.site)) if v is not None}
    results = []
    for p in args.images:
        case = guard.run(p, meta)
        results.append(case)
        if "coordinator" in case:
            print(f"\n=== {case['image_id']} ===")
            for c in cards(case):
                print(f"  {c['id']:<8} {c['title']:<16} {c['note']}")
            for r in case["coordinator"]["reasons"]:
                print(f"   • {r}")
        if args.gradcam and guard.diagnosis is not None:
            _save_gradcam(guard, Path(p), Path(args.gradcam))
    if args.json:
        Path(args.json).write_text(json.dumps(results, indent=2, ensure_ascii=False, default=str))
        print(f"\nFull agent outputs written to {args.json}")


def _save_gradcam(guard, path: Path, out_dir: Path) -> None:
    import cv2

    from .data import load_rgb

    rgb = load_rgb(path)
    try:
        cam = guard.diagnosis.gradcam(rgb)
    except Exception as e:  # pragma: no cover
        log.warning("Grad-CAM unavailable: %s", e)
        return
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    overlay = (0.6 * rgb + 0.4 * heat).astype(np.uint8)
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f"{path.stem}_gradcam.jpg"), overlay[..., ::-1])


def cmd_submit(args) -> None:
    from .submit import submit, submit_csv

    if args.csv:
        resp = submit_csv(args.csv, url=args.url, token=args.token, headers=args.header, fields=args.field,
                          file_field=args.file_field, dry_run=args.dry_run)
    else:
        resp = submit(args.summary, url=args.url, token=args.token, headers=args.header, fields=args.field,
                      flat=args.flat, dry_run=args.dry_run)
    if not args.dry_run:
        print(json.dumps(resp, indent=2, default=str))


# ------------------------------------------------------------------ parser
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("dermaguard", description="Agentic DermaGuard — six-agent skin lesion triage")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp, images=True):
        sp.add_argument("--config", action="append", default=None, help="YAML config; repeat to layer files")
        if images:
            sp.add_argument("--images", required=True, help="Image directory (searched recursively)")
            sp.add_argument("--csv", default=None, help="Metadata CSV (image_id[, dx, age, sex, localization])")

    def infer(sp):
        sp.add_argument("--checkpoint", action="append", required=True, help="Model checkpoint; repeat for an ensemble")
        sp.add_argument("--device", default=None)
        sp.add_argument("--workers", type=int, default=2)
        sp.add_argument("--batch-size", type=int, default=32)
        sp.add_argument("--no-cache", action="store_true")
        sp.add_argument("--team", default=None)

    sp = sub.add_parser("calibrate-quality", help="Derive quality thresholds from training data")
    common(sp)
    sp.add_argument("--out", default="configs/quality_calibrated.yaml")
    sp.add_argument("--limit", type=int, default=3000)
    sp.add_argument("--workers", type=int, default=2)
    sp.set_defaults(func=cmd_calibrate)

    sp = sub.add_parser("train", help="Train one Diagnosis Agent model")
    common(sp)
    sp.add_argument("--out", default="runs/diagnosis")
    sp.add_argument("--val-images", default=None)
    sp.add_argument("--val-csv", default=None)
    sp.add_argument("--holdout", type=float, default=0.1)
    for a, t in (("--epochs", int), ("--batch-size", int), ("--lr", float), ("--num-workers", int), ("--image-size", int)):
        sp.add_argument(a, type=t)
    sp.add_argument("--backbone")
    sp.add_argument("--device", default=None)
    sp.set_defaults(func=cmd_train)

    sp = sub.add_parser("fit", help="Fit A3/A4/fusion models and write the out-of-fold validation report")
    common(sp, images=False)
    infer(sp)
    sp.add_argument("--train-images", required=True)
    sp.add_argument("--train-csv", required=True)
    sp.add_argument("--val-images", required=True)
    sp.add_argument("--val-csv", required=True)
    sp.add_argument("--lesion-limit", type=int, default=4000)
    sp.add_argument("--out", default="runs/artifacts")
    sp.set_defaults(func=cmd_fit)

    sp = sub.add_parser("evaluate", help="Run all six agents on a labelled set")
    common(sp)
    infer(sp)
    sp.add_argument("--artifacts", default=None)
    sp.add_argument("--out", default="runs/eval")
    sp.add_argument("--title", default="DermaGuard — evaluation")
    sp.set_defaults(func=cmd_evaluate)

    sp = sub.add_parser("predict-test", help="Hidden test set → submission.csv")
    common(sp)
    infer(sp)
    sp.add_argument("--artifacts", required=True)
    sp.add_argument("--out", default="runs/test")
    sp.add_argument("--expected-ids", default=None, help="CSV listing the official test image ids (for checking)")
    sp.set_defaults(func=cmd_predict_test)

    sp = sub.add_parser("predict", help="Run all six agents on individual images")
    common(sp, images=False)
    sp.add_argument("images", nargs="+")
    sp.add_argument("--checkpoint", action="append", default=None)
    sp.add_argument("--artifacts", default=None)
    sp.add_argument("--device", default=None)
    sp.add_argument("--age", type=float)
    sp.add_argument("--sex")
    sp.add_argument("--site", help="lesion localization, e.g. back, face, lower extremity")
    sp.add_argument("--gradcam", default=None)
    sp.add_argument("--json", default=None, help="Write full agent outputs to this JSON file")
    sp.set_defaults(func=cmd_predict)

    sp = sub.add_parser("submit", help="Upload submission.csv (or a summary JSON) to the organisers' API")
    sp.add_argument("--csv", default=None, help="CSV file to upload (final submission)")
    sp.add_argument("--summary", default="runs/level1/summary.json")
    sp.add_argument("--url", default=None)
    sp.add_argument("--token", default=None)
    sp.add_argument("--file-field", default="file")
    sp.add_argument("--header", action="append")
    sp.add_argument("--field", action="append")
    sp.add_argument("--flat", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_submit)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _setup_logging(args.verbose)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
