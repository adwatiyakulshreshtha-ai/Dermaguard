"""Training loop for the Diagnosis Agent."""

from __future__ import annotations

import json
import logging
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from .agents.quality import remove_hair
from .config import Config
from .constants import CLASSES
from .data import LesionDataset, Sample, class_counts
from .modeling import (
    _norm_stats,
    build_model,
    eval_transform,
    fit_temperature,
    get_device,
    save_checkpoint,
    train_transform,
)

log = logging.getLogger(__name__)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def holdout_split(
    samples: list[Sample], csv_path: str | None, frac: float, seed: int
) -> tuple[list[Sample], list[Sample]]:
    """Stratified split; grouped by ``lesion_id`` when available to avoid leakage
    (HAM10000 has several images of the same lesion)."""
    labels = np.array([s.label for s in samples])
    n_splits = max(2, round(1 / frac))
    groups = None
    if csv_path:
        df = pd.read_csv(csv_path)
        if "lesion_id" in df.columns and "image_id" in df.columns:
            lut = dict(zip(df["image_id"].astype(str), df["lesion_id"].astype(str)))
            groups = np.array([lut.get(s.image_id, s.image_id) for s in samples])
    if groups is not None:
        splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tr, va = next(splitter.split(np.zeros(len(labels)), labels, groups))
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        tr, va = next(splitter.split(np.zeros(len(labels)), labels))
    return [samples[i] for i in tr], [samples[i] for i in va]


def _class_weights(counts: np.ndarray) -> torch.Tensor:
    # Inverse square-root frequency: boosts rare classes without exploding gradients.
    w = 1.0 / np.sqrt(np.maximum(counts, 1))
    return torch.tensor(w / w.mean(), dtype=torch.float32)


@torch.no_grad()
def _collect_logits(model, loader, device) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    all_logits, all_labels = [], []
    for x, y, _ in loader:
        x = x.to(device, non_blocking=True)
        logits = (model(x) + model(torch.flip(x, dims=[3]))) / 2
        all_logits.append(logits.float().cpu())
        all_labels.append(y)
    return torch.cat(all_logits), torch.cat(all_labels)


def train(
    cfg: Config,
    train_samples: list[Sample],
    val_samples: list[Sample],
    output_dir: str | Path,
    device: str | None = None,
) -> Path:
    tc, mc = cfg.train, cfg.model
    seed_everything(tc.seed)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    dev = get_device(device)
    log.info("Training %s on %s | train=%d holdout=%d", mc.backbone, dev, len(train_samples), len(val_samples))

    model = build_model(mc).to(dev)
    mean, std = _norm_stats(model)
    preprocess = remove_hair if tc.hair_removal else None
    train_ds = LesionDataset(train_samples, train_transform(mc.image_size, mean, std), preprocess)
    val_ds = LesionDataset(val_samples, eval_transform(mc.image_size, mean, std), preprocess)

    counts = class_counts(train_samples)
    log.info("Class counts: %s", dict(zip(CLASSES, counts.tolist())))
    sampler, shuffle, loss_weights = None, True, None
    if tc.imbalance_strategy == "weighted_sampler":
        cw = _class_weights(counts).numpy() ** 2
        sampler = WeightedRandomSampler([cw[s.label] for s in train_samples], len(train_samples))
        shuffle = False
    elif tc.imbalance_strategy == "weighted_loss":
        loss_weights = _class_weights(counts).to(dev)

    pin = dev.type == "cuda"
    train_dl = DataLoader(
        train_ds, tc.batch_size, shuffle=shuffle, sampler=sampler,
        num_workers=tc.num_workers, pin_memory=pin, drop_last=True, persistent_workers=tc.num_workers > 0,
    )
    val_dl = DataLoader(val_ds, tc.batch_size * 2, num_workers=tc.num_workers, pin_memory=pin)

    criterion = nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=tc.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=tc.lr, weight_decay=tc.weight_decay)
    total_steps = tc.epochs * len(train_dl)
    warmup = min(len(train_dl), total_steps // 10)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_amp = tc.amp and dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_bacc, best_epoch, bad_epochs = -1.0, -1, 0
    history: list[dict] = []
    ckpt_path = out / "diagnosis_agent.pt"

    for epoch in range(1, tc.epochs + 1):
        model.train()
        t0, running, n = time.time(), 0.0, 0
        for x, y, _ in train_dl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            running += loss.item() * x.size(0)
            n += x.size(0)

        logits, labels = _collect_logits(model, val_dl, dev)
        preds = logits.argmax(1).numpy()
        bacc = balanced_accuracy_score(labels.numpy(), preds)
        acc = float((preds == labels.numpy()).mean())
        val_loss = float(nn.functional.cross_entropy(logits, labels))
        row = {
            "epoch": epoch, "train_loss": running / max(n, 1), "val_loss": val_loss,
            "val_acc": acc, "val_balanced_acc": bacc, "lr": scheduler.get_last_lr()[0],
            "seconds": round(time.time() - t0, 1),
        }
        history.append(row)
        log.info(
            "epoch %02d | train_loss %.4f | val_loss %.4f | acc %.4f | bal_acc %.4f | %.0fs",
            epoch, row["train_loss"], val_loss, acc, bacc, row["seconds"],
        )

        if bacc > best_bacc:
            best_bacc, best_epoch, bad_epochs = bacc, epoch, 0
            temperature = fit_temperature(logits, labels)
            save_checkpoint(
                ckpt_path, model, mc,
                {"temperature": temperature, "epoch": epoch, "holdout_balanced_acc": bacc},
            )
        else:
            bad_epochs += 1
            if bad_epochs >= tc.early_stopping_patience:
                log.info("Early stopping at epoch %d (best %d)", epoch, best_epoch)
                break

    (out / "train_history.json").write_text(
        json.dumps({"best_epoch": best_epoch, "best_balanced_acc": best_bacc, "history": history,
                    "config": cfg.to_dict()}, indent=2)
    )
    log.info("Best holdout balanced accuracy %.4f at epoch %d", best_bacc, best_epoch)
    return ckpt_path
