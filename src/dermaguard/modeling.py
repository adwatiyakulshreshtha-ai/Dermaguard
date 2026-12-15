"""Model construction, transforms, checkpoint IO and calibration."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import timm
import torch
from torch import nn
from torchvision import transforms as T

from .config import ModelConfig
from .constants import CLASSES

log = logging.getLogger(__name__)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def get_device(prefer: str | None = None) -> torch.device:
    if prefer:
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(cfg: ModelConfig, pretrained: bool | None = None) -> nn.Module:
    return timm.create_model(
        cfg.backbone,
        pretrained=cfg.pretrained if pretrained is None else pretrained,
        num_classes=len(CLASSES),
        drop_rate=cfg.dropout,
    )


def _norm_stats(model: nn.Module) -> tuple[tuple[float, ...], tuple[float, ...]]:
    dc = getattr(model, "pretrained_cfg", None) or {}
    return tuple(dc.get("mean", IMAGENET_MEAN)), tuple(dc.get("std", IMAGENET_STD))


def train_transform(size: int, mean, std) -> T.Compose:
    # Dermoscopy has no canonical orientation, so flips and full rotations are safe.
    return T.Compose(
        [
            T.RandomResizedCrop(size, scale=(0.6, 1.0), ratio=(0.8, 1.25)),
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(),
            T.RandomApply([T.RandomRotation(180)], p=0.5),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03),
            T.ToTensor(),
            T.Normalize(mean, std),
        ]
    )


def eval_transform(size: int, mean, std) -> T.Compose:
    return T.Compose([T.Resize((size, size)), T.ToTensor(), T.Normalize(mean, std)])


def save_checkpoint(path: str | Path, model: nn.Module, cfg: ModelConfig, extra: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mean, std = _norm_stats(model)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "model_cfg": cfg.__dict__,
            "classes": list(CLASSES),
            "mean": mean,
            "std": std,
            **extra,
        },
        path,
    )
    log.info("Saved checkpoint to %s", path)


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ModelConfig(**ckpt["model_cfg"])
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()
    if list(ckpt.get("classes", CLASSES)) != list(CLASSES):
        raise ValueError("Checkpoint class order does not match this code version")
    return model, ckpt


def fit_temperature(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Temperature scaling (Guo et al., 2017) so confidences are trustworthy for triage."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)
    nll = nn.CrossEntropyLoss()

    def closure():
        opt.zero_grad()
        loss = nll(logits / log_t.exp(), labels)
        loss.backward()
        return loss

    opt.step(closure)
    t = float(log_t.detach().exp().clamp(0.05, 10.0))
    return t
