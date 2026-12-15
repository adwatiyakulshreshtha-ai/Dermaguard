"""Diagnosis Agent (A2).

An ensemble of fine-tuned ImageNet CNNs (e.g. EfficientNet-B3 + ConvNeXt-Tiny)
predicting the seven HAM10000 classes. Each member is temperature-calibrated
and evaluated with up to 8-way dihedral test-time augmentation (flips and 90°
rotations — dermoscopy has no canonical orientation); member probabilities are
averaged. Grad-CAM from the first member shows which region drove the call.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader

from ..constants import CLASS_NAMES, CLASSES, HIGH_RISK_CLASSES
from ..data import LesionDataset, Sample
from ..modeling import eval_transform, get_device, load_checkpoint
from .base import Agent, AgentReport

log = logging.getLogger(__name__)


def tta_views(x: torch.Tensor, n: int = 8) -> list[torch.Tensor]:
    views = [x, torch.flip(x, dims=[3]), torch.flip(x, dims=[2]), torch.flip(x, dims=[2, 3])]
    if n > 4:
        r = torch.rot90(x, 1, dims=[2, 3])
        views += [r, torch.flip(r, dims=[3]), torch.flip(r, dims=[2]), torch.flip(r, dims=[2, 3])]
    return views[:max(1, n)]


def uncertainty(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum() / math.log(len(p)))


class _Member:
    def __init__(self, path: str | Path, device: torch.device):
        self.model, ckpt = load_checkpoint(path, device)
        self.temperature = float(ckpt.get("temperature", 1.0))
        self.image_size = int(ckpt["model_cfg"]["image_size"])
        self.backbone = ckpt["model_cfg"]["backbone"]
        self.transform = eval_transform(self.image_size, ckpt["mean"], ckpt["std"])
        self.name = Path(path).parent.name or Path(path).stem


class DiagnosisAgent(Agent):
    name = "diagnosis_agent"
    role = "Predict the lesion class with calibrated class probabilities."

    def __init__(self, checkpoints: str | Path | list, device: str | None = None, tta: bool = True, tta_views: int = 8):
        self.device = get_device(device)
        paths = [checkpoints] if isinstance(checkpoints, (str, Path)) else list(checkpoints)
        self.members = [_Member(p, self.device) for p in paths]
        self.n_views = tta_views if tta else 1
        for m in self.members:
            log.info("Diagnosis member %s: %s @%dpx (T=%.2f)", m.name, m.backbone, m.image_size, m.temperature)
        # Backwards-compatible attributes.
        self.model, self.temperature = self.members[0].model, self.members[0].temperature
        self.image_size, self.backbone = self.members[0].image_size, "+".join(m.backbone for m in self.members)

    @torch.no_grad()
    def _member_probs(self, m: _Member, batch: torch.Tensor) -> torch.Tensor:
        batch = batch.to(self.device, non_blocking=True)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.device.type == "cuda"):
            logits = torch.stack([m.model(v).float() for v in tta_views(batch, self.n_views)]).mean(0)
        return torch.softmax(logits / m.temperature, dim=1).cpu()

    def predict_array_members(self, rgb: np.ndarray) -> np.ndarray:
        img = Image.fromarray(rgb)
        return np.stack([self._member_probs(m, m.transform(img).unsqueeze(0))[0].numpy() for m in self.members])

    def predict_array(self, rgb: np.ndarray) -> np.ndarray:
        return self.predict_array_members(rgb).mean(0)

    def predict_samples_members(self, samples: list[Sample], batch_size: int = 32, num_workers: int = 2,
                                preprocess=None) -> np.ndarray:
        """Return (n_members, n_samples, n_classes)."""
        out = np.zeros((len(self.members), len(samples), len(CLASSES)), dtype=np.float32)
        for mi, m in enumerate(self.members):
            ds = LesionDataset(samples, transform=m.transform, preprocess=preprocess)
            dl = DataLoader(ds, batch_size=batch_size, num_workers=num_workers, pin_memory=self.device.type == "cuda")
            for x, _, idx in dl:
                out[mi, idx.numpy()] = self._member_probs(m, x).numpy()
            log.info("Member %s done (%d images)", m.name, len(samples))
        return out

    def predict_samples(self, samples, batch_size: int = 32, num_workers: int = 2, preprocess=None) -> np.ndarray:
        return self.predict_samples_members(samples, batch_size, num_workers, preprocess).mean(0)

    def report(self, probs: np.ndarray, member_probs: np.ndarray | None = None) -> AgentReport:
        return build_report(probs, member_probs, [m.name for m in self.members])

    def gradcam(self, rgb: np.ndarray, class_idx: int | None = None) -> np.ndarray:
        import cv2

        m = self.members[0]
        x = m.transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        m.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            feats = m.model.forward_features(x)
            feats.retain_grad()
            logits = m.model.forward_head(feats)
            idx = int(logits.argmax(1)) if class_idx is None else class_idx
            logits[0, idx].backward()
        weights = feats.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * feats).sum(1))[0].detach().cpu().numpy()
        cam = cv2.resize(cam, (rgb.shape[1], rgb.shape[0]))
        return cam / (cam.max() + 1e-8)


def build_report(probs: np.ndarray, member_probs: np.ndarray | None, member_names: list[str]) -> AgentReport:
    probs = np.asarray(probs)
    order = np.argsort(probs)[::-1]
    top = CLASSES[order[0]]
    conf = float(probs[order[0]])
    risk = float(sum(probs[CLASSES.index(c)] for c in HIGH_RISK_CLASSES))
    members = [CLASSES[int(np.argmax(mp))] for mp in member_probs] if member_probs is not None else []
    reasons = [
        f"Most likely {CLASS_NAMES[top]} ({top}) with {conf:.0%} confidence.",
        "Differential: " + ", ".join(f"{CLASSES[i]} {probs[i]:.0%}" for i in order[1:3]) + ".",
        f"Combined probability of malignant/pre-malignant classes: {risk:.0%}.",
    ]
    if len(members) > 1:
        reasons.append("Ensemble members: " + ", ".join(f"{n}→{t}" for n, t in zip(member_names, members)) + ".")
    return AgentReport(
        agent=DiagnosisAgent.name,
        summary=f"Predicted {top} ({conf:.0%})",
        reasons=reasons,
        data={
            "predicted_class": top,
            "confidence": round(conf, 4),
            "probabilities": {c: round(float(p), 4) for c, p in zip(CLASSES, probs)},
            "uncertainty": round(uncertainty(probs), 4),
            "high_risk_probability": round(risk, 4),
            "member_predictions": members,
        },
    )
