"""Domain constants for HAM10000 and the triage decision space."""

from __future__ import annotations

from enum import Enum

# HAM10000 diagnostic codes, in a fixed order used for model outputs.
CLASSES: tuple[str, ...] = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
CLASS_TO_IDX: dict[str, int] = {c: i for i, c in enumerate(CLASSES)}

CLASS_NAMES: dict[str, str] = {
    "akiec": "Actinic keratosis / intraepithelial carcinoma",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesion",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevus",
    "vasc": "Vascular lesion",
}

# Malignant or pre-malignant classes that should always reach a clinician.
HIGH_RISK_CLASSES: frozenset[str] = frozenset({"mel", "bcc", "akiec"})


class Decision(str, Enum):
    """Final triage decision produced by the system."""

    AUTO_TRIAGE = "AUTO_TRIAGE"
    REFER = "REFER"
    RE_IMAGE = "RE_IMAGE"


class QualityStatus(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
