"""The six DermaGuard agents.

A1 ImageQualityAgent · A2 DiagnosisAgent · A3 LesionAnalysisAgent ·
A4 ReasoningContextAgent · A5 SafetyAgent · A6 CoordinatorAgent
"""

from .base import Agent, AgentReport
from .context import ContextModel, ReasoningContextAgent
from .coordinator import CoordinatorAgent
from .lesion import LesionAnalysisAgent, LesionModel
from .quality import ImageQualityAgent
from .safety import SafetyAgent

__all__ = ["Agent", "AgentReport", "ImageQualityAgent", "DiagnosisAgent", "LesionAnalysisAgent", "LesionModel",
           "ReasoningContextAgent", "ContextModel", "SafetyAgent", "CoordinatorAgent"]


def __getattr__(name: str):
    # Lazy import so the CPU-only agents work without torch installed.
    if name == "DiagnosisAgent":
        from .diagnosis import DiagnosisAgent

        return DiagnosisAgent
    raise AttributeError(name)
