"""Traffic sign recognition models and utilities for the course project."""

from .models import (
    MODEL_ALIASES,
    MODEL_DESCRIPTIONS,
    MODEL_REGISTRY,
    TSRBaseCNN,
    TSRCBAMNet,
    TSRMultiScaleNet,
    TSRSENet,
    build_model,
    canonical_model_name,
)

__all__ = [
    "MODEL_ALIASES",
    "MODEL_DESCRIPTIONS",
    "MODEL_REGISTRY",
    "TSRBaseCNN",
    "TSRCBAMNet",
    "TSRMultiScaleNet",
    "TSRSENet",
    "build_model",
    "canonical_model_name",
]
