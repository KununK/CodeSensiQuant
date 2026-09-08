"""Self-contained additive-quantization training backend."""

from .aq import QuantizedLinear, QuantizedWeight
from .engine import AQEngine

__all__ = ["AQEngine", "QuantizedLinear", "QuantizedWeight"]
