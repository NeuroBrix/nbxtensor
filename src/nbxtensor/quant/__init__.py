"""Quantized tensors: `QuantizedTensor` (packed integer weights with their scales) and `assemble_quantized` (a weight
table's quantized pieces joined). Resolved at first use."""
from nbxtensor._lazy import attach

_NAMES = {"QuantizedTensor": "nbxtensor.quant.quantized_tensor", "assemble_quantized": "nbxtensor.quant.quantized_tensor",
          "STORAGE_LEAVES": "nbxtensor.quant.quantized_tensor"}
__all__ = list(_NAMES)
__getattr__ = attach(__name__, _NAMES, globals())
