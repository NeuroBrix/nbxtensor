"""nbxtensor - an inference-first tensor library, torch-free.

The tensor library of NeuroBrix, built to stand on its own: dtypes, shapes,
strides and views, memory that is planned rather than discovered, device
backends (CUDA, Apple Metal, CPU) and Triton kernels that declare their own
cost. NeuroBrix's Triton engine is its first client; it imports this package
and never re-implements what lives here.

What is in the library today, area by area, is the README's status table;
the versions are numbered as `nbxtensor/docs/design/DESIGN.md` section 7 says (the
first publication is 0.0.1, each fix after it increments, the Rust rewrite is
2.0.0).
"""

#: the one version number; `pyproject.toml` states the same (tests/test_version.py)
__version__ = "0.2.0"

from nbxtensor.device import Device  # noqa: E402  (plain data: importing it opens no device runtime)
from nbxtensor.functional import __all__ as _functional  # noqa: E402  (names only: nothing is opened at import)

#: name -> the module defining it; resolved at first use (`__getattr__`), so `import nbxtensor` opens no runtime
_LAZY = {
    **{name: "nbxtensor.functional" for name in _functional},
    "finfo": "nbxtensor.dtype.itemsize",
    "Tensor": "nbxtensor.tensor",
    "DType": "nbxtensor.dtype.nbx_dtype",
    "Stream": "nbxtensor.memory.streams",
    "Event": "nbxtensor.memory.streams",
    "is_rng_graph_capturable": "nbxtensor.random.device_rng",
    "manual_seed": "nbxtensor.random.device_rng",
    "QuantizedWeight": "nbxtensor.weight_quant",
    "parse_weight_quant_mode": "nbxtensor.weight_quant",
    "quantize_weight_2d": "nbxtensor.weight_quant",
    "dequantize_weight_2d": "nbxtensor.weight_quant",
    "quantized_linear": "nbxtensor.weight_quant",
    "quantized_matmul": "nbxtensor.weight_quant",
    "quantized_addmm": "nbxtensor.weight_quant",
    "save_quantized_weight": "nbxtensor.weight_quant",
    "load_quantized_weight": "nbxtensor.weight_quant",
    "fused_residual_rms_norm": "nbxtensor.fused_ops",
    "fused_swiglu": "nbxtensor.fused_ops",
    "fused_geglu": "nbxtensor.fused_ops",
    "fused_adaln_modulate": "nbxtensor.fused_ops",
}

_NAMESPACES = ("audio", "device", "errors", "host_ops", "inspect", "inspection", "interop", "io", "kernel_names", "linalg",
               "memory", "nn", "profile", "random", "shape", "tuning", "vision")

__all__: list = ["Device", *_LAZY, *_NAMESPACES]


def __getattr__(name):
    """A functional name (`nbxtensor.zeros`), core type, or public namespace, imported at first use."""
    import importlib
    if name == "tensor":                    # the submodule, callable as the functional `tensor` (tensor.py's end)
        value = importlib.import_module("nbxtensor.tensor")
    elif name == "Tensor":
        mod = importlib.import_module("nbxtensor.tensor")
        value = getattr(mod, "Tensor", None) or getattr(mod, "NBXTensor")
    elif name == "DType":
        mod = importlib.import_module("nbxtensor.dtype.nbx_dtype")
        value = getattr(mod, "DType", None) or getattr(mod, "NBXDtype")
    elif name == "Stream":
        mod = importlib.import_module("nbxtensor.memory.streams")
        value = getattr(mod, "Stream", None) or getattr(mod, "NBXStream")
    elif name == "Event":
        mod = importlib.import_module("nbxtensor.memory.streams")
        value = getattr(mod, "Event", None) or getattr(mod, "NBXEvent")
    elif name in _LAZY:
        value = getattr(importlib.import_module(_LAZY[name]), name)
    elif name in _NAMESPACES:
        value = importlib.import_module(f"nbxtensor.{name}")
    else:
        raise AttributeError(f"module 'nbxtensor' has no attribute {name!r}")
    globals()[name] = value
    return value
