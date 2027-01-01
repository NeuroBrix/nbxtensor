"""Dtypes: the one table of widths (`dtypes.yml`) and its reader (the submodule `itemsize`), the enum (`DType`), promotion
(`promotion`) and precision by policy (`policy`). Resolved at first use: importing opens no runtime."""
from nbxtensor._lazy import attach

_NAMES = {**{n: "nbxtensor.dtype.nbx_dtype" for n in ("DType", "parse_dtype", "dtype_size")},
          **{n: "nbxtensor.dtype.itemsize" for n in ("finfo", "FInfo", "FloatLimits", "itemsize", "kind",
                                                     "canonical_name", "known_dtypes")},
          **{n: "nbxtensor.dtype.promotion" for n in ("promoted", "binary_result", "scalar_result",
                                                      "float_math_input")},
          **{n: "nbxtensor.dtype.policy" for n in ("Policy", "get_policy", "Compute", "compute", "set_compute",
                                                   "has_native_bf16", "set_compute_dtype", "get_compute_dtype",
                                                   "default_classes")},
          **{n: "nbxtensor.dtype.operands" for n in ("attention_operand_alignment", "attention_weights_precision",
                                                     "contraction_accumulator_dtype",
                                                     "constant_load_dtype", "contraction_accumulator_bytes")},
          **{n: "nbxtensor.dtype.convert" for n in ("saturate_scalar", "bf16_bits_to_f32", "bf16_bits_to_f16")},
          **{n: "nbxtensor.dtype.outputs" for n in ("amp_fp32_output_dtype", "built_output_dtype_name",
                                                    "built_output_is_complex")}}
__all__ = list(_NAMES) + ["policy"]
_attach = attach(__name__, _NAMES, globals())


def __getattr__(name: str):
    """Resolve dtype names and the `policy` submodule lazily."""
    if name == "policy":
        import importlib as _imp
        return _imp.import_module("nbxtensor.dtype.policy")
    return _attach(name)
