"""Precision by policy (DESIGN rule 12): an explicit, immutable object that says in which dtype each op computes.

Modelled on JAX's jmp (`Policy(param_dtype, compute_dtype, output_dtype)`, `get_policy("params=float32,
compute=float16,output=float32")`), with the op classes of PyTorch's autocast as its default (`policy.yml`): a
policy is plain data - three dtype names, a flag, and the op classes as a mapping of names - handed to the calls that
use it. No hidden state, no context manager, no global switch: a call computes in the dtype the policy it was given
says (rule 11: what a Rust core would take as a struct).

- `param`: the dtype weights are kept in; `compute`: the dtype the "lower" class computes in; `output`: the dtype a
  caller's results are returned in.
- `compute_dtype(op, input_dtypes)`: the dtype op `op` computes in, from its class: `float32` (whatever the compute
  dtype; or the compute dtype for a `float32_half_io` op when `float32_ops_half_io` is set), `lower` (the compute
  dtype), `promote` (the widest floating input), none (its inputs promoted among themselves).
- `fill_value(op, value, dtype)`: a scalar fill of a `scalar_fill` / `creation_fill` op clamped to `dtype`'s finite
  range (a mask sentinel written for bfloat16 does not overflow float16).

An application builds the policy from what it knows (NeuroBrix: its DtypeEngine, from the hardware profile and the
container) and passes it; the library knows no model and no profile.

The process's compute settings (`Compute`): what the kernel wrappers read at call time where no policy is passed to
them - the component's compute dtype, the calibration's fp16-safe verdict, whether the device computes bfloat16
natively, and the hardware profile the application gave. ONE frozen record (rule 11: a struct), read with `compute()`
and replaced whole with `set_compute(...)`, which returns the record it replaced for the caller to restore; the
setters and getters below are one-line doors to it. No other module keeps a copy.
"""
from __future__ import annotations

import dataclasses
import functools
from pathlib import Path
from typing import Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

from nbxtensor.dtype.itemsize import canonical_name, finite_max, kind
from nbxtensor.dtype.promotion import binary_result

_FILE = Path(__file__).resolve().parent / "policy.yml"
CLASSES = ("float32", "lower", "promote", "float32_half_io", "scalar_fill", "creation_fill")

__all__ = ["Policy", "default_classes", "get_policy", "CLASSES", "Compute", "compute", "set_compute",
           "set_compute_dtype", "get_compute_dtype", "set_activations_fp16_safe", "get_activations_fp16_safe",
           "has_native_bf16", "shipped_decode_rows_full_precision"]


@functools.lru_cache(maxsize=1)
def _classes_from_file() -> Tuple[Tuple[str, FrozenSet[str]], ...]:
    import yaml
    data = (yaml.safe_load(_FILE.read_text()) or {}).get("classes") or {}
    unknown = sorted(set(data) - set(CLASSES))
    missing = sorted(set(CLASSES) - set(data))
    if unknown or missing:
        raise ValueError(f"{_FILE}: classes {unknown} unknown, {missing} missing (known: {', '.join(CLASSES)})")
    return tuple((c, frozenset(str(o) for o in data[c])) for c in CLASSES)


@functools.lru_cache(maxsize=1)
def shipped_decode_rows_full_precision() -> int:
    """The decode-row count the library ships (`policy.yml`, with the evidence that set it): a matrix product with at
    most this many rows keeps a float32 result from half inputs, unless `set_compute(decode_rows_full_precision=N)`
    declared another. A file without it is refused by name."""
    import yaml
    rows = (yaml.safe_load(_FILE.read_text()) or {}).get("decode_rows_full_precision")
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 1:
        raise ValueError(f"{_FILE}: decode_rows_full_precision must be a whole number of rows, 1 or more; "
                         f"it reads {rows!r}")
    return rows


def default_classes() -> Dict[str, FrozenSet[str]]:
    """The shipped op classes (`policy.yml`): {class: frozenset of op names}."""
    return dict(_classes_from_file())


def _result(names: Sequence[str]) -> str:
    """The dtype inputs of `names` compute in together: the type promotion of every pair (`binary_result`)."""
    return functools.reduce(binary_result, names)


def _floating(dtype: str) -> bool:
    return kind(dtype) == "float"


@dataclasses.dataclass(frozen=True)
class Policy:
    param: str = "float32"
    compute: str = "float32"
    output: str = "float32"
    float32_ops_half_io: bool = False
    classes: Tuple[Tuple[str, FrozenSet[str]], ...] = dataclasses.field(default_factory=_classes_from_file)

    def __post_init__(self):
        for field in ("param", "compute", "output"):
            name = canonical_name(getattr(self, field))
            if not _floating(name):
                raise ValueError(f"Policy.{field}: {name!r} is not a floating dtype")
            object.__setattr__(self, field, name)
        names = [c for c, _ in self.classes]
        if sorted(names) != sorted(CLASSES):
            raise ValueError(f"Policy.classes: {names} - a policy names every class ({', '.join(CLASSES)})")
        object.__setattr__(self, "classes", tuple((c, frozenset(ops)) for c, ops in self.classes))

    def _ops(self, cls: str) -> FrozenSet[str]:
        return dict(self.classes)[cls]

    def ops(self, cls: str) -> FrozenSet[str]:
        """The op names of class `cls`."""
        if cls not in CLASSES:
            raise KeyError(f"Policy.ops: {cls!r} is not a class ({', '.join(CLASSES)})")
        return self._ops(cls)

    def op_class(self, op: str) -> Optional[str]:
        """The compute class of `op` (`float32`, `lower`, `promote`), or None when it is in none."""
        for cls in ("float32", "lower", "promote"):
            if op in self._ops(cls):
                return cls
        return None

    def compute_dtype(self, op: str, input_dtypes: Sequence[str]) -> Optional[str]:
        """The dtype `op` computes in, given its inputs' dtypes; None when it has no input (a creation op takes the
        dtype it is asked for). An op with no floating input computes in its inputs' promoted dtype."""
        names = [canonical_name(d) for d in input_dtypes]
        if not names:
            return None
        if not any(_floating(n) for n in names):
            return _result(names)
        cls = self.op_class(op)
        if cls == "float32":
            if self.float32_ops_half_io and op in self._ops("float32_half_io"):
                return self.compute
            return "float32"
        if cls == "lower":
            return self.compute
        return _result([n for n in names if _floating(n)] if cls == "promote" else names)

    def fill_value(self, op: str, value, dtype: str):
        """`value`, a scalar a fill op converts to `dtype`, clamped to that dtype's finite range when `op` is a fill
        op (a value of another kind, or of an op in no fill class, is returned unchanged)."""
        if op not in self._ops("scalar_fill") and op not in self._ops("creation_fill"):
            return value
        if not isinstance(value, float):
            return value
        name = canonical_name(dtype)
        if not _floating(name):
            return value
        top = finite_max(name)
        return max(-top, min(top, value))

    def replace(self, **changes) -> "Policy":
        """A new policy with `changes` (the policy itself never changes)."""
        return dataclasses.replace(self, **changes)

    def as_dict(self) -> Dict[str, object]:
        """The policy as plain data (names and lists only)."""
        return {"param": self.param, "compute": self.compute, "output": self.output,
                "float32_ops_half_io": self.float32_ops_half_io,
                "classes": {c: sorted(ops) for c, ops in self.classes}}


def get_policy(spec: str, classes: Optional[Mapping[str, Sequence[str]]] = None) -> Policy:
    """A policy from jmp's spelling: `"params=float32,compute=float16,output=float32"` (also `p=`, `c=`, `o=`, and
    `"float16"` alone for all three); `classes` replaces the shipped op classes."""
    spec = spec.strip()
    fields: Dict[str, str] = {}
    if "=" not in spec:
        fields = {"param": spec, "compute": spec, "output": spec}
    else:
        alias = {"p": "param", "params": "param", "param": "param", "c": "compute", "compute": "compute",
                 "o": "output", "output": "output"}
        for part in spec.split(","):
            key, _, value = part.partition("=")
            key = key.strip().lower()
            if key not in alias:
                raise ValueError(f"get_policy: {key!r} names no field (params, compute, output)")
            fields[alias[key]] = value.strip()
    if classes is not None:
        fields["classes"] = tuple((c, frozenset(classes[c])) for c in CLASSES)
    return Policy(**fields)


@dataclasses.dataclass(frozen=True)
class Compute:
    """The process's compute settings, read by the kernel wrappers at call time (the module docstring).

    - `dtype`: the running component's compute dtype (an `DType`; None: an op writes its input's dtype). A
      self-managed wrapper (the convolutions) writes its output in it.
    - `activations_fp16_safe`: the calibration's verdict for the running component; under a float16 compute dtype an
      op that computes in float32 casts its output back to it when True.
    - `native_bf16`: whether the device computes bfloat16 natively (the hardware profile's `has_native_bf16`); the
      matrix products keep a float32 output from half inputs when False.
    - `hardware_profile`: the profile the application gave (`ops.wrappers.set_hardware_profile`, a name API.md
      section 11 sends back to the engine), None before.
    - `decode_rows_full_precision`: a matrix product with at most this many rows keeps a float32 store from half
      inputs (a decode row: stored half, decoding drifts). None: the value the library ships in `policy.yml` with its
      evidence (`shipped_decode_rows_full_precision`); an application declares another here."""

    dtype: object = None
    activations_fp16_safe: bool = False
    native_bf16: bool = True
    hardware_profile: object = None
    decode_rows_full_precision: object = None
    graph_dtype: object = None


_HELD = [Compute()]                 # the one record; replaced whole, never mutated


def compute() -> Compute:
    """The process's compute settings now."""
    return _HELD[0]


def set_compute(**changes) -> Compute:
    """Replace the settings by a copy with `changes` (the `Compute` fields); returns the record replaced, for the
    caller to restore (`set_compute(**dataclasses.asdict(previous))`). An unknown field is refused by name."""
    rows = changes.get("decode_rows_full_precision")
    if rows is not None and (isinstance(rows, bool) or not isinstance(rows, int) or rows < 1):
        raise ValueError(f"decode_rows_full_precision: a whole number of rows, 1 or more (or None), not {rows!r}")
    previous = _HELD[0]
    _HELD[0] = dataclasses.replace(previous, **changes)
    return previous


def set_compute_dtype(dt) -> None:
    """The running component's compute dtype (`Compute.dtype`); None: an op writes its input's."""
    set_compute(dtype=dt)


def get_compute_dtype():
    """`Compute.dtype`, None when no component set one."""
    return _HELD[0].dtype


def set_activations_fp16_safe(safe: bool) -> None:
    """The running component's fp16-safe verdict (`Compute.activations_fp16_safe`)."""
    set_compute(activations_fp16_safe=bool(safe))


def get_activations_fp16_safe() -> bool:
    """`Compute.activations_fp16_safe`."""
    return _HELD[0].activations_fp16_safe


def has_native_bf16() -> bool:
    """`Compute.native_bf16`: whether the device computes bfloat16 natively."""
    return _HELD[0].native_bf16
