"""One record per public door of the library: what it is called, which types it takes, the inputs it is tried on and
the value each must give. The tables (`_doors_*.py`: one per family, and `EXTRA_TABLES`) hold the records, one runner
(`test_public_doors.py`) executes them, one audit (`tools/public_api_test_audit.py`) reads what is missing.

THE FOUR REGIMES (elements of the largest array a sample passes)
----------------------------------------------------------------
petit   1 to 64: odd and unaligned sizes, 0-D and 1-D scalars, the masked tail of a tile.
moyen   1 024 to 65 536: several warps, more than four rows of tiles.
grand   1 048 576 to 16 777 216 (4 to 64 MiB of 4-byte values): the runner gives the pool back after each.
vide    0: `(0,)`, `(2, 0, 4)`.

WRITING A RECORD
----------------
- `DoorInfo.tensor`: a door that computes on tensors. `sample_builder(regime, dtype)` returns at least one `DoorSample`
  per regime. A regime is left out only in `na_reasons`, with the mathematical reason; an input the door refuses is a
  sample with `expected_error`, not a regime left out.
- `DoorSample`: NumPy alone. Every array reaches the door as a tensor of the card, also inside a list or a tuple;
  `AsDtype` carries the values of a type NumPy has not (bfloat16). The reference is a value, or a function of the
  sample's own arguments, computed in float64. An integer or boolean result is compared exactly, any other by
  `rtol` and `atol`.
  The type of the result is checked too: a float64 reference stands for the sample's own `dtype` when that is a float
  (complex128 when it is a complex), any other reference has the very type the door must return.
- `DoorInfo.contract`: a door that computes no tensor (a record, an exception, a setting, a memory counter).
  `check_fn(device)` asserts what `docs/API.md` says of it; `device` is 0, or None on a host without one.
- `aliases`: the other public names of the same door, each executed too.

A door is named by its public path alone. Nothing here, nor in a table, reads a name that is not public
(`scripts/check_engine_imports.py` is run on these files), nor names another tensor library: a reference is NumPy or a
written formula.
"""
from __future__ import annotations

import functools
import importlib
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

REGIMES = ("petit", "moyen", "grand", "vide")
REGIME_ELEMENTS = {"petit": (1, 64), "moyen": (1_024, 65_536), "grand": (1_048_576, 16_777_216), "vide": (0, 0)}

# family -> the module that holds its table (`TABLE`, a tuple of records)
FAMILY_TABLES = {"pointwise": "_doors_pointwise",
                 "reductions_shapes_indexing": "_doors_reductions_shapes_indexing",
                 "linalg_conv_signal": "_doors_linalg_conv_signal",
                 "nn_functional": "_doors_nn_functional",
                 "namespaces_and_tensor": "_doors_namespaces_and_tensor"}
# tables read beside the family ones: `_doors_tensor_and_ops` holds the methods of `Tensor` and the quantized, fused,
# `audio` and `vision` doors of `namespaces_and_tensor`
EXTRA_TABLES = ("_doors_tensor_and_ops",)

Refusal = Union[type, Tuple[type, str]]         # the exception's class, or the class and a pattern its text matches


@dataclass(frozen=True)
class AsDtype:
    """An array given to the door as `dtype`, a type NumPy has not ("bfloat16")."""
    values: np.ndarray
    dtype: str


@dataclass(frozen=True)
class DoorSample:
    args_np: Tuple[Any, ...]
    kwargs_np: Mapping[str, Any] = field(default_factory=dict)
    reference_fn_or_value: Any = None
    expected_error: Optional[Refusal] = None
    rtol: float = 0.0
    atol: float = 0.0
    elements: Optional[int] = None              # the size of a sample that passes no array (`zeros(shape)`)


@dataclass(frozen=True)
class DoorInfo:
    """One public door. Written by `DoorInfo.tensor(...)` or `DoorInfo.contract(...)`, which take the fields of their
    kind and no other."""
    namespace: str
    name: str
    kind: Literal["tensor", "contract"]
    aliases: Tuple[Tuple[str, str], ...] = ()
    # kind "tensor"
    dtypes: Tuple[str, ...] = ()
    sample_builder: Optional[Callable[[str, str], Sequence[DoorSample]]] = None
    na_reasons: Mapping[str, str] = field(default_factory=dict)
    # kind "contract"
    requires_device: bool = False
    check_fn: Optional[Callable[[Optional[int]], None]] = None

    def __post_init__(self):
        due, other = {"tensor": (self.sample_builder, self.check_fn),
                      "contract": (self.check_fn, self.sample_builder)}.get(self.kind, (None, None))
        if due is None or other is not None:
            raise ValueError(f"{self.namespace}.{self.name}: a {self.kind!r} door is a tensor one with a "
                             "`sample_builder`, or a contract one with a `check_fn`")

    @classmethod
    def tensor(cls, namespace: str, name: str, *, dtypes: Sequence[str],
               sample_builder: Callable[[str, str], Sequence[DoorSample]], aliases: Sequence[Tuple[str, str]] = (),
               na_reasons: Optional[Mapping[str, str]] = None) -> DoorInfo:
        """A door that computes on tensors."""
        return cls(namespace, name, "tensor", tuple(aliases), dtypes=tuple(dtypes), sample_builder=sample_builder,
                   na_reasons=dict(na_reasons or {}))

    @classmethod
    def contract(cls, namespace: str, name: str, check_fn: Callable[[Optional[int]], None], *,
                 aliases: Sequence[Tuple[str, str]] = (), requires_device: bool = False) -> DoorInfo:
        """A door that computes no tensor."""
        return cls(namespace, name, "contract", tuple(aliases), requires_device=requires_device, check_fn=check_fn)


def door_path(namespace: str, name: str) -> str:
    """The public path of a door: `("nbxtensor", "Tensor.sum")` and `("nbxtensor.Tensor", "sum")` are one door."""
    return f"{namespace}.{name}"


def resolve(path: str) -> Any:
    """The object a public path names. A property comes back as the property; AttributeError when there is none."""
    parts = path.split(".")
    for cut in range(len(parts) - 1, 0, -1):
        module = ".".join(parts[:cut])
        try:
            found = importlib.import_module(module)
        except ModuleNotFoundError as exc:
            if exc.name is None or not (module == exc.name or module.startswith(exc.name + ".")):
                raise
            continue
        for part in parts[cut:]:
            found = getattr(found, part)
        return found
    raise AttributeError(f"{path}: no module of that name")


def door_function(path: str) -> Callable:
    """What a sample calls: the door itself, or the read of a property on the tensor it is given."""
    found = resolve(path)
    if isinstance(found, property):
        attribute = path.rpartition(".")[2]
        return lambda tensor: getattr(tensor, attribute)
    return found


def register(infos: Sequence[DoorInfo]) -> Tuple[DoorInfo, ...]:
    """`infos` as they are, or ValueError naming the door two records (or a record and an alias) both claim."""
    owner: Dict[str, str] = {}
    for info in infos:
        primary = door_path(info.namespace, info.name)
        for path in (primary, *(door_path(*alias) for alias in info.aliases)):
            if path in owner:
                raise ValueError(f"{path} is declared twice: by {owner[path]} and by {primary}")
            owner[path] = primary
    return tuple(infos)


def all_registered_doors() -> Tuple[DoorInfo, ...]:
    """Every record of the tables (`FAMILY_TABLES` and `EXTRA_TABLES`), no door twice."""
    tables = (*FAMILY_TABLES.values(), *EXTRA_TABLES)
    return register([info for table in tables for info in importlib.import_module(table).TABLE])


# ---- what each record is executed as -------------------------------------------------------------------------------

def sample_id(info: DoorInfo, regime: str, dtype: str, index: int) -> str:
    return f"{info.namespace}.{info.name}::{regime}::{dtype}::{index}"


def alias_id(info: DoorInfo, alias: Tuple[str, str]) -> str:
    return f"{alias[0]}.{alias[1]}::alias_of::{info.namespace}.{info.name}"


def contract_id(info: DoorInfo) -> str:
    return f"{info.namespace}.{info.name}::contract"


def regimes_of(info: DoorInfo) -> Tuple[str, ...]:
    return tuple(r for r in REGIMES if r not in info.na_reasons)


def expected_ids(info: DoorInfo) -> Dict[str, List[str]]:
    """Every test the runner makes of `info`, by what it proves: a regime, `contract`, or `alias <path>`."""
    if info.kind == "contract":
        found = {"contract": [contract_id(info)]}
    else:
        found = {regime: [sample_id(info, regime, dtype, i) for dtype in info.dtypes
                          for i in range(len(info.sample_builder(regime, dtype)))] for regime in regimes_of(info)}
    for alias in info.aliases:
        found[f"alias {door_path(*alias)}"] = [alias_id(info, alias)]
    return found


# ---- inputs --------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _uniform() -> np.ndarray:
    """A prime count of values in [0, 1): repeated under a larger shape, no row of it meets itself."""
    return np.random.default_rng(4302).random(1_048_573)


def values(shape: Sequence[int], dtype: str, low: float = -3.0, high: float = 3.0, start: int = 0) -> np.ndarray:
    """Reproducible values of `shape` in [low, high): a slice of one random array from `start` (another `start`, another
    operand). Integers are the floor of them, a boolean is their upper half; "bfloat16" gives float32 values, to wrap
    in `AsDtype`."""
    count = int(np.prod(shape, dtype=np.int64))
    flat = np.take(_uniform(), np.arange(start, start + count), mode="wrap")
    if dtype == "bool":
        return (flat >= 0.5).reshape(shape)
    scaled = low + (high - low) * flat
    kind = np.dtype("float32" if dtype == "bfloat16" else dtype)
    return (np.floor(scaled) if kind.kind in "iu" else scaled).astype(kind).reshape(shape)


def arrays_in(value: Any) -> List[np.ndarray]:
    """Every array of a sample's argument, lists, tuples and mappings opened."""
    if isinstance(value, AsDtype):
        return [value.values]
    if isinstance(value, np.ndarray):
        return [value]
    if isinstance(value, Mapping):
        value = list(value.values())
    if isinstance(value, (list, tuple)):
        return [a for v in value for a in arrays_in(v)]
    return []


def elements_of(sample: DoorSample) -> List[int]:
    """The sizes of the arrays a sample passes, or the one size it states."""
    if sample.elements is not None:
        return [sample.elements]
    return [a.size for a in arrays_in((sample.args_np, sample.kwargs_np))]
