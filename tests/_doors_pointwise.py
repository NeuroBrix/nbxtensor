"""The doors that compute each element on its own (`_door_core.py` says how a record is written)."""
from __future__ import annotations

import numpy as np

from _door_core import DoorInfo, DoorSample, values


def _bitwise_not(regime, dtype):
    shapes = {"petit": [(), (1,), (7,), (3, 21)], "moyen": [(1_025,), (5, 7, 101)], "grand": [(1_048_579,)],
              "vide": [(0,), (2, 0, 4)]}[regime]
    info = None if dtype == "bool" else np.iinfo(dtype)
    low, high = (0, 1) if info is None else (max(info.min, -2**31), min(info.max, 2**31))
    return [DoorSample((values(s, dtype, low, high),), reference_fn_or_value=np.bitwise_not) for s in shapes]


def _view_as_complex(regime, dtype):
    shapes = {"petit": [(2,), (7, 2), (3, 5, 2)], "moyen": [(1_031, 2), (5, 7, 101, 2)], "grand": [(524_309, 2)],
              "vide": [(0, 2), (2, 0, 4, 2)]}[regime]
    out = "complex128" if dtype == "float64" else "complex64"
    return [DoorSample((values(s, dtype),), reference_fn_or_value=lambda x: (x[..., 0] + 1j * x[..., 1]).astype(out))
            for s in shapes]


TABLE = (
    DoorInfo.tensor("nbxtensor", "bitwise_not", dtypes=("bool", "uint8", "int8", "int16", "int32", "int64"),
                    sample_builder=_bitwise_not, aliases=(("nbxtensor.functional", "bitwise_not"),)),
    DoorInfo.tensor("nbxtensor", "view_as_complex", dtypes=("float16", "float32", "float64"),
                    sample_builder=_view_as_complex, aliases=(("nbxtensor.functional", "view_as_complex"),)),
)
