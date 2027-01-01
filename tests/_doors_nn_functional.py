"""The doors of `nbxtensor.nn.functional` (`_door_core.py` says how a record is written)."""
from __future__ import annotations

import numpy as np

from _door_core import AsDtype, DoorInfo, DoorSample, values

_ALPHA, _SCALE = 1.6732632423543772, 1.0507009873554805


def _selu_reference(x):
    x = (x.values if isinstance(x, AsDtype) else x).astype(np.float64)
    return np.asarray(_SCALE * np.where(x > 0, x, _ALPHA * np.expm1(x)))


def _selu(regime, dtype):
    shapes = {"petit": [(), (1,), (7,), (3, 21)], "moyen": [(1_025,), (5, 7, 101)], "grand": [(1_048_579,)],
              "vide": [(0,), (2, 0, 4)]}[regime]
    rtol, atol = {"bfloat16": (1e-2, 1e-2), "float16": (2e-3, 2e-3), "float32": (2e-5, 2e-6)}[dtype]
    samples = []
    for shape in shapes:
        x = values(shape, dtype, -6, 6)
        if dtype == "bfloat16":                 # its own values: the low half of each float32 cleared
            x = AsDtype(np.asarray(x.view(np.uint32) & 0xFFFF0000, np.uint32).view(np.float32), dtype)
        samples.append(DoorSample((x,), reference_fn_or_value=_selu_reference, rtol=rtol, atol=atol))
    return samples


def _squared_difference(x, y, reduction="mean"):
    d = np.square(x.astype(np.float64) - y.astype(np.float64))
    return d if reduction == "none" else np.asarray(d.sum() if reduction == "sum" else d.mean())


def _mse_loss(regime, dtype):
    cases = {"petit": [((1,), "mean"), ((7,), "sum"), ((3, 21), "mean"), ((3, 21), "none")],
             "moyen": [((1_025,), "mean"), ((5, 7, 101), "sum"), ((5, 7, 101), "none")],
             "grand": [((1_048_579,), "mean"), ((1_027, 1_031), "none")],
             "vide": [((0,), "none"), ((2, 0, 4), "none")]}[regime]
    rtol, atol = {"float16": (4e-3, 1e-6), "float32": (2e-5, 1e-6)}[dtype]
    samples = [DoorSample((values(s, dtype), values(s, dtype, start=77)), {"reduction": r}, _squared_difference,
                        rtol=rtol, atol=atol) for s, r in cases]
    if regime == "petit":       # a weighted mean is refused by the argument's name, never computed without it
        x = values((7,), dtype)
        samples.append(DoorSample((x, x), {"weight": x}, expected_error=(NotImplementedError, "weight")))
    return samples


TABLE = (
    DoorInfo.tensor("nbxtensor.nn.functional", "selu", dtypes=("bfloat16", "float16", "float32"), sample_builder=_selu),
    DoorInfo.tensor("nbxtensor.nn.functional", "mse_loss", dtypes=("float16", "float32"), sample_builder=_mse_loss),
)
