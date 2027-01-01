"""The doors of linear algebra, convolution and signal (`_door_core.py` says how a record is written)."""
from __future__ import annotations

import numpy as np

from _door_core import DoorInfo, DoorSample, values


def _norm(x, ord=2.0, dim=None, keepdim=False):
    x = np.abs(x.astype(np.float64))
    if ord == np.inf:
        return x.max(axis=dim, keepdims=keepdim)
    if ord == 0:
        return np.asarray(np.count_nonzero(x, axis=dim, keepdims=keepdim), np.float64)
    return np.asarray((x ** ord).sum(axis=dim, keepdims=keepdim) ** (1.0 / ord))


def _vector_norm(regime, dtype):
    cases = {"petit": [((), {}), ((7,), {}), ((7,), {"ord": 1}), ((7,), {"ord": np.inf}), ((7,), {"ord": 0}),
                       ((7,), {"ord": 3}), ((3, 5), {"dim": 1, "keepdim": True}), ((3, 4, 5), {"dim": (0, 2)})],
             "moyen": [((1_025,), {}), ((5, 7, 101), {"dim": -1, "ord": 1}), ((5, 7, 101), {"dim": 1, "ord": np.inf})],
             "grand": [((1_048_579,), {}), ((1_048_579,), {"ord": np.inf}), ((1_027, 1_031), {"dim": 1})],
             "vide": [((0,), {}), ((2, 0, 4), {"dim": 1, "keepdim": True}), ((2, 0, 4), {"dim": 2, "ord": np.inf})],
             }[regime]
    rtol = {"float16": 2e-3, "float32": 1e-5}[dtype]
    samples = [DoorSample((values(s, dtype),), k, _norm, rtol=rtol) for s, k in cases]
    if regime == "vide":        # a maximum over nothing has no value
        samples.append(DoorSample((values((2, 0, 4), dtype),), {"ord": np.inf, "dim": 1},
                                expected_error=(RuntimeError, "no value over dimension")))
    return samples


TABLE = (
    DoorInfo.tensor("nbxtensor.linalg", "vector_norm", dtypes=("float16", "float32"), sample_builder=_vector_norm),
)
