"""The doors that reduce, reshape, create, sample or index (`_door_core.py` says how a record is written)."""
from __future__ import annotations

from _door_core import DoorInfo, DoorSample, values


def _unshuffled(x, factor):
    n, c, h, w = x.shape
    blocks = x.reshape(n, c, h // factor, factor, w // factor, factor)
    return blocks.transpose(0, 1, 3, 5, 2, 4).reshape(n, c * factor * factor, h // factor, w // factor)


def _pixel_unshuffle(regime, dtype):
    cases = {"petit": [((1, 1, 2, 2), 2), ((1, 3, 4, 4), 2), ((2, 1, 3, 9), 3)],
             "moyen": [((2, 5, 12, 18), 2), ((3, 7, 27, 33), 3)],
             "grand": [((1, 3, 514, 682), 2)],
             "vide": [((0, 3, 4, 4), 2), ((2, 0, 4, 4), 2), ((2, 3, 0, 4), 2)]}[regime]
    return [DoorSample((values(s, dtype, 0 if dtype == "uint8" else -100, 100), f), reference_fn_or_value=_unshuffled)
            for s, f in cases]


TABLE = (
    DoorInfo.tensor("nbxtensor", "pixel_unshuffle", dtypes=("float16", "float32", "int32", "uint8"),
                    sample_builder=_pixel_unshuffle,
                    aliases=(("nbxtensor.functional", "pixel_unshuffle"),
                             ("nbxtensor.nn.functional", "pixel_unshuffle"))),
)
