"""`nbxtensor.random.Generator`: one seeded host generator object, the library's equivalent of torch's CPU
`Generator`. Its algorithm is MT19937 as torch's CPU generator runs it (`random.mt_randn.MT19937`), so the same seed
gives the same draws as `torch.Generator().manual_seed(seed)` on every backend: `normal` as torch's `randn`, `uniform`
as its `rand`, `integers` as its `randint`, each continuing the one stream in call order. Draws are NumPy arrays on
the host; a caller places them (`nbxtensor.tensor`)."""
from __future__ import annotations

from typing import Iterable, Tuple

import numpy as np

__all__ = ["Generator"]


def _shape(shape) -> Tuple[int, ...]:
    return (int(shape),) if isinstance(shape, int) else tuple(int(s) for s in shape)


def _count(shape: Iterable[int]) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


class Generator:
    """A seeded MT19937 stream (`algorithm`), its draws in call order. `seed` is its `initial_seed`; the same seed
    gives the same draws."""

    algorithm = "mt19937"

    def __init__(self, seed: int) -> None:
        from nbxtensor.random.mt_randn import MT19937
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise TypeError(f"Generator: seed {seed!r} is not an int")
        self._seed = seed
        self._mt = MT19937(seed)

    @property
    def initial_seed(self) -> int:
        return self._seed

    def normal(self, shape, dtype="float32") -> np.ndarray:
        """The stream's next standard normals as a host array of `shape` and `dtype` (torch's CPU `randn`)."""
        shape = _shape(shape)
        return self._mt.randn(_count(shape), dtype=dtype).reshape(shape)

    def uniform(self, shape) -> np.ndarray:
        """The stream's next [0, 1) uniforms as a float32 array of `shape` (torch's CPU `rand`)."""
        shape = _shape(shape)
        return self._mt.uniform_f32(_count(shape)).reshape(shape)

    def integers(self, low: int, high: int, shape) -> np.ndarray:
        """The stream's next integers in [low, high) as an int64 array of `shape` (torch's CPU `randint`: one 32-bit
        word per value, `low + word % (high - low)`). A range of 2^32 or more, or an empty one, is refused by name."""
        span = int(high) - int(low)
        if not 0 < span < 2 ** 32:
            raise ValueError(f"Generator.integers: the range [{low}, {high}) holds {span} values; this stream draws "
                             f"from 1 to 2^32 - 1")
        shape = _shape(shape)
        words = self._mt.words(_count(shape)).astype(np.int64)
        return (int(low) + words % span).reshape(shape)
