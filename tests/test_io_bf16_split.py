"""The loaders' float -> bfloat16 rounding split across their workers (`nbxtensor.io.safetensors.convert_into` with
`io`) gives the bytes of one call (nbxtensor.io.safetensors)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from nbxtensor.dtype.convert import f32_to_bf16_bits
from nbxtensor.io import safetensors as sf
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.io.safetensors import convert_into


class _Counting:
    """An executor that counts the parts handed to it."""
    def __init__(self, pool):
        self.pool, self.parts = pool, 0

    def submit(self, fn, *args):
        self.parts += 1
        return self.pool.submit(fn, *args)


@pytest.mark.parametrize("dtype, stored", [(np.float32, DType.float32), (np.float16, DType.float16)])
def test_the_split_rounding_is_the_one_call(monkeypatch, dtype, stored):
    monkeypatch.setattr(sf, "_CONVERT_PART", 1 << 12)
    n = 8 * 4096 + 37                                          # several spans, a ragged tail
    a = (np.random.default_rng(0).standard_normal(n) * 300).astype(dtype)
    a[[1, n // 2, n - 1]] = [np.nan, np.inf, -np.inf]
    out = np.empty(2 * n, np.uint8)
    with ThreadPoolExecutor(4) as pool:
        counted = _Counting(pool)
        got = convert_into(a.tobytes(), stored, DType.bfloat16, out, (4, counted))
    assert counted.parts == 4, "the work must actually be split"
    assert got is out
    assert got.tobytes() == f32_to_bf16_bits(a.astype(np.float32)).tobytes()


@pytest.mark.parametrize("stored, held", [(DType.float32, DType.float16), (DType.bfloat16, DType.float16),
                                          (DType.float16, DType.bfloat16)])
def test_a_destination_of_another_element_count_is_refused_by_name(stored, held):
    """One element into the bytes of four: a broadcast would fill all four silently; it is refused instead."""
    raw = np.ones(1, np.float32 if stored == DType.float32 else np.uint16).tobytes()
    with pytest.raises(ValueError, match="weight conversion would overflow: 1 .* elements into 4"):
        convert_into(raw, stored, held, np.zeros(8, np.uint8))
