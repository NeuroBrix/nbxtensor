"""The loaders' float -> bfloat16 rounding split across their workers (`nbxtensor.io.safetensors.convert_into` with
`io`) gives the bytes of one call (nbxtensor.io.safetensors)."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from nbxtensor.dtype.convert import f32_to_bf16_bits
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.io.safetensors import PAGE, convert_into, spans


@pytest.mark.parametrize("dtype, stored", [(np.float32, DType.float32), (np.float16, DType.float16)])
def test_the_split_rounding_is_the_one_call(dtype, stored):
    n = 8 * PAGE + 37                                          # several spans, a ragged tail
    a = (np.random.default_rng(0).standard_normal(n) * 300).astype(dtype)
    a[[1, n // 2, n - 1]] = [np.nan, np.inf, -np.inf]
    out = np.empty(2 * n, np.uint8)
    with ThreadPoolExecutor(4) as pool:
        assert len(spans(a.size, a.itemsize, 1, 4)) == 4, "the work must actually be split"
        got = convert_into(a.tobytes(), stored, DType.bfloat16, out, (4, pool))
    assert got is out
    assert got.tobytes() == f32_to_bf16_bits(a.astype(np.float32)).tobytes()
