"""`cat` copies each input into its slot of the output with one 64-bit division per element (the slab it sits in);
the offset inside the slab is what is left.

What this test does if the code is wrong: a slot offset, a slab size or a stride mistaken in that arithmetic puts an
element somewhere else, and the result differs from numpy's concatenate in at least one bit (the copy has no rounding,
so equality is exact). Every case is read back whole, over several dims, input counts (up to the kernel's four per
launch and beyond it), unequal extents along the cat dim, and two dtypes.

Run: python -m pytest tests/test_a_cat_puts_every_element_where_numpy_does.py   (a GPU device)
"""
import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor import device as D
from nbxtensor.tensor import Tensor

pytestmark = pytest.mark.skipif(not D.available(), reason="a device runs the copy kernel")

CASES = [
    ((3, 5, 7), 0, (3, 1, 4)),
    ((3, 5, 7), 1, (5, 2, 1)),
    ((3, 5, 7), 2, (7, 3)),
    ((2, 4, 6, 8), 2, (6, 1, 5, 2, 9)),
    ((2, 4, 6, 8), 3, (8, 8, 3)),
    ((1, 1, 33), 2, (33, 1)),
    ((17,), 0, (17, 4, 1)),
]


@pytest.mark.parametrize("dtype", [np.float16, np.float32])
@pytest.mark.parametrize("shape, dim, widths", CASES)
def test_the_output_equals_numpys_concatenate(shape, dim, widths, dtype):
    rng = np.random.default_rng(1234)
    parts = []
    for w in widths:
        s = list(shape)
        s[dim] = w
        parts.append(rng.standard_normal(s).astype(dtype))
    got = nt.functional.cat([Tensor.from_numpy(p).to_device(D.Device("cuda", 0)) for p in parts], dim).to_host().numpy()
    want = np.concatenate(parts, axis=dim)
    assert got.shape == want.shape
    assert np.array_equal(got.view(np.uint8), want.view(np.uint8))
