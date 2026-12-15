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
    got = nt.functional.cat([Tensor.from_numpy(p).to_device(D.current()) for p in parts], dim).to_host().numpy()
    want = np.concatenate(parts, axis=dim)
    assert got.shape == want.shape
    assert np.array_equal(got.view(np.uint8), want.view(np.uint8))


#: Views that start inside their storage (a narrowed or selected slab) and a strided view: a cat along dim 0 must read
#: each from where the view starts, not from its storage's first element (the Metal fast path read the storage base).
_VIEWS = {
    "narrowed": lambda t: t.narrow(0, 3, 9),
    "selected": lambda t: t.view(3, 5).select(0, 2),
    "strided": lambda t: t.view(3, 5).narrow(1, 1, 2).contiguous().view(-1).narrow(0, 1, 4),
}


@pytest.mark.parametrize("entry", ["functional", "tensor"])
@pytest.mark.parametrize("view", sorted(_VIEWS))
def test_a_cat_along_dim_0_reads_each_view_from_where_it_starts(view, entry):
    import nbxtensor.tensor as _tensor_module
    base = np.arange(15, dtype=np.float32)
    a = _VIEWS[view](Tensor.from_numpy(base).to_device(D.current()))
    b = Tensor.from_numpy(base[:3].copy()).to_device(D.current())
    want = np.concatenate([_VIEWS[view](Tensor.from_numpy(base)).numpy(), base[:3]])
    cat = nt.functional.cat if entry == "functional" else _tensor_module.cat
    got = cat([a, b], 0).to_host().numpy()
    np.testing.assert_array_equal(got, want)


def test_a_roll_over_the_flattened_tensor_wraps_as_numpy_does():
    base = np.arange(15, dtype=np.float32).reshape(3, 5)
    got = nt.functional.roll(Tensor.from_numpy(base).to_device(D.current()), -3).to_host().numpy()
    np.testing.assert_array_equal(got, np.roll(base, -3))
