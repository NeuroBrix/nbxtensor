"""An integer index past either end of an axis is refused with IndexError, as torch does.

Before, `select` (and `t[i]`, which is `select(0, i)`) built a view at any index: its pointer lay outside the
tensor's memory, and since Python iterates a sequence by indexing until IndexError, iterating a tensor (`tuple(t)`,
`list(t)`, a `for` loop) never ended. A call that read a tensor where a shape was expected (`rms_norm(x, w)`) grew
the process until the host swapped (32 GB resident on a 24 GB machine, 2026-12-08)."""
from itertools import islice

import numpy as np
import pytest

from nbxtensor.tensor import Tensor


def _t(shape=(3, 2)):
    return Tensor.from_numpy(np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape))


@pytest.mark.parametrize("i", [3, 7, -4, -9])
def test_an_index_past_the_axis_is_an_index_error(i):
    with pytest.raises(IndexError, match="out of range"):
        _t()[i]


@pytest.mark.parametrize("dim, i", [(1, 2), (1, -3), (0, 3), (-1, 2)])
def test_select_past_the_axis_is_an_index_error(dim, i):
    with pytest.raises(IndexError, match="out of range"):
        _t().select(dim, i)


@pytest.mark.parametrize("i", [0, 2, -1, -3])
def test_every_index_inside_the_axis_still_selects_its_row(i):
    t = _t()
    assert np.array_equal(t[i].numpy(), np.arange(6, dtype=np.float32).reshape(3, 2)[i])


def test_iterating_a_tensor_ends_at_its_length():
    rows = list(islice(iter(_t()), 10))                 # capped: before the fix the iteration never ended
    assert len(rows) == 3
    assert [r.numpy().tolist() for r in rows] == [[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]]
