"""An integer index past either end of an axis is refused with IndexError, as torch does.

Before, `select` (and `t[i]`, which is `select(0, i)`) built a view at any index: its pointer lay outside the
tensor's memory, and since Python iterates a sequence by indexing until IndexError, iterating a tensor (`tuple(t)`,
`list(t)`, a `for` loop) never ended. A call that read a tensor where a shape was expected (`rms_norm(x, w)`) grew
the process until the host swapped (32 GB resident on a 24 GB machine, 2026-12-08)."""
from itertools import islice

import numpy as np
import pytest

from _no_device import fake_tensor, forbid_the_device
from nbxtensor.tensor import Tensor

# The bounds and the views are offsets: they are checked on a fake pointer with every device door shut, so the
# card-less gate runs them. Only the reading of the rows' values needs a device.


@pytest.fixture
def t(monkeypatch):
    forbid_the_device(monkeypatch)
    return fake_tensor((3, 2))


@pytest.mark.parametrize("i", [3, 7, -4, -9])
def test_an_index_past_the_axis_is_an_index_error(t, i):
    with pytest.raises(IndexError, match="out of range"):
        t[i]


@pytest.mark.parametrize("dim, i", [(1, 2), (1, -3), (0, 3), (-1, 2)])
def test_select_past_the_axis_is_an_index_error(t, dim, i):
    with pytest.raises(IndexError, match="out of range"):
        t.select(dim, i)


def test_iterating_a_tensor_ends_at_its_length(t):
    rows = list(islice(iter(t), 10))                    # capped: before the fix the iteration never ended
    assert len(rows) == 3
    assert [r._offset for r in rows] == [0, 2, 4] and all(tuple(r.shape) == (2,) for r in rows)


@pytest.mark.parametrize("i", [0, 2, -1, -3])
def test_every_index_inside_the_axis_still_selects_its_row(i):
    data = np.arange(6, dtype=np.float32).reshape(3, 2)
    assert np.array_equal(Tensor.from_numpy(data)[i].numpy(), data[i])
