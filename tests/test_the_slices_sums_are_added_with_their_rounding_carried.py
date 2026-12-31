"""`group_norm_tiled._compensated_total` adds the slices' sums and carries the rounding of every addition beside the total
(Neumaier's sum): whichever of the total and the next term is larger, the part that is lost is taken from the smaller.

What this test does if the code is wrong: a rounding taken from the total alone (Kahan's sum) loses the total itself
when a term far larger than it comes, and [1, 1e8, 1, -1e8] answers 0 in place of 2 - RED.
No device is needed: the kernel's own body is run on NumPy's float32."""
import types

import numpy as np
import pytest

from nbxtensor._impl.ops import group_norm_tiled


class _Address:
    """An array read from a position, as a kernel's pointer."""

    def __init__(self, values, at=0):
        self.values, self.at = values, at

    def __add__(self, n):
        return _Address(self.values, self.at + n)


_TL = types.SimpleNamespace(
    float32=np.float32, zeros=lambda shape, dtype: dtype(0), range=range, abs=np.abs,
    load=lambda p: np.float32(p.values[p.at]), where=lambda c, a, b: np.float32(a if c else b))


def _total(monkeypatch, sums, cell, cells):
    monkeypatch.setattr(group_norm_tiled, "tl", _TL)
    body = group_norm_tiled._compensated_total.fn
    return body(_Address(np.asarray(sums, np.float32).ravel()), cell, cells, len(sums))


@pytest.mark.parametrize("terms", [[1.0, 1e8, 1.0, -1e8], [1e8, 1.0, -1e8, 1.0], [-1.0, 3e7, -3e7, 0.25], [0.1] * 257])
def test_the_total_is_the_exact_one_whatever_the_order_of_the_terms(monkeypatch, terms):
    exact = np.float32(np.sum(np.asarray(terms, np.float32).astype(np.float64)))
    assert _total(monkeypatch, [[t] for t in terms], 0, 1) == pytest.approx(exact, rel=1e-6)


def test_each_cell_adds_its_own_slices(monkeypatch):
    sums = [[1.0, 10.0, 100.0], [2.0, 20.0, 200.0]]
    assert [_total(monkeypatch, sums, c, 3) for c in range(3)] == [3.0, 30.0, 300.0]
