"""repeat_interleave's per-element loop bound is 32-bit, and it matches numpy's `repeat`.

Kokoro reached aten.repeat_interleave after weight_norm was fixed, and was
refused: "scf.for with 64-bit loop bounds: the induction lowering would not
terminate (hang). Use 32-bit bounds." `repeats` arrives i64 by default;
the loop `range(0, repeats, BLOCK)` then has a 64-bit bound.

Casting `repeats` to i32 is the refusal's own remedy, safe because a
per-element count of 2**31 needs an 8 GB output for one element (the allocator
refuses first) and numerically inert on CUDA. The output must still match
numpy's repeat of an arange.

Runnable: PYTHONPATH=src python3 -m pytest \
    tests/test_repeat_interleave_32bit_bound.py -v
"""
from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest


def test_the_loop_bound_is_cast_to_int32():
    """Structural: the value feeding the range() is narrowed. Asserted on the
    source so it holds for the shapes no runtime test exercises."""
    import nbxtensor._impl.ops.repeat_interleave as R

    src = Path(R.__file__).read_text()
    assert ".to(tl.int32)" in src, (
        "the loop bound `repeats` must be cast to i32; a 64-bit scf.for bound "
        "hangs the induction lowering of this platform")


@pytest.mark.skipif(sys.platform != "darwin", reason="the 64-bit bound refusal is this platform's")
def test_repeat_interleave_matches_numpy_repeat():
    import numpy as np
    from nbxtensor._impl.ops import shape_wrappers as _nbx_shape_wrappers
    from nbxtensor.tensor import Tensor
    repeats = np.array([3, 1, 4, 1, 5, 2], dtype=np.int64)
    # the tensor wrapper returns the INDEX map (0,0,0,1,2,2,2,2,...)
    got = _nbx_shape_wrappers.repeat_interleave_tensor_wrapper(
        Tensor.from_numpy(repeats)).numpy().ravel()
    want = np.repeat(np.arange(len(repeats)), repeats)
    assert np.array_equal(got, want), (
        f"repeat_interleave index map differs from numpy's:\n got={got}\n want={want}")
