"""Regression guard: transpose_2d_kernel must not call .to() on scalar M/N (Triton specializes 1 as Python int)."""
from __future__ import annotations

import inspect
from nbxtensor._impl.ops.strided_copy import transpose_2d_kernel


def test_transpose_2d_kernel_does_not_call_dot_to_on_scalar_m_or_n():
    src = inspect.getsource(transpose_2d_kernel.fn)
    assert "M.to(" not in src
    assert "N.to(" not in src
    assert "(z64 * M) * N" in src
