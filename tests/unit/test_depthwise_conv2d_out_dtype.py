"""Regression guard: depthwise_conv2d_kernel must cast accum to out_ptr.dtype.element_ty, not tl.float16."""
from __future__ import annotations

from nbxtensor._impl.ops.depthwise_conv2d import depthwise_conv2d_kernel


def test_depthwise_conv2d_stores_at_output_pointer_dtype():
    src = depthwise_conv2d_kernel.fn.src
    assert "out_ptr.dtype.element_ty" in src
    assert "accum.to(tl.float16)" not in src
