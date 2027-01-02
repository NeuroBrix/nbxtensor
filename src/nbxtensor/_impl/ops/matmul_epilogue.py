# Copyright NeuroBrix, Apache-2.0
"""The activation a matrix product applies to its own output: one body for every product kernel (ops/matmul.py,
ops/baddbmm_op.py, and ops/matmul_m8n8k4.py, whose Gluon kernel compiles it too). Each code runs the function the
activation's own kernel runs, so the fused product and the product followed by the activation give the same bits."""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl

from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._common import sigmoid
from nbxtensor._impl.ops.gelu import gelu_fp32
from nbxtensor._impl.ops.maximum import _larger
from nbxtensor._impl.ops.sigmoid import _sigmoid_single
from nbxtensor._impl.ops.tanh import _tanh_single


@kernel_identity("matmul.epilogue")
@triton.jit
def matmul_epilogue(c, EPILOGUE: tl.constexpr):
    """The activation EPILOGUE (1 silu, 2 gelu, 3 gelu tanh, 4 relu, 5 tanh, 6 sigmoid) of `c`, the product already
    rounded to its output dtype, as the product alone would have stored it. The caller's store rounds the result."""
    if EPILOGUE == 4:
        # a zero taken from `c`: in a Gluon kernel a tensor made from nothing, as by zeros_like, has no layout
        out = _larger(c, tl.where(c == c, 0.0, 0.0).to(c.dtype))
    else:
        x = c.to(tl.float32)
        if EPILOGUE == 1:
            out = x * sigmoid(x)
        elif EPILOGUE == 2:
            out = gelu_fp32(x, False)
        elif EPILOGUE == 3:
            out = gelu_fp32(x, True)
        elif EPILOGUE == 5:
            out = _tanh_single(x)
        else:
            tl.static_assert(EPILOGUE == 6, "a matrix product has no such epilogue")
            out = _sigmoid_single(x)
    return out
