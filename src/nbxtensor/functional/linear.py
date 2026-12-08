"""Matrix products and convolutions by torch's names (`nbxtensor.matmul`, `addmm`, `conv2d`, ...): each one call of the op
map. The scalars `beta` and `alpha` are keyword arguments, as torch's: result = beta * input + alpha * (product)."""
from __future__ import annotations

from nbxtensor.functional._door import _op, _refuse

__all__ = ["addmm", "addmv", "addr", "baddbmm", "bmm", "conv1d", "conv2d", "conv_transpose1d", "dot", "matmul",
           "matmul_add", "matmul_batched", "mm", "mv"]


def matmul(input, other, *, out=None):
    """The matrix product with torch's broadcasting of batch axes and its 1-D rules (op `matmul`)."""
    _refuse("matmul", out=out)
    return _op("matmul")(input, other)


def mm(input, mat2, *, out_dtype=None, out=None):
    """The product of two matrices (op `mm`)."""
    _refuse("mm", out_dtype=out_dtype, out=out)
    return _op("mm")(input, mat2)


def bmm(input, mat2, *, out_dtype=None, out=None):
    """The product of two batches of matrices, [b, n, m] @ [b, m, p] (op `bmm`)."""
    _refuse("bmm", out_dtype=out_dtype, out=out)
    return _op("bmm")(input, mat2)


def mv(input, vec, *, out=None):
    """A matrix times a vector (op `mv`)."""
    _refuse("mv", out=out)
    return _op("mv")(input, vec)


def dot(input, tensor, *, out=None):
    """The dot product of two 1-D tensors (op `dot`)."""
    _refuse("dot", out=out)
    return _op("dot")(input, tensor)


def addmm(input, mat1, mat2, *, beta=1, alpha=1, out=None):
    """beta * input + alpha * (mat1 @ mat2) (op `addmm`)."""
    _refuse("addmm", out=out)
    return _op("addmm")(input, mat1, mat2, beta=beta, alpha=alpha)


def addmv(input, mat, vec, *, beta=1, alpha=1, out=None):
    """beta * input + alpha * (mat @ vec) (op `addmv`)."""
    _refuse("addmv", out=out)
    return _op("addmv")(input, mat, vec, beta=beta, alpha=alpha)


def addr(input, vec1, vec2, *, beta=1, alpha=1, out=None):
    """beta * input + alpha * the outer product of vec1 and vec2 (op `addr`)."""
    _refuse("addr", out=out)
    return _op("addr")(input, vec1, vec2, beta=beta, alpha=alpha)


def baddbmm(input, batch1, batch2, *, beta=1, alpha=1, out=None):
    """beta * input + alpha * (batch1 @ batch2), batch by batch (op `baddbmm`)."""
    _refuse("baddbmm", out=out)
    return _op("baddbmm")(input, batch1, batch2, beta=beta, alpha=alpha)


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """A 1-D convolution over [N, C, L] (op `conv1d`)."""
    return _op("conv1d")(input, weight, bias, stride, padding, dilation, groups)


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """A 2-D convolution over [N, C, H, W] (op `conv2d`)."""
    return _op("conv2d")(input, weight, bias, stride, padding, dilation, groups=groups)


def conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1):
    """A 1-D transposed convolution over [N, C, L] (op `conv_transpose1d`)."""
    return _op("conv_transpose1d")(input, weight, bias, stride, padding, output_padding, groups, dilation)


def matmul_add(input, mat1, mat2, *, beta=1, alpha=1, out=None):
    """Compute `beta * input + alpha * (mat1 @ mat2)` through the backend seam."""
    _refuse("matmul_add", out=out)
    return _op("addmm")(input, mat1, mat2, beta=beta, alpha=alpha)


def matmul_batched(input, mat2, *, out_dtype=None, out=None):
    """Compute batched matrix product `[b, n, m] @ [b, m, p]` through the backend seam."""
    _refuse("matmul_batched", out_dtype=out_dtype, out=out)
    return _op("bmm")(input, mat2)
