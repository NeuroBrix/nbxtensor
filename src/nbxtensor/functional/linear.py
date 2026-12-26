"""Matrix products and convolutions by torch's names (`nbxtensor.matmul`, `addmm`, `conv2d`, ...): each one call of the op
map. The scalars `beta` and `alpha` are keyword arguments, as torch's: result = beta * input + alpha * (product).

`contract_half` (keyword, every product and convolution here but `dot`, `addr`, `baddbmm`): the store width the caller
decided for this op. True: the caller's dtype engine measured the output fp16-safe, an fp16 product above the decode rows
stores fp16 even on hardware without native bfloat16; False, the default, the conservative store. No process-wide switch
decides it."""
from __future__ import annotations

from nbxtensor.functional._door import _op, _refuse

_ORIG_LIN_OP = _op
_FAST_INIT = False
_nt_mod = None
_launcher = None
_alloc = None
_NATIVE = None


def _init_fast():
    global _FAST_INIT, _nt_mod, _launcher, _alloc, _NATIVE
    from nbxtensor import tensor as nt_mod
    from nbxtensor.backend import launcher as launcher_mod
    from nbxtensor.memory import allocator as alloc_mod
    _nt_mod = nt_mod
    _launcher = launcher_mod
    _alloc = alloc_mod
    _NATIVE = nt_mod._NATIVE
    _FAST_INIT = True

__all__ = ["addmm", "addmm_epilogue", "addmv", "addr", "baddbmm", "bmm", "bmm_epilogue", "conv1d", "conv2d",
           "conv_transpose1d", "conv_transpose2d", "dot", "matmul", "matmul_add", "matmul_batched", "mm", "mm_epilogue", "mv"]


def matmul(input, other, *, contract_half: bool = False, out=None):
    """The matrix product with torch's broadcasting of batch axes and its 1-D rules (op `matmul`)."""
    _refuse("matmul", out=out)
    contract_half = bool(contract_half)
    if not _FAST_INIT:
        _init_fast()
    if (
        _op is _ORIG_LIN_OP
        and isinstance(input, _NATIVE.NativeTensorBase)
        and isinstance(other, _NATIVE.NativeTensorBase)
        and _alloc.DeviceAllocator._interceptor is None
        and _alloc.DeviceAllocator._pool_enabled
        and _alloc.DeviceAllocator._pool_enabled_init
        and _alloc._MALLOC_TRACE_FILE is None
        and not _alloc.DeviceAllocator._POOL.ranges
        and _launcher._BUILD is None
        and _launcher._RECORDER is None
        and input._contig
        and input.ndim == 2
        and other.ndim == 2
        and input._shape[1] == other._shape[0]      # any other pair goes to the op, which refuses it by name
        and input._device_idx == other._device_idx
        and "cpu" not in (input._device, other._device)      # a host tensor goes to the op, which refuses it by name
    ):
        gen = _alloc.DeviceAllocator._device_generation.get(input._device_idx, 0)
        stream, rt = _launcher._fast_op_stream()
        # the store width is part of the plan key: a half-store plan is never served to a conservative call
        res = _NATIVE.op_matmul_fast(_nt_mod.Tensor, input, other, contract_half, stream, gen)
        if res is not None:
            if rt is not None:
                rt.note_dispatch(0)
            return res
        dt_key = (int(input._dtype) << 8) | (int(other._dtype) & 0xff)
        shape_extra = (*input._shape, *other._shape, *other._strides, int(contract_half))
        return _launcher.record_op_plan(
            3, input._device_idx, dt_key, shape_extra,
            [input, other], lambda: _op("matmul")(input, other, contract_half=contract_half),
        )
    return _op("matmul")(input, other, contract_half=contract_half)


def mm(input, mat2, *, contract_half: bool = False, out_dtype=None, out=None):
    """The product of two matrices (op `mm`)."""
    _refuse("mm", out_dtype=out_dtype, out=out)
    return _op("mm")(input, mat2, contract_half=contract_half)


def bmm(input, mat2, *, contract_half: bool = False, out_dtype=None, out=None):
    """The product of two batches of matrices, [b, n, m] @ [b, m, p] (op `bmm`)."""
    _refuse("bmm", out_dtype=out_dtype, out=out)
    return _op("bmm")(input, mat2, contract_half=contract_half)


def mv(input, vec, *, contract_half: bool = False, out=None):
    """A matrix times a vector (op `mv`)."""
    _refuse("mv", out=out)
    return _op("mv")(input, vec, contract_half=contract_half)


def dot(input, tensor, *, out=None):
    """The dot product of two 1-D tensors (op `dot`)."""
    _refuse("dot", out=out)
    return _op("dot")(input, tensor)


def addmm(input, mat1, mat2, *, beta=1, alpha=1, contract_half: bool = False, out=None):
    """beta * input + alpha * (mat1 @ mat2) (op `addmm`)."""
    _refuse("addmm", out=out)
    return _op("addmm")(input, mat1, mat2, beta=beta, alpha=alpha, contract_half=contract_half)


def addmv(input, mat, vec, *, beta=1, alpha=1, contract_half: bool = False, out=None):
    """beta * input + alpha * (mat @ vec) (op `addmv`)."""
    _refuse("addmv", out=out)
    return _op("addmv")(input, mat, vec, beta=beta, alpha=alpha, contract_half=contract_half)


def addr(input, vec1, vec2, *, beta=1, alpha=1, out=None):
    """beta * input + alpha * the outer product of vec1 and vec2 (op `addr`)."""
    _refuse("addr", out=out)
    return _op("addr")(input, vec1, vec2, beta=beta, alpha=alpha)


def baddbmm(input, batch1, batch2, *, beta=1, alpha=1, out=None):
    """beta * input + alpha * (batch1 @ batch2), batch by batch (op `baddbmm`)."""
    _refuse("baddbmm", out=out)
    return _op("baddbmm")(input, batch1, batch2, beta=beta, alpha=alpha)


def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, contract_half: bool = False):
    """A 1-D convolution over [N, C, L] (op `conv1d`)."""
    return _op("conv1d")(input, weight, bias, stride, padding, dilation, groups, contract_half=contract_half)


def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, contract_half: bool = False):
    """A 2-D convolution over [N, C, H, W] (op `conv2d`)."""
    return _op("conv2d")(input, weight, bias, stride, padding, dilation, groups=groups, contract_half=contract_half)


def conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1, *,
                     contract_half: bool = False):
    """A 1-D transposed convolution over [N, C, L] (op `conv_transpose1d`)."""
    return _op("conv_transpose1d")(input, weight, bias, stride, padding, output_padding, groups, dilation,
                                   contract_half=contract_half)


def conv_transpose2d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1, *,
                     contract_half: bool = False):
    """A 2-D transposed convolution over [N, C, H, W] (op `conv_transpose2d`)."""
    return _op("conv_transpose2d")(input, weight, bias, stride, padding, output_padding, groups, dilation,
                                   contract_half=contract_half)


def matmul_add(input, mat1, mat2, *, beta=1, alpha=1, contract_half: bool = False, out=None):
    """Compute `beta * input + alpha * (mat1 @ mat2)` (op `addmm`)."""
    _refuse("matmul_add", out=out)
    return _op("addmm")(input, mat1, mat2, beta=beta, alpha=alpha, contract_half=contract_half)


def matmul_batched(input, mat2, *, contract_half: bool = False, out_dtype=None, out=None):
    """Compute batched matrix product `[b, n, m] @ [b, m, p]` (op `bmm`)."""
    _refuse("matmul_batched", out_dtype=out_dtype, out=out)
    return _op("bmm")(input, mat2, contract_half=contract_half)


def mm_epilogue(input, mat2, *, epilogue="silu", approximate="none", other=None, contract_half: bool = False,
                out=None):
    """Matrix product of two 2-D tensors with a fused elementwise epilogue (op `mm_epilogue`)."""
    _refuse("mm_epilogue", out=out)
    return _op("mm_epilogue")(input, mat2, epilogue=epilogue, approximate=approximate, other=other,
                              contract_half=contract_half)


def addmm_epilogue(input, mat1, mat2, *, beta=1, alpha=1, epilogue="silu", approximate="none", other=None,
                   contract_half: bool = False, out=None):
    """Compute `beta * input + alpha * (mat1 @ mat2)` with a fused elementwise epilogue (op `addmm_epilogue`)."""
    _refuse("addmm_epilogue", out=out)
    return _op("addmm_epilogue")(input, mat1, mat2, beta=beta, alpha=alpha,
                                 epilogue=epilogue, approximate=approximate, other=other, contract_half=contract_half)


def bmm_epilogue(input, mat2, *, epilogue="silu", approximate="none", other=None, contract_half: bool = False,
                 out=None):
    """Batched matrix product `[b, n, m] @ [b, m, p]` with an elementwise epilogue (op `bmm_epilogue`)."""
    _refuse("bmm_epilogue", out=out)
    return _op("bmm_epilogue")(input, mat2, epilogue=epilogue, approximate=approximate, other=other,
                               contract_half=contract_half)
