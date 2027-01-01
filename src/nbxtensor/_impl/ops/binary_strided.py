"""Element-wise kernels over operands read by their own strides (add, sub, mul, div; every other
two-operand op in `elements_strided_nd_kernel`; where and masked_fill) - pure @triton.jit, N-D
scalable like `strided_copy`.

`_prepare_binary` used to broadcast a smaller operand by `expand(...).
contiguous()` - a full-size transient per call: a conv bias (32,) over a
448 × 448 image was 6.4 M elements written and read back per layer
(351 strided copies per Real-ESRGAN upscale, the copy census of
2026-09-07); an attention mask (S, S) broadcast over the heads the same.
These kernels read each operand through its strides (0 on a broadcast
dim), so the broadcast costs nothing and a transposed operand is read
in place. The arithmetic is the flat kernels' expression, verbatim
(`x + alpha * y`, `x * y`), so the bytes are those of the copying path.
"""

import triton
import nbxtensor._impl.ops._launch_seam  # noqa: F401  this module's launches go through nbxtensor's launcher
import triton.language as tl


from nbxtensor._impl.ops.ew_tile import tile_dependent, tile_independent  # noqa: F401  (ops/ew_tile.py)
from nbxtensor._impl.ops.ew_tile import synthetic  # noqa: E402  (ops/ew_synthetic.py: the recipe of the tile proof)
from nbxtensor._impl.ops.ew_synthetic import strided_nd  # noqa: E402
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops.eq import _is_number, _order
from nbxtensor._impl.ops.maximum import _larger
from nbxtensor._impl.ops.minimum import _smaller
from nbxtensor._impl.ops.pow import _integer_power
from nbxtensor._impl.ops.remainder import _float_floor_divide, _float_remainder
from triton.language.extra import libdevice


@synthetic(strided_nd("n_elements", "shape_ptr", {"x_ptr": "x_stride_ptr", "y_ptr": "y_stride_ptr"},
                      scalars=("alpha",)))
@tile_independent
@kernel_identity("binary_strided.add_strided_nd")
@triton.jit
def add_strided_nd_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    alpha,
    shape_ptr,      # GPU pointer → NDIM int64 extents of the output
    x_stride_ptr,   # GPU pointer → NDIM int64 strides of x (0 on a broadcast dim)
    y_stride_ptr,   # GPU pointer → NDIM int64 strides of y
    BLOCK_SIZE: tl.constexpr,
    NDIM: tl.constexpr,
):
    """out = x + alpha * y, x and y read by their strides, out contiguous."""
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offsets < n_elements
    remaining = offsets
    x_off = tl.zeros_like(offsets)
    y_off = tl.zeros_like(offsets)
    for i in tl.static_range(NDIM):
        dim = NDIM - 1 - i
        d = tl.load(shape_ptr + dim)
        xs = tl.load(x_stride_ptr + dim)
        ys = tl.load(y_stride_ptr + dim)
        idx = remaining % d
        remaining = remaining // d
        x_off = x_off + idx * xs
        y_off = y_off + idx * ys
    x = tl.load(x_ptr + x_off, mask=mask)
    y = tl.load(y_ptr + y_off, mask=mask)
    tl.store(output_ptr + offsets, x + alpha * y, mask=mask)


@synthetic(strided_nd("n_elements", "shape_ptr", {"x_ptr": "x_stride_ptr", "y_ptr": "y_stride_ptr"}))
@tile_independent
@kernel_identity("binary_strided.mul_strided_nd")
@triton.jit
def mul_strided_nd_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    shape_ptr,
    x_stride_ptr,
    y_stride_ptr,
    BLOCK_SIZE: tl.constexpr,
    NDIM: tl.constexpr,
):
    """out = x * y, x and y read by their strides, out contiguous."""
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offsets < n_elements
    remaining = offsets
    x_off = tl.zeros_like(offsets)
    y_off = tl.zeros_like(offsets)
    for i in tl.static_range(NDIM):
        dim = NDIM - 1 - i
        d = tl.load(shape_ptr + dim)
        xs = tl.load(x_stride_ptr + dim)
        ys = tl.load(y_stride_ptr + dim)
        idx = remaining % d
        remaining = remaining // d
        x_off = x_off + idx * xs
        y_off = y_off + idx * ys
    x = tl.load(x_ptr + x_off, mask=mask)
    y = tl.load(y_ptr + y_off, mask=mask)
    tl.store(output_ptr + offsets, x * y, mask=mask)


@synthetic(strided_nd("n_elements", "shape_ptr", {"x_ptr": "x_stride_ptr", "y_ptr": "y_stride_ptr"},
                      scalars=("alpha",)))
@tile_independent
@kernel_identity("binary_strided.sub_strided_nd")
@triton.jit
def sub_strided_nd_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    alpha,
    shape_ptr,
    x_stride_ptr,
    y_stride_ptr,
    BLOCK_SIZE: tl.constexpr,
    NDIM: tl.constexpr,
):
    """out = x - alpha * y, x and y read by their strides, out contiguous."""
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offsets < n_elements
    remaining = offsets
    x_off = tl.zeros_like(offsets)
    y_off = tl.zeros_like(offsets)
    for i in tl.static_range(NDIM):
        dim = NDIM - 1 - i
        d = tl.load(shape_ptr + dim)
        xs = tl.load(x_stride_ptr + dim)
        ys = tl.load(y_stride_ptr + dim)
        idx = remaining % d
        remaining = remaining // d
        x_off = x_off + idx * xs
        y_off = y_off + idx * ys
    x = tl.load(x_ptr + x_off, mask=mask)
    y = tl.load(y_ptr + y_off, mask=mask)
    tl.store(output_ptr + offsets, x - alpha * y, mask=mask)


@synthetic(strided_nd("n_elements", "shape_ptr", {"x_ptr": "x_stride_ptr", "y_ptr": "y_stride_ptr"}))
@tile_independent
@kernel_identity("binary_strided.div_strided_nd")
@triton.jit
def div_strided_nd_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    shape_ptr,
    x_stride_ptr,
    y_stride_ptr,
    BLOCK_SIZE: tl.constexpr,
    NDIM: tl.constexpr,
):
    """out = x / y, x and y read by their strides, out contiguous."""
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offsets < n_elements
    remaining = offsets
    x_off = tl.zeros_like(offsets)
    y_off = tl.zeros_like(offsets)
    for i in tl.static_range(NDIM):
        dim = NDIM - 1 - i
        d = tl.load(shape_ptr + dim)
        xs = tl.load(x_stride_ptr + dim)
        ys = tl.load(y_stride_ptr + dim)
        idx = remaining % d
        remaining = remaining // d
        x_off = x_off + idx * xs
        y_off = y_off + idx * ys
    x = tl.load(x_ptr + x_off, mask=mask)
    y = tl.load(y_ptr + y_off, mask=mask)
    tl.store(output_ptr + offsets, x / y, mask=mask)


@synthetic(strided_nd("n_elements", "shape_ptr", {"x_ptr": "x_stride_ptr"},
                      scalars=("scalar",)))
@tile_independent
@kernel_identity("binary_strided.add_scalar_strided_nd")
@triton.jit
def add_scalar_strided_nd_kernel(
    x_ptr, output_ptr,
    n_elements,
    scalar,
    shape_ptr,
    x_stride_ptr,
    BLOCK_SIZE: tl.constexpr,
    NDIM: tl.constexpr,
):
    """out = x + scalar, x read by its strides, out contiguous (add_scalar_kernel's expression)."""
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offsets < n_elements
    remaining = offsets
    x_off = tl.zeros_like(offsets)
    for i in tl.static_range(NDIM):
        dim = NDIM - 1 - i
        d = tl.load(shape_ptr + dim)
        xs = tl.load(x_stride_ptr + dim)
        idx = remaining % d
        remaining = remaining // d
        x_off = x_off + idx * xs
    x = tl.load(x_ptr + x_off, mask=mask)
    tl.store(output_ptr + offsets, x + scalar, mask=mask)


@synthetic(strided_nd("n_elements", "shape_ptr", {"x_ptr": "x_stride_ptr"},
                      scalars=("scalar",)))
@tile_independent
@kernel_identity("binary_strided.mul_scalar_strided_nd")
@triton.jit
def mul_scalar_strided_nd_kernel(
    x_ptr, output_ptr,
    n_elements,
    scalar,
    shape_ptr,
    x_stride_ptr,
    BLOCK_SIZE: tl.constexpr,
    NDIM: tl.constexpr,
):
    """out = x * scalar, x read by its strides, out contiguous (mul_scalar_kernel's expression)."""
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)   # 64-bit from the program id: the product itself wraps past 2^31 elements (register 58)
    mask = offsets < n_elements
    remaining = offsets
    x_off = tl.zeros_like(offsets)
    for i in tl.static_range(NDIM):
        dim = NDIM - 1 - i
        d = tl.load(shape_ptr + dim)
        xs = tl.load(x_stride_ptr + dim)
        idx = remaining % d
        remaining = remaining // d
        x_off = x_off + idx * xs
    x = tl.load(x_ptr + x_off, mask=mask)
    tl.store(output_ptr + offsets, x * scalar, mask=mask)


@synthetic(strided_nd("n_elements", "shape_ptr", {"x_ptr": "x_stride_ptr", "y_ptr": "y_stride_ptr"}))
@tile_independent
@kernel_identity("binary_strided.elements_strided_nd")
@triton.jit
def elements_strided_nd_kernel(
    x_ptr, y_ptr, output_ptr,
    n_elements,
    shape_ptr,
    x_stride_ptr,
    y_stride_ptr,
    OP: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    NDIM: tl.constexpr,
):
    """out = x OP y, x and y read by their strides, out contiguous (booleans for a comparison and a logical op). Each
    expression is its flat kernel's."""
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    remaining = offsets
    x_off = tl.zeros_like(offsets)
    y_off = tl.zeros_like(offsets)
    for i in tl.static_range(NDIM):
        dim = NDIM - 1 - i
        d = tl.load(shape_ptr + dim)
        xs = tl.load(x_stride_ptr + dim)
        ys = tl.load(y_stride_ptr + dim)
        idx = remaining % d
        remaining = remaining // d
        x_off = x_off + idx * xs
        y_off = y_off + idx * ys
    x = tl.load(x_ptr + x_off, mask=mask, other=0)
    y = tl.load(y_ptr + y_off, mask=mask, other=1)             # a lane past the end divides by one
    if OP == "eq":
        if x.dtype == tl.float32:
            out = ((_order(x) == _order(y)) & _is_number(x) & _is_number(y)).to(tl.int1)
        else:
            out = (x == y).to(tl.int1)
    elif OP == "ne":
        if x.dtype == tl.float32:
            out = ((_order(x) != _order(y)) | ~(_is_number(x) & _is_number(y))).to(tl.int1)
        else:
            out = (x != y).to(tl.int1)
    elif OP == "lt":
        if x.dtype == tl.float32:
            out = ((_order(x) < _order(y)) & _is_number(x) & _is_number(y)).to(tl.int1)
        else:
            out = (x < y).to(tl.int1)
    elif OP == "le":
        if x.dtype == tl.float32:
            out = ((_order(x) <= _order(y)) & _is_number(x) & _is_number(y)).to(tl.int1)
        else:
            out = (x <= y).to(tl.int1)
    elif OP == "gt":
        if x.dtype == tl.float32:
            out = ((_order(x) > _order(y)) & _is_number(x) & _is_number(y)).to(tl.int1)
        else:
            out = (x > y).to(tl.int1)
    elif OP == "ge":
        if x.dtype == tl.float32:
            out = ((_order(x) >= _order(y)) & _is_number(x) & _is_number(y)).to(tl.int1)
        else:
            out = (x >= y).to(tl.int1)
    elif OP == "logical_and":
        out = (x != 0) & (y != 0)
    elif OP == "logical_or":
        out = (x != 0) | (y != 0)
    elif OP == "logical_xor":
        out = (x != 0).to(tl.int1) ^ (y != 0).to(tl.int1)
    elif OP == "maximum":
        if x.dtype == tl.float32:
            out = _larger(x, y)
        else:
            out = tl.maximum(x, y)
    elif OP == "minimum":
        if x.dtype == tl.float32:
            out = _smaller(x, y)
        else:
            out = tl.minimum(x, y)
    elif OP == "bitwise_and":
        out = x & y
    elif OP == "bitwise_or":
        out = x | y
    elif OP == "left_shift":
        out = x << y
    elif OP == "right_shift":
        out = x >> y
    elif OP == "int_div":
        out = x // y
    elif OP == "int_floor_div":
        q = x // y
        r = x - q * y
        out = q - ((r != 0) & ((r < 0) != (y < 0))).to(q.dtype)
    elif OP == "floor_divide":
        out = _float_floor_divide(x, y)
    elif OP == "remainder":
        if x.dtype.is_int():
            rest = x % y
            out = tl.where((rest != 0) & ((rest < 0) != (y < 0)), rest + y, rest)
        else:
            out = _float_remainder(x, y)
    elif OP == "int_pow":
        out = _integer_power(x, y)
    else:
        tl.static_assert(OP == "pow", "elements_strided_nd: no such operation")
        out = libdevice.pow(x, y)
    tl.store(output_ptr + offsets, out, mask=mask)


@synthetic(strided_nd("n_elements", "shape_ptr", {"cond_ptr": "cond_stride_ptr", "x_ptr": "x_stride_ptr",
                                                  "y_ptr": "y_stride_ptr"}))
@tile_independent
@kernel_identity("binary_strided.where_strided_nd")
@triton.jit
def where_strided_nd_kernel(
    cond_ptr, x_ptr, y_ptr, output_ptr,
    n_elements,
    shape_ptr,
    cond_stride_ptr,
    x_stride_ptr,
    y_stride_ptr,
    BLOCK_SIZE: tl.constexpr,
    NDIM: tl.constexpr,
):
    """out = where(cond, x, y), the three read by their strides, out contiguous."""
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    remaining = offsets
    cond_off = tl.zeros_like(offsets)
    x_off = tl.zeros_like(offsets)
    y_off = tl.zeros_like(offsets)
    for i in tl.static_range(NDIM):
        dim = NDIM - 1 - i
        d = tl.load(shape_ptr + dim)
        idx = remaining % d
        remaining = remaining // d
        cond_off = cond_off + idx * tl.load(cond_stride_ptr + dim)
        x_off = x_off + idx * tl.load(x_stride_ptr + dim)
        y_off = y_off + idx * tl.load(y_stride_ptr + dim)
    cond = tl.load(cond_ptr + cond_off, mask=mask)
    x = tl.load(x_ptr + x_off, mask=mask)
    y = tl.load(y_ptr + y_off, mask=mask)
    tl.store(output_ptr + offsets, tl.where(cond.to(tl.int1), x, y), mask=mask)


@synthetic(strided_nd("n_elements", "shape_ptr", {"input_ptr": "x_stride_ptr", "mask_ptr": "mask_stride_ptr"},
                      scalars=("fill_value",)))
@tile_independent
@kernel_identity("binary_strided.masked_fill_strided_nd")
@triton.jit
def masked_fill_strided_nd_kernel(
    input_ptr, mask_ptr, output_ptr,
    n_elements,
    fill_value,
    shape_ptr,
    x_stride_ptr,
    mask_stride_ptr,
    BLOCK_SIZE: tl.constexpr,
    NDIM: tl.constexpr,
):
    """out = fill_value where the mask is True, else the input, both read by their strides, out contiguous."""
    pid = tl.program_id(0).to(tl.int64)
    offsets = pid.to(tl.int64) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    remaining = offsets
    x_off = tl.zeros_like(offsets)
    m_off = tl.zeros_like(offsets)
    for i in tl.static_range(NDIM):
        dim = NDIM - 1 - i
        d = tl.load(shape_ptr + dim)
        idx = remaining % d
        remaining = remaining // d
        x_off = x_off + idx * tl.load(x_stride_ptr + dim)
        m_off = m_off + idx * tl.load(mask_stride_ptr + dim)
    x = tl.load(input_ptr + x_off, mask=mask)
    m = tl.load(mask_ptr + m_off, mask=mask)
    tl.store(output_ptr + offsets, tl.where(m.to(tl.int1), fill_value, x), mask=mask)
