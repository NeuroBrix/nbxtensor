# nbxtensor: public API, version 1 (proposal)

Written by the reference Apple Silicon host agent on 28/10/2026 for the maintainer's review (order of 21:00, point 3a), on branch
`nbxtensor` 76a18217. It fixes the names DESIGN.md §4 leaves open. Every entry is drawn from code that
exists today, cited `file:line` on that commit, and judged against two rules:

- **Rule 10, a documented public API.** An exported name is API. Anything not listed here stays `_private`.
  Each export ships with its docstring and its test, and the README's examples run as tests.
- **Rule 11, an API a Rust core can implement.** Only plain data crosses the boundary: dtypes, shapes,
  strides, device ids, byte counts, and op descriptions given as data. No duck-typed inputs, no
  overloaded positional arguments, no dynamic attributes, and no state hidden in module globals. A
  v2 Rust core (PyO3) must be able to sit behind the same Python names without a behaviour change.

Section 9 lists what today's code does that this API does not keep, and why.

A reference `nbx_tensor.py:N` (or `kernels/nbx_tensor.py:N`) names the engine file every item came from before the
move (one file until M1, 2026-10-28): its provenance, not where it lives now - the module each section documents
is where it lives.

## 0. The public face: torch's names

The top level holds the functions torch documents at its own top level, with torch's arguments;
`nbxtensor.nn.functional` holds torch.nn.functional's. Each is one call of the op map entry its docstring names, and
each gives torch's answer on the same input: `tests/test_the_torch_named_doors_answer_as_torch_does.py` checks every
one against answers recorded once with torch 2.14 on the CPU (the suite imports no torch). An argument torch takes
that the library does not serve (`out=`, `inplace=True`, `generator=`, `layout`, `requires_grad`, `memory_format`) is
refused by name, never ignored. Every name is resolved at first use: `import nbxtensor` opens no runtime.

```python
import nbxtensor as nt
import nbxtensor.errors
import nbxtensor.nn.functional as F
from nbxtensor.errors import ShapeRefused, DTypeRefused, DeviceRefused, NotOnThisBackend
from nbxtensor.memory import reset_for_test, PagedKVCache
```

#### `nbxtensor`: pointwise (`nbxtensor/functional/pointwise.py`)

```python
def abs(input, *, out=None)
    # |input|, element-wise (op `abs`).
def add(input, other, *, alpha=1, out=None)
    # input + alpha * other (op `add`).
def addcdiv(input, tensor1, tensor2, *, value=1, out=None)
    # input + value * tensor1 / tensor2 (op `addcdiv`).
def addcmul(input, tensor1, tensor2, *, value=1, out=None)
    # input + value * tensor1 * tensor2 (op `addcmul`).
def angle(input, *, out=None)
    # The argument of each complex entry, 0 or pi for a real one (op `angle`).
def bitwise_and(input, other, *, out=None)
    # input & other for integer and bool tensors (op `bitwise_and`).
def bitwise_left_shift(input, other, *, out=None)
    # input << other for integer tensors (op `bitwise_left_shift`).
def bitwise_not(input, *, out=None)
    # ~input for integer and bool tensors (op `bitwise_not`).
def bitwise_or(input, other, *, out=None)
    # input | other for integer and bool tensors (op `bitwise_or`).
def bitwise_right_shift(input, other, *, out=None)
    # input >> other for integer tensors, arithmetic for signed ones (op `bitwise_right_shift`).
def bucketize(input, boundaries, *, out_int32=False, right=False, out=None)
    # The index of the bucket each entry falls in, `boundaries` sorted ascending (op `bucketize`).
def fill_where(input, mask, value)
    # Return a copy of `input` with `value` written where `mask` is True.
def sub_from(input, other)
    # Return `other - input` element-wise.
def ceil(input, *, out=None)
    # The smallest integer value not below each entry (op `ceil`).
def clamp(input, min=None, max=None, *, out=None)
    # Each entry held within [min, max]; either bound may be None, not both (op `clamp`).
def clip(input, min=None, max=None, *, out=None)
    # `clamp`'s other name (op `clip`).
def complex(real, imag, *, out=None)
    # The complex tensor real + i * imag (op `complex`).
def cos(input, *, out=None)
    # cos(input), element-wise (op `cos`).
def div(input, other, *, rounding_mode=None, out=None)
    # input / other; `rounding_mode` None (true division), "trunc" or "floor" (op `div`).
def eq(input, other, *, out=None)
    # input == other, element-wise (op `eq`).
def erf(input, *, out=None)
    # The error function, element-wise (op `erf`).
def exp(input, *, out=None)
    # e ** input, element-wise (op `exp`).
def exp2(input, *, out=None)
    # 2 ** input, element-wise (op `exp2`).
def floor(input, *, out=None)
    # The largest integer value not above each entry (op `floor`).
def floor_divide(input, other, *, out=None)
    # input / other rounded down (op `floor_divide`).
def ge(input, other, *, out=None)
    # input >= other, element-wise (op `ge`).
def gt(input, other, *, out=None)
    # input > other, element-wise (op `gt`).
def imag(input)
    # The imaginary parts of a complex tensor (op `imag`).
def isfinite(input)
    # True where an entry is neither infinite nor NaN (op `isfinite`).
def isin(elements, test_elements, *, assume_unique=False, invert=False)
    # True where an entry of `elements` is in `test_elements` (False with `invert`) (op `isin`).
def isinf(input)
    # True where an entry is +inf or -inf (op `isinf`).
def isnan(input)
    # True where an entry is NaN (op `isnan`).
def le(input, other, *, out=None)
    # input <= other, element-wise (op `le`).
def lerp(input, end, weight, *, out=None)
    # input + weight * (end - input) (op `lerp`).
def log(input, *, out=None)
    # The natural logarithm, element-wise (op `log`).
def log10(input, *, out=None)
    # The base-10 logarithm, element-wise (op `log10`).
def log2(input, *, out=None)
    # The base-2 logarithm, element-wise (op `log2`).
def logical_and(input, other, *, out=None)
    # Both entries non-zero (op `logical_and`).
def logical_not(input, *, out=None)
    # True where an entry is zero (op `logical_not`).
def logical_or(input, other, *, out=None)
    # Either entry non-zero (op `logical_or`).
def logical_xor(input, other, *, out=None)
    # Exactly one entry non-zero (op `logical_xor`).
def lt(input, other, *, out=None)
    # input < other, element-wise (op `lt`).
def maximum(input, other, *, out=None)
    # The larger of the two, element-wise; NaN when either is NaN (op `maximum`).
def minimum(input, other, *, out=None)
    # The smaller of the two, element-wise; NaN when either is NaN (op `minimum`).
def mul(input, other, *, out=None)
    # input * other (op `mul`).
def nan_to_num(input, nan=0.0, posinf=None, neginf=None, *, out=None)
    # NaN replaced by `nan`, +inf by `posinf` and -inf by `neginf`; a bound left None is the largest (or lowest) finite value of the input's dtype, as torch's (op `nan_to_num`).
def ne(input, other, *, out=None)
    # input != other, element-wise (op `ne`).
def neg(input, *, out=None)
    # -input, element-wise (op `neg`).
def pow(input, exponent, *, out=None)
    # input ** exponent (op `pow`).
def real(input)
    # The real parts of a complex tensor; a real tensor as it is (op `real`).
def reciprocal(input, *, out=None)
    # 1 / input, element-wise (op `reciprocal`).
def remainder(input, other, *, out=None)
    # input - floor(input / other) * other: the remainder with the divisor's sign (op `remainder`).
def round(input, *, decimals: "int" = 0, out=None)
    # Each entry rounded to the nearest integer, halves to even (op `round`); `decimals` other than 0 is refused.
def rsqrt(input, *, out=None)
    # 1 / sqrt(input), element-wise (op `rsqrt`).
def sigmoid(input, *, out=None)
    # 1 / (1 + exp(-input)), element-wise (op `sigmoid`).
def sin(input, *, out=None)
    # sin(input), element-wise (op `sin`).
def sqrt(input, *, out=None)
    # The square root, element-wise (op `sqrt`).
def sub(input, other, *, alpha=1, out=None)
    # input - alpha * other (op `sub`).
def tan(input, *, out=None)
    # tan(input), element-wise (op `tan`).
def tanh(input, *, out=None)
    # The hyperbolic tangent, element-wise (op `tanh`).
def trunc(input, *, out=None)
    # Each entry with its fractional part dropped (op `trunc`).
def view_as_complex(input)
    # A float tensor whose last dimension is 2 read as a complex tensor (op `view_as_complex`).
def view_as_real(input)
    # A complex tensor read as a float tensor with a last dimension of 2 (op `view_as_real`).
```

Examples (each line is a case the door test runs against torch 2.14; `a`, `b`, `w`, `i` are tensors of the case's shapes):

```python
nt.abs(a)
nt.angle(a)
nt.bitwise_not(a)
nt.ceil(a)
nt.cos(a)
nt.erf(a)
nt.exp(a)
nt.exp2(a)
nt.floor(a)
nt.imag(a)
nt.real(a)
nt.isfinite(nt.div(a, b))
nt.isinf(nt.div(a, b))
nt.isnan(nt.sqrt(a))
nt.log(a)
nt.logical_not(a)
nt.neg(a)
nt.reciprocal(a)
nt.round(nt.mul(a, 4))
nt.rsqrt(a)
nt.sigmoid(a)
nt.sin(a)
nt.sqrt(a)
nt.tan(a)
nt.tanh(a)
nt.trunc(nt.mul(a, 3))
nt.view_as_real(nt.view_as_complex(a))
nt.view_as_real(a)
nt.add(a, b, alpha=2.5)
nt.add(a, 3)
nt.sub(a, b, alpha=0.5)
nt.mul(a, b)
nt.div(a, b)
nt.div(a, b, rounding_mode='floor')
nt.div(a, b, rounding_mode='trunc')
nt.floor_divide(a, b)
nt.remainder(a, b)
nt.pow(a, b)
nt.pow(a, 2)
nt.maximum(a, b)
nt.minimum(a, b)
nt.eq(a, b)
nt.ne(a, b)
nt.ge(a, b)
nt.gt(a, b)
nt.le(a, b)
nt.lt(a, b)
nt.logical_and(a, b)
nt.logical_or(a, b)
nt.logical_xor(a, b)
nt.bitwise_and(a, b)
nt.bitwise_or(a, b)
nt.bitwise_left_shift(a, b)
nt.bitwise_right_shift(a, b)
nt.view_as_real(nt.complex(a, b))
nt.addcdiv(a, b, c, value=0.5)
nt.addcmul(a, b, c, value=-2.0)
nt.lerp(a, b, 0.3)
nt.clamp(a, -0.5, 0.7)
nt.clamp(a, min=0.1)
nt.clamp(a, max=0.1)
nt.clip(a, -1.0, 1.0)
nt.nan_to_num(nt.div(a, b), nan=7.0)
nt.isin(a, b)
nt.isin(a, b, invert=True)
nt.bucketize(a, nt.sort(b)[0])
nt.bucketize(a, nt.sort(b)[0], right=True)
nt.view_as_real(nt.stft(a, 16, 4, window=w, return_complex=True))
nt.view_as_real(nt.stft(a, 16, 4, window=w, center=False, return_complex=True))
```

#### `nbxtensor`: reduction (`nbxtensor/functional/reduction.py`)

```python
def all(input, dim=None, keepdim=False, *, out=None)
    # True where every entry along `dim` is non-zero (op `all`).
def amax(input, dim=(), keepdim=False, *, out=None)
    # The largest entries along `dim` (every axis when empty), values only (op `amax`).
def any(input, dim=None, keepdim=False, *, out=None)
    # True where some entry along `dim` is non-zero (op `any`).
def argmax(input, dim=None, keepdim=False)
    # The index of the largest entry, of the flattened input when `dim` is None (op `argmax`).
def argmin(input, dim=None, keepdim=False)
    # The index of the smallest entry, of the flattened input when `dim` is None (op `argmin`).
def bincount(input, weights=None, minlength=0)
    # How many times each non-negative integer occurs in a 1-D `input`, at least `minlength` bins, or with `weights` the sum of the weights that fall in each bin (op `bincount`).
def cumsum(input, dim, *, dtype=None, out=None)
    # The running sum along `dim`, in `dtype` when given (op `cumsum`).
def equal(input, other) -> "bool"
    # True when both have the same shape and entries (op `equal`).
def histc(input, bins=100, min=0, max=0, *, out=None)
    # How many entries of a floating point `input` fall in each of `bins` equal bins over [min, max], in `input`'s dtype; `max` itself is in the last bin, an entry outside in none. Equal ends ask for the range of `input` (op `histc`).
def is_nonzero(input) -> "bool"
    # Whether a one-entry tensor's entry is non-zero; refused for any other size (op `is_nonzero`).
def max(input, dim=None, keepdim=False, *, out=None)
    # The largest entry (`dim` None), or (values, indices) along `dim` (ops `max`, `maximum`).
def mean(input, dim=None, keepdim=False, *, dtype=None, out=None)
    # The mean of `input`'s entries along `dim`, computed in `dtype` when given (op `mean`).
def min(input, dim=None, keepdim=False, *, out=None)
    # The smallest entry (`dim` None), or (values, indices) along `dim` (ops `min`, `minimum`).
def nonzero(input, *, out=None, as_tuple=False)
    # The coordinates of the non-zero entries, int64 [count, input.ndim], in row-major order (op `nonzero`).
def norm(input, p="fro", dim=None, keepdim=False, out=None, dtype=None)
    # The 2-norm of `input`'s entries along `dim` ("fro" or 2; other orders are `nbxtensor.linalg.vector_norm`'s), the input cast to `dtype` first when given (op `norm`).
def numel(input) -> "int"
    # The number of entries of `input` (op `numel`).
def prod(input, dim=None, keepdim=False, *, dtype=None)
    # The product of `input`'s entries along one `dim`, or of all of them, the input cast to `dtype` first when given (op `prod`).
def softmax(input, dim, *, dtype=None)
    # exp(input) / sum(exp(input)) along `dim`; the input is cast to `dtype` first when given, as torch's (op `softmax`).
def sort(input, dim=-1, descending=False, *, stable=False, out=None)
    # (values, indices) of `input` sorted along `dim` (op `sort`).
def std(input, dim=None, *, correction=1, keepdim=False, out=None)
    # The standard deviation along `dim`, `correction` subtracted from the count (1: Bessel's) (op `std`).
def sum(input, dim=None, keepdim=False, *, dtype=None)
    # The sum of `input`'s entries along `dim`, accumulated in `dtype` when given (op `sum`).
def trace(input)
    # The sum of a matrix's diagonal (op `trace`).
def var(input, dim=None, *, correction=1, keepdim=False, out=None)
    # The variance along `dim`, `correction` subtracted from the count (1: Bessel's) (op `var`).
```

Examples (each line is a case the door test runs against torch 2.14; `a`, `b`, `w`, `i` are tensors of the case's shapes):

```python
nt.bucketize(a, nt.sort(b)[0])
nt.bucketize(a, nt.sort(b)[0], right=True)
nt.sum(a)
nt.sum(a, 1, keepdim=True)
nt.sum(a, (0, 2))
nt.mean(a, -1)
nt.prod(a, 1)
nt.amax(a, 0)
nt.amax(a)
nt.max(a)
tuple(nt.max(a, 1))
nt.max(a, b)
nt.min(a)
tuple(nt.min(a, 0, keepdim=True))
nt.argmax(a)
nt.argmax(a, 1)
nt.argmin(a, 0, keepdim=True)
nt.all(a)
nt.all(a, 1)
nt.any(a, 0)
nt.std(a, 1)
nt.var(a, 0, correction=0)
nt.norm(a)
nt.norm(a, 2, 1)
nt.cumsum(a, 1)
nt.softmax(a, -1)
tuple(nt.sort(a, 1, descending=True))
nt.bincount(a, minlength=9)
nt.trace(a)
nt.numel(a)
nt.equal(a, a)
nt.histc(a, 8, -1, 1)
nt.nonzero(a)
nt.is_nonzero(a)
nt.atleast_1d(nt.sum(a))
```

#### `nbxtensor`: linear (`nbxtensor/functional/linear.py`)

```python
def addmm(input, mat1, mat2, *, beta=1, alpha=1, contract_half: bool=False, out=None)
    # beta * input + alpha * (mat1 @ mat2) (op `addmm`).
def matmul_add(input, mat1, mat2, *, beta=1, alpha=1, contract_half: bool=False, out=None)
    # Compute `beta * input + alpha * (mat1 @ mat2)` through the backend seam.
def matmul_batched(input, mat2, *, contract_half: bool=False, out_dtype=None, out=None)
    # Compute batched matrix product `[b, n, m] @ [b, m, p]` through the backend seam.
def from_bytes(buffer, dtype, count: int = -1, offset: int = 0, device=None)
    # Create a 1-D tensor of `dtype` from raw bytes in `buffer`.
def addmv(input, mat, vec, *, beta=1, alpha=1, contract_half: bool=False, out=None)
    # beta * input + alpha * (mat @ vec) (op `addmv`).
def addr(input, vec1, vec2, *, beta=1, alpha=1, out=None)
    # beta * input + alpha * the outer product of vec1 and vec2 (op `addr`).
def baddbmm(input, batch1, batch2, *, beta=1, alpha=1, out=None)
    # beta * input + alpha * (batch1 @ batch2), batch by batch (op `baddbmm`).
def bmm(input, mat2, *, contract_half: bool=False, out_dtype=None, out=None)
    # The product of two batches of matrices, [b, n, m] @ [b, m, p] (op `bmm`).
def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, contract_half: bool=False)
    # A 1-D convolution over [N, C, L] (op `conv1d`).
def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, contract_half: bool=False)
    # A 2-D convolution over [N, C, H, W] (op `conv2d`).
def conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1, *, contract_half: bool=False)
    # A 1-D transposed convolution over [N, C, L] (op `conv_transpose1d`).
def conv_transpose2d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1, *, contract_half: bool=False)
    # A 2-D transposed convolution over [N, C, H, W] (op `conv_transpose2d`).
def dot(input, tensor, *, out=None)
    # The dot product of two 1-D tensors (op `dot`).
def matmul(input, other, *, contract_half: bool=False, out=None)
    # The matrix product with torch's broadcasting of batch axes and its 1-D rules (op `matmul`).
def mm(input, mat2, *, contract_half: bool=False, out_dtype=None, out=None)
    # The product of two matrices (op `mm`).
def mv(input, vec, *, contract_half: bool=False, out=None)
    # A matrix times a vector (op `mv`).
def mm_epilogue(input, mat2, *, epilogue="silu", approximate="none", other=None, contract_half: bool=False, out=None)
    # Matrix product of two 2-D tensors with a fused elementwise epilogue (op `mm_epilogue`).
def addmm_epilogue(input, mat1, mat2, *, beta=1, alpha=1, epilogue="silu", approximate="none", other=None, contract_half: bool=False, out=None)
    # Compute `beta * input + alpha * (mat1 @ mat2)` with a fused elementwise epilogue (op `addmm_epilogue`).
def bmm_epilogue(input, mat2, *, epilogue="silu", approximate="none", other=None, contract_half: bool=False, out=None)
    # Batched matrix product `[b, n, m] @ [b, m, p]` with an elementwise epilogue (op `bmm_epilogue`).
```

Examples (each line is a case the door test runs against torch 2.14; `a`, `b`, `w`, `i` are tensors of the case's shapes):

```python
nt.matmul(a, b)
nt.mm(a, b)
nt.bmm(a, b)
nt.mv(a, b)
nt.dot(a, b)
nt.addmm(c, a, b, beta=0.5, alpha=2.0)
nt.addmv(c, a, b, beta=0.5, alpha=2.0)
nt.addr(c, a, b, beta=0.5, alpha=2.0)
nt.baddbmm(c, a, b, beta=0.25, alpha=3.0)
nt.conv1d(a, w, b, stride=2, padding=1)
nt.conv2d(a, w, None, 1, 1, 1, 2)
nt.conv_transpose1d(a, w, b, stride=2, padding=1, output_padding=1)
```

#### `nbxtensor`: shape (`nbxtensor/functional/shape.py`)

```python
def atleast_1d(*tensors)
    # Each tensor with at least one axis (one tensor in: one out) (op `atleast_1d`).
def atleast_2d(*tensors)
    # Each tensor with at least two axes (one tensor in: one out) (op `atleast_2d`).
def broadcast_tensors(*tensors)
    # The tensors expanded to their common broadcast shape, views (op `broadcast_tensors`).
def chunk(input, chunks, dim=0)
    # `input` cut into `chunks` near-equal views along `dim` (the last may be smaller) (op `chunk`).
def clone(input, *, memory_format=None)
    # A copy of `input` in new memory (op `clone`); a `memory_format` is refused.
def concat(tensors, dim=0, *, out=None)
    # `cat`'s other name: the tensors joined along `dim` (op `concat`).
def flatten(input, start_dim=0, end_dim=-1)
    # `input` with axes `start_dim`..`end_dim` merged into one (op `flatten`).
def flip(input, dims)
    # `input` reversed along each axis of `dims` (op `flip`).
def gather(input, dim, index, *, sparse_grad=False, out=None)
    # out[i][j] = input[index[i][j]][j] for dim 0, and so on: entries read along `dim` at `index` (op `gather`).
def index_add(input, dim, index, source, *, alpha=1, out=None)
    # A copy of `input` with alpha * `source`'s slices added at `index` along `dim` (op `index_add`).
def index_select(input, dim, index, *, out=None)
    # The slices of `input` along `dim` at the 1-D `index` (op `index_select`).
def gather_rows(input, dim, index, *, out=None)
    # Select slices of `input` along `dim` at the 1-D `index`.
def movedim(input, source, destination)
    # `input` with axis (or axes) `source` moved to `destination`, a view (op `movedim`).
def narrow(input, dim, start, length)
    # `length` entries of `input` along `dim` from `start`, a view (op `narrow`).
def permute(input, dims)
    # `input` with its axes in the order `dims`, a view (op `permute`).
def pixel_shuffle(input, upscale_factor)
    # [*, C*r*r, H, W] rearranged to [*, C, H*r, W*r], r = `upscale_factor` (op `pixel_shuffle`).
def pixel_unshuffle(input, downscale_factor)
    # [*, C, H*r, W*r] rearranged to [*, C*r*r, H, W], r = `downscale_factor` (op `pixel_unshuffle`).
def repeat_interleave(input, repeats=None, dim=None, *, output_size=None)
    # Each entry of `input` repeated `repeats` times along `dim` (of the flattened input when None); with `input` alone (a 1-D count tensor) the indices 0, 1, ...
def reshape(input, shape)
    # `input`'s entries in `shape` (one axis may be -1), a view where the strides allow (op `reshape`).
def roll(input, shifts, dims=None)
    # `input` rolled by `shifts` along `dims` (of the flattened input when None), wrapping around (op `roll`).
def scatter(input, dim, index, src=None, *, value=None, reduce=None)
    # A copy of `input` with `src`'s entries (or the number `value`) written at `index` along `dim` (ops `scatter`, `full`); `reduce` is refused (`scatter_reduce` is the name that reduces).
def scatter_add(input, dim, index, src)
    # A copy of `input` with `src`'s entries added at `index` along `dim` (op `scatter_add`).
def scatter_reduce(input, dim, index, src, reduce, *, include_self=True)
    # A copy of `input` with `src`'s entries reduced into it at `index` along `dim`: "sum", "prod", "mean", "amax" or "amin", `input`'s own entries counted when `include_self` (op `scatter_reduce`).
def select(input, dim, index)
    # The slice of `input` at `index` along `dim`, that axis removed, a view (op `select`).
def select_scatter(input, src, dim, index)
    # A copy of `input` with `src` written as its slice at `index` along `dim` (op `select_scatter`).
def slice_scatter(input, src, dim=0, start=None, end=None, step=1)
    # A copy of `input` with `src` written over its slice start:end:step along `dim` (op `slice_scatter`).
def split(tensor, split_size_or_sections, dim=0)
    # `tensor` cut along `dim` into views of `split_size_or_sections` entries each (an int; the last may be smaller), or of the listed sizes (ops `split` / `split_with_sizes`).
def squeeze(input, dim=None)
    # `input` without its size-1 axes (only `dim` when given), a view (op `squeeze`).
def t(input)
    # A matrix transposed (a 0-D or 1-D tensor as it is), a view (op `t`).
def tensor_split(input, indices_or_sections, dim=0)
    # `input` cut along `dim` into `indices_or_sections` near-equal views (an int) or at the listed indices (op `tensor_split`).
def transpose(input, dim0, dim1)
    # `input` with axes `dim0` and `dim1` swapped, a view (op `transpose`).
def tril(input, diagonal=0, *, out=None)
    # The lower triangle of the last two axes, from `diagonal` down; the rest zero (op `tril`).
def triu(input, diagonal=0, *, out=None)
    # The upper triangle of the last two axes, from `diagonal` up; the rest zero (op `triu`).
def unbind(input, dim=0)
    # The slices of `input` along `dim`, that axis removed, as a tuple of views (op `unbind`).
def unsqueeze(input, dim)
    # `input` with a size-1 axis inserted at `dim`, a view (op `unsqueeze`).
```

Examples (each line is a case the door test runs against torch 2.14; `a`, `b`, `w`, `i` are tensors of the case's shapes):

```python
nt.reshape(a, (6, -1))
nt.permute(a, (2, 0, 1))
nt.transpose(a, 0, 2)
nt.t(a)
nt.movedim(a, 0, -1)
nt.squeeze(a)
nt.squeeze(a, 1)
nt.unsqueeze(a, 1)
nt.flatten(a, 1)
nt.flip(a, (0, 2))
nt.roll(a, 2, 1)
nt.roll(a, -3)
nt.narrow(a, 1, 1, 3)
nt.select(a, 0, 2)
tuple(nt.chunk(a, 3, 1))
tuple(nt.split(a, 3, 1))
tuple(nt.split(a, [2, 5], 1))
tuple(nt.tensor_split(a, 3, 1))
tuple(nt.unbind(a, 1))
nt.concat([a, b], 1)
nt.atleast_1d(nt.sum(a))
nt.atleast_2d(a)
tuple(nt.broadcast_tensors(a, b))
nt.clone(a)
nt.tril(a, -1)
nt.triu(a, 1)
nt.repeat_interleave(a, 2, 0)
nt.repeat_interleave(a)
nt.pixel_shuffle(a, 2)
nt.pixel_unshuffle(a, 2)
nt.gather(a, 1, i)
nt.index_select(a, 1, i)
nt.index_add(a, 0, i, s, alpha=2.0)
nt.scatter(a, 1, i, s)
nt.scatter(a, 1, i, value=-9.0)
nt.scatter_add(a, 1, i, s)
nt.scatter_reduce(a, 1, i, s, 'amax', include_self=False)
nt.select_scatter(a, s, 0, 1)
nt.slice_scatter(a, s, 1, 1, 5, 2)
```

#### `nbxtensor`: sampling (`nbxtensor/functional/sampling.py`)

```python
def bernoulli(input, *, generator=None, out=None)
    # 0 or 1 per entry, 1 with the probability the entry holds (op `bernoulli`).
def multinomial(input, num_samples, replacement=False, *, generator=None, out=None)
    # `num_samples` indices drawn per row of `input`, each with the probability its weight holds (op `multinomial`).
def manual_seed(seed: int, device=None) -> None
    # Seed the device-resident RNG state [seed mod 2^31, 0] in place (device state only, not run stream/pin).
def is_rng_graph_capturable() -> bool
    # Return True when device RNG draws use the persistent device state without host run-stream or pin overrides.
def device_rng_state(device=None)
    # Return the persistent int64[2] device-resident [seed, offset] tensor for device.
def rand(*size, dtype=None, device=None, out=None)
    # Draw uniform `[0, 1)` random values of `size` from the run stream (op `rand`).
def randn(*size, dtype=None, device=None, out=None)
    # Draw standard normal random values of `size` from the run stream (op `randn`).
def randn_like(input, *, dtype=None, device=None, out=None)
    # Draw standard normal random values with the shape of `input` (op `randn_like`).

class QuantizedWeight             # quantized 2D weight container (mode, data, scale, orig_shape, orig_dtype, group_size, hadamard, pretransposed)
nbxtensor.weight_quant.VALID_WEIGHT_QUANT_MODES: tuple = ("none", "int8", "int4", "int4_hadamard")   # a weight's mode
def parse_weight_quant_mode(mode) -> tuple[str, bool]   # validate and parse "none" | "int8" | "int4" | "int4_hadamard" (refuses 2-bit/int2)
def quantize_weight_2d(tensor, mode="int8", *, group_size=64, hadamard=False) -> QuantizedWeight
def dequantize_weight_2d(qw, *, out_dtype=None) -> Tensor
def quantized_linear(x, weight, bias=None) -> Tensor
def quantized_matmul(a, b) -> Tensor
def quantized_addmm(bias, a, b) -> Tensor
def save_quantized_weight(qw, path) -> Path             # serialize QuantizedWeight to NBXQ1 binary format
def load_quantized_weight(path, *, device="cpu") -> QuantizedWeight
def fused_residual_rms_norm(x, residual, weight=None, eps=1e-6, *, out_dtype=None, weight_dtype=None) -> tuple[Tensor, Tensor]
def fused_swiglu(gate, up) -> Tensor
def fused_geglu(gate, up, *, approximate="none") -> Tensor
def fused_adaln_modulate(x_normed, scale, shift) -> Tensor
    # x_normed * (1 + scale) + shift in one kernel, bit for bit the chain of three ops (scale/shift: [B, C], [B, 1.., C] or [C]);
    # mixed float dtypes promote and round each step as the chain's ops do (a float64 mixed with another is refused).
def apply_token_bitmask(logits, bitmask) -> None
    # Mask disallowed token logits in place from a packed bitmask (op `apply_token_bitmask`).
def outside_nucleus(cumulative, top_p: float)
    # Return boolean mask of sorted tokens outside cumulative probability `top_p` (op `outside_nucleus`).
def penalize_repeats(logits, seen_ids, penalty: float)
    # Apply repetition `penalty` to `logits` at `seen_ids` (op `penalize_repeats`).
```

Examples (each line is a case the door test runs against torch 2.14; `a`, `b`, `w`, `i` are tensors of the case's shapes):

```python
nt.bernoulli(a)
nt.multinomial(a, 1)
```

#### `nbxtensor`: spectral (`nbxtensor/functional/spectral.py`)

```python
def istft(input, n_fft, hop_length=None, win_length=None, window=None, center=True, normalized=False, onesided=None, length=None, return_complex=False)
    # The signal whose spectrogram is `input`, by inverse transform of each frame and windowed overlap-add (op `istft`).
def stft(input, n_fft, hop_length=None, win_length=None, window=None, center=True, pad_mode="reflect", normalized=False, onesided=None, return_complex=None)
    # The complex spectrogram [.., n_fft // 2 + 1, frames] of a real 1-D or 2-D `input` (op `stft`).
```

Examples (each line is a case the door test runs against torch 2.14; `a`, `b`, `w`, `i` are tensors of the case's shapes):

```python
nt.view_as_real(nt.stft(a, 16, 4, window=w, return_complex=True))
nt.view_as_real(nt.stft(a, 16, 4, window=w, center=False, return_complex=True))
nt.istft(nt.stft(a, 16, 4, window=w, return_complex=True), 16, 4, window=w, length=64)
```

#### `nbxtensor`: creation (`nbxtensor/functional/creation.py`)

```python
def empty_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None)
    # A tensor of `input`'s shape (and dtype and device unless given), its entries not set (op `empty_like`).
def full_like(input, fill_value, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None)
    # `fill_value` in `input`'s shape (and dtype and device unless given) (op `full_like`).
def ones_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None)
    # Ones in `input`'s shape (and dtype and device unless given) (op `ones_like`).
def zeros_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=None)
    # Zeros in `input`'s shape (and dtype and device unless given) (op `zeros_like`).
```

Examples (each line is a case the door test runs against torch 2.14; `a`, `b`, `w`, `i` are tensors of the case's shapes):

```python
nt.zeros_like(a)
nt.ones_like(a, dtype=D16)
nt.full_like(a, 2.5)
nt.empty_like(a).shape
```

#### `nbxtensor.nn.functional` (`nbxtensor/nn/functional.py`)

```python
def adaptive_avg_pool2d(input, output_size)
    # The mean over the windows that cut [N, C, H, W] into `output_size` (op `adaptive_avg_pool2d`).
def avg_pool1d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True)
    # The mean over each `kernel_size` window of [N, C, L] or [C, L] (op `avg_pool1d`).
def avg_pool2d(input, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)
    # The mean over each `kernel_size` window of [N, C, H, W] (op `avg_pool2d`).
def batch_norm(input, running_mean, running_var, weight=None, bias=None, training=False, momentum=0.1, eps=1e-05)
    # `input` [N, C, *] normalised per channel by the running statistics (by the batch's own, and the running ones updated, when `training`), then scaled and shifted (op `batch_norm`).
def celu(input, alpha=1.0, inplace=False)
    # max(0, input) + min(0, alpha * (exp(input / alpha) - 1)) (op `celu`).
def conv1d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, contract_half: bool=False)
    # A 1-D convolution over [N, C, L] (op `conv1d`).
def conv2d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, contract_half: bool=False)
    # A 2-D convolution over [N, C, H, W] (op `conv2d`).
def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, contract_half: bool=False)
    # A three-dimensional convolution of `input` (N, C, D, H, W) by `weight` (O, C/groups, kD, kH, kW) (op `convolution`, its five-dimensional route).
def conv_transpose1d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1, *, contract_half: bool=False)
    # A 1-D transposed convolution over [N, C, L] (op `conv_transpose1d`).
def conv_transpose2d(input, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1, *, contract_half: bool=False)
    # A 2-D transposed convolution over [N, C, H, W] (op `conv_transpose2d`).
def dropout(input, p=0.5, training=True, inplace=False)
    # Each entry zeroed with probability `p` and the rest scaled by 1 / (1 - p) when `training`; `input` itself otherwise (op `dropout`).
def elu(input, alpha=1.0, inplace=False)
    # input where positive, alpha * (exp(input) - 1) elsewhere (op `elu`).
def embedding(input, weight, padding_idx=None, max_norm=None, norm_type=2.0, scale_grad_by_freq=False, sparse=False)
    # The rows of `weight` at the indices `input` (op `embedding`); `max_norm` is refused.
def gelu(input, approximate="none")
    # The Gaussian error linear unit, exact ("none") or its tanh approximation ("tanh") (op `gelu`).
def glu(input, dim=-1)
    # The gated linear unit: the first half of `input` along `dim` times sigmoid of the second half (op `glu`).
def group_norm(input, num_groups, weight=None, bias=None, eps=1e-05)
    # `input` [N, C, *] normalised per sample over each of `num_groups` groups of channels, then scaled and shifted per channel (op `group_norm`).
def interpolate(input, size=None, scale_factor=None, mode="nearest", align_corners=None, recompute_scale_factor=None, antialias=False)
    # `input` resampled to `size` or by `scale_factor` in `mode` (op `interpolate`); `recompute_scale_factor` and `antialias` are refused.
def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-05)
    # `input` normalised over its last axes `normalized_shape` (zero mean, unit variance), then scaled by `weight` and shifted by `bias` (op `layer_norm`).
def leaky_relu(input, negative_slope=0.01, inplace=False)
    # input where positive, negative_slope * input elsewhere (op `leaky_relu`).
def prelu(input, weight)
    # input where positive, weight * input elsewhere, `weight` one slope or one for each channel (op `prelu`).
def linear(input, weight, bias=None, *, contract_half: bool=False)
    # input @ weight.T + bias (op `linear`).
def log_softmax(input, dim=None, _stacklevel=3, dtype=None)
    # log(softmax(input)) along `dim`, computed stably, the input cast to `dtype` first when given (op `log_softmax`).
def max_pool2d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)
    # The largest entry of each window of [N, C, H, W], with the flat index of each when `return_indices` (ops `max_pool2d` / `max_pool2d_with_indices`).
def max_pool3d(input, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)
    # The largest entry of each window of [N, C, D, H, W], with the flat index of each when `return_indices` (ops `max_pool3d` / `max_pool3d_with_indices`).
def mish(input, inplace=False)
    # input * tanh(softplus(input)) (op `mish`).
def mse_loss(input, target, size_average=None, reduce=None, reduction="mean", weight=None)
    # The squared difference of `input` and `target`, averaged, summed or per entry by `reduction` (op `mse_loss`); `weight` is refused.
def nll_loss(input, target, weight=None, size_average=None, ignore_index=-100, reduce=None, reduction="mean")
    # The negative log-likelihood of the classes `target` under the log-probabilities `input` (op `nll_loss`).
def normalize(input, p: float = 2.0, dim: int = 1, eps: float = 1e-12, *, out=None)
    # Normalize `input` along `dim` with Lp norm clamped below by `eps`.
def lstm(input, hx, params, has_biases: bool = True, num_layers: int = 1, dropout: float = 0.0, train: bool = False, bidirectional: bool = False, batch_first: bool = False)
    # Run an LSTM layer sequence through the backend seam.
def fused_moe(gate_scores, hidden_states, gate_weights, up_weights, down_weights, top_k: int, num_experts: int, **kwargs)
    # Run a routed SwiGLU mixture-of-experts layer through the backend seam.
def tiled_conv2d(input_tensor, weight, bias, sh_st, sw_st, pad_h, pad_w, dh, dw, groups, tile_factor, *, contract_half: bool=False)
    # Run band-streaming 2D convolution through the backend seam.
def tiled_upsample_conv2d(proxy_or_tensor, weight, bias, stride, padding, dilation, transposed, output_padding, groups, tile_factor, *, contract_half: bool=False)
    # Run fused band-streaming upsample and 2D convolution through the backend seam.
def pad(input, pad: "Sequence[int]", mode: "str" = "constant", value: "float" = 0.0)
    # `input` padded by `pad` (before, after pairs from the last dimension backwards), `mode` "constant", "reflect" or "replicate" (op `pad`).
def pixel_shuffle(input, upscale_factor)
    # [*, C*r*r, H, W] rearranged to [*, C, H*r, W*r], r = `upscale_factor` (op `pixel_shuffle`).
def pixel_unshuffle(input, downscale_factor)
    # [*, C, H*r, W*r] rearranged to [*, C*r*r, H, W], r = `downscale_factor` (op `pixel_unshuffle`).
def relu(input, inplace=False)
    # max(input, 0), element-wise (op `relu`).
def rms_norm(input, normalized_shape, weight=None, eps=None, weight_dtype=None, epsilon=None, out_dtype=None)
    # `input` divided by the root mean square of its last axis, then scaled by `weight` (ops `rms_norm`, `ones`); `eps` None is the input dtype's machine epsilon, as torch's.
def scaled_dot_product_attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False, k_pre_transposed: bool=False, *, contract_half: bool=False)
    # softmax(query @ key.T * scale + mask) @ value, `scale` 1 / sqrt(head size) when None (op `scaled_dot_product_attention`); `enable_gqa` is refused (repeat the key and value heads first).
def selu(input, inplace=False)
    # The scaled exponential linear unit, torch's constants (op `selu`).
def sigmoid(input)
    # 1 / (1 + exp(-input)) (op `sigmoid`).
def silu(input, inplace=False)
    # input * sigmoid(input) (op `silu`).
def softmax(input, dim=None, _stacklevel=3, dtype=None)
    # exp(input) / sum(exp(input)) along `dim`, the input cast to `dtype` first when given (op `softmax`); `dim` is required (torch's implicit choice is deprecated).
def softplus(input, beta=1.0, threshold=20.0)
    # log(1 + exp(beta * input)) / beta, input itself where beta * input > threshold (op `softplus`).
def tanh(input)
    # The hyperbolic tangent (op `tanh`).
def threshold(input, threshold, value, inplace=False)
    # input where input > threshold, `value` elsewhere (op `threshold`).
def unfold(input, kernel_size, dilation=1, padding=0, stride=1)
    # The sliding `kernel_size` blocks of [N, C, H, W] as columns [N, C * kh * kw, L] (op `im2col`).
def fold(input, output_size, kernel_size, dilation=1, padding=0, stride=1)
    # Combine an array of sliding local blocks into a large containing tensor (op `fold`).
```

Examples (each line is a case the door test runs against torch 2.14; `a`, `b`, `w`, `i` are tensors of the case's shapes):

```python
F.relu(a)
F.conv1d(a, w, None, 1, 2, 2)
F.conv3d(a, w, b, 1, 1)
F.conv_transpose1d(a, w, None, 2)
F.pixel_unshuffle(a, 2)
F.leaky_relu(a, 0.2)
F.prelu(a, w)
F.elu(a, 0.7)
F.celu(a, 1.5)
F.selu(a)
F.gelu(a)
F.gelu(a, approximate='tanh')
F.silu(a)
F.mish(a)
F.sigmoid(a)
F.tanh(a)
F.softplus(a, 2.0, 1.0)
F.threshold(a, 0.1, -3.0)
F.glu(a, 1)
F.softmax(a, dim=0)
F.log_softmax(a, dim=1)
F.dropout(a, 0.5, training=False)
F.linear(a, w, b)
F.embedding(i, w)
F.layer_norm(a, (6,), w, b, 1e-5)
F.group_norm(a, 2, w, b)
F.batch_norm(a, m, v, w, b)
F.rms_norm(a, (6,), w, 1e-6)
F.rms_norm(a, [6])
F.avg_pool2d(a, 2, 2, 1, count_include_pad=False)
F.adaptive_avg_pool2d(a, (2, 3))
F.max_pool2d(a, 3, 2, 1)
tuple(F.max_pool2d(a, 2, return_indices=True))
F.max_pool3d(a, 2)
F.interpolate(a, scale_factor=2)
F.interpolate(a, size=(5, 7), mode='bilinear', align_corners=False)
F.unfold(a, 2, padding=1, stride=2)
F.pad(a, (1, 2), value=0.5)
F.conv2d(a, w)
F.pixel_shuffle(a, 2)
F.scaled_dot_product_attention(q, k, v)
F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=0.3)
F.mse_loss(a, b)
F.mse_loss(a, b, reduction='none')
F.nll_loss(F.log_softmax(a, dim=1), t)
F.nll_loss(F.log_softmax(a, dim=1), t, reduction='sum')
def conv3d_chunked(*args, **kwargs)   # Run chunked 3D convolution (no op: chunked conv3d wrapper)
```

### The namespaces: `nbxtensor.memory`, `dtype`, `random`, `io`, `quant`, `interop`

Each package states its names in `__all__` and reads each from the module that defines it the first time it is used.
Below, each namespace's names with the first sentence of their docstring, then an example that calls every one (an illustration: the
calls that need no loaded model run in `tests/test_each_namespace_face_does_what_it_says.py`). A name
only reachable by its module path is the library's machinery: it may change between versions.

#### `nbxtensor.memory`

```python
def set_limit(nbytes, device=None) -> None
    # Hold this process to a card of `nbytes` bytes on `device` (an ordinal; None: every device), or lift the
    # limit (`nbytes` None): the allocator refuses what such a card refuses and its pool parks a fraction of the
    # limit (`DeviceAllocator.set_limit`).
def release_weights(weights: dict) -> bool
    # A loaded weight set released after its devices drain (`memory_pool.release_weights`): True when it was the
    # library's, False and untouched otherwise.
def pin_host_buffer(buffer=None, *, address=None, nbytes=None)
    # Page-lock a host buffer the application already holds (a numpy array, bytes, or `address=`/`nbytes=`) for
    # the device in force: a named `HostPin` (`status`, `pinned`, `device_visible`, `reason`), never an
    # exception on a driver's refusal: the caller keeps the bytes pageable (`host_pin.pin_host_buffer`).
def unpin_host_buffer(pin)
    # Give back what `pin_host_buffer` page-locked: a named `HostPin`, never raised (`host_pin.unpin_host_buffer`).
def gather_and_pin(held)
    # Gather a held piece ({key: (bytes, shape, dtype)}) into one page-aligned host block laid out as an arena,
    # point each entry at its slice, and page-lock the block with one call: a named `HostPin`
    # (`gathered_pin.gather_and_pin`).
def host_tensor_bytes(table, skip=()) -> int
    # The bytes of a weight table's host tensors, keys in `skip` left out (`host_tensors.host_tensor_bytes`).
def pin_host_tensors(table, skip=()) -> int
    # Page-lock a weight table's host tensors in place, keys in `skip` left out; how many were replaced by their
    # pinned twin (`host_tensors.pin_host_tensors`).
def join_weights(held: dict, loaded: dict) -> dict
    # `loaded` with its arenas joined to `held`'s, to update `held` with (`memory_pool.join_weights`).
def bind_tied(weights: dict, param: str, source_weights: dict, source_key: str, *, shape=None, dtype=None)
    # `weights[param]` made the tensor `source_weights[source_key]`: an alias, no copy, the source's arenas kept
    # alive while it is loaded, re-bound by table and key across the tables' `release_weights` and
    # `join_weights`; a missing key, a shape or a dtype that differs refused by name (`tied.bind_tied`).
def tied_params(weights: dict) -> frozenset
    # The entries of a table that are another table's tensor, aliased now or due at the next bind or reload: the
    # ones a loader need not read (`tied.tied_params`).
def weight_bytes(*tables) -> int
    # The bytes the tables hold, each allocation once: a tie 0 while its source is loaded, the arenas it keeps
    # once the source is released (`tied.weight_bytes`).
def pool_enabled() -> bool
    # Whether the allocator parks freed blocks (`pool.parks_freed_blocks`).
def pool_parked_cap_bytes(vendor: str, architecture: str, total_bytes: float) -> int
    # The bytes the pool may keep parked on such a device, 0 unbounded (`pool.parked_cap_bytes`).
def pool_fit_slack(vendor: str, architecture: str) -> float
    # The most the pool hands out beyond a request, as a fraction of it (`pool.fit_slack`).
def bytes_in_use(device_idx=None) -> int
    # Live bytes the allocator handed out on `device_idx` (None: every device).
def bytes_peak(device_idx=None) -> int
    # The highest live bytes the allocator handed out on `device_idx` since its last `reset_bytes_peak` (None:
    # the sum over every device).
def reset_bytes_peak(device_idx=None) -> None
    # Restart `bytes_peak` from the live bytes on `device_idx` (None: every device).
def pool_cached_bytes(device_idx=None) -> int
    # Bytes the pool keeps parked in free blocks on `device_idx` (None: every device); counted in `bytes_in_use`.
def pool_stats() -> dict
    # A copy of the pool's counters since the process began: hits (`exact`, `fit`), `miss`, `flushes`,
    # `evictions` and the bytes they returned.
def blocks_in_use(device_idx=None) -> dict
    # {address: bytes} of every block a tensor holds on `device_idx` (None: every device), the pool's free
    # blocks not in it.
def device_free_bytes(device_idx=None) -> int
    # The driver's free bytes on `device_idx` (None: the current device), the pool's parked bytes included; a
    # refusal raises `DeviceQueryFailed`.
def device_total_bytes(device_idx=None) -> int
    # The device's total memory on `device_idx` (None: the current device); a refusal raises `DeviceQueryFailed`.
def free_memory_mb(index: int)
    # The driver's free memory on device `index`, in MB; a refusal raises `DeviceQueryFailed`.
def driver_bytes_peak()
    # The most one device held at once since the process started (live driver bytes, the pool's cache included);
    # None where the backend keeps no such count.
def host_pinned_allocated() -> int
    # Live bytes of pinned host memory the allocator handed out.
def release_host_pinned() -> int
    # Release all cached unused pinned host buffers back to the backend; returns bytes freed.
def host_pinned_pool_stats() -> dict
    # Counters and byte totals of the default `HostPinnedPool`.
def host_pinned_pool()
    # Return the process-wide default `HostPinnedPool`.
def release_cached(device=None) -> int
    # Every block the pool keeps parked given back to the driver; the bytes freed (0 with the pool off).
def empty_cache(device=None) -> int
    # The blocks the pool keeps parked on `device` (a `Device` or the runtime's ordinal; None: every device)
    # given back to the driver; the bytes freed, 0 with the pool off (`DeviceAllocator.release_cached`).
class AllocatorStats(device: Optional[int], live: int, peak: int, pool_cached: int, host_pinned: int,
        host_pinned_peak: int)
    # One reading of the allocator's counters, plain ints (`memory.stats`): the `device` read (None: every
    # device), its `live` bytes handed out, their `peak` since the last `reset_bytes_peak`, the bytes the pool
    # keeps parked there (`pool_cached`, counted in `live`), and the process's pinned host bytes now and at
    # their highest (`host_pinned`, `host_pinned_peak`).
def stats(device=None) -> AllocatorStats
    # The allocator's counters for `device` (a `Device` or the runtime's ordinal; None: every device) in one
    # record: the same numbers `bytes_in_use`, `bytes_peak`, `pool_cached_bytes`,
    # `host_pinned_allocated` and the pinned peak answer one by one.
def return_to_driver(dev: int) -> None
    # After a card's work ends, its cached free memory back to the driver (the expandable range's free chunks
    # and the pool's free blocks).
def open_window(device_idx: int) -> int
    # Start watching what this process holds from the driver on `device_idx`; a token for `close_window`.
def window_start(token: int)
    # What this process held from the driver when the window `token` opened; None for a token never opened.
def close_window(device_idx: int, token: int)
    # The most this process held from the driver on `device_idx` since `open_window` gave `token`, the window
    # closed; None for a token not open there.
def register_idle_reclaimer(reclaim) -> None
    # `reclaim(dev) -> bytes` called when a malloc on `dev` is refused after the pool's flush, to release memory
    # the application holds idle; registered once.
def weight_arenas()
    # A weight set's memory, to count, allocate and pin (`memory_pool.WeightArenas`).
class TiedWeightsRefused
    # A tie that cannot be made or restored; the message names the entry and why.
class HostPinnedPool(*, alloc_fn: "Optional[Callable[[int], int]]" = None, free_fn: "Optional[Callable[[int],
        None]]" = None, max_pool_bytes: "Optional[int]" = None, min_bucket_bytes: "int" = 4096) -> "None"
    # Thread-safe bucketed cache for page-locked host memory allocations.
class Event(*, enable_timing: "bool" = False, handle: "Optional[int]" = None, _ops: "Any" = None) -> "None"
    # Generic GPU ordering/timing event (equivalent to ``torch.cuda.Event``).
class Stream(device_idx: "Optional[int]" = None, *, handle: "Optional[int]" = None, _ops: "Any" = None) -> "None"
    # Generic GPU execution/copy stream (equivalent to ``torch.cuda.Stream``).
def copy_async(src, dst, *, stream: "Optional[Union[Stream, int]]" = None, non_blocking: "bool" = True, _ops: "Any"
        = None)
    # Copy raw bytes between two ``Tensor`` instances (H2D, D2H, D2D, or H2H).
class PeakSampler(read: "Callable[[], int]", period_s: "float", cache_read: "Optional[Callable[[], int]]" = None)
    # The largest of a device-bytes reading between `start()` and `stop()`, sampled every `period_s` on a thread.
class SlotStore(size: int, num_weights: int = 0, num_inputs: int = 0)
    # O(1) tensor storage via integer-indexed list.
def slot_store(size: int, num_weights: int = 0, num_inputs: int = 0) -> Arena
    # A store of `size` slots laid out [weights | inputs | intermediates].
def end_store_request(store: Arena) -> None
    # A request ended: its inputs and intermediates dropped, the weights kept for the next one.
def release_store(store: Arena) -> None
    # An unload: every device holding one of the store's tensors synchronised (a kernel still queued may read
    # them), then every slot dropped, the weights included.
def store_held_bytes(store: Arena, device_idx: int) -> tuple
    # (weights, the rest): the bytes the store holds on `device_idx`, each allocation counted once.
def store_contents(store: Arena, large: int) -> dict
    # What the store holds, by region, and its intermediates of at least `large` bytes (`Arena.census`).
```

```python
import nbxtensor as nt
from nbxtensor import memory
memory.set_limit(8 << 30)                                   # this process holds at most 8 GiB of the device
x = nt.zeros(1 << 20)
memory.bytes_in_use(), memory.bytes_peak(), memory.reset_bytes_peak()
memory.pool_enabled(), memory.pool_cached_bytes(), memory.pool_stats(), memory.blocks_in_use()
memory.device_free_bytes(), memory.device_total_bytes(), memory.free_memory_mb(0), memory.driver_bytes_peak()
s = memory.stats()                                          # an AllocatorStats: live, peak, pool_cached, host_pinned
memory.empty_cache(), memory.release_cached(), memory.return_to_driver(0)
token = memory.open_window(0); memory.window_start(token); top = memory.close_window(0, token)
sampler = memory.PeakSampler(memory.bytes_in_use, period_s=0.001)
sampler.start(); y = x * 2; peak = sampler.stop()
memory.register_idle_reclaimer(lambda dev: 0)               # called when a malloc is refused after the flush
memory.pool_parked_cap_bytes("apple", "m4", 24e9), memory.pool_fit_slack("apple", "m4")
# host memory: pinned buffers and their pool
pin = memory.pin_host_buffer(bytearray(1 << 20)); memory.unpin_host_buffer(pin)
memory.host_pinned_allocated(), memory.host_pinned_pool_stats(), memory.release_host_pinned()
pool = memory.host_pinned_pool()                   # the process's HostPinnedPool
own = memory.HostPinnedPool(max_pool_bytes=1 << 30)
# streams, events and ordered copies
stream = memory.Stream(); done = memory.Event()
memory.copy_async(nt.zeros(4), nt.ones(4), stream=stream)
# a weight table: its bytes, tied parameters, host tensors pinned, held bytes gathered and placed
table = {"embed.weight": nt.zeros(16, 8)}
memory.weight_bytes(table), memory.host_tensor_bytes(table), memory.pin_host_tensors(table)
memory.bind_tied(table, "head.weight", table, "embed.weight"); memory.tied_params(table)
held = {"w": (bytes(64), (16,), "float32")}
pinned = memory.gather_and_pin(held); placed = memory.join_weights(held, table)
arenas = memory.weight_arenas(); memory.release_weights(table)
# a request's slot store
store = memory.slot_store(1 << 20); memory.store_held_bytes(store, 0); memory.store_contents(store, 1 << 16)
memory.end_store_request(store); memory.release_store(store)   # SlotStore is its type; TiedWeightsRefused its refusal
```

#### `nbxtensor.dtype`

```python
class DType(*values)
    # Enum where members are also (and must be) ints
def parse_dtype(d) -> "DType"
    # Parse dtype from string or DType.
def dtype_size(dtype: "DType") -> "int"
    # The bytes one element of `dtype` takes (the dtype table's width).
def finfo(dtype: "Any") -> "FInfo"
    # The limits of floating `dtype`, every one computed from the table's `bits`, `max`, `digits` and `min_exp`;
    # any other kind, or a float the table states no digits or exponent for, is refused by name.
class FInfo(dtype: "str", bits: "int", eps: "float", max: "float", min: "float", tiny: "float", resolution: "float")
    # A floating dtype's limits, as torch's `finfo` names them: `bits`, `eps` (2^(1-digits): the gap from 1 to
    # the next value), `max`, `min` (-max), `tiny` (the smallest normal value, 2^min_exp; also
    # `smallest_normal`), `resolution` (10^-floor((digits - 1) log10 2)) and the `dtype`'s name.
FloatLimits = FInfo
def kind(dtype: "Any") -> "str"
    # The class of `dtype`: float, int, uint, bool or complex (the table's `kind`).
def canonical_name(dtype: "Any") -> "str"
    # The table's name for `dtype` (not checked against the table: `itemsize` refuses).
def known_dtypes() -> "Tuple[str, ...]"
    # Every dense dtype the table carries, sorted.
def promoted(dtypes: "Sequence[str]") -> "Optional[str]"
    # The dtype every floating input of an op is brought to, or None when no promotion applies: the widest
    # floating dtype among `dtypes` (the first of them in order on a tie), when it is wider than two bytes.
def binary_result(a: "str", b: "str") -> "str"
    # The dtype an element-wise op of two tensors of dtypes `a` and `b` computes and writes in: the Array API
    # standard's type promotion (data-apis.org/array-api, "Type Promotion Rules"), the same whatever the
    # operands' order: within a kind the wider; a signed with an unsigned integer, the signed integer wide
    # enough for both (none holds uint64: refused by name); a real float with a complex, the complex carrying
    # the wider float's precision.
def scalar_result(dtype: "str", scalar) -> "str"
    # The dtype an element-wise op of an array of `dtype` and a Python scalar computes in: the scalar is WEAK,
    # it takes the array's dtype (the Array API standard's "mixing arrays with Python scalars", NumPy's NEP 50)
    #: a bool with a bool array, an int with an integer array when the value fits it (refused by name
    # otherwise: the standard leaves the overflow open, a silent wrap is never taken), an int or a float with a
    # real float array, an int, float or complex with a complex array, a complex with a real float array as the
    # complex of that precision (complex64 for a half float: the table holds no complex32).
def float_math_input(dtype: "str") -> "str"
    # The dtype a floating-math op reads an input of `dtype` at: float32 for an integer or bool input, the
    # input's own dtype otherwise.
class Policy(param: "str" = "float32", compute: "str" = "float32", output: "str" = "float32", float32_ops_half_io:
        "bool" = False, classes: "Tuple[Tuple[str, FrozenSet[str]], ...]" = <factory>)
    # Policy(param: 'str' = 'float32', compute: 'str' = 'float32', output: 'str' = 'float32',
    # float32_ops_half_io: 'bool' = False, classes: 'Tuple[Tuple[str, FrozenSet[str]], ...]' = <factory>)
def get_policy(spec: "str", classes: "Optional[Mapping[str, Sequence[str]]]" = None) -> "Policy"
    # A policy from jmp's spelling: `"params=float32,compute=float16,output=float32"` (also `p=`, `c=`, `o=`,
    # and `"float16"` alone for all three); `classes` replaces the shipped op classes.
class Compute(dtype: "object" = None, native_bf16: "bool" = True, hardware_profile: "object" = None,
        decode_rows_full_precision: "object" = None, graph_dtype: "object" = None)
    # The process's compute settings, read by the kernel wrappers at call time (the module docstring).
def compute() -> "Compute"
    # The process's compute settings now.
def set_compute(**changes) -> "Compute"
    # Replace the settings by a copy with `changes` (the `Compute` fields); returns the record replaced, for the
    # caller to restore (`set_compute(**dataclasses.asdict(previous))`).
def has_native_bf16() -> "bool"
    # `Compute.native_bf16`: whether the device computes bfloat16 natively.
def set_compute_dtype(dt) -> None
    # Set the active compute dtype policy.
def get_compute_dtype() -> "str"
    # Return the active compute dtype policy name.
def attention_operand_alignment(profile: dict)
    # How the profile aligns attention operands of different dtypes (`precision.attention_operands`); none is refused.
def contraction_accumulator_dtype(dtype: str)
    # The dtype the partial results of a split contraction are summed in: float32 for a half, else `dtype` itself.
def saturate_scalar(value: "float", dtype)
    # Saturate a Python scalar to the finite range of `dtype`.
def bf16_bits_to_f32(bits)
    # Decode uint16 bfloat16 bit patterns to float32 NumPy values.
def amp_fp32_output_dtype(compute_dtype: str, graph_dtype: Optional[str], safe: bool, narrowed: bool, built: Optional[str]=None)
    # The output dtype of an op computed in float32 inside a half forward (`dtype.outputs`).
def built_output_dtype_name(record: Optional[Dict[str, Any]])
    # The first output dtype the op's built record states, or None.
def built_output_is_complex(record: Optional[Dict[str, Any]]) -> "bool"
    # Whether the op's built record states a complex output dtype.
```

```python
from nbxtensor import dtype
dtype.parse_dtype("bfloat16") is dtype.DType.bfloat16, dtype.dtype_size(dtype.DType.float16)   # True, 2
dtype.finfo("float16").eps, dtype.kind("int8"), dtype.canonical_name("float32"), dtype.known_dtypes()
dtype.promoted(["float16", "bfloat16"]), dtype.binary_result("int32", "float16")   # 'float32', 'float16'
dtype.scalar_result("float16", 2.5), dtype.float_math_input("int64")               # 'float16', 'float32'
policy = dtype.get_policy("params=float32,compute=bfloat16,output=float32")        # a Policy
dtype.set_compute(dtype="bfloat16"); dtype.compute().dtype; dtype.has_native_bf16()   # Compute is its record
```

#### `nbxtensor.random`

```python
class Generator(seed: "int") -> "None"
    # A seeded MT19937 stream (`algorithm`), its draws in call order.
def mt_randn(seed: int, shape: Iterable[int], dtype: Any = "float32") -> np.ndarray
    # A fresh MT19937 generator seeded with `seed`, its first `prod(shape)` standard normals reshaped.
def set_run_seed(seed)
    # Arm (or disarm with None) the run stream; resets the draw counter and the init-draw generator.
def active() -> bool
    # Whether the run stream is armed (`set_run_seed` with a seed, not None).
def next_seed() -> int
    # Next per-draw kernel seed: splitmix64 of (run_seed, counter), 31-bit.
def next_normal(shape, dtype='float32')
    # The run stream's next standard normals as a float32 numpy array of `shape` (torch's CPU `randn` for the
    # run's seed, continued): the draw of every seeded random op of either engine.
def next_uniform(shape)
    # The run stream's next [0, 1) uniforms as a float32 numpy array of `shape` (torch's CPU `rand`, continued).
def init_draw(shape, dtype='float32')
    # The run's next initial-noise draw as a float32 numpy array of `shape`: the vendor's CPU draw for the
    # run's seed (`nbxtensor/random/mt19937.MT19937`), the same bytes in both engines.
```

```python
from nbxtensor import random
g = random.Generator(42)                                     # one seeded host generator
random.set_run_seed(42); random.active()                     # True: the run's draws follow the seed
noise = random.init_draw((1, 4, 64, 64))                     # the run's initial noise, the vendor's CPU draw
random.next_normal((8,)), random.next_uniform((8,)), random.next_seed()
random.set_run_seed(None)
```

#### `nbxtensor.io`

```python
class Reader(ceiling: "int", start: "Optional[int]" = None)
    # Parallel reads of one process's weight loads, their width grown by their own measure (`Growth`) up to `ceiling`.
class Growth(ceiling: "int", start: "Optional[int]" = None)
    # The width rule, alone: one in flight first; after a width's measure, twice the width (never past
    # `ceiling`) while that measure is the best so far; else settled on the best width measured.
def constant_array(raw: "bytes", stored: "str", shape: "Sequence[int]", compute: "str", stores_fp64: "bool") ->
        "Tuple[np.ndarray, Optional[DType]]"
    # `raw` (elements of the `stored` dtype, row-major `shape`) as the contiguous host array of the dtype
    # `constant_load_dtype(stored, compute, stores_fp64)` names, and the dtype its BITS are when numpy cannot
    # name it (bfloat16 kept as bfloat16 travels as uint16: pass it to `Tensor.from_numpy(dtype=)`), else
    # None.
def archived_storage(blob: "bytes") -> "Optional[bytes]"
    # The bytes of the first storage of a `torch.save` archive (its first `archive/data/` member); None when the
    # archive holds no storage.
class StoredConstant(raw: "memoryview", dtype: "str", shape: "Tuple[int, ...]")
    # One constant as a safetensors file stores it: its raw bytes, the dtype they are, its shape.
def read_stored_constants(path, keys: "Optional[Iterable[str]]" = None) -> "Dict[str, StoredConstant]"
    # {key: StoredConstant} for `keys` of the safetensors file at `path` (all when None), read in ONE positioned
    # read of the range that covers them; a missing key, an unknown dtype code or a short file is refused by name.
def read_pickled_tensors(path) -> "Dict[str, StoredConstant]"
    # {name: StoredConstant} of a file `torch.save` wrote, in its archive or its older stream, one tensor alone under
    # the name "": a file that names anything but a tensor is refused by that name, and nothing it says is ever run.
def read_seconds(directory, nbytes: "int", sample: "int" = 256 << 20) -> "float"
    # Measure parallel read throughput and estimate seconds to read `nbytes`.
def read_safetensors(path, keys=None, device="cpu", *, reader, chunk_bytes: "int", slots: "int", hold_as=None) ->
        "Dict[str, Tensor]"
    # The tensors of a safetensors file read by positioned reads, never a mapping: on the host as views of their
    # run's buffer, to a card through a ring of `slots` page-locked slots with non-blocking uploads, straight into a
    # unified card's bytes (`nbxtensor.io.direct`).
```

```python
from nbxtensor import io
reader = io.Reader(ceiling=8)                                # parallel reads, width grown up to 8 (Growth: the rule)
weights = io.read_safetensors("shard_000.safetensors", device="cuda:0", reader=reader, chunk_bytes=64 << 20, slots=2)
array, dt = io.constant_array(raw_bytes, "bfloat16", (4, 4), "float32", stores_fp64=False)
blob = io.archived_storage(open("constant.pt", "rb").read())
stored = io.read_stored_constants("components/text_encoder/constants.safetensors")   # one read, every constant
c = stored["c_rotary"]; array, dt = io.constant_array(c.raw, c.dtype, c.shape, "float16", stores_fp64=False)
voice = io.read_pickled_tensors("voice.pt")[""]                                       # a torch.save file, never run
```

#### `nbxtensor.quant`

```python
class QuantizedTensor(qweight: Tensor, scales: Tensor, qmins: Tensor, logical_shape: Tuple[int, int],
        transposed: bool = False)
    # int4-g128-asym weight triplet under one graph-facing handle.
def assemble_quantized(weights: dict) -> int
    # Fold `.qweight`/`.scales`/`.qmins` triplets in a loaded weights dict into QuantizedTensor entries under
    # the graph key `<base>.weight`.
```

```python
from nbxtensor import quant
quant.assemble_quantized(weights)     # every `.qweight` / `.scales` / `.qmins` triplet becomes one QuantizedTensor
STORAGE_LEAVES: tuple
    # the leaves an encoded `X.weight` is stored under: packed values, per-group scales, per-group minimums
```

#### `nbxtensor.interop`

```python
def from_dlpack(obj: "Any", device: "Optional[Any]" = None)
    # A Tensor of the elements `obj` exports through DLPack (`obj.__dlpack__()`).
def copy_to_address(tensor, address: int) -> None
    # The tensor's values, in C order, copied into device memory at `address`, a buffer another library
    # allocated on the same heap and device with room for them (a strided view is made contiguous first).
def host_bytes(tensor) -> bytearray
    # The tensor's values, in C order, as host bytes (read through the host when the tensor is on a device).
```

```python
from nbxtensor import interop
t = interop.from_dlpack(numpy_array)                         # another library's array, through DLPack
interop.host_bytes(t); interop.copy_to_address(t, address)   # host bytes; a copy into a buffer it allocated
```

#### `nbxtensor.tuning`

```python
def math_attention_cost(q, k, v, mask=None, is_causal=False, native_bf16=None, force_accum=None, head_dim_ok=True, contract_half: bool=False, unit=None)
    # Estimate memory and compute cost for unfused math attention.
def chunked_math_attention_cost(q, k, v, chunk_rows, mask=None, is_causal=False, native_bf16=None, force_accum=None, contract_half: bool=False, unit=None)
    # Estimate memory and compute cost for row-chunked math attention.
def conv3d_cost(x, w, stride=1, padding=0, dilation=1, groups=1, bias=False, out_dtype=None, unit=None, contract_half: bool=False)
    # Estimate workspace and output cost for a 3D convolution.
def conv3d_chunked_cost(x, w, stride=1, padding=0, dilation=1, groups=1, bias=False, out_dtype=None, unit=None, contract_half: bool=False)
    # Estimate workspace and output cost for a 3D convolution run in chunks of output frames.
def copied_operands(op, operands, transposed=False, over=None, shape=None) -> "Tuple[int, ...]"
    # The positions of the operands (`OperandSpec`s) an ATen op copies to one row-major run before it reads them:
    # copied_operands("aten::softmax", [OperandSpec((4, 8), (1, 4), "float16")], over=[-1])  ->  (0,)
def writes_in_its_copy(op) -> bool
    # Whether the op writes its result in the copy it makes of its first operand, when both have one width (rms_norm).
def result_strides(op, x, shape=None, **asked) -> "Optional[Tuple[int, ...]]"
    # The strides of the op's result when they follow its operand's own (an element-wise function of a permuted operand, a view):
    # result_strides("aten::transpose", OperandSpec((4, 8), (8, 1), "float16"), (8, 4), dim0=0, dim1=1)  ->  (1, 8)
def registered_kernels() -> "List[str]"
    # Return sorted names of all autotuned kernels loaded in the process.
def configs_for(kernel_name: str) -> "List[Dict[str, Any]]"
    # Return candidate configuration dictionaries for a registered kernel.
def launch_key(key: tuple) -> "str"
    # Format a tuning launch key tuple into its canonical certificate string.
def active_hardware() -> "Optional[Tuple[str, str]]"
    # Return `(vendor, name)` for the active hardware description, or None.
def bind_hardware(hardware: "Any")
    # Bind `hardware` as the active hardware description for the current scope.
def certifying(on: "Optional[bool]" = None) -> "bool"
    # Query or toggle certification sweep mode.
def oracles()
    # Return the float64 reference oracle module used for kernel verification.
def read_seconds(directory, nbytes: int, sample: int = 256 << 20) -> "float"
    # Measure parallel read throughput and estimate seconds to read `nbytes`.
def reset_run_caches() -> "None"
    # Clear per-run op and dtype widening caches at request start.
def resolve_op(op_name: str)
    # Resolve a canonical or graph operation name through the backend seam.
def measure_ms(fn, warmup: int = 25, rep: int = 100) -> "float"
    # Measure median execution time of `fn` in milliseconds.
def bench_flush_to_allocate() -> "int"
    # Bytes the next timed bench allocates for its cache flush on the current device: 0 once it holds its scratch.
```

```python
from nbxtensor import tuning
with tuning.bind_hardware(hardware):
    kernels = tuning.registered_kernels()
BroadcastClonePyroxy: type
    # what an engine's intercepted clone of a broadcast view returns: the view itself and its broadcast axes, for the
    # pixel shuffle that reads through it
ChainSentinel: type
    # what a fused residual chain's inner ops return: a shape, dtype and device with no data; the merge reads the
    # chain's output
FusionUpsampleProxy: type
    # what an intercepted upsample returns: its input and its scales, for the convolution that reads through it
TileBlend: type   # the whole a set of overlapping tiles' results is crossfaded into (`nbxtensor.ops.tiles`)
axis_slices: module   # slices of one axis read and written as views (`nbxtensor.ops.axis_slices`)
```

#### `nbxtensor.device` and `nbxtensor.inspect` additions

```python
def gpu_backend() -> "str"                     # Return the active GPU backend kind name.
def set_cpu_threads(threads: "int") -> "None"  # Set the worker thread count for the CPU backend pool.
def host_values(tensor, *args, **kwargs)       # Read a tensor's values onto the host as a NumPy array for diagnostics.
```

#### `nbxtensor.tuning`, `nn.functional`, `random`, `dtype`, `memory` engine doors

```python
# nbxtensor.tuning
def unit_flash_takes(q_dtype, k_dtype, head_dim: int, unit=None) -> "bool"
def sdpa_route(*args, **kwargs)
def seed_autotune() -> "int"
def capture_autotune() -> "int"
# nbxtensor.nn.functional
def pool_hidden(hidden, mask, kind: str)
def gated_delta_rule(*args, **kwargs)
def group_norm_statistics(x, num_groups: int, eps: float)
def group_norm_apply(x, weight, bias, num_groups: int, mean, rstd)
# nbxtensor.random
SeededDrawStream, seeded_gaussian, draw_from_probabilities, draw_from_masked_logits, apply_repetition_penalty
pinned_seed, pinned_normal
# nbxtensor.dtype
itemsize
# nbxtensor.memory
release_flow_memory, break_aliases, parse_device_idx, parse_device_idxs, needs_move, transfer_tensor
StepStabilizer, ExpertSlotStore, HeldExperts, HostSpill, HostPages, DeferredFrees
KV_STAGE_BYTES, kv_stage_bytes
VALID_KV_QUANT_MODES: tuple   # what `kv_quant` may be: "none", "int8", "int4_asymmetric", "fp8"
arena_layout, tensor_nbytes, keys_seq_major, one_head_per_group, held_ids, chunk_rows
host_memory_state, oom_advice
# nbxtensor.tuning (batch 3)
arch_fingerprint, launch_keys, tiling_sizes, certified, matrix_unit, OperandSpec
# nbxtensor.device (batch 3)
set_fp64_support, backend_kernels_read_data_ptr, device_label, invalidate_device_cache
is_apple_silicon, cpu_backend_installed, prewarm_compiler, device_facts, device_files
# nbxtensor.io (batch 3)
ShardMaps, advise_no_cache, can_drop_pages, SF_DTYPE_INFO, mapped_view, fp16_range_scan
load_to_pinned_host, held_form, place_in_arena, place_held, convert_into
read_safetensors, ShardLayout, coalesce, read_bound, direct_storage_status
# nbxtensor.tuning (batch 4)
autotune_bucket, autotune_cache, autotune_harness, autotune_settings, launch_observer, declare_proof_cards, export_ew_proofs, kernel_qual
def export_ew_proofs(kept_path, shipped_path) -> str   # merge kept ew proofs into a shipped table; TileUnproven on a disagreeing variant; CLI python -m nbxtensor.tuning export-ew-proofs
def autotuners() -> "Dict[str, Any]"                                 # Return {kernel_qual: Autotuner} for every registered autotuned kernel loaded.
def autotuner(kernel_qual_name: str) -> "Any"                         # Return the registered Autotuner for kernel_qual_name; raises KeyError if not loaded.
def hardware_file() -> "Dict[str, Any]"                               # Return the active device-file dictionary ({} when none matched).
def bind_hardware_file(file_or_dict, *, exact: bool = True)           # Context manager binding a device-file YAML path or dict for autotune ladders.
def without_matrix_unit() -> "Iterator[None]"                           # Context manager temporarily suppressing the active matrix unit.
class SdpaMathBudget(NamedTuple)                                      # Chunked math-attention budget: (scores_budget_bytes, min_chunk_rows, max_chunks).
def sdpa_math_budget(device_idx: Optional[int] = None) -> "SdpaMathBudget"  # Return the SDPA math-attention budget for device_idx (or current device).
def certified.entries(vendor: str, profile: str, kernel_qual: str, dtype: str, tuner=None) -> "Optional[Dict[str, Dict]]"  # Return the certified entries dict for (vendor, profile, kernel_qual, dtype), or None when absent.
def certified.variant_slot(memory_class: int) -> "str"                # Return the certified variant slot name for a VRAM memory class.
def autotune_cache.artifact_path() -> "Optional[Path]"                # Return the Path of the process replay artifact, or None when unavailable.
# nbxtensor.nn.functional (batch 4)
TileBlend, tile_starts, tile_window, add_inplace, make_upsample_proxy_interceptor
BroadcastClonePyroxy, FusionUpsampleProxy, pair, ChainSentinel, resolve_chain_weights
band_streamed_chain, l2_normalize, axis_slices
def gated_delta_rule_shapes(q, k, v, g, beta, state=None) -> "tuple"  # Validate and return (B, L, Hk, Hv, dk, dv) for the serial scan.
def gated_delta_rule_dtypes(q, k, v, g, beta, state, compute_dtype)  # Validate and return the resolved compute DType for the serial scan.
def gated_delta_rule_scan(q, k, v, g, beta, state=None, *, qk_l2norm: bool, eps: float, scale: float, compute_dtype)  # Run the serial gated-delta-rule scan directly and return (o, state_out).
# nbxtensor.device (batch 4)
install_help, cpu_backend, metal_backend, backend_floor, level_zero, device_names
process_memory, device_measure, install_metal, runtime
# nbxtensor.memory (batch 4)
shadow_launch, spill_bytes_per_position, kv_host_tier, KVSession, block_upload, pool_simulate
# nbxtensor.dtype & nbxtensor (batch 4)
constant_load_dtype, contraction_accumulator_bytes, shape
# batch 5 (final 8 engine doors)
cpu_blas, host_measure, frozen_plan, install_launcher, conv3d_chunked, STORAGE_LEAVES, cold_read_gbps, evict
# top-level & memory submodules
device, kernel_names, chunk_rule, paged_kv, policy, safetensors
```

#### `nbxtensor.errors`

```python
class OutOfDeviceMemory(RuntimeError)       # Device allocator could not honor a request after drain and retry.
class DeviceQueryFailed(RuntimeError)       # A device query the runtime refused.
class DeviceUnreadable(DeviceQueryFailed)   # Driver memory read returned 0/0 (no context), never an OOM.
class BackendUnavailable(RuntimeError)      # Requested backend or its bindings are not usable on this host.
class TiedWeightsRefused(ValueError)        # A tied-weight binding or restore cannot be made.
class ExtentImpossible(RuntimeError)        # An op would produce a tensor with an impossible extent.
class DeviceNotNamed(ValueError)            # Argument names no valid library device.
class TargetNotDeclarable(ValueError)       # `declare_target` received an unsupported maker or capability string.
class NoGpuRuntime(RuntimeError)            # No GPU runtime library loads and no device probe answers.
class ShardsRefused(ValueError)             # A shard declaration the library refuses to build.
class UnusableDistribution(ValueError)      # Logits cannot be sampled (NaN, +inf, or all -inf).
class KeyTooLargeForClass(RuntimeError)     # Key operands and output exceed the certified capacity class.
class UnreadableKey(ValueError)             # A certificate key could not be parsed.
class KeyNotCertified(RuntimeError)         # No certified entry serves this key.
class TileUnproven(RuntimeError)            # Candidate tile failed numerical or runtime verification.
class NotSynthesisable(RuntimeError)        # Kernel inputs cannot be synthesized for screening.
class WideNotProvable(RuntimeError)         # Reference float64 verification could not be proved.
class ProofCouldNotRun(RuntimeError)        # Verification harness could not execute the candidate.
class DeviceFault(RuntimeError)             # Kernel or device execution raised a hardware fault.
class ShapeRefused(ValueError)              # Tensor shape violates an op's contract.
class DTypeRefused(TypeError)               # Tensor dtype violates an op's contract.
class DeviceRefused(ValueError)             # Tensor device violates an op's contract.
class NotOnThisBackend(NotImplementedError) # Operation is not implemented on the active backend.
class LaunchTooWide(RuntimeError)
    # A launch whose grid does not fit the counters its backend's dispatch carries: a group count, or a work-item
    # position along one axis, past the width of its type (`launcher.grid_refusal`)
class ReadRefused(ValueError)
    # A safetensors file, or a read of it, the direct reader will not make (`nbxtensor.io.direct`); the message names
    # the file, the tensor and what is wrong: a range outside the payload or not its shape's size, an overlap, a dtype
    # code the format table lacks, a truncated file, a read size or ring depth that is not a positive integer, a held
    # dtype that is not a DType or that the stored one has no conversion to
class ClosedEventRefused(ValueError)
    # An event handle 0 (an event closed or never created) handed to record, wait or synchronize: waiting on it would
    # order nothing, so the host could read bytes the device has not written yet
class HostViewRefused(ValueError)
    # A host view (`Tensor.host_view`) asked of a tensor the host cannot read in place: on a backend whose device
    # addresses are not host addresses, or a strided tensor (its elements are not one run)
```

#### Backend FFI op-name list (291 fixed ops)

Every public operation reaches its implementation through `nbxtensor._impl.backend.execute(op_name, ...)` using plain-data `TensorDesc(ptr, shape, strides, dtype, device)` descriptors and scalar/tuple parameters so a Rust driver backend maps 1-to-1 without changing any public signature. Fixed op names:

```text
_fft_c2c, _fft_c2r, _fft_r2c, _local_scalar_dense, _log_softmax, _safe_softmax, _scaled_dot_product_attention,
_scaled_dot_product_cudnn_attention, _scaled_dot_product_efficient_attention, _scaled_dot_product_flash_attention,
_scaled_dot_product_flash_attention_for_cpu, _softmax, _to_copy, _unsafe_view, _upsample_nearest_exact1d,
_upsample_nearest_exact2d, _weight_norm, _weight_norm_interface, abs, adaptive_avg_pool2d, add, addcdiv, addcmul,
addmm, addmm_epilogue, addmv, addr, alias, all, amax, angle, any, apply_token_bitmask, arange, argmax, argmin,
as_strided, atleast_1d, atleast_2d, avg_pool1d, avg_pool2d, baddbmm, batch_norm, bernoulli, bfloat16, bincount,
bitwise_and, bitwise_left_shift, bitwise_not, bitwise_or, bitwise_right_shift, bmm, bmm_epilogue, broadcast_tensors,
bucketize, cat, ceil, celu, chunk, clamp, clamp_min, clip, clone, col2im, complex, concat, constant_pad_nd,
contiguous, conv1d, conv2d, conv_depthwise2d, conv_transpose1d, conv_transpose2d, convolution, copy, copy_, cos,
cross_entropy_loss, cudnn_batch_norm, cumsum, depthwise_conv2d, detach, dim, div, dot, dropout, elu, embedding, empty,
empty_like, eq, equal, erf, exp, exp2, expand, expand_as, fft_irfft, fft_rfft, fill, fill_, flatten, flip, float,
floor, floor_divide, fold, full, full_like, fused_moe, gated_delta_rule, gather, ge, gelu, glu, grid_sampler_2d,
group_norm, group_norm_apply, group_norm_statistics, gt, half, hardsigmoid, hardswish, im2col, imag, index, index_add,
index_put, index_put_, index_select, int, interpolate, is_contiguous, is_nonzero, isfinite, isin, isinf, isnan, istft,
item, layer_norm, le, leaky_relu, lerp, lift_fresh, linalg_norm, linalg_vector_norm, linear, linspace, log,
log10, log2, log_sigmoid, log_softmax, logical_and, logical_not, logical_or, logical_xor, long, lstm, lt, masked_fill,
masked_scatter, matmul, max, max_pool2d, max_pool2d_with_indices, max_pool3d, max_pool3d_with_indices, maximum, mean,
min, minimum, mish, mm, mm_epilogue, movedim, mse_loss, mul, multinomial, mv, nan_to_num, narrow, native_batch_norm,
native_dropout, native_group_norm, native_layer_norm, ne, neg, new_empty, new_ones, new_zeros, nll_loss, norm, normal,
normalize, numel, ones, ones_like, outside_nucleus, pad, penalize_repeats, permute, pixel_shuffle, pixel_unshuffle,
pool_hidden, pow, prelu, prod, rand, rand_like, randn, randn_like, real, reciprocal, reflection_pad1d, reflection_pad2d,
reflection_pad3d, relu, remainder, repeat, repeat_interleave, replication_pad1d, replication_pad2d, replication_pad3d,
reshape, reshape_as, rms_norm, roll, rope_fused, round, rsqrt, rsub, scalar_tensor, scaled_dot_product_attention,
scatter, scatter_add, scatter_reduce, select, select_scatter, selu, sigmoid, silu, sin, size, slice, slice_scatter,
softmax, softplus, sort, split, split_with_sizes, sqrt, squeeze, stack, std, stft, stride, sub, sum, swiglu_fused, t,
tan, tanh, tensor_split, threshold, tiled_conv2d, tiled_upsample_conv2d, to, topk, trace, transpose, tril, triu,
trunc, type_as, unbind, unfold, unfold_backward, uniform, unsqueeze, upsample_bilinear2d, upsample_linear1d,
upsample_nearest1d, upsample_nearest2d, upsample_nearest3d, var, view, view_as, view_as_complex, view_as_real, where,
zeros, zeros_like
```

#### `nbxtensor.shape` and `nbxtensor.Device`

Integers in, integers out (section 3 lists each function):

```python
from nbxtensor import shape, Device
shape.contiguous_strides((2, 3, 4))                      # (12, 4, 1)
shape.is_contiguous((2, 3), (3, 1))                      # True
shape.is_one_run((2, 3), (1, 2))                         # True: a permute of a contiguous tensor
shape.view_strides((2, 3, 4), (12, 4, 1), (6, 4))        # [4, 1]; None when no view exists
shape.broadcast_shapes((2, 1), (1, 3))                   # (2, 3)
shape.broadcast_strides((3,), (1,), (2, 3))              # ((2, 3), (0, 1))
shape.slice_bounds(2, None, 10)                          # (2, 10)
shape.max_linear_offset((2, 3), (3, 1))                  # 5
Device("metal", 0) == Device.parse("metal:0")            # True
```

## 1. Plain data at the edges

| concept | Python v1 | Rust v2 | today |
|---|---|---|---|
| dtype | `nbxtensor.DType`, an `IntEnum` whose values never change | `#[repr(u8)] enum DType` | `DType` (kernels/nbx_tensor.py:174) |
| shape | `tuple[int, ...]` | `&[i64]` | tuples everywhere |
| strides | `tuple[int, ...]`, in **elements** | `&[i64]` | `_strides` slot (nbx_tensor.py:3227) |
| device | `nbxtensor.Device(kind: str, index: int)`, frozen; kind is `"cuda"`, `"hip"`, `"metal"`, `"xpu"` or `"cpu"` | `struct Device { kind: DeviceKind, index: u32 }` | strings `"cuda:0"`, plus `.device` returning the tensor itself (nbx_tensor.py:3338) |
| bytes, offsets | `int` | `u64` / `i64` | ints |
| pointer | `int` (device address) | `u64` | `data_ptr()` |
| stream, event | `int` handles | `u64` | `DeviceAllocator.create_stream / create_event` |
| op description | `dict` of plain values (op name, attribute names to ints, floats, bools, tuples, DType) | `struct OpDesc` | graph.json `attributes`, resolved by the engine |

The library never reads a NeuroBrix profile, a family file or a model name (rule 3). Device facts reach
it as plain values: a `Capabilities` record, a matrix-unit description `dict`.

### `nbxtensor`: the functional names of the separation's second lot (`nbxtensor/functional/creation.py`), each one call of the op map

Re-exported at the top level and resolved at first use (`import nbxtensor` opens no runtime). Arguments are torch's
where torch has the function; `device` is a `Device`, its text ("metal:0") or the runtime's ordinal (None: the
current device); "cpu" and a backend other than the one in force are refused (`DeviceNotNamed`).

```python
def tensor(data, dtype=None, device=None) -> Tensor       # (`nbxtensor.tensor` is also the submodule holding
    # Tensor: the module is callable, its call is this function) a copy of a scalar, nested list or NumPy array; Python
    # data takes torch's dtype (bool, int64, float32, complex64); bfloat16 / float8 reached from float32 by the cast
def from_numpy(arr, device=None, dtype=None) -> Tensor    # wrap/copy NumPy array; device="cpu" shares contiguous host memory without a GPU runtime
def zeros(*size, dtype=None, device=None) -> Tensor       # op `zeros` (float32 unless dtype)
def ones(*size, dtype=None, device=None) -> Tensor        # op `ones`
def empty(*size, dtype=None, device=None) -> Tensor       # op `empty`: values are whatever the memory held
def full(size, fill_value, dtype=None, device=None) -> Tensor   # op `full`; dtype of the value as torch's
def arange(start, end=None, step=1, dtype=None, device=None) -> Tensor   # op `arange` (int64 for int bounds)
def cat(tensors, dim=0) -> Tensor                         # op `cat`
    # every size but `dim`'s is the same, or the join is refused; a tensor of shape (0,) adds nothing
def stack(tensors, dim=0) -> Tensor                       # op `stack`
def where(condition, input, other) -> Tensor              # op `where`, broadcast
def topk(input, k, dim=-1, largest=True, sorted=True) -> (Tensor, Tensor)   # op `topk`: (values, indices)
def pad(input, pad, mode="constant", value=0.0) -> Tensor # op `pad` (constant, reflect, replicate)
def frombuffer(buffer, dtype, count=-1, offset=0, device=None) -> Tensor   # the bytes copied, read as `dtype`
def quantile(input, q: float, dim=None, keepdim=False) -> Tensor
    # torch's linear interpolation: op `sort`, the rank q*(n-1) in the input's dtype, op `lerp` between the two
    # neighbours (the last rounding is lerp's, as torch's own backends differ there); NaN in a slice answers NaN;
    # float32 / float64 only
def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1, *, contract_half: bool=False) -> Tensor   # op `convolution`
def finfo(dtype) -> FInfo                                    # `dtype.itemsize.finfo`
# nbxtensor.linalg (`nbxtensor/linalg.py`)
def norm(x, ord=None, dim=None, keepdim=False, dtype=None) -> Tensor   # op `linalg_norm`
def vector_norm(x, ord=2.0, dim=None, keepdim=False) -> Tensor   # op `linalg_vector_norm`
```

## 2. `nbxtensor.dtype`: the one table

The dense entries of `config/dtypes.yml` move into the library as its data file. Its two readers,
`triton/itemsize.py` and the `_DTYPE_SIZES` dict in kernels/nbx_tensor.py:192, become one module.
Both engine branches read this module; the engine keeps no reader of its own (its PyTorch-branch mirror left 2026-10-29).

```python
class DType(IntEnum):        # values frozen; new members are appended, never renumbered
    float16 = 0; bfloat16 = 1; float32 = 2; float64 = 3
    int8 = 4; int16 = 5; int32 = 6; int64 = 7; uint8 = 8; bool = 9
    complex64 = 10; complex128 = 11
    # appended in M2 from the table: uint16 = 12, uint32 = 13, uint64 = 14,
    # float8_e4m3fn = 15, float8_e5m2 = 16

def dtype(name: str) -> DType            # canonical name or a table alias ("fp16", "bf16", "int1"); else ValueError naming the table
def name(dt: DType) -> str               # "float16" … ; `bool`, never `bool_`
def itemsize(dt: DType) -> int           # bytes per element (triton/itemsize.py:80 itemsize)
def is_floating(dt: DType) -> bool       # nbx_tensor.py:240 _FLOATING_DTYPES
def is_complex(dt: DType) -> bool        # nbx_tensor.py:303
def key_name(dt: DType) -> str           # the launch-key spelling ("fp16"); launch_keys.py:49 tag
def from_safetensors(code: str) -> DType # itemsize.py from_safetensors
def storage_dtype(dt: DType, stores_fp64: bool) -> DType   # itemsize.py storage_dtype (the table's without_fp64)
def representation_bytes(enc: str, numel: int, split: bool = False) -> int  # dense, hi+lo split, packed (itemsize.py)
def finite_max(dt: DType) -> float       # triton/dtype.py:136 _HALF_MAX, extended to every floating dtype from the table
def saturate(value: float, dt: DType) -> float    # triton/dtype.py:139 saturate_scalar
def promote(dts: Sequence[DType]) -> DType        # the ONE promotion rule (below)
def accumulator(dt: DType) -> DType      # triton/dtype.py:280 contraction_accumulator_dtype
```

**Promotion.** Today there are two rules. `TritonDtypeEngine._wrap_promote` (triton/dtype.py:1069) takes
the widest floating input, but only when that input is wider than 2 bytes. `wrappers._promote_int_unary`
(kernels/wrappers.py:944) turns an integer or bool input of a float-math unary into float32. The v1
`promote(dts)` keeps both and nothing else:

- floats present and the widest is wider than 2 bytes: return that widest float;
- floats present, all 2 bytes wide: no change (the AMP policy chooses);
- no float present and the op is float-math: float32.

Whether an op is float-math stays policy, held by the engine's AMP op sets. The library takes it as an
argument: `promote(dts, float_math: bool)`.

**Host conversions: `nbxtensor.dtype.convert`, one module in place of three copies.** The three copies
today are nbx_tensor.py:245,276, kernels/autotune_certify.py:269,302 and triton/weight_loader.py:110.

```python
def f32_to_bf16_bits(a: np.ndarray, *, chunk_bytes: int) -> np.ndarray   # round to nearest, ties to even; NaN stays a quiet NaN (nbx_tensor.py:276 = autotune_certify.py:269)
def bf16_bits_to_f32(bits: np.ndarray) -> np.ndarray                     # exact widening (autotune_certify.py:302; the void-carrier decode of nbx_tensor.py:245 becomes a view to uint16 at the call)
def bf16_bits_to_f16(bits: np.ndarray, *, workers: int) -> np.ndarray     # weight_loader.py:110, the parallelism an argument instead of the loader's global pool
```

`chunk_bytes` is the certifier's streaming chunk, which kept the 14 GB guard from firing on CogVideoX
(autotune_certify.py:278). `workers` is the loader's split. Both become arguments, so neither leaves a
module-global pool behind. The device-side bf16 to fp16 kernel (weight_loader.py:456
`_bf16_to_fp16_inplace`) becomes `astype` on a tensor viewed over the same buffer (section 4).

### `nbxtensor.dtype.promotion`: the Array API's promotion (DESIGN rule 13)

```python
def binary_result(a: str, b: str) -> str            # two arrays' dtypes -> the dtype they compute in
def scalar_result(dtype: str, scalar) -> str        # an array's dtype and a Python scalar (weak, NEP 50)
def promoted(dtypes: Sequence[str]) -> Optional[str]  # floating inputs brought to the widest, when over two bytes
def float_math_input(dtype: str) -> str             # the dtype a floating-math op reads an input of `dtype` at
def zero_dim_result(dtype: str, zero_dim: str) -> str
    # The dtype an element-wise op of an array of `dtype` with dimensions and a 0-d array of `zero_dim` computes in:
    # the array's own when the 0-d one's category (bool, integer, float, complex) is not higher, `binary_result`
    # otherwise
```

### `nbxtensor.dtype.operands`: the kernels' operand decisions (DESIGN rule 12)

```python
def contraction_accumulator_dtype(dtype: str) -> str        # a contraction's partials: float32 for a half dtype
def contraction_accumulator_bytes(store_bytes: int) -> int  # the same rule read on a width
def matrix_unit_representation(dtype: str, unit: dict) -> Optional[str]                 # "native" / "split" / None
def matrix_unit_flash_representation(q: str, k: str, v: str, unit: dict) -> Optional[str]
ATTENTION_OPERAND_ALIGNMENTS = ("narrowest", "widest")
def attention_operand_alignment(profile: dict) -> str       # a device's precision.attention_operands, refused if absent
def attention_operand_dtypes(q, k, v, alignment, q_round=None) -> tuple   # (q, k, v, q_round) the attention runs at
def matrix_unit_split_scale(unit: dict) -> tuple            # (hi_exp, lo_shift) of the split representation
def constant_load_dtype(built: str, compute: str, stores_fp64: bool) -> str   # the dtype a graph constant is bound in
```

### `nbxtensor.dtype.outputs`: an op's output dtype (DESIGN rule 12)

```python
COMPLEX_DTYPE_NAMES = frozenset({"complex32", "complex64", "complex128", "chalf", "cfloat", "cdouble"})
def built_output_dtype_name(record: dict) -> Optional[str]   # output_dtypes[0] at the record's top level, plain name
def built_output_is_complex(record: dict) -> bool            # any recorded output dtype complex (never the op's name or inputs)
def amp_fp32_output_dtype(compute_dtype, graph_dtype, safe, narrowed, built: Optional[str]=None) -> str
    # the output of an op computed float32 inside a half forward: bfloat16 follows the graph dtype,
    # float16 narrows only under `safe` / `narrowed`; a float32 island recorded in the graph only under `narrowed`
```

`nbxtensor.dtype.convert.saturate_scalar(value, dtype)`: a Python number clamped to a half float's finite range (the table's `max`); anything else unchanged.

### `nbxtensor.memory`: the names left: allocator, arenas, pools, transfers, layouts, OOM advice

The application's door (`nbxtensor.memory` itself), each name answered by the module holding the mechanism:

```python
def set_limit(nbytes, device=None) -> None
def release_weights(weights: dict) -> bool                     # memory_pool.release_weights
def join_weights(held: dict, loaded: dict) -> dict             # memory_pool.join_weights (a table's ties restored)
def bind_tied(weights: dict, param: str, source_weights: dict, source_key: str, *, shape=None, dtype=None) -> Tensor
    # tied.bind_tied: weights[param] made the tensor source_weights[source_key] (another table's, or this table's own):
    # an alias, no copy, no allocation; a missing key, a source that is not a Tensor, or a shape / dtype differing
    # from the entry at `param` (or from `shape` / `dtype` when given) refused by name: TiedWeightsRefused. One record
    # per table in its "_arenas" (it moves with "_arenas" when the dict is rebuilt; no loaded dict is held). Lifetime:
    # a LOADED alias keeps the source's arenas (the blocks holding its address) alive, so releasing the source
    # releases its name, not its memory, and the arenas go with the last alias; a released consumer keeps nothing;
    # a source reloaded through join_weights(table, loaded) is what the consumer's reload aliases, a source reloaded
    # as a new dict is re-bound by the next bind_tied; a consumer reloaded before its source waits (tied_params names
    # it) and is refused by name only when its source can never come back (its table dropped without a release);
    # a source that owns no memory and lies in no arena of its table is refused by name (nothing could keep it).
def tied_params(weights: dict) -> frozenset                    # the tied entries (a loader need not read them)
def weight_bytes(*tables) -> int                               # the tables' bytes, each allocation once: a tie 0
    # while its source is loaded, the arenas its alias keeps counted once (capacity) after the source's release
TiedWeightsRefused                                                # a tie refused by name (ValueError)
def pool_enabled() -> bool                                      # pool.parks_freed_blocks
def pool_parked_cap_bytes(vendor, architecture, total_bytes) -> int   # pool.parked_cap_bytes
def pool_fit_slack(vendor, architecture) -> float              # pool.fit_slack
# the allocator's figures and the pool's controls, same arguments as `DeviceAllocator`'s (2026-11-13):
def bytes_in_use(device_idx=None) -> int                   # live bytes handed out (None: every device)
def pool_cached_bytes(device_idx=None) -> int                  # bytes parked in the pool's free blocks
def pool_stats() -> dict                                       # a copy of the pool's counters (hits, miss, flushes, evictions)
def blocks_in_use(device_idx=None) -> dict                     # {address: bytes} of the blocks tensors hold
def device_free_bytes(device_idx=None) -> int                  # the driver's free bytes (None: current device)
def device_total_bytes(device_idx=None) -> int                 # the device's total memory (refused: DeviceQueryFailed)
def free_memory_mb(index: int) -> float                        # the driver's free memory in MB (refused: DeviceQueryFailed)
def bytes_peak(device_idx=None) -> int               # highest live bytes on a device since its last reset (None: summed)
def reset_bytes_peak(device_idx=None) -> None                  # restart that peak from the live bytes (None: every device)
def driver_bytes_peak() -> Optional[int]                       # the most one device held at once since the start
def host_pinned_allocated() -> int                             # live pinned host bytes
def release_cached(device=None) -> int                                  # the pool's parked blocks given back; bytes freed
def empty_cache(device=None) -> int                            # the same for one device (a Device or an ordinal; None:
    # every device); 0 with the pool off; a "cpu" Device refused (DeviceNotNamed) naming release_host_pinned
def stats(device=None) -> AllocatorStats                       # the counters above for one device in one record
@dataclass(frozen=True)
class AllocatorStats:   # device: Optional[int]; live; peak (since reset_bytes_peak); pool_cached (in live);
    # host_pinned; host_pinned_peak: plain ints, the numbers bytes_in_use, bytes_peak,
    # pool_cached_bytes, host_pinned_allocated and the allocator's pinned peak give one by one
def return_to_driver(dev: int) -> None                         # a card's cached free memory back to the driver
def open_window(device_idx: int) -> int                        # start watching what the process holds; a token
def window_start(token: int) -> Optional[int]                  # what was held when the window opened
def close_window(device_idx: int, token: int) -> Optional[int] # the most held since it opened; the window closed
def register_idle_reclaimer(reclaim) -> None                   # `reclaim(dev) -> bytes` when a malloc is refused
def weight_arenas() -> WeightArenas                            # a weight set's memory to count, allocate and pin
# a compiled sequence's slot memory and its lifecycle (`memory.slot_stores`, 2026-11-13):
SlotStore                                                      # the slot store ([weights | inputs | intermediates])
def slot_store(size, num_weights=0, num_inputs=0) -> SlotStore # the store a sequence takes at compile
def end_store_request(store) -> None                           # a request ended: inputs and intermediates dropped
def release_store(store) -> None                               # an unload: devices synchronised, then every slot dropped
def store_held_bytes(store, device_idx) -> tuple               # (weights, the rest) bytes it holds on a device
def store_contents(store, large: int) -> dict                  # what it holds by region, its large intermediates
class StackedSlabPromotion(fetch, device_idx: int)             # promote a host expert slab to device once per slab
```

### `nbxtensor.memory.streams`: device streams and events, and an ordered copy (re-exported by `nbxtensor.memory`)

```python
class Stream(device_idx: Optional[int] = None, *, handle: Optional[int] = None)
    # an execution or copy stream of a device (None: the current one), or a stream the caller already holds (`handle`)
    .handle -> int   .device_idx -> Optional[int]
    def synchronize(self) -> None                  # the host waits until the stream's work is done
    def record_event(self, event=None) -> Event # `event` (or a new ordering event) recorded on this stream
    def wait_event(self, event) -> None            # this stream waits for `event`; the host does not
    def wait_stream(self, other: Stream) -> None   # this stream's later work after `other`'s present work
    def close(self) -> None                        # the handle destroyed when owned (idempotent)
class Event(*, enable_timing: bool = False, handle: Optional[int] = None)
    # an ordering (or timing) event on a device
    .handle -> int   .enable_timing -> bool
    def record(self, stream=None) -> None          # recorded on `stream` (an Stream or a handle; None: stream 0)
    def synchronize(self) -> None                  # the host waits until the event completed
    def elapsed_time(self, end_event: Event) -> float   # milliseconds from this event to `end_event` (timing events)
    def close(self) -> None                        # the handle destroyed when owned (idempotent)
def copy_async(src, dst, *, stream=None, non_blocking=True) -> Tensor
    # the raw bytes of one Tensor into another of the same byte size (host to device, device to host, device to
    # device, host to host); `dst` must span one dense window (else ValueError), a strided `src` is made contiguous
    # first; queued on `stream` (an Stream or a handle) when non_blocking or a stream is given, else a synchronous
    # copy; returns `dst`
```

### `nbxtensor.memory.host_pin`: a host buffer the application holds, page-locked for the device in force

```python
PINNED: str = "pinned"             # page-locked by this call
UNIFIED: str = "unified_memory"    # nothing to lock: the device reads the host's memory in place
EMPTY: str = "empty"               # zero bytes
REFUSED: str = "refused"           # the runtime refused; the reason is on the HostPin
UNSUPPORTED: str = "unsupported"   # this runtime has no call that page-locks memory already allocated
NO_BACKEND: str = "no_backend"     # no device in force
UNPINNED: str = "unpinned"         # given back
NOT_PINNED: str = "not_pinned"     # nothing to give back
def pin_host_buffer(buffer=None, *, address=None, nbytes=None) -> HostPin
    # page-lock a numpy array, bytes, or `address=`/`nbytes=`: a named HostPin, never raised on a driver's refusal
    # (the caller keeps the bytes pageable); re-exported as `nbxtensor.memory.pin_host_buffer`
def unpin_host_buffer(pin: HostPin) -> HostPin     # what pin_host_buffer locked, given back; a pin that locked nothing
    # (unified memory, a refusal) or was given back already answers NOT_PINNED and calls no driver
class HostPin   # what one pin or unpin did: .status (PINNED, UNIFIED, EMPTY, REFUSED, UNSUPPORTED, NO_BACKEND,
    # UNPINNED, NOT_PINNED), .backend, .address, .nbytes, .code, .reason (the driver's words), .pinned -> bool,
    # .device_visible -> bool; a live pin (PINNED) keeps its buffer and unpins when dropped
```

### `nbxtensor.memory.host`: how this process's host memory is allocated: two switches, each set once

```python
def set_mmap_threshold(nbytes: int) -> Optional[int]
    # glibc's mmap threshold pinned to nbytes (a freed large block goes back to the OS); None where the C library is
    # not glibc (nothing done); ValueError below 1
def set_huge_pages(enabled: bool) -> bool
    # whether numpy's large arrays may ask for transparent huge pages (numpy's own switch; no effect off Linux)
class HostSwitchAlreadySet(RuntimeError)
    # a second call with another value: the first already shaped every allocation since (the same value is accepted)
```

### `nbxtensor.memory.parked`: a tensor parked in host memory between two runs, brought back once

```python
class ParkedTensor(t: Tensor)
    # t copied to host memory (page-locked when it came from a device); .shape, .dtype kept for symbol binding
    def nbytes(self) -> int        # the device bytes it holds: 0
    def upload(self) -> Tensor  # back on its device (a host tensor as it is), once; a second call: AlreadyUploaded
class AlreadyUploaded(RuntimeError)
```

### `nbxtensor.memory.prefetch`: host-to-device copies a few layers ahead of the compute

```python
class LayerPrefetcher(depth: int, device)
    # copies of host tensors to `device` (an ordinal or "cuda:N"), keyed by the caller's keys, on one copy stream of
    # its own; no stream (every copy synchronous) at depth 0, on a device sharing host memory, for a host target, and
    # for a host tensor that is not page-locked. depth < 0, a device text without ordinal: ValueError
    .depth -> int   .device -> str   .device_idx -> int   .copy_stream_handle -> int (0: synchronous)
    .cached_keys -> tuple   key in p   len(p)
    def next_keys(self, ordered_keys, current_key) -> list   # the first `depth` keys above current_key
    def prefetch(self, key, host_tensors: Mapping[str, Tensor], device=None) -> Dict[str, Tensor]
        # the copies started (None entries skipped, a device tensor kept); a key already prefetched: its first copies
    def wait(self, key, compute_stream=None) -> Dict[str, Tensor]
        # the copies once compute_stream is ordered after them (no stream: the host waits)
    def drop(self, key) -> None                   # one key's copies forgotten
    def clear(self, keep=None) -> None            # every key's but keep's
    def close(self) -> None                       # everything, and the copy stream (idempotent); also a context manager
```

### `nbxtensor.memory.block_ratchet`: the memory half of streaming a model's blocks through a device

```python
class BlockRatchet(prefetcher: LayerPrefetcher, host_blocks: Mapping[int, Mapping[str, Tensor]], resident=())
    # blocks of host tensors copied to the device and dropped again; `resident` blocks stay across passes. Binding a
    # block's copies (or its host originals) to the ops that read them is the caller's executor's: rebind to
    # host_originals(b) first, then evict(b)
    .prefetcher   .resident -> frozenset   .blocks_on_device -> list
    def on_device(self, block) -> Optional[dict]          # its device copies, or None
    def prefetch(self, block) -> Optional[dict]           # copies started; None for a block it does not hold
    def wait(self, block, compute_stream=None) -> dict    # the copies, compute_stream ordered after them
    def host_originals(self, block) -> dict               # its host tensors
    def evict(self, block) -> bool                        # copies dropped, then the device waited for; False if absent
    def streamed_on_device(self) -> list                  # the non-resident blocks on the device
    def end_pass(self) -> None                            # copies not waited for forgotten, the resident blocks' kept
    def close(self) -> None                               # every block forgotten, the prefetcher closed
```

`nbxtensor.memory.allocator`

```python
class DeviceAllocator   # one device's allocator: its pool, its streams, what it holds and what it gives back
class ExtentImpossible(RuntimeError)
    # An op would produce a tensor with an extent that cannot exist (<= 0 where the op defines a length, or a rank the op does not produce).
class AllocatorInterceptor
    # What stands in front of the allocator's five device operations (allocate, free, copy, set, synchronise) while installed.
DeviceAllocator.pool_cached_bytes(device_idx=None) -> int   # bytes parked in the pool's free blocks (None: every device)
DeviceAllocator.pool_enabled() -> bool                      # freed blocks parked rather than returned (NBX_ALLOC_POOL)
DeviceAllocator.pool_stats() -> dict                        # a copy of the pool's counters (hits, miss, flushes, evictions)
DeviceAllocator.blocks_in_use(device_idx=None) -> dict      # {address: bytes} of the blocks tensors hold, the free ones apart
```

`nbxtensor.memory.pages` - pure bookkeeping (standard library only: no tensor, no triton, no torch)

```python
class StateExhausted(RuntimeError)
    # a request for more pages than the pool may grant
class PagePool
    # fixed pages of `tokens_per_page` positions: grants, reference counts, the fenced release queue
def key_window(window) -> int
    # a caller's key window as the kernels read it: 0 for None (every key), a positive whole number, else refused by name
class PageTable
    # one sequence's pages in order (fork, copy-on-write `writable`, `reserve`, `slots`, `free`)
class MetalStateFence
    # the Metal kernels' release fence (record, completed, drain(pool)) over the Apple backend handed in; one without fence() / completed_fence() refused by name
def block_table(tables: Sequence[PageTable]) -> Tuple[array, int]
    # What the paged attention read takes for a batch: one row per sequence of its page ids in position order, rows
    # padded with -1 to the longest (int32, row-major), and the row width
```

`nbxtensor.memory.fixed_state` - a session's fixed-size state: the kinds whose bytes do not grow with the tokens

```python
STATE_KINDS                       # ("recurrent", "conv"); "kv" is the paged KV cache's and is refused by name here
class StateDeclaration(kind, shape, dtype, ops)
    # recurrent: shape ["batch", heads, k_dim, v_dim], float32 always; conv: ["batch", channels, taps-1], a floating
    # dtype (the op's); `ops` the ordered op ids it serves, one buffer each; shape(batch), nbytes(batch) (exact, every op)
class FixedState(declaration, batch, devices, fence=None)
    # allocated at zero, each op's buffer on its device (one index, or one per op), fixed addresses until forget:
    # tensor(op_id) (the buffer a kernel writes in place), write(op_id, src), zero(), reorder(index) (an index gather
    # of the batch rows, in place), copy() / restore() / release_copy() (the one kept copy: refused while one is kept),
    # forget(); held_bytes(), copy_bytes(), has_copy, forgotten; host rewrites inside `fence` (drain before, record
    # after); every other use refused by name
BATCH: str = 'batch'
    # the symbolic first dimension of a fixed state's declared shape; every other one is a positive size
```

`nbxtensor.memory.kv_session` - a serving session's cache between turns (pure bookkeeping)

```python
class KVSession
    # the token ids a session's cache holds position by position, matched against a turn's ids; the cache it marks; the per-turn ledger
def held_ids(prompt_ids, generated, cache_len) -> List[int]
    # the ids a cache of cache_len positions holds after a request (prompt then the fed generated tokens)
def forgetting_on_failure(kv_session, run)
    # run(); a failure leaves the session holding nothing
def chunk_rows(ids, start, rows, absolute) -> List[Tuple[int, int, List[int], List[int]]]
    # the chunks of a prefill from `start`: (first position, real rows, ids, positions), the last padded with its last row
```

`nbxtensor.memory.kv_host_tier` - the KV cache's host tier, the shared half (pure bookkeeping)

```python
DEVICE, HOST
    # where an indexed page lives
class HostPagePool
    # `capacity` host pages, each one page index of every layer's K and V contiguous: take, give, free_pages; grow(n),
    # shrink(n) (the last n pages, when all are free) as the host memory grows or frees a slice
def host_tier_pages(budget_bytes, num_layers, k_page_bytes, v_page_bytes) -> int
    # the whole host pages a budget holds, a page being one page index of every layer's K and V; 0 (the tier off)
    # below one page
def sequence_pages(tables, batch) -> List[int]
    # a serving cache's one sequence's device pages in position order (refused for a batch > 1)
class PrefixIndex
    # the whole pages a cache holds as a tree of page-aligned id blocks: match (longest held prefix), insert, hold /
    # let_go (a running request's pages), device_victims / offloaded / restored, host_victims / drop, forget_device, counts
```

`nbxtensor.memory.kv_host_pages` - the KV host tier's raw pages and copies for the Triton paged cache

```python
class HostPages
    # host pages, each [layer][K page, V page] contiguous, allocated in slices of `slice_pages` up to `max_pages` (the
    # budget a ceiling): grow, shrink, capacity, nbytes() (the bytes its slices hold), contiguous(a, b) (one slice), page_view, address(host_page, layer,
    # which), close; fixed(capacity, ...) one slice at once; page-locked when asked, pageable otherwise (unified memory)
def offload(k_pools, v_pools, pages, host, host_pages) -> None
    # each device page (every layer's K and V, `pool[page]`) copied to its host page, after the device's queued work
def restore(k_pools, v_pools, host, host_pages, pages, fence=None, owner=None) -> None
    # each host page copied back into a device page in place (the pools never move), inside the cache's fence
KV_STAGE_BYTES: int
    # the device bytes a gathered copy goes through unless its caller gives `bound`; a setting of the library, measured
def kv_stage_bytes(layers, k_page_bytes, v_page_bytes, pages, bound=None) -> int
    # the bytes of the staging buffer one card allocates for `pages` pages of its `layers` layers, nothing allocated: the
    # whole pages that fit in `bound`, at least one (a page larger than the bound goes alone), at most `pages`
def offload_gathered(k_pools, v_pools, pages, host, host_pages, bound=None) -> None
    # `offload` for a discrete card: every layer's page gathered on the device (one kernel per K and V, bits unchanged),
    # then one copy per page and per run of a device's layers (consecutive host pages: one copy); the same host layout.
    # Past one staging buffer the pages go group by group: one half gathered while the other is copied
def restore_scattered(k_pools, v_pools, host, host_pages, pages, fence=None, owner=None, bound=None) -> None
    # `restore` the same way back: copied to the device, scattered into the pools in place, inside the cache's fence
    # (drained once before the first write, recorded once after the last)
```

`nbxtensor.memory.paged_kv`

```python
class PagedKVCache
    # per-layer page pools on each layer's card, the block table, append/decode through it, truncate, gather_pages, gather_card_pages (the card's part of a sequence spilled to the host); on_reallocate(uid, generation)
    # decode and decode_rows take window=None: the row at position p reads the keys p - window < k <= p, spilled ones included
    # the host tier's protocol: tier_layout, tier_length, tier_offload, tier_restore, tier_resume;
    # tier_offload and tier_restore take `bound`, the staging bytes of a gathered copy on one card (`kv_stage_bytes`)
    # the mid-decode spill: card_pages (pages per sequence on the card, 0 unbounded) and host_spill (a HostSpill): past
    # card_pages the oldest written pages move to the host, `spilled` positions held there, the decode adds their partial;
    # one sequence; a prompt past the card's pages, a gather or a tier park of a spilled sequence refused by name
def readable_keys(queries, keys, window=None, spans=()) -> np.ndarray
    # [queries, keys] bool, on the host: causal, under a window only the last `window` keys, the positions of one span
    # (first, past_last) reading each other both ways whatever the window
def chunk_mask(device_idx, start, rows, keys, memo, window=None, spans=()) -> Tensor
    # a prefill chunk's fp32 0/-inf mask [rows, keys]: `readable_keys` at the cached length, the keys past the end masked
def require_causal_mask(attn_mask, rows, where, window=None, spans=(), start=0) -> None
    # refuse by name a graph mask that is not the declared pattern (`readable_keys`) over the chunk's rows, the first at
    # position `start`; read on the device at every call
def chunk_attention(cache, layer_idx, q, start, heads, scale, dropout_p, memo, contract_half=False, window=None, spans=())
    # a prefill chunk attending over the cache's keys gathered as whole pages; window and spans as `readable_keys`, each
    # span whole inside the chunk or outside it
def keys_seq_major(q, k, pre_transposed=None)
    # k in q's [B, H, S, D] order: the recorded layout decides, else a k shaped [B, H, D, S] is transposed; square and unrecorded: refused
def one_head_per_group(t, kv_heads, group)
    # keys or values whose heads were repeated `group` times (GQA), [B, kv_heads*group, S, D], read as [B, kv_heads, S, D] (a view)
def device_length(cache)
    # The cache's length on the device (its first layer's `lens` entry, a device int tensor the launches read), or
    # None when it keeps none: no `lens`, an empty or unset first entry, or a batch above one (one length per
    # sequence)
def device_positions(cache, start: int, end: int)
    # The positions [len + start, len + end) as a device int64 tensor, `len` the cache's device length before this
    # step appends (`device_length`), or None without one: a launch reads the position instead of baking it, so a
    # replayed step is exact
```

`nbxtensor.memory.host_spill` - the positions a decoding sequence spilled from the card's pages to host memory

```python
def spill_bytes_per_position(num_layers, kv_heads, k_dim, v_dim) -> int
    # host bytes one spilled position costs across every layer (float32 K and V); a server sizes its reach by it
class HostSpill(num_layers, kv_heads, k_dim, v_dim, budget_bytes)
    # per layer K / V float32 [H_kv, positions, D], written once per spilled page (append(layer, k_pages, v_pages)),
    # grown by doubling up to the budget (refused by name past it: reach(), position_bytes()); partial(layer, q,
    # groups, scale, first=0) -> the attention partial over them from position `first` on (the decode step's one row); blocks(layer, positions) ->
    # (k, v) views of at most `positions` positions each, in order (a prefill chunk hands them back to the card);
    # truncate(length), clear(), length, nbytes()
```

`nbxtensor.memory.arena`

```python
class Arena
    # O(1) tensor storage via integer-indexed list.
    # bytes_on(device_idx) -> (weights, rest): the bytes its slots hold on the device, each allocation once
    # census(large) -> {weights|inputs|intermediates: [tensors, bytes], empty, other, types, large: [(slot, tensor)]}
    # release(): clear_all() after every device holding one of the slots' tensors synchronised
```

`nbxtensor.memory.device_memory`

```python
class DeviceMemory   # what a backend's memory implements; every call returns the backend's status first (0: done)
class AbiMemory(DeviceMemory)
    # The memory primitives of a runtime that exposes the C ABI of a CUDA-style runtime (CUDA, HIP), through its symbol table.
SELECTED: set   # The devices this process has selected through the runtime (`set_device`)
```

`nbxtensor.memory.device_transfer`

```python
def parse_device_idxs(device)
    # All CUDA ordinals named in a device string, in order of appearance.
def parse_device_idx(device)
    # The first CUDA ordinal named in a device string.
def needs_move(t: Tensor, target_dev: int)
    # True iff `t` must be transferred to land on cuda:target_dev.
def transfer_tensor(tensor: Tensor, target_dev: int)
    # Copy a Tensor to cuda:target_dev, preserving shape/strides/dtype.
```

`nbxtensor.memory.layout`

```python
ARENA_ALIGNMENT: int = 256   # the bytes every offset of an arena is a multiple of
def tensor_nbytes(shape: Sequence[int], dtype)
    # The bytes a dense tensor of `shape` holds at `dtype` (a name, a torch spelling or a DType, as `itemsize`).
class ArenaLayout
    # The placement of tensors in one arena: each tensor's offset and the arena's total bytes.
def arena_layout(sizes: Iterable[int], alignment: int=ARENA_ALIGNMENT)
    # The layout of tensors of `sizes` bytes (placement order) in one arena
def aligned(nbytes: int, alignment: int=ARENA_ALIGNMENT) -> int   # `nbytes` rounded up to `alignment`
```

`nbxtensor.memory.deferred_frees` - the tensors a run dropped, freed after the work that may still read them

```python
def sync_devices_of(tensors) -> None
    # synchronise every device owning one of them (the current device when none names one), the current one restored
class Drain(NamedTuple)               # reason ("cliff" | "pressure"), tensors, nbytes
class DeferredFrees(cliff, count, floor=None, reserve=0, interval=1, one_device=True)
    # add(t); step(at) -> Drain | None (released at the bytes cliff or the count; with the pool off, at `floor` bytes
    # when the free bytes read every `interval` steps fall under `reserve`); release(sync=True) -> bytes; len, nbytes;
    # the allocator's out-of-memory reclaimer while it lives
```

`nbxtensor.memory.memory_pool`

```python
def release_flow_memory(device=None)
    # Release what a finished stage held: synchronise the devices named, collect garbage (finalizers free), give the pool's cached blocks back to the driver.
def release_weights(weights: dict) -> bool
    # the library's weight caches dropped; a set of Tensors (arenas under "_arenas") released after its devices
    # synchronise, the pool emptied: True; another library's weights untouched: False
def join_weights(held: dict, loaded: dict) -> dict
    # `loaded` with its arenas merged into `held`'s (a second arena on a device under a distinct key), to update `held`
def break_aliases(tensors, freed) -> int
    # Before the entries of `tensors` (list or dict) at `freed` are freed: every other entry viewing one of their allocations replaced by its contiguous(); the count.
class WeightArenas
    # One weight set's memory: reserve(device, nbytes) / reserve_host(nbytes) at the arenas' alignment, allocate() (one
    # ComponentArena per device, one HostPinnedArena), pin_host() once the host weights are written; .devices, .host.
class ComponentArena
    # Single contiguous GPU memory block for one component's weights.
class HostPinnedArena
    # One page-locked host block for weights held on the host, sub-allocated like `ComponentArena`.
    # On a backend that registers host memory (`DeviceMemory.host_register`), ordinary memory written by the load,
    # then page-locked once by `pin()` before any transfer reads it; elsewhere the backend's page-locked allocation.
```

`nbxtensor.memory.metal`

```python
class MetalMemory(DeviceMemory)
    # The memory primitives of the one Metal device of this process, over its runtime.
ALLOC_REFUSED: int = 1
    # this backend's status for an allocation refused (the runtime's `_ERR_ALLOC`): the account returns it when the
    # budget refuses, so a refusal reads the same whichever of the two said no
SHADER_VALIDATION: str = 'MTL_SHADER_VALIDATION'
    # the switch Metal reads when the process opens its device: every load and store of a pipeline is checked against
    # its bound buffer's length (shader validation)
def shader_validation_on() -> bool
    # Whether this process runs with Metal's shader validation (`MTL_SHADER_VALIDATION=1` in its environment)
class GuardedMetalBuffer
    # A Metal buffer whose END is the end of a DEDICATED MTLBuffer, in a process with shader validation on: a load or
    # a store past the extent is past the bound buffer's length, so Metal does not make it and reports it on the
    # command buffer (`MetalRuntime.take_validation_reports`) - the Metal side of `memory.guarded`
```

`nbxtensor.memory.oom_advice`

```python
def what_would_have_fit(oom, shape: Optional[Sequence]=None)
    # One sentence naming what would have made the refused allocation fit.
def annotate(message: str, cause, shape: Optional[Sequence]=None)
    # Append the advice to an op-failure message when the cause is an OOM.
def held_memory_report(named=(), big=1 << 30, bucket=100 << 20) -> List[str]
    # who holds the device memory, as log lines: blocks in use by size per device, a cycle collection's effect on the
    # big blocks, the tensors on them named from (name, tensor) pairs or ORPHAN with their referrers, autotuners
    # still holding tensors
```

`nbxtensor.memory.pointer_tables`

```python
def build_ptr_tables(gate_weights, up_weights, down_weights)
    # Build per-projection absolute pointer tables (on Metal by device capture under a pinned scope)
def release_pinned_tables()
    # Drop every cached table that PINS (Metal), releasing its pins
class PtrTables
    # Per-projection absolute pointer tables for zero-copy expert access.
class TablePins
    # The holder of per-call pointer tables' pins for a cache of experts that outlives the call (an expert store): held until the holder ends them (`end`), one pin per new set of wraps
def end_call_pins(tables: "PtrTables", holder: "TablePins" = None, sync: bool = False) -> None
    # End a per-call table's pins: the holder takes them when there is one; otherwise the call ends them, after a device sync when `sync`
def tables_for_call(gate_weights, up_weights, down_weights, num_experts: int, per_call: bool, act_dev: int)
    # The pointer tables of one call, `act_dev` current again on return: built fresh and never cached when the weights live for this call only (`per_call`), else through the fingerprinted LRU cache
```

`nbxtensor.memory.expert_slots`

```python
class ExpertSlotStore(residency, device_idx: int, like, in_place: bool = False)
    # `residency.n_slots` device slots of one expert geometry (`like`: one expert's (gate, up, down) host triple) in ONE arena on `device_idx`, each projection a 256-byte-aligned view. WHICH expert sits in WHICH slot is the caller's: `residency` answers n_slots, assign(layer, routed) -> ({expert: slot}, missed), reserve(layer, experts, protect) -> {expert: slot}, resident() -> [((layer, expert), slot)] least recently routed first, reset(), clear(), hits, misses, summary(). `in_place`: slots are pointers to mapped host views bound in place (a unified device), nothing copied
    #   acquire(layer, routed, n_experts, host) -> (gate, up, down) lists over all experts, the misses copied into their slots on the store's stream (`host(e)` gives expert e's host triple), an unrouted entry pointing at a routed slot
    #   prefetch(layer, experts, host, protect) -> the number of experts copied ahead of their call into slots outside `protect`
    #   enable_device_decode(layer_index, n_experts): arms the residency ON THE CARD for one-token calls (slot map, owners, stamps, a clock)
    #   decode_on_card(layer, flat_indices, flat_scores, hidden, host, top_k, K, N_gate) -> [1, K]: slots assigned and misses copied by kernels, the half decode band read through the slots' table; no host decision
    #   what the fused op (`ops.moe_fused.fused_moe`) asks and tells it, a subclass deciding more: decodes_on_card(layer) -> bool (armed, and `layer` in the card's map); on_routed(layer, routed, host) (the experts a call routes to, read back before its slots are acquired; nothing kept); on_enqueued(layer, routed) (a grouped call's launches enqueued; nothing done)
    #   slots, slot_bytes, device_bytes, bytes_in, table_pins, summary(), release()
class HeldExperts(device_idx: int, layers)
    # Every expert of whole layers copied once into one arena on `device_idx` (`layers`: {layer key: [(gate, up, down) host triples]}): `.layers[key]` -> (gate, up, down) lists of device views, `.bytes`, `release()`
```

`nbxtensor.memory.pool`

```python
def parks_freed_blocks() -> bool
    # whether the allocator parks freed blocks (NBX_ALLOC_POOL, on unless "0"): the switch's one reading
def parked_cap_bytes(vendor, architecture, total_bytes) -> int
    # the bytes the pool may keep parked on such a device (0: unbounded), its file's alloc_pool_parked_cap_fraction
def fit_slack(vendor, architecture) -> float
    # the most the pool hands out beyond a request, as a fraction of it (alloc_pool_fit_slack_fraction; 0 absent)
class SegmentPool
    # The free blocks of every device's segments, and the blocks in use inside them.
class Simulation
    # What the allocator holds for a sequence of allocations and frees
def simulate(events: Iterable[Tuple[str, object, int]], parked_cap: int=0, align: int=POOL_ALIGN, split_min: int=POOL_SPLIT_MIN, pooled: bool=True, vmm_chunk: Optional[int]=None, cap: Optional[int]=None) -> Simulation
    # Replay `events`: ("alloc", key, nbytes), ("arena", key, nbytes) and ("free", key, 0), `key` any hashable naming one allocation: through the allocator's own pool (`SegmentPool`) and its own order; `vmm_chunk` > 0 grows the large class in an expandable range of that chunk, `cap` the card's bytes
class Range
    # One reserved virtual address range of a device: chunks mapped into it as the pool's large class grows (R16)
def range_add(pool: SegmentPool, dev: int, base: int, size: int, chunk: int) -> Range
    # A reserved range joins the device's large class.
def range_extend(pool: SegmentPool, dev: int, nbytes: int) -> Optional[Tuple[Range, int, int]]
    # Grow the last range's top by `nbytes` (whole chunks): the new free block, or None when the range is full.
def range_unmapped(pool: SegmentPool, dev: int, ptr: int, nbytes: int) -> List[Tuple[Range, int]]
    # The (range, chunk) pairs a block touches that are not mapped yet.
def range_reclaimable(pool: SegmentPool, dev: int) -> List[Tuple[Range, int]]
    # The mapped chunks lying whole inside free blocks: what a refusal may unmap.
POOL_SMALL_BYTES: int = 1048576   # the largest request of the small class (torch's caching allocator: kSmallSize)
POOL_SMALL_SEGMENT_BYTES: int = 2097152
POOL_ALIGN: int = 512            # the bytes every block's size is rounded up to
POOL_SPLIT_MIN: int = 1048576    # the least remainder a large block is split for
LARGE: int = 0                   # the size class of the large blocks
SMALL: int = 1                   # the size class of the small blocks
    # the segment a small request grows the device by, carved for the small requests that follow (kSmallBuffer)
```

`nbxtensor.inspect` - shadow-device simulation and virtual-memory replay probes

```python
# nbxtensor.inspect
def enable_shadow_devices(device_count: int = 1) -> None
    # Turn this process into a shadow of `device_count` devices: no device memory, no launch, no value; idempotent; refused (`DevicesVisible`) while the driver sees a device
class DevicesVisible(RuntimeError)
    # `enable_shadow_devices` was asked with a device in sight
def vmm_granularity(device: int) -> Optional[int]
    # The device's VMM granularity in bytes, or None when it has no VMM
def first_vmm_replay(device: int) -> Tuple[float, float]
    # The chunk probe's initial replay timing `(replay_s, child_s)`
def measure_vmm_chunk(device: int, granularity: int, ks: Sequence[int], reps: int, off_first: Optional[float] = None) -> Tuple[Optional[int], Dict[int, List[float]]]
    # Replay recorded allocations across candidate chunk multiples and return `(chunk, times)`
def without_pool() -> Iterator[None]
    # Temporarily disable the device allocator block pool for the current scope
def shadowed_card(*, device: int = 0, live_bytes: Optional[Dict[int, int]] = None, cached_bytes: Optional[Dict[int, int]] = None, vmm_chunk_bytes: Optional[int] = None, vmm_range_bytes: int = 1024 << 20) -> Iterator[int]
    # Temporarily stand the shadow in for allocator counters, pool cache, or a VMM-backed card
def allocation_bytes(obj) -> int
    # Return the recorded device allocation byte span for a `Tensor` or `HostPin`
def measure_miss_copy(nbytes: int, reps: int, blocks, warps, experts: int) -> dict
    # Benchmark host-to-device miss-copy configurations and return `{block, warps, gbps, grid}` with every candidate's
    # rate in `grid`
```

`nbxtensor.memory.vmm`

```python
class Vmm(lib, device: int)
    # One device's virtual memory management calls (CUDA's driver API through ctypes): load(libs), supported(), granularity(), reserve(), unreserve(), create(), map(), unmap(), release(): each returns the driver's status code
    # The constructor builds the chunks' access grant (the device, then every device the driver says reaches it as a peer); a driver call that fails there raises a RuntimeError naming the call, the device and the status
class GuardedRange
    # A device buffer whose END touches an UNMAPPED granule: any access past its extent faults, every time
```

`nbxtensor.backend.process_memory`

```python
def process_device_bytes(device: int) -> Optional[int]
    # The bytes the driver attributes to THIS process on the visible `device` (NVML's per-process accounting), or None when the backend or the driver gives none: never the card's free/total
def driver_release() -> Optional[str]
    # The installed NVIDIA driver's release as NVML names it (`nvmlSystemGetDriverVersion`, e.g. 535.309.01), read
    # without a CUDA context; None when NVML is absent or does not answer
def device_memory_info(device: int) -> Optional[Tuple[int, int, int]]
    # Device-level `(total, free, used)` bytes from NVML (`nvmlDeviceGetMemoryInfo`) for the visible `device` without
    # opening a CUDA context, or None when NVML is unavailable or refuses
def measure_runtime_context(device: int, *, _wddm_attempts: int=3) -> Optional[Tuple[int, int]]
    # Measure `(runtime_total_bytes, runtime_context_bytes)` for the visible `device`
```

`nbxtensor.memory.block_upload`

```python
def open_copy_stream(device: int) -> int
    # A new copy stream on `device` (made current), as a handle; raises when the driver cannot create one
def upload_block(host: Dict[str, object], device: int, stream: int = 0) -> Tuple[Dict[str, object], Optional[int]]
    # Each HOST-resident tensor of `host` copied to `device` (async on `stream`, else synchronous); returns (name -> device copy, the readiness event or None)
def wait_for_upload(event: int) -> None
    # The compute (default) stream waits until the upload that recorded `event` is complete; the event is released
def drop_upload_events(events: Iterable[int]) -> None
    # Release readiness events nobody will wait on
def close_copy_stream(stream: int, events: Iterable[int] = ()) -> None
    # Release a copy stream (0: none was opened) and the readiness events still recorded on it
def wait_device() -> None
    # Every operation queued on the current device completes (after a block's copies are dropped)
```

`nbxtensor.memory.slab`

```python
class SlabAllocator(nbytes: int, dev_idx: Optional[int])   # a first-fit free list over one slab of device memory
def first_fit_extent(events: List[Tuple[int, int, int]]) -> int
    # The slab a run needs: the highest offset the slab's first fit reaches over the run's allocations and frees
class StepSlab(SlabAllocator)
    # Per-sequence slab RECYCLED at every decode step (P-REPLAY-KV- DECODE B1).
class SlabInterceptor(AllocatorInterceptor)
    # The allocator's interceptor for slab-served runs.
ALIGN: int = 512   # matches typical device allocation granularity
ACTIVE_SLABS: List['SlabAllocator']
    # Slabs with outstanding carved allocations - the free path consults this PERMANENTLY (not only while recording):
    # a slab-carved tensor may die on any later run when its arena slot is overwritten, and its finalizer must return
    # the range to the slab, never free a slab-interior pointer to the driver
def forget_device(dev: int) -> None
    # The slabs of `dev`'s context leave `ACTIVE_SLABS` once the device was given back (`release_device_context`):
    # their memory went with the context, their carved tensors' frees are no-ops (`DeviceAllocator.free_device`'s
    # generation rule), and a slab left there would claim the free of a new tensor the new context put at the same
    # address
def unmeasured()
    # Allocations made inside are not the measured run's: a runtime sweep (`ops._configs.run_with_notice`) allocates
    # its candidates and its screening copies, frees them before it returns and releases them to the driver
    # (`backend.launcher.screen_configs`), and allocates `do_bench`'s flush scratch at the device's first bench, kept
    # for the process's life and never the step's
```

`nbxtensor.memory.step_stabilizer` - a decoding sequence's step slab, stabilized over its first runs

```python
class StepStabilizer(state, label)
    # one per sequence on the slab interceptor `state`; tick(dev_idx) at each run's start: runs 1-2 pass through,
    # run 3 measures the bytes the step carves (banked at the next tick of any sequence), runs 4+ carve from its
    # recycled StepSlab (StepSlab.for_carved), put in force as state.stab_slab; runs, total, slab
SAY_AT_RUN    # the run whose carve sequence is compared with the previous one, once, at debug level
```

### `nbxtensor.ops.tiling_sizes`: the sizes the tiled and chunked paths cut by (the tiling table in force: `ops.tiling_policy`)

Every figure is read from the tiling table in force (`set_tiling` / `tiling_table`), never written in the code.

```python
def conv3d_chunk_bytes()
    # The per-transient bound of the chunked conv3d path (`conv3d.chunk_bytes`).
def conv2d_band_bytes()
    # The conv2d band-streaming threshold (`conv2d.band_bytes`).
def conv3d_need(x_shape: Sequence[int], w_shape: Sequence[int], stride, padding, dilation, in_bytes: int, out_bytes: int)
    # (bytes the ONE-SHOT path holds at its peak, folded bytes per output frame).
def conv3d_one_shot_peak(x_shape: Sequence[int], w_shape: Sequence[int], stride, padding, dilation, in_bytes: int, out_bytes: int)
    # The bytes the one-shot conv3d path (`_conv3d_via_conv2d`) holds at its peak BESIDE its input
def residual_chain_bands(H: int, tile_factor: int, halo: int)
    # The bands a band-streamed residual chain runs over its spatial axis
def chunk_frames(frame_bytes: int)
    # Output frames per chunk
def conv3d_chunk_lengths(frames: int, frame_bytes: int)
    # The distinct lengths, in output frames, of the chunks a chunked conv3d runs
def conv2d_tiles(N: int, out_c: int, in_hw: Sequence[int], out_hw: Sequence[int], kernel: Sequence[int], stride: Sequence[int], padding: Sequence[int], dilation: Sequence[int], out_bytes: int, band_bytes: int)
    # (axis, tiles) of a convolution whose output is over `band_bytes`: cut in height, or in width when one output row is over it; each tile (o0, o1, i0, i1, skip). (0, []) when no cut makes a smaller tile.
def tiled_conv2d_bands(IH: int, out_h: int, kh: int, sh: int, dh: int, pad_h: int, tile_factor: int)
    # The bands of the op-level tiled conv (real halo)
def tiled_conv2d_band_bytes(x_shape: Sequence[int], w_shape: Sequence[int], stride, padding, dilation, tile_factor: int, in_bytes: int, out_bytes: int)
    # What a tiled 2-D conv holds BESIDE its input and its whole output while its largest band runs
def sdpa_scores_bytes(batch: int, nheads: int, Tq: int, Tk: int)
    # The bytes of an attention's fp32 scores.
def sdpa_scores_bound(budget_bytes: int, head_dim_pow2: bool)
    # The fp32 scores bound an attention routes on
def sdpa_chunk_rows(bound: int, batch: int, nheads: int, Tq: int, Tk: int, min_chunk_rows: int, max_chunks: int)
    # Query rows per chunk that keep each chunk's fp32 scores within `bound`, aligned to the arch's row block (`memory.sdpa_math_min_chunk_rows`); 0 when the shape cannot chunk within the arch's chunk ceiling (`memory.sdpa_math_max_chunks`).
def sdpa_chunk_plan(bound: int, batch: int, nheads: int, Tq: int, Tk: int, min_chunk_rows: int)
    # (slices per chunk, query rows per chunk) that keep each chunk's fp32 scores within `bound`
def sdpa_device_scores_budget(base_bytes: int, device_fraction: float, device_memory_mb)
    # The scores budget on one device
def sdpa_math_scores_budget(base_bytes: int, device_fraction: float, device_memory_mb)
    # The math route's scores budget on the device that executes an attention
def op_budget_fraction()
    # The fraction of a card an op's transient is measured against (`op_level.op_budget_card_fraction`).
def op_budget_bytes(card_bytes: int, resident_bytes: int)
    # An op's budget on its card
def conv_band_factor(total_bytes: int, kept_bytes: int, card_bytes: int)
    # Bands an overflowing convolution (or upsample->conv pair) runs in
def upsample_overflows(out_bytes: int, card_bytes: int)
    # An upsample output worth fusing into its conv even when the conv does not overflow.
def rms_norm_overflows(out_bytes: int, card_bytes: int)
    # An rms_norm whose output runs in H bands.
def rms_norm_band_factor(out_bytes: int, card_bytes: int)
    # Bands an overflowing rms_norm runs in
def residual_chain_band_factor(bytes_fp32: int)
    # Bands a residual chain streams in
def residual_chain_min_base_bytes_fp32()
    # The base-tensor size (fp32) from which a residual chain is detected.
def spatial_halo(extent: int)
    # The proportional spatial overlap of a tile of `extent`
def spatial_overlap(extent: int)
    # A spatial tile's overlap
def temporal_halo(t_tile: int)
    # The proportional temporal overlap of a tile of `t_tile` frames
def inplace_min_bytes()
    # The output size from which an add or an element-wise unary writes into its dead input.
PAGED_DECODE_TILE_CANDIDATES: tuple
    # The position tiles the paged read is compiled for: powers of two, each dividing the largest, so a page sized
    # from the largest holds a whole number of tiles of every candidate
```

### `nbxtensor.ops.axis_slices`: one axis read and written a slice at a time (the stitch of a run in slices)

```python
def take_slice(x, axis: int, total: int, inner: int | None, start: int, length: int)
    # rows [start, start+length) of `axis` split as the view (P, total, inner), contiguous; only the slice is copied
def take_slice_cyclic(x, axis, total, inner, start, length)   # the same, rows taken modulo `total`
def put_slice(full, part, axis, total, inner, start, length) -> None   # a slice's output written into the whole
def whole_shape(part_shape, axis, total, length) -> tuple[int, ...]
def own(x, dtype=None)                  # a copy the next run cannot overwrite, in `dtype` when given
def accumulate(acc, part, dtype)        # partials summed in the accumulator dtype (acc None at the first slice)
def store(acc, dtype)                   # the sum stored once in the output's dtype
```

Written over the methods a tensor shares with torch's: a Tensor, or the tensor of an engine whose library is torch.

### `nbxtensor.ops.tiles`: a tensor computed tile by tile: windows read, results crossfaded

```python
def crossfade_ramp(n: int, before: int, after: int) -> np.ndarray
    # float32 weights along one axis: 1 inside, (i + 0.5) / overlap across each overlap (two tiles sum to 1)
def tile_starts(extent: int, tile: int, stride: int) -> List[int]
    # every tile's start along one axis: 0, stride, ... while a whole tile fits, then one flush with the far edge
def tile_window(x, starts, sizes)
    # the Tensor tile at `starts` on the trailing axes, its two trailing axes edge-replicated up to `sizes`, contiguous
class TileBlend(like, out_shape, weight_shape, axes)   # axes: (axis, every tile's output start, a tile's length)
    add(result, index)    # one tile's result crossfaded into the whole at its position index along each axis
    result()              # the weighted sum divided by the summed weights
```

The caller decides where the tiles sit; `TileBlend` calls only methods a tensor shares with torch's.

### `nbxtensor.ops.inplace`: an element-wise activation written into the buffer it reads

```python
INPLACE_SAFE: frozenset   # leaky_relu, relu, silu, gelu, hardswish, elu, mish: matched-offset kernels
def unary_(name: str, x, *args, min_bytes: int, **kwargs)
    # the activation of x written INTO x when x holds >= min_bytes and is contiguous, a new tensor otherwise; a name
    # outside INPLACE_SAFE: ValueError. Its in-place add twin: elementwise_wrappers.add_inplace_nbx
```

### `nbxtensor.ops.token_bitmask`: a token bitmask applied to a decode step's logits (constrained decoding)

```python
def apply_token_bitmask(logits, bitmask) -> None
    # fp32 [rows, vocab] logits: every token whose bit is clear (bit v % 32 of int32 word v // 32, the layout
    # llguidance and XGrammar fill) set to -inf in place; a mask of another shape, or allowing no token, refused by name
def bitmask_words(vocab) -> int
    # ceil(vocab / 32)
def token_bitmask(allowed, vocab) -> np.ndarray
    # the [1, ceil(vocab / 32)] int32 mask allowing exactly `allowed`
```

### `nbxtensor.ops.token_filters`: a sampler's filters on a decode step's device row

```python
def penalize_repeats(logits, seen_ids, penalty)    # every seen id's logit / penalty when > 0, x penalty otherwise;
                                                   # in place (computed in float32), returned
def outside_nucleus(cumulative, top_p)             # bool mask over descending probabilities' running sums: True where
                                                   # the sum before the token exceeds top_p (the first token never)
```

### `nbxtensor.inspection`: a tensor's values read on the host for a diagnostic

```python
# nbxtensor.inspection
def host_values(t) -> np.ndarray
    # every value as one flat float32 array (cast on the device); a complex tensor as its interleaved real/imag parts
def non_finite(t) -> str | None
    # "NaN" when a value is NaN, else "Inf" when one is infinite, else None
def value_stats(t) -> dict
    # shape, dtype, is_complex, head10 (first row), last_pos10 (last position's row, None below rank 2),
    # l2_norm (float64 accumulation), batch_norms (per batch item when the batch is 2 or 3)
def last_position_row(t) -> np.ndarray | None
    # the whole last position's row: index -1 along axis 1 at rank >= 3 (batch 0), along axis 0 at rank 2
def digest(t, algorithm: str, nbytes: int | None = None, **params) -> str
    # hashlib.new(algorithm, bytes, **params).hexdigest() over the elements in row-major order, the first nbytes
def values_at(t, positions) -> list[float]
    # the values at row-major flat positions, each element read alone after a device synchronisation
def label(t) -> str
    # a tensor as a diagnostic line names it: shape, dtype, device and object id ("-" when None)
def label(t) -> str
    # shape, dtype, device and the object's id, for a diagnostic line ("-" for None): never the tensor's address
```

### `nbxtensor.ops.fused_upsample_conv`: a convolution streamed in bands of output rows

```python
def tiled_conv2d(x, weight, bias, sh, sw, pad_h, pad_w, dh, dw, groups, tile_factor) -> Tensor
    # conv2d computed in `tile_factor` bands of output rows, each band reading its halo rows (zero padding only at
    # the image's edges): the bytes of one conv2d, with the peak of one band
def tiled_upsample_conv2d(x_or_proxy, weight, bias, stride, padding, dilation, transposed, output_padding,
                          groups, tile_factor) -> Tensor
    # the same over a nearest upsample fused in (`FusionUpsampleProxy`): the upsampled input is never materialised
def pair(v) -> tuple           # (h, w) of a convolution argument given as one int or a pair
```

### `nbxtensor.ops.elementwise_wrappers`: element-wise ops on Tensor (activations, unary and binary arithmetic, comparisons, bitwise and logical, interpolation)

`nbxtensor.ops.elementwise_wrappers`

```python
def begin_run()
    # A Triton sequence's run begins
def relu(x, out=None)
def silu(x, out=None)
def gelu(x, approximate: str='none', out=None)
def sigmoid_wrapper(x)
def tanh_wrapper(x)
def hardsigmoid(x)
def hardswish(x, out=None)
def leaky_relu(x, negative_slope: float=0.01, out=None)
def prelu_wrapper(x, weight)
def prelu_kernel_wrapper(x, weight)
def elu(x, alpha: float=1.0, out=None)
def mish(x, out=None)
def selu_wrapper(x)
def neg(x)
def exp(x)
def sin(x)
def cos(x)
def rsqrt(x)
def sqrt_wrapper(x)
def abs_wrapper(x)
def log_wrapper(x)
def log2_wrapper(x)
def log10_wrapper(x)
def reciprocal(x)
def pow_wrapper(x, exponent)
def clamp(x, min_val=None, max_val=None)
def erf(x)
def floor_wrapper(x)
def ceil_wrapper(x)
def floor_divide_wrapper(a, b)
    # aten::floor_divide: floor(a / b), result in a's dtype.
def round_wrapper(x, *, decimals: int=0)
def trunc_wrapper(x)
def add_inplace_nbx(target, other, alpha: float=1.0)
    # In-place element-wise add
def mul(a, b)
def div(a, b, rounding_mode=None)
def rsub(a, b)
    # Reverse subtraction
def maximum_wrapper(a, b)
def minimum_wrapper(a, b)
def gt(a, b)
def ge(a, b)
def lt(a, b)
def eq(a, b)
def ne(a, b)
def isin_wrapper(elements, test_elements, *, invert: bool=False, assume_unique: bool=False)
    # aten::isin: elementwise membership test.
def invoke_silu_and_mul(input_tensor, M, N)
    # Launch fused SwiGLU kernel
def swiglu_fused_wrapper(gate, up)
    # Fused SwiGLU with split gate/up tensors
def rope_fused_wrapper(q_raw, k_raw, cos, sin)
    # Fused RoPE (Liger-style rotate_half): applies to Q and K in one launch.
def bf16_to_fp16_gpu(src: Tensor, out: 'Tensor | None'=None)
    # bfloat16 patterns (a 2-byte integer tensor holding the raw bits) to float16 on the device
def glu_wrapper(x, dim: int=-1, act_func: str='sigmoid')
    # Gated Linear Unit
def le(a, b)
def softplus_wrapper(x, beta: float=1.0, threshold: float=20.0)
def remainder_wrapper(a, b)
    # Remainder (modulo)
def exp2_wrapper(x)
def tan_wrapper(x)
def celu_wrapper(x, alpha: float=1.0)
def log_sigmoid_wrapper(x)
def isfinite_wrapper(x)
def isinf_wrapper(x)
def isnan_wrapper(x)
def nan_to_num_wrapper(x, nan: float=0.0, posinf: float=3.4028235e+38, neginf: float=-3.4028235e+38, inplace: bool=False)
    # `inplace`
def threshold_wrapper(x, threshold: float, value: float)
def addcdiv_wrapper(input, tensor1, tensor2, value: float=1.0)
    # result = input + value * (tensor1 / tensor2)
def addcmul_wrapper(input, tensor1, tensor2, value: float=1.0)
    # result = input + value * tensor1 * tensor2
def bitwise_and_wrapper(a, b)
def bitwise_or_wrapper(a, b)
def bitwise_not_wrapper(x)
def logical_and_wrapper(a, b)
def logical_or_wrapper(a, b)
def logical_not_wrapper(x)
def lerp_wrapper(input, end, weight)
    # Linear interpolation
def min_wrapper(x, dim=None, keepdim=False)
    # Min reduction.
def max_wrapper(x, dim=None, keepdim=False)
    # Max reduction.
def bincount_wrapper(x, weights=None, minlength: int=0)
    # Bincount via CPU numpy (input is small 1D int tensor from MoE routing).
def sort_wrapper(x, dim: int=-1, descending: bool=False, stable: bool=False)
    # Sort via Triton radix sort.
def logical_xor_wrapper(a, b)
def bitwise_left_shift_wrapper(a, b)
def bitwise_right_shift_wrapper(a, b)
def addr_wrapper(input, vec1, vec2, beta: float=1.0, alpha: float=1.0)
    # Outer product add
def clamp_min_wrapper(x, min_val)
    # Clamp minimum
def topk_wrapper(x, k: int, dim: int=-1, largest: bool=True, sorted: bool=True)
    # Top-k via 2-stage Triton pipeline.
def trace_wrapper(x)
    # Sum of diagonal elements.
def bernoulli_wrapper(x, p=None, *, generator=None)
    # bernoulli(tensor) → 0/1 values based on probabilities.
def fold_wrapper(*args, **kwargs)
    # fold: NOT YET IMPLEMENTED in Triton.
def clear_bias_caches()
    # Evict the module-global attention bias caches.
def angle_wrapper(x)
    # angle(complex_tensor) → atan2(imag, real).
def complex_wrapper(real, imag)
    # complex(real, imag) → complex64 tensor (interleaved [real, imag] pairs).
def lstm_wrapper(input_, hx, params, has_biases=True, num_layers=1, dropout=0.0, train=False, bidirectional=False, batch_first=False)
    # Triton-pure aten::lstm.
```

### `nbxtensor.ops.shape_wrappers`

`nbxtensor.ops.shape_wrappers`

```python
def grid_sampler_2d_wrapper(inp, grid, interpolation_mode=0, padding_mode=0, align_corners=False)
    # aten::grid_sampler_2d: pure Triton 2D grid sampler.
def copy_to(x, dtype: object)
def upsample_nearest1d_wrapper(x, output_size, scales=None)
    # Upsample nearest 1D via 2D
def upsample_nearest2d_wrapper(x, output_size, scales_h=None, scales_w=None)
    # Upsample nearest 2D.
def triu_wrapper(x, diagonal: int=0)
    # Upper triangular.
def tril_wrapper(x, diagonal: int=0)
    # Lower triangular.
def roll_wrapper(x, shifts, dims=None)
    # Circular shift along given dim(s): `torch.roll` semantics.
def flip_wrapper(x, dims)
    # Reverse elements along the given dimension(s).
def broadcast_tensors_wrapper(*tensors)
    # aten::broadcast_tensors(Tensor[] tensors) -> Tensor[].
def pixel_shuffle_wrapper(x, upscale_factor: int)
    # Pixel shuffle
def pixel_unshuffle_wrapper(x, downscale_factor: int)
    # Pixel unshuffle
def upsample_nearest3d_wrapper(x, output_size, scales_d=None, scales_h=None, scales_w=None)
    # Upsample nearest 3D
def repeat_interleave_self_int_wrapper(inp, repeats: int, dim: int=0, output_size: int=None)
    # repeat_interleave with scalar repeats
def repeat_interleave_tensor_wrapper(repeats, output_size: int=None)
    # repeat_interleave with tensor repeats
def repeat_interleave_self_tensor_wrapper(inp, repeats, dim: int=0, output_size: int=None)
    # repeat_interleave with tensor repeats applied to input.
def repeat_interleave_wrapper(*args, **kwargs)
    # aten::repeat_interleave dispatcher: routes by args, since the bare op_type cannot distinguish the overloads
def constant_pad_nd_wrapper(x, pad_list, value: float=0.0)
    # constant_pad_nd via Triton kernel.
def pad_wrapper(x, pad_list, mode: str='constant', value: float=0.0)
    # F.pad via Triton: routes by mode + padded-dim count (len(pad_list)//2).
def reflection_pad1d_wrapper(x, pad_list)
    # Reflection pad 1D: `F.pad(mode='reflect')` on the last dim.
def reflection_pad2d_wrapper(x, pad_list)
    # Reflection pad 2D: `F.pad(mode='reflect')` semantics.
def reflection_pad3d_wrapper(x, pad_list)
    # Reflection pad 3D (last three dims): F.pad(mode='reflect').
def replication_pad1d_wrapper(x, pad_list)
    # Replication pad 1D (last dim): F.pad(mode='replicate'), one pass (`_replication_pad_last`).
def replication_pad2d_wrapper(x, pad_list)
    # Replication pad 2D (last two dims): F.pad(mode='replicate'), one pass (`_replication_pad_last`).
def replication_pad3d_wrapper(x, pad_list)
    # Replication pad 3D (last three dims): F.pad(mode='replicate'), one pass (`_replication_pad_last`).
def interpolate_wrapper(x, size=None, scale_factor=None, mode: str='nearest', align_corners=None, **kwargs)
    # F.interpolate via Triton upsample kernels.
```

### `nbxtensor.ops.linalg_wrappers`

`nbxtensor.ops.linalg_wrappers`

```python
def mm(a, b, out_dtype=None, *, _epilogue: int=0, contract_half: bool=False)
    # Matrix multiplication
def bmm(a, b, out_dtype=None, *, allow_strided_b: bool=False, _epilogue: int=0, contract_half: bool=False)
    # Batched matrix multiplication
def matmul_wrapper(a, b)
    # General matmul dispatcher
def linear_wrapper(input, weight, bias=None)
    # aten::linear: y = input @ weight.T + bias.
def addmm(bias, a, b, out_dtype=None, *, beta: float=1.0, alpha: float=1.0, _epilogue: int=0, contract_half: bool=False)
    # C = beta * bias + alpha * (A @ B).
def mm_epilogue_wrapper(a, b, epilogue: str='silu', approximate: str='none')
    # custom::mm_epilogue: aten::mm fused with a unary elementwise epilogue (fusion_vertical pass, EXACT gate).
def addmm_epilogue_wrapper(bias, a, b, beta: float=1.0, alpha: float=1.0, epilogue: str='silu', approximate: str='none')
    # custom::addmm_epilogue: aten::addmm fused with a unary elementwise epilogue (fusion_vertical pass, EXACT gate).
def dot_wrapper(x, y)
    # Dot product
def mv_wrapper(mat, vec)
    # Matrix-vector multiply
def baddbmm_wrapper(input, batch1, batch2, out_dtype=None, *, beta: float=1.0, alpha: float=1.0)
    # Batched addmm
def addmv_wrapper(input, mat, vec, beta: float=1.0, alpha: float=1.0)
    # Matrix-vector with bias
def upsample_bilinear2d_wrapper(x, output_size, align_corners=False, scales_h=None, scales_w=None)
    # Bilinear upsampling.
def upsample_linear1d_wrapper(x, output_size, align_corners: bool=False, scales=None)
    # upsample_linear1d via bilinear2d
def mm_cost(a, b, epilogue: int=0, native_bf16=None, force_accum=None, contract_half=None)
    # `mm` on `a` [M, K] and `b` [K, N] (`operand.Spec`s), in the wrapper's order
def matrix_unit_runs(tuner, args, kwargs)
    # (tile, run) for each matrix-unit tile the profile declares for a matmul_kernel / addmm_kernel launch the rule
    # gives to the unit: each run writes the launch's output on the unit, for a certifier to prove and time (the unit is
    # the rule's, never the faster of two routes)
def addmm_cost(bias, a, b, epilogue: int=0, native_bf16=None, force_accum=None, contract_half=None)
    # `addmm` on `bias` ([N], [1, N] or [M, N]), `a` [..., K] and `b` [K, N] (`operand.Spec`s), in the wrapper's order
def bmm_cost(a, b, allow_strided_b: bool=False, native_bf16=None, force_accum=None, contract_half=None, unit=None)
    # `bmm` on `a` [B, M, K] and `b` [B, K, N] (`operand.Spec`s)
```

### `nbxtensor.ops.conv_wrappers`

`nbxtensor.ops.conv_wrappers`

```python
def conv_transpose_wrapper(x, weight, bias=None, stride=1, padding=0, dilation=1, output_padding=0, groups=1)
    # Transposed convolution: aten::convolution(transposed=True).
def conv3d_chunked_wrapper(x, weight, bias=None, stride=1, padding=0, dilation=1, transposed=False, output_padding=0, groups=1, *args, **kwargs)
    # A 3-D convolution the caller's plan chunks (op-level tiling, `conv3d_chunks`)
def conv2d_wrapper(x, weight, bias=None, stride=1, padding=0, dilation=1, transposed=False, output_padding=0, groups=1, out=None)
    # Convolution forward.
def conv1d_wrapper(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1)
    # Conv1D via conv2d with unsqueeze.
def causal_conv1d_wrapper(x, weight, bias=None, state=None)
    # The causal depthwise convolution over the sequence, with its state: (y, state_out); state = the last taps-1 input columns [B, C, K-1] at x's dtype.
def conv_transpose1d_wrapper(x, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1)
    # aten::conv_transpose1d: 1D transposed convolution.
def conv_transpose2d_wrapper(x, weight, bias=None, stride=1, padding=0, output_padding=0, groups=1, dilation=1)
    # aten::conv_transpose2d: 2D transposed convolution.
def avg_pool1d_wrapper(x, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True)
    # Average pooling 1D forward over [N, C, L] or [C, L] by delegating to avg_pool2d_wrapper.
def avg_pool2d_wrapper(x, kernel_size, stride=None, padding=0, ceil_mode=False, count_include_pad=True, divisor_override=None)
    # Average pooling 2D forward.
def max_pool2d_wrapper(x, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False, return_indices=False)
    # Max pooling 2D forward.
def max_pool3d_with_indices_wrapper(x, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False)
    # Max pooling 3D forward: aten::max_pool3d_with_indices.
def max_pool3d_wrapper(x, kernel_size, stride=None, padding=0, dilation=1, ceil_mode=False)
    # aten::max_pool3d: values-only variant.
def adaptive_avg_pool2d_wrapper(x, output_size)
    # Adaptive average pooling 2D.
def conv_depthwise2d_wrapper(x, weight, bias=None, stride=1, padding=0, dilation=1)
    # Depthwise conv2d.
def unfold_backward_wrapper(grad_in, input_sizes, dim, size, step)
    # unfold_backward (overlap-add)
def im2col_wrapper(x, kernel_size, dilation, padding, stride)
    # aten::im2col / nn.Unfold: sliding local blocks of an NCHW tensor.
def col2im_wrapper(input, output_size, kernel_size, dilation=1, padding=0, stride=1)
    # aten::col2im / nn.Fold: combine sliding local blocks into a 4D (or 3D unbatched) tensor.
def conv2d_cost(x, w, stride=1, padding=0, dilation=1, groups=1, bias=False, out_dtype=None, out_given=False, krsc=False, unit=None, depthwise_enabled=True)
    # `conv2d_wrapper` on an input `x` and a weight `w` (`operand.Spec`s)
def conv3d_cost(x, w, stride=1, padding=0, dilation=1, groups=1, bias=False, out_dtype=None, unit=None)
    # `_conv3d_via_conv2d` on an input `x` [B, Cin, T, H, W] and a weight `w` [Cout, Cin_g, kt, kh, kw]
```

### `nbxtensor.ops.index_wrappers`

`nbxtensor.ops.index_wrappers`

```python
def where_wrapper(cond, x=None, y=None)
def masked_fill(x, mask, value: float)
def is_nonzero_wrapper(x)
    # aten::is_nonzero: returns the scalar truthiness of a 1-element tensor.
def embedding(weight, indices, padding_idx=-1, **kwargs)
    # Embedding lookup
def index_select_wrapper(x, dim: int, index)
    # Index select along dimension.
def gather_wrapper(input, dim: int, index)
    # Gather along dimension.
def masked_scatter_wrapper(x, mask, source)
    # aten::masked_scatter: fill mask-True elements of `x` from the flat `source` buffer in row-major order (torch semantics).
def scatter_wrapper(input, dim: int, index, src, *, reduce=None)
    # Scatter
def scatter_add_wrapper(input, dim: int, index, src)
    # Scatter add
def index_add_wrapper(x, dim: int, index, source, alpha: float=1.0)
    # Index add
def nonzero_wrapper(x)
    # aten::nonzero: int64 [count, x.ndim], the coordinates of every non-zero element, row-major.
def nonzero_1d_wrapper(mask, expected=None)
    # Ascending int64 indices of the True elements of a 1-D mask.
def bucketize_wrapper(x, boundaries, out_int32: bool=False, right: bool=False)
    # aten::bucketize.Tensor: per-element boundary index (linear scan kernel, kernels/ops/bucketize.py).
def index_put_wrapper(x, indices, values, accumulate: bool=False)
    # aten::index_put / index_put_: scatter-write `values` into `x`.
```

### `nbxtensor.ops.reduction_wrappers`

`nbxtensor.ops.reduction_wrappers`

```python
def mean_wrapper(x, dim=None, keepdim=False, dtype=None)
    # Mean reduction.
def sum_wrapper(x, dim=None, keepdim=False, dtype=None)
    # Sum reduction.
def amax_wrapper(x, dim=None, keepdim=False)
    # Max reduction (one dim, a 1-elem list, or an arbitrary list of dims).
def argmax_wrapper(x, dim=None, keepdim=False)
    # Argmax reduction.
def argmin_wrapper(x, dim=None, keepdim=False)
    # Argmin reduction.
def cumsum_wrapper(x, dim: int=0, dtype=None)
    # Cumulative sum along dimension.
def all_wrapper(x, dim=None, keepdim=False)
    # Test if all elements are non-zero.
def any_wrapper(x, dim=None, keepdim=False)
    # Test if any element is non-zero.
def prod_wrapper(x, dim=None, keepdim=False, dtype=None)
    # Product reduction.
def std_wrapper(x, dim=None, correction=1, keepdim=False)
    # Standard deviation.
def var_wrapper(x, dim=None, correction=1, keepdim=False)
    # Variance.
def scatter_reduce_wrapper(input, dim: int, index, src, reduce: str, include_self: bool=True)
    # scatter_reduce
```

### `nbxtensor.ops.norm_wrappers`

`nbxtensor.ops.norm_wrappers`

```python
def native_layer_norm(x, normalized_shape, weight, bias, eps=1e-05)
    # LayerNorm matching ATen native_layer_norm signature.
def layer_norm_wrapper(x, normalized_shape, weight=None, bias=None, eps=1e-05, cudnn_enable=True)
    # aten::layer_norm: the high-level op returns ONLY the normalized output (native_layer_norm also returns mean/rstd).
def norm_wrapper(x, p=2, dim=None, keepdim=False, dtype=None)
    # aten::norm(self, p, dim, keepdim): Lp norm reduction over ``dim``.
def group_norm_wrapper(x, num_groups: int, weight, bias, eps=1e-05)
    # GroupNorm.
def native_group_norm_wrapper(input, weight, bias, N, C, HxW, num_groups, eps)
    # Adapter for ATen's low-level `aten::native_group_norm`.
def batch_norm_wrapper(x, weight, bias, running_mean, running_var, training: bool=False, momentum: float=0.1, eps: float=1e-05, cudnn_enabled: bool=False)
    # BatchNorm / InstanceNorm forward (kernel from FlagGems).
def linalg_norm_wrapper(x, ord=None, dim=None, keepdim: bool=False, dtype=None)
    # General norm (aten::linalg_norm): defaults ord=None/'fro' to L2 vector norm.
def vector_norm_wrapper(x, ord: float=2.0, dim=None, keepdim=False)
    # Vector norm: dispatches by ord to L0/L1/L2/Linf/Lp kernels.
def weight_norm_interface_wrapper(v, g, dim: int=0)
    # Weight normalization
def normal_wrapper(*args, generator=None, **kwargs)
    # normal(mean, std, size) → N(mean, std) via Triton randn + transform.
def group_norm_statistics(x, num_groups: int, eps: float)
    # (mean, rstd) [N, G] fp32 of `x` [N, C, ...] over each group: the first pass of an exact tiled group norm (`core/strategies/tiled_norm.py`), over the WHOLE input, without its normalised tensor.
def group_norm_apply(x, weight, bias, num_groups: int, mean, rstd)
    # `aten::native_group_norm`'s three outputs for a slice `x` given the whole input's statistics: the second pass
```

### `nbxtensor.ops.launch_keys`

`nbxtensor.ops.launch_keys`

```python
Launch = Tuple[str, tuple]   # one launch: the kernel's qualified name and its key
F32, F16, BF16               # the three dtypes a rule names, as the keys hold them
def matmul_out_dtype(dt: DType, M: int, force_fp32: bool, native_bf16: bool, force_accum: bool=False, contract_half: bool=False)
    # The store dtype of mm/bmm/addmm/mv/addmv (see `wrappers._matmul_out_dtype` for the why)
def mm_dtypes(a: DType, b: DType, native_bf16: bool, force_accum: bool=False)
    # `mm`'s operand decisions
def addmm_dtypes(a: DType, b: DType, bias: DType, native_bf16: bool, force_accum: bool=False)
    # `addmm`'s operand decisions
def bmm_dtypes(a: DType, b: DType, native_bf16: bool, force_accum: bool=False)
    # `bmm`'s operand decisions
def matrix_unit_operands(a: DType, b: DType, M: int, unit: Optional[dict]=None)
    # (rep_a, rep_b)
def matrix_unit_takes(a: DType, b: DType, M: int)
    # The profile's matrix unit runs this GEMM (`matrix_unit_operands`).
def matrix_unit_rules(a: DType, b: DType, M: int)
    # The matrix unit takes this GEMM at the only tile the profile declares: the launch forms no autotune key
def key_has_a_choice(kernel: str, key: tuple)
    # False for a key whose launch leaves a certificate nothing to choose (`matrix_unit_rules`)
def gemm_row_representative(m_bucket: int, a: DType, b: DType, unit_keyed: bool=False)
    # The largest row count M whose GEMM launch forms the autotune key of M bucket `m_bucket`
def matrix_unit_conv_operands(x: DType, w: DType, M: int, N: int, kh: int, kw: int, unit: Optional[dict]=None)
    # (the operands' representations, the tile rows) of a convolution's implicit GEMM on the matrix unit, or None
def mv_launches(N: int, K: int, mat: DType, vec: DType, native_bf16: bool, force_accum: bool=False, contract_half: bool=False)
    # `mv_wrapper` on a [N, K] matrix and a [K] vector
def addmv_launches(N: int, K: int, mat: DType, vec: DType, bias: DType, native_bf16: bool, force_accum: bool=False, contract_half: bool=False)
    # `addmv_wrapper` on a [N, K] matrix, a [K] vector and a [N] bias
def mm_launches(M: int, K: int, N: int, a: DType, b: DType, native_bf16: bool, force_accum: bool=False, contract_half: bool=False)
    # `mm` (and `mm_epilogue`)
def addmm_launches(M: int, K: int, N: int, a: DType, b: DType, bias: DType, native_bf16: bool, force_accum: bool=False, contract_half: bool=False, bias_row: bool=True)
    # `addmm` on a 2-D activation (an N-D one is flattened to (numel/K, K) first)
def bmm_launches(M: int, K: int, N: int, a: DType, b: DType, native_bf16: bool, force_accum: bool=False, contract_half: bool=False)
    # `bmm`
def baddbmm_launches(M: int, K: int, N: int, a: DType, b: DType, bias: DType)
    # `baddbmm_wrapper`
def mm_out(M: int, a: DType, b: DType, native_bf16: bool, force_accum: bool=False, contract_half: bool=False)
    # The dtype `mm` stores for these operands (its launch or its per-row GEMV alike).
def bmm_out(M: int, a: DType, b: DType, native_bf16: bool, force_accum: bool=False, contract_half: bool=False)
    # The dtype `bmm` stores for these operands
def row_breakpoints(lo: int, hi: int)
    # The row counts M in (lo, hi] at which a GEMM's launch CLASS changes on the bound profile
def matmul_route(a_rank: int, b_rank: int)
    # `matmul_wrapper`'s route by operand ranks (torch.matmul semantics)
def matmul_launches(a_shape, b_shape, a: DType, b: DType, native_bf16: bool, force_accum: bool=False, contract_half: bool=False)
    # `matmul_wrapper` (and `linear_wrapper`, which calls it with the transposed weight)
def lstm_launches(B: int, T: int, I: int, H: int, num_layers: int, bidirectional: bool, x: DType, native_bf16: bool)
    # `lstm_wrapper` -> `_lstm_run_direction`, per layer and direction
def gated_delta_rule_launches(dk: int, dv: int, q: DType, k: DType, v: DType, g: DType, beta: DType)
    # `gated_delta_rule_wrapper`: one launch of the serial scan at any length and batch (the length is never in the key)
def gated_delta_rule_chunked_launches(dk: int, dv: int, q: DType, k: DType, v: DType, g: DType, beta: DType)
    # `gated_delta_rule_chunked_wrapper`: its three launches (prepare, state, output) at any length and batch, keyed by dk, dv and dtype tags
def gated_delta_rule_op_launches(B: int, L: int, Hk: int, Hv: int, dk: int, dv: int, q: DType, k: DType, v: DType, g: DType, beta: DType)
    # `gated_delta_rule_op`: the launches of the form `gated_delta_rule_path` answers (refused by name where it refuses)
def moe_route_launches(E: int, H: int, top_k: int, hidden: DType, router_weight: DType)
    # `moe_route`: one launch, one program per token row; key (E, H, top_k) and the five operands' dtype tags (n_group never in the key)
def dft_r2c_launches(M: int, N: int, onesided: bool, native_bf16: bool)
    # `fft_r2c_wrapper` on a length that is not a power of two
def dft_c2r_launches(M: int, bins: int, N: int, native_bf16: bool)
    # `fft_c2r_wrapper` -> `_dft_c2r`, any length
def stft_launches(lead: int, length: int, n_fft: int, hop_length: Optional[int], win_length: Optional[int], onesided: Optional[bool], native_bf16: bool)
    # `stft_wrapper` on a signal of `lead` rows x `length` samples
def istft_launches(batch: int, bins: int, frames: int, n_fft: int, native_bf16: bool)
    # `istft_wrapper` on a [batch, bins, frames] spectrum
def sdpa_operand_dtypes(q: DType, k: DType, v: DType, q_round: Optional[DType]=None, *, alignment: Optional[str]=None)
    # The (q, k, v, q_round) dtypes `scaled_dot_product_attention_wrapper` computes attention with
def decode_vec_takes(headdim: int, headdim_v: int, mask_numel: Optional[int], seqlen_k: int)
    # Whether a single-query attention on the math route runs the vector decode kernel (no autotuned key): `_try_decode_vec`'s contract
def moe_align_classes(experts: int, pairs: int) -> Tuple[int, int]
    # the MoE alignment's padded expert count and its key's length class (the layer's pairs' bucket)
def moe_align_launches(tokens: int, top_k: int, experts: int, w: DType) -> List[Launch]
    # the three alignment stages of a fused MoE layer, at the FMA block and every unit tile's rows
def decode_reduce_launch(splits: int, Dv: int, out: DType) -> Launch
    # the fixed-order combine after both split decodes: keyed by the splits, GROUPS 1 and the value head dim
def decode_vec_launches(H: int, Hk: int, Tk: int, D: int, Dv: int, q: DType, k: DType, v: DType, bias: Optional[DType], q_round: Optional[DType]=None)
    # the vector decode's split launch: keyed by the keys' bucket, the head dims, the GQA group and the bias; then the shared reduce
def paged_decode_launches(H: int, Hk: int, Tk: int, D: int, Dv: int, q: DType, kv: DType, page_tokens: int)
    # a cached decode step's paged read: keyed by the longest sequence's bucket, the page, the head dims, the GQA group
def flash_any_head_dim()
    # The arch's profile MEASURED the tl.dot flash kernel correct at every head dim (`flash.any_head_dim_correct`)
def flash_tiles_certified()
    # The tl.dot flash's tile is certified per key (workstream 1) where the profile declares no hand table of tiles (`sdpa_thresholds`)
def flash_launches(Tq: int, Tk: int, D: int, q: DType, k: DType, v: DType, bias: Optional[DType]=None)
    # The tl.dot flash where its tile is certified (`flash_tiles_certified`)
def flash_headdim_detour(D: int)
    # The head dim the flash route runs at
def conv_weight_layout()
    # The order a convolution weight is stored in on this arch
def conv_weight_krsc(w_shape, groups: int, transposed: bool, layout: str)
    # Whether a convolution weight of this shape is stored KRSC under `layout`
def krsc_conv_weights(dag: dict, layout: str)
    # The tensor ids of the graph weights stored KRSC
def is_krsc_weight(w)
    # A logical (K, C, R, S) weight whose memory is (K, R, S, C), contiguous.
def unit_flash(D: int, q: DType, k: DType, v: DType, unit: Optional[dict]=None)
    # (representation, tile) of this attention's flash on the profile's matrix unit, or None
def unit_flash_takes(D: int, q: DType, k: DType, v: DType, unit: Optional[dict]=None)
    # Whether the device's matrix unit runs this attention's flash route (`unit_flash`)
def unit_flash_launches(Tq: int, Tk: int, D: int, q: DType, k: DType, v: DType, bias: Optional[DType]=None)
    # The flash on the profile's matrix unit (`unit_flash`, ops/flash_attention_m8n8k4.py)
def sdpa_route(batch: int, nheads: int, Tq: int, Tk: int, D: int, Dv: int, budget_bytes: int, min_chunk_rows: int, max_chunks: int, force_math: bool=False, unit_flash: bool=False)
    # The attention route
def math_attention_launches(B: int, H: int, Hk: int, Tq: int, Tk: int, D: int, Dv: int, q: DType, k: DType, v: DType, native_bf16: bool, force_accum: bool=False, contract_half: bool=False)
    # `_math_attention`
def chunked_math_attention_launches(B: int, H: int, Hk: int, Tq: int, Tk: int, D: int, Dv: int, q: DType, k: DType, v: DType, native_bf16: bool, rows: int, force_accum: bool=False, contract_half: bool=False)
    # `_math_attention_chunked`
def conv_width_key(in_h: int, out_h: int, in_w: int, out_w: int, kw: int, stride_w: int, pad_w: int, dil_w: int)
    # The width a convolution's key carries
def conv_dtypes(x: DType, w: DType)
    # A convolution's operands, narrowed to the narrowest of the pair when they differ.
def conv_out_hw(in_h, in_w, kh, kw, sh, sw, ph, pw, dh, dw)
def conv2d_route(N: int, in_c: int, out_c: int, out_h: int, out_w: int, dh: int, dw: int, groups: int, out: DType, band_bytes: int, depthwise_enabled: bool=True)
    # "depthwise" (groups == in_c == out_c at dilation 1), "band" (the output, stored at `out`, over `band_bytes`) or "plain": the order the wrapper tests them in.
def conv2d_launches(N: int, in_c: int, in_h: int, in_w: int, out_c: int, kh: int, kw: int, sh: int, sw: int, ph: int, pw: int, dh: int, dw: int, groups: int, x: DType, w: DType, compute: Optional[DType], band_bytes: int, depthwise_enabled: bool=True, unit: Optional[dict]=None, graph: Optional[DType]=None, contract_half: bool=False)
    # `conv2d_wrapper` on a 4-D weight
def tiled_conv2d_launches(N: int, in_c: int, IH: int, IW: int, out_c: int, kh: int, kw: int, sh: int, sw: int, ph: int, pw: int, dh: int, dw: int, groups: int, x: DType, w: DType, compute: Optional[DType], band_bytes: int, tile_factor: int, graph: Optional[DType]=None, contract_half: bool=False)
    # The launches of an op-level tiled conv
def conv_launches(x_shape, w_shape, stride, padding, dilation, transposed: bool, groups: int, x: DType, w: DType, compute: Optional[DType], band_bytes: int, depthwise_enabled: bool=True, native_bf16: Optional[bool]=None, contract_half: bool=False, output_padding=0, graph: Optional[DType]=None, chunked: bool=False)
    # `conv2d_wrapper` by the weight's rank
def causal_conv1d_launches(x_shape, w_shape, x: DType, w: DType, compute: Optional[DType], band_bytes: int, depthwise_enabled: bool=True, graph: Optional[DType]=None, contract_half: bool=False)
    # `causal_conv1d_wrapper`: the state joined (no key), then one depthwise conv1d over [B, C, K-1+L]
def softmax_feat_bucket(feat: int)
    # The row length's class in a softmax key
def softmax_launches(rows: int, feat: int, log: bool, x: DType, out: DType)
    # `softmax` / `log_softmax` over a row of `feat` (rows = every other element)
def layer_norm_launches(rows: int, feat: int, has_weight: bool, has_bias: bool, x: DType, w: Optional[DType], b: Optional[DType], out: DType)
    # `wrappers.native_layer_norm` over rows of `feat` (the normalized extent
def rms_norm_launches(rows: int, feat: int, has_weight: bool, x: DType, w: Optional[DType], out: DType)
    # `wrappers.rms_norm` over rows of `feat` (the last dim)
def elementwise_classes(largest: int)
    # Every element-wise class (`ops/elementwise_launch.ew_bucket`
def group_norm_launches(N: int, C: int, HxW: int, groups: int, has_weight: bool, has_bias: bool, x: DType, w: Optional[DType], b: Optional[DType])
    # `wrappers.group_norm_wrapper` (one program per batch x group, the group's channel x spatial extent walked in chunks)
def row_reduce_launches(kind: str, rows: int, feat: int, x: DType)
    # `wrappers.mean_wrapper` / `sum_wrapper` / `amax_wrapper` over rows of `feat` (the reduced elements
def fused_moe_launches(tokens: int, top_k: int, experts: int, hidden: int, inter: int, w: DType)
    # a fused MoE layer's grouped GEMMs: gate/up and down, keyed by the valid (token, expert) pairs' bucket and the experts
def moe_decode_vec_half_launches(top_k: int, hidden: int, inter: int, w: DType)
    # a one-token MoE layer on one card's half-precision experts: gateup, the down partials, their fixed-order sum
MATMUL: str = 'matmul'   # the kernels' names in a launch key, `MATMUL` to `MOE_ALIGN`: a matrix product
ADDMM: str = 'matmul.addmm'   # a matrix product added to a tensor
BADDBMM: str = 'baddbmm'   # the batched one
CONV2D: str = 'conv2d.forward'   # a 2-D convolution
DEPTHWISE: str = 'depthwise_conv2d'   # a depthwise 2-D convolution
SOFTMAX: str = 'softmax.forward'   # softmax, a row held in registers
SOFTMAX_LOOPED: str = 'softmax.forward_looped'   # softmax, a longer row one tile at a time
ELEMENTWISE: str = 'elementwise.launch'   # an element-wise launch, keyed by its count's class
GROUP_NORM: str = 'groupnorm.forward'   # group norm
ROW_REDUCE: dict   # a reduction of the last axis: 'mean', 'sum' or 'amax' -> its kernel's name
UNIT_FLASH: str = 'attention.flash_m8n8k4'   # flash attention on the matrix unit
FLASH: str = 'attention.flash.forward'   # flash attention
LAYER_NORM: str = 'layernorm.forward'   # layer norm
RMS_NORM: str = 'rmsnorm.forward'   # RMS norm
RESIDUAL_RMS_NORM: str = 'rmsnorm.residual_fused'   # RMS norm of `x + residual`, the sum kept
GEMV_VEC: str = 'gemv_vec'   # a matrix-vector product
ADDMV: str = 'addmv'   # a matrix-vector product added to a vector
FUSED_MOE: str = 'fused_moe'   # a mixture of experts' layer in one launch
MOE_GATEUP_HALF: str = 'moe_decode_vec.gateup_vec_half'   # one decode step's gate and up projections, half inputs
MOE_DOWN_HALF: str = 'moe_decode_vec.down_split_vec_half'
    # one decode step's down projection cut in parts, half inputs
MOE_PART_REDUCE: str = 'moe_decode_vec.part_reduce'   # the sum of those parts
DECODE_VEC: str = 'decode_attn_vec.split'   # one decode step's attention, the keys cut in splits
PAGED_DECODE: str = 'paged_decode_attn.split'   # the same read from a paged cache
DECODE_REDUCE: str = 'flash_decode.reduce'   # the merge of the splits
GATED_DELTA_RULE: str = 'gated_delta_rule.scan'   # the gated delta rule's scan, a token at a time
GATED_DELTA_RULE_CHUNKED: tuple   # its chunked form's stages: prepare, state, output
MOE_ROUTE: str = 'moe_route'   # the experts chosen for each token
MOE_ALIGN: tuple   # the tokens sorted by expert, its four launches in order
def key_dtype_name(dt: DType) -> str
    # A dtype as the autotune key spells it (`str` of the Triton dtype the tensor reports)
def declared_decode_rows() -> int
    # The row count up to which a matrix product keeps its float32 store from half inputs: the compute record's
    # `decode_rows_full_precision` when an application set it (`set_compute`), else the value the library ships with
    # its evidence (`policy.shipped_decode_rows_full_precision`, data in `policy.yml`)
def ieee_dot(a: DType, b: DType, out: DType, promote_a: bool, promote_b: bool, native_bf16: bool) -> bool
    # IEEE_PRECISION of the GEMM kernels: strict fp32 in `tl.dot`
def fp32_dot_takes_tf32() -> bool
    # The profiled device's default `tl.dot` on fp32 operands takes a reduced-precision path (TF32 on Ampere and
    # newer, xf32 on AMD CDNA3): its `fp32_dot.tf32_default`
def empty_product(M: int, N: int) -> bool
    # A product with no output row or no output column does no work: its wrapper returns the empty output before any
    # launch, so no key is formed for it (review 1249: an empty bmm formed an M-bucket-0 key the wrapper then swept at
    # run time)
def gemv_takes(a: DType, b: DType, M: int) -> bool
    # `mm` runs this GEMM as GEMV rows (one weight read for all `M`, `gemv_rows_kernel`; `mv_wrapper` at one row): M
    # <= 4 always (decode, a short verify pass), M up to the device's `gemv_rows_max()` when the matrix unit does not
    # take it
def gemv_rows_max() -> int
    # The most rows a GEMM may have and still run as GEMV rows on the profiled device: its `gemv_rows.max_rows`, 4
    # when the device file states none (rows 1 to 4 are GEMVs on every device)
GEMV_ROWS_KERNEL_MAX: int = 8
    # The most activation rows one `gemv_rows` launch carries (one weight read for all of them): the kernel's own
    # limit
def square_default_key(kernel: str, key: tuple) -> Optional[tuple]
    # The certified default of a flash key whose query rows are fewer than its keys (a continuing turn's prefill: the
    # new rows attend to the cached history): the square key of the same key length, (Tk, Tk, the rest unchanged),
    # read when the directory holds no entry for the key itself
def sdpa_chunk_rows(bound: int, batch: int, nheads: int, Tq: int, Tk: int, min_chunk_rows: int, max_chunks: int) ->
        int
    # Query rows per chunk that keep each chunk's fp32 scores within `bound`, aligned to the arch's row block
    # (`memory.sdpa_math_min_chunk_rows`); 0 when the shape cannot chunk within the arch's chunk ceiling
    # (`memory.sdpa_math_max_chunks`)
CONV_WEIGHT_LAYOUTS: tuple   # a convolution weight's layouts: (out, in, rows, columns), or the inputs last
def conv_width_representative(n: int, in_h: int, in_w: int, out_c: int, out_h: int, kw: int, stride_w: int, pad_w:
        int, dil_w: int, groups: int, x: DType, w: DType, kh: int, unit: Optional[dict]=None) -> Optional[Tuple[int,
        int]]
    # (input width, output width) a convolution key is drawn at: the largest input width whose launch forms the key -
    # the key's own width for a 2-D convolution (`conv_width_key` keeps its extents), and for a ONE-ROW convolution
    # the widest of its W bucket the matrix unit does not take (`matrix_unit_conv_operands`), as
    # `gemm_row_representative` does for M
def conv_out_dtype(x: DType, compute: Optional[DType], graph: Optional[DType]=None, contract_half: bool=False) ->
        DType
    # The dtype a convolution stores (`conv_wrappers._conv_out_dtype`, its key and its cost): the input's when no
    # compute dtype is set; under a float16 compute dtype in a graph traced wider (`graph`, the component's graph
    # dtype) float32, the conservative store, UNLESS the caller passes `contract_half=True` (its dtype engine measured
    # this op's output fp16-safe); otherwise the compute dtype
def tiled_conv2d_bands(IH: int, out_h: int, kh: int, sh: int, dh: int, pad_h: int, tile_factor: int)
    # The bands of Prism's op-level tiled conv - `tiling_sizes.tiled_conv2d_bands`, the one cut the run, the census
    # and Prism's price of the band read
SOFTMAX_FUSED_MAX_FEAT: int = 16384
    # The longest row the single-program softmax holds (a row's padded length in registers); a longer one runs the
    # looped kernel (`softmax_forward_looped_kernel`, one tile at a time, keyed as the single-program one)
def residual_rms_norm_launches(rows: int, feat: int, has_weight: bool, x: DType, residual: DType, w: Optional[DType],
        out: DType) -> List[Launch]
    # `fused_ops.fused_residual_rms_norm` over rows of `feat` (the last dim): `rms_norm(x + residual)` and the sum in
    # one kernel
def elementwise_launches(n_elements: int) -> List[Launch]
    # One element-wise launch of `n_elements` (`ops/elementwise_launch.ew_meta`: the fused SwiGLU, GeGLU and adaLN
    # modulation, every kernel that takes its tile from its count's class): its class's key, the shared copy's - the
    # class's top (`autotune.buckets.elements`) and its two fp32 operands
```

### `nbxtensor.ops`: the kernel modules and the remaining wrappers (each module's public kernels, launchers and helpers)

`nbxtensor.ops.abs`

```python
def abs_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.adaptive_avg_pool2d`

```python
def adaptive_avg_pool2d_kernel(input_ptr, output_ptr, n_elements, IH, IW, OH, OW, stride_n, stride_c, stride_h, stride_w, BLOCK_SIZE: tl.constexpr)
    # Adaptive average pool 2D.
def adaptive_avg_pool2d_tiled_kernel(input_ptr, output_ptr, N, C, IH, IW, OH, OW, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr)
    # Tiled variant for spatial parallelism.
```

`nbxtensor.ops.add`

```python
def add_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, alpha, BLOCK_SIZE: tl.constexpr)
    # out = x + alpha * y (tensor + tensor)
def add_scalar_kernel(x_ptr, output_ptr, n_elements, scalar, BLOCK_SIZE: tl.constexpr)
    # out = x + scalar
def add_scalar_dev_kernel(x_ptr, s_ptr, output_ptr, n_elements, alpha, BLOCK_SIZE: tl.constexpr)
    # out = x + (s * alpha) where s is a 0-d DEVICE tensor.
def add_bias_broadcast_kernel(x_ptr, bias_ptr, output_ptr, n_elements, feat_dim, alpha, BLOCK_SIZE: tl.constexpr)
    # out[i] = x[i] + alpha * bias[i % feat_dim].
```

`nbxtensor.ops.addcdiv`

```python
def addcdiv_forward_kernel(input_ptr, tensor1_ptr, tensor2_ptr, output_ptr, n_elements, value, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.addcmul`

```python
def addcmul_forward_kernel(input_ptr, tensor1_ptr, tensor2_ptr, output_ptr, n_elements, value, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.addmv_op`

```python
def addmv_kernel(A_ptr, B_ptr, inp_ptr, out_ptr, N, M, N_BUCKET, M_BUCKET, alpha, beta, stride_an, stride_am, stride_bm, stride_in, stride_outn, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Matrix-vector multiply with bias
```

`nbxtensor.ops.addr`

```python
def addr_kernel(input_ptr, vec1_ptr, vec2_ptr, output_ptr, beta, alpha, M, N, stride_input_m, stride_input_n, stride_vec1, stride_vec2, stride_output_m, stride_output_n, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Outer product add
```

`nbxtensor.ops.all_reduce`

```python
def reduce_all(a, b)
def all_kernel_mid(inp, mid, n_elements, mid_size, BLOCK_SIZE: tl.constexpr)
    # Pass 1
def all_kernel_result(mid, out, MID_SIZE, BLOCK_MID: tl.constexpr)
    # Pass 2
def all_kernel_dim(inp, out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Check all non-zero along compressed inner dim N.
```

`nbxtensor.ops.amax`

```python
def amax_forward_kernel(input_ptr, output_ptr, batch_dim, feat_dim, BATCH_BUCKET, FEAT_BUCKET, input_batch_stride, input_feat_stride, BLOCK_SIZE_BATCH: tl.constexpr, BLOCK_SIZE_FEAT: tl.constexpr)
    # Max reduction over the last dimension
```

`nbxtensor.ops.any_reduce`

```python
def reduce_any(a, b)
def any_kernel_mid(inp, mid, n_elements, mid_size, BLOCK_SIZE: tl.constexpr)
    # Pass 1
def any_kernel_result(mid, out, MID_SIZE, BLOCK_MID: tl.constexpr)
    # Pass 2
def any_kernel_dim(inp, out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Check any non-zero along compressed inner dim N.
```

`nbxtensor.ops.arange_op`

```python
def arange_kernel(output_ptr, start, step, n_elements, BLOCK_SIZE: tl.constexpr)
    # Generate sequential values
```

`nbxtensor.ops.argmax`

```python
def argmax_kernel_1(inp, mid_value, mid_index, M, BLOCK_SIZE: tl.constexpr)
def argmax_kernel_2(mid_value, mid_index, out, mid_size, BLOCK_MID: tl.constexpr)
def argmax_kernel_inner(inp, out_index, M, N, TILE_N: tl.constexpr, ONE_TILE_PER_CTA: tl.constexpr)
    # Argmax along the innermost (last) dimension.
```

`nbxtensor.ops.argmin`

```python
def argmin_kernel_1(inp, mid_value, mid_index, M, BLOCK_SIZE: tl.constexpr)
def argmin_kernel_2(mid_value, mid_index, out, mid_size, BLOCK_MID: tl.constexpr)
def argmin_kernel(inp, out_index, M, N, K, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Argmin along an arbitrary dimension.
```

`nbxtensor.ops.atan2`

```python
def atan2_kernel(y_ptr, x_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.attention_wrappers`

```python
def paged_kv_append(new, pool, slot_mapping)
    # Write new positions into a layer's paged pool (state engine step 2, ops/paged_decode_attn.py).
def paged_kv_gather(pool, block_table, positions, heads, dtype)
    # A layer's K (or V) of every sequence as whole pages, contiguous [B, heads, positions, D] (a prefill chunk over a session's cache reads its keys through it)
def paged_decode_attention(q, k_pool, v_pool, block_table, seq_lens, softmax_scale, max_seq_len, q_round=None, host_partial=None, q_scale=None, k_scale=None, window=None)
    # Decode attention (one query position) read through the page table: the vector split-KV kernel of ops/decode_attn_vec.py on paged K / V, merged by the fixed-order `flash_decode_reduce_kernel`; host_partial (acc, m, l) of spilled positions joins as the last split. window: the row at position p reads the keys p - window < k <= p (None: every key).
def host_decode_partial(q, k, v, n_tokens, groups, scale)   # nbxtensor.ops.host_decode_partial
    # the split kernel's partial (unnormalised acc, max m, sum l, natural exp, float32) over host positions k / v
    # [H_kv, positions, D] float32 for query rows q [H, D]; an empty part neutral (m -inf, l 0)
def merge_partials(parts)   # nbxtensor.ops.host_decode_partial
    # the reduce's fixed-order log-sum-exp combine on the host: [H, D_v]
def decode_reduce(opart, mpart, lpart, out)
    # The fixed-order combine of a split decode (`flash_decode_reduce_kernel`), one program per query row; its warps are the key's certified configuration
def math_attention_cost(q, k, v, mask=None, is_causal=False, native_bf16=None, force_accum=None, contract_half=None, unit=None)
    # `_math_attention` on q [B, H, Tq, D], k [B, Hk, Tk, D], v [B, Hk, Tk, Dv] and an optional additive `mask` (`operand.Spec`s
def chunked_math_attention_cost(q, k, v, chunk_rows: int, mask=None, is_causal=False, native_bf16=None, force_accum=None, contract_half=None, unit=None)
    # `_math_attention_chunked`
def flash_route_heads(tq: int, tk: int, hd: int, q: str, k: str, v: str) -> int
    # the fewest heads (a power of two, batch 1) with which the wrapper's route takes the flash at these lengths
```

`nbxtensor.ops.autotune_settings`

```python
def miss_explainer()
    # The explainer in force, or None.
def set_store(path) -> None
    # Set the directory of proven kernel settings: a path, or a callable returning one (read each time the store is
    # asked - an application can set it when it starts without resolving it then); `None` restores the library's own,
    # the user's cache (`backend.device_facts.certified_dir`)
def set_miss_explainer(explain) -> None
    # Install `explain(kernel_qual, key, memory_gb) -> str`: where the application expected a key it finds uncertified
    # to come from, appended to the refusal; None removes it
```

`nbxtensor.ops.avg_pool2d`

```python
def avg_pool2d_forward_kernel(input_ptr, output_ptr, in_stride_n, in_stride_c, in_stride_h, in_stride_w, in_c, in_h, in_w, out_h, out_w, kernel_h: tl.constexpr, kernel_w: tl.constexpr, stride_h: tl.constexpr, stride_w: tl.constexpr, padding_h: tl.constexpr, padding_w: tl.constexpr, dilation_h: tl.constexpr, dilation_w: tl.constexpr, COUNT_INCLUDE_PAD: tl.constexpr, divisor_override, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr)
```

`nbxtensor.ops.baddbmm_op`

```python
def baddbmm_kernel(A_ptr, B_ptr, out_ptr, bias_ptr, alpha, beta, M, N, K, M_BUCKET, N_BUCKET, K_BUCKET, stride_ab, stride_am, stride_ak, stride_bb, stride_bk, stride_bn, stride_ob, stride_om, stride_on, bias_batch_stride, bias_m_stride, bias_n_stride, IEEE_PRECISION: tl.constexpr=False, PROMOTE_B: tl.constexpr=False, HAS_BIAS: tl.constexpr=True, BLOCK_M: tl.constexpr=64, BLOCK_N: tl.constexpr=64, BLOCK_K: tl.constexpr=32, GROUP_M: tl.constexpr=8)
    # out[b] = beta*bias[b] + alpha*(A[b] @ B[b]) (HAS_BIAS=True) out[b] = A[b] @ B[b] (HAS_BIAS=False)
```

`nbxtensor.ops.batch_norm`

```python
def batch_norm_forward_kernel(input_pointer, weight_pointer, bias_pointer, mean_pointer, inv_std_pointer, output_pointer, running_mean_pointer, running_var_pointer, batch_dim, spatial_dim, input_batch_stride, input_feat_stride, input_spatial_stride, output_batch_stride, output_feat_stride, output_spatial_stride, momentum, eps, is_train: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
```

`nbxtensor.ops.binary_strided`

```python
def add_strided_nd_kernel(x_ptr, y_ptr, output_ptr, n_elements, alpha, shape_ptr, x_stride_ptr, y_stride_ptr, BLOCK_SIZE: tl.constexpr, NDIM: tl.constexpr)
    # out = x + alpha * y, x and y read by their strides, out contiguous.
def mul_strided_nd_kernel(x_ptr, y_ptr, output_ptr, n_elements, shape_ptr, x_stride_ptr, y_stride_ptr, BLOCK_SIZE: tl.constexpr, NDIM: tl.constexpr)
    # out = x * y, x and y read by their strides, out contiguous.
def sub_strided_nd_kernel(x_ptr, y_ptr, output_ptr, n_elements, alpha, shape_ptr, x_stride_ptr, y_stride_ptr, BLOCK_SIZE: tl.constexpr, NDIM: tl.constexpr)
    # out = x - alpha * y, x and y read by their strides, out contiguous.
def div_strided_nd_kernel(x_ptr, y_ptr, output_ptr, n_elements, shape_ptr, x_stride_ptr, y_stride_ptr, BLOCK_SIZE: tl.constexpr, NDIM: tl.constexpr)
    # out = x / y, x and y read by their strides, out contiguous.
def add_scalar_strided_nd_kernel(x_ptr, output_ptr, n_elements, scalar, shape_ptr, x_stride_ptr, BLOCK_SIZE: tl.constexpr, NDIM: tl.constexpr)
    # out = x + scalar, x read by its strides, out contiguous (add_scalar_kernel's expression).
def mul_scalar_strided_nd_kernel(x_ptr, output_ptr, n_elements, scalar, shape_ptr, x_stride_ptr, BLOCK_SIZE: tl.constexpr, NDIM: tl.constexpr)
    # out = x * scalar, x read by its strides, out contiguous (mul_scalar_kernel's expression).
```

`nbxtensor.ops.bitwise_and`

```python
def bitwise_and_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.bitwise_left_shift`

```python
def bitwise_left_shift_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # Bitwise left shift
def bitwise_left_shift_scalar_kernel(x_ptr, output_ptr, n_elements, shift_amount, BLOCK_SIZE: tl.constexpr)
    # Bitwise left shift by scalar
```

`nbxtensor.ops.bitwise_not`

```python
def bitwise_not_forward_kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.bitwise_or`

```python
def bitwise_or_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.bitwise_right_shift`

```python
def bitwise_right_shift_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # Bitwise right shift
def bitwise_right_shift_scalar_kernel(x_ptr, output_ptr, n_elements, shift_amount, BLOCK_SIZE: tl.constexpr)
    # Bitwise right shift by scalar
```

`nbxtensor.ops.bucketize`

```python
def bucketize_kernel(x_ptr, boundaries_ptr, out_ptr, n_elements, n_boundaries, RIGHT: tl.constexpr, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.cat_op`

```python
def cat_copy_kernel_4(out_ptr, in_ptr_a, in_ptr_b, in_ptr_c, in_ptr_d, dim_size_in_a, dim_size_in_b, dim_size_in_c, dim_size_in_d, dim_size_out, dim_prod_post, dim_offset_a, dim_offset_b, dim_offset_c, dim_offset_d, total_elements_a, total_elements_b, total_elements_c, total_elements_d, BLOCK_X: tl.constexpr)
    # Copy up to 4 input tensors into their correct positions in the output.
```

`nbxtensor.ops.celu`

```python
def celu_forward_kernel(input_ptr, output_ptr, n_elements, alpha, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.clamp`

```python
def clamp_forward_kernel(input_ptr, output_ptr, n_elements, min_val, max_val, has_min: tl.constexpr, has_max: tl.constexpr, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.clamp_min`

```python
def clamp_min_forward_kernel(input_ptr, output_ptr, n_elements, min_val, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.conv2d`

```python
def conv2d_forward_kernel(input_pointer, weight_pointer, output_pointer, batch_dim, in_feat_dim, in_height, in_width, out_feat_dim, out_height, out_width, in_width_key, out_width_key, input_batch_stride, input_in_feat_stride, input_height_stride, input_width_stride, weight_out_feat_stride, weight_in_feat_stride, weight_height_stride, weight_width_stride, output_batch_stride, output_out_feat_stride, output_height_stride, output_width_stride, kernel_height: tl.constexpr, kernel_width: tl.constexpr, stride_height: tl.constexpr, stride_width: tl.constexpr, padding_height: tl.constexpr, padding_width: tl.constexpr, groups: tl.constexpr, fp16: tl.constexpr, dilation_height: tl.constexpr=1, dilation_width: tl.constexpr=1, BLOCK_SIZE_BHW: tl.constexpr=64, BLOCK_SIZE_INF: tl.constexpr=32, BLOCK_SIZE_OUTF: tl.constexpr=64, WIDE_OFFSETS: tl.constexpr=True, SPATIAL_FAST: tl.constexpr=False)
def conv2d_bias_inplace_kernel(out_ptr, bias_ptr, n, HW, C, BLOCK: tl.constexpr)
    # out[i] += bias[(i // HW) % C], in place, flat over a CONTIGUOUS NCHW output.
```

`nbxtensor.ops.conv2d_m8n8k4`

```python
def conv2d_m8n8k4_kernel(X, Wt, Bias, C, M, NG, K, IH, IW, OH, OW, stride_xn, stride_xc, stride_xh, stride_xw, stride_wo, stride_cn, stride_cc, stride_ch, stride_cw, CG, OG, KH: gl.constexpr, KW: gl.constexpr, SH_: gl.constexpr, SW_: gl.constexpr, PH: gl.constexpr, PW: gl.constexpr, DH: gl.constexpr, DW: gl.constexpr, HAS_BIAS: gl.constexpr, MB: gl.constexpr, NB: gl.constexpr, BK: gl.constexpr, GROUP_M: gl.constexpr, L: gl.constexpr, LA: gl.constexpr, LB: gl.constexpr, GA: gl.constexpr, GB: gl.constexpr)
def conv_layouts(MB: int, NB: int, WM: int, WN: int, BK: int)
    # The GEMM's layouts (ops/matmul_m8n8k4.py, B k-contiguous) with the gathered A walked row-fastest
```

`nbxtensor.ops.conv_depthwise2d`

```python
def conv_depthwise2d_kernel(input_ptr, weight_ptr, output_ptr, N, C_in, IH, IW, C_out, KH, KW, OH, OW, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, ch_mult, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr)
    # Depthwise conv2d kernel.
def conv_depthwise2d_bias_kernel(input_ptr, weight_ptr, bias_ptr, output_ptr, N, C_in, IH, IW, C_out, KH, KW, OH, OW, stride_h, stride_w, pad_h, pad_w, dilation_h, dilation_w, ch_mult, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr)
    # Depthwise conv2d with bias, same structure as above.
```

`nbxtensor.ops.conv_transpose2d`

```python
def conv_transpose2d_kernel(input_ptr, weight_ptr, output_ptr, N, C_in, IH, IW, C_out, KH, KW, OH, OW, stride_h, stride_w, pad_h, pad_w, dil_h, dil_w, C_in_per_g, C_out_per_g, BLOCK_SIZE: tl.constexpr)
    # Scatter-based transposed convolution kernel (groups + dilation aware).
def col2im1d_kernel(y_ptr, out_ptr, C_out, K, L_in, L_out, stride, pad, BLOCK_SIZE: tl.constexpr, TAPS: tl.constexpr)
    # The overlap-add of a 1-D transposed convolution computed as a GEMM: each output position gathers its taps.
```

`nbxtensor.ops.copy`

```python
def copy_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # Copy tensor (with implicit dtype conversion via pointer types).
```

`nbxtensor.ops.copy_op`

```python
def copy_kernel(src_ptr, dst_ptr, n_elements, BLOCK_SIZE: tl.constexpr, SATURATE_F16: tl.constexpr=False)
    # Copy src to dst.
```

`nbxtensor.ops.cos`

```python
def cos_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.count_nonzero`

```python
def count_nonzero_kernel(x_ptr, out_ptr, numel, BLOCK_SIZE: tl.constexpr)
    # Count non-zero elements via block-local sum + atomic global add.
def count_nonzero_dim_kernel(x_ptr, out_ptr, N, numel, BLOCK_SIZE: tl.constexpr)
    # Count non-zero elements along a dimension (after dim_compress).
```

`nbxtensor.ops.cummax`

```python
def scan_part_max_kernel(inp, out, out_indices, partial_max, partial_max_indices, n_elements, BLOCK_SIZE: tl.constexpr, NEED_PARTIAL: tl.constexpr)
    # Block-local cumulative maximum with optional partial output.
def add_base_max_kernel(out, out_indices, partial_max, partial_max_indices, n_elements, BLOCK_SIZE: tl.constexpr)
    # Fan-out phase
```

`nbxtensor.ops.cummin`

```python
def scan_part_min_kernel(inp, out, out_indices, partial_min, partial_min_indices, n_elements, BLOCK_SIZE: tl.constexpr, NEED_PARTIAL: tl.constexpr)
    # Block-local cumulative minimum with optional partial output.
def add_base_min_kernel(out, out_indices, partial_min, partial_min_indices, n_elements, BLOCK_SIZE: tl.constexpr)
    # Fan-out phase
```

`nbxtensor.ops.cumsum`

```python
def get_scan_accum_type(inp_dtype: tl.dtype)
def scan_part_sum_kernel(inp, out, partial_sum, n_elements, part_num, BLOCK_SIZE: tl.constexpr)
def add_base_sum_kernel(out, partial_sum, n_elements, part_num, BLOCK_SIZE: tl.constexpr)
def scan_part_sum_abc_kernel(inp, out, partial_sum, B, C, part_num, BLOCK_SIZE: tl.constexpr)
def add_base_sum_abc_kernel(out, partial_sum, B, C, part_num, BLOCK_SIZE: tl.constexpr)
def reduce_then_scan_block_sum_kernel_row(in_ptr, block_sum_ptr, N, tiles_per_cta, TILE_SIZE: tl.constexpr)
    # Block sum
def reduce_then_scan_root_scan_kernel_row(in_ptr, out_ptr, N, TILE_SIZE: tl.constexpr)
    # Persistent scan of block sums (or small row).
def reduce_then_scan_block_scan_kernel_row(in_ptr, previous_sum_ptr, out_ptr, N, num_tiles_n, tiles_per_cta, TILE_SIZE: tl.constexpr)
    # Final block scan
```

`nbxtensor.ops.decode_attn_vec`

```python
def decode_vec_splits(seqlen_k: int) -> int
    # The splits the vector decode cuts its keys into: its grid and the shared reduce's autotune key
def decode_attn_vec_split_kernel(q_ptr, k_ptr, v_ptr, bias_ptr, opart_ptr, mpart_ptr, lpart_ptr, T_k, seg_len, T_BUCKET, sm_scale, stride_qh, stride_kh, stride_kn, stride_vh, stride_vn, stride_oh, stride_os, stride_mh, GQA_GROUPS: tl.constexpr, BLOCK_D: tl.constexpr, D: tl.constexpr, D_V: tl.constexpr, HAS_BIAS: tl.constexpr, Q_TO: tl.constexpr=None, Q_SATURATE: tl.constexpr=False, BLOCK_N: tl.constexpr=32)
    # One query row per program and split of the keys (grid = (B*H_q, split)): the split-KV partials
```

`nbxtensor.ops.depthwise_conv2d`

```python
def depthwise_conv2d_kernel(x_ptr, w_ptr, out_ptr, N, C, H_in, W_in, H_out, W_out, W_in_key, W_out_key, x_n_stride, x_c_stride, x_h_stride, x_w_stride, w_c_stride, w_kh_stride, w_kw_stride, out_n_stride, out_c_stride, out_h_stride, out_w_stride, kh: tl.constexpr, kw: tl.constexpr, stride_h: tl.constexpr, stride_w: tl.constexpr, pad_h: tl.constexpr, pad_w: tl.constexpr, fp16: tl.constexpr, BLOCK_HW: tl.constexpr=64, BLOCK_C: tl.constexpr=32, WIDE_OFFSETS: tl.constexpr=True)
```

`nbxtensor.ops.dequant_gemv`

```python
def dequant_int4_kernel(wq_ptr, scales_ptr, mins_ptr, out_ptr, K, N, stride_wk, stride_wn, stride_sg, stride_sn, stride_ok, stride_on, BLOCK_K_C: tl.constexpr, BLOCK_N_C: tl.constexpr, GROUP_C: tl.constexpr, PACK_C: tl.constexpr)
    # Standalone dequant
def gemv_ref_kernel(x_ptr, w_ptr, out_ptr, K, N, stride_wk, stride_wn, BLOCK_K_C: tl.constexpr, BLOCK_N_C: tl.constexpr)
    # Reference dense-weight GEMV
def dequant_gemv_int4_kernel(x_ptr, wq_ptr, scales_ptr, mins_ptr, out_ptr, K, N, stride_wk, stride_wn, stride_sg, stride_sn, BLOCK_K_C: tl.constexpr, BLOCK_N_C: tl.constexpr, GROUP_C: tl.constexpr, PACK_C: tl.constexpr)
    # Fused
```

`nbxtensor.ops.dft`

```python
def dft_rfft_matrix_kernel(cos_ptr, nsin_ptr, N_bins, N, two_pi_over_N, BLOCK_SIZE: tl.constexpr)
    # Forward rfft basis
def idft_c2r_matrix_kernel(cos_ptr, sin_ptr, N_bins, N, two_pi_over_N, inv_N, n_even, BLOCK_SIZE: tl.constexpr)
    # Inverse rfft (irfft) basis, exploiting Hermitian symmetry.
```

`nbxtensor.ops.dispatch`

```python
def has_kernel(op_type: str)
def list_kernels()
```

`nbxtensor.ops.div`

```python
def div_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # out = x / y (tensor / tensor)
def div_scalar_kernel(x_ptr, output_ptr, n_elements, scalar, BLOCK_SIZE: tl.constexpr)
    # out = x / scalar
def div_scalar_dev_kernel(x_ptr, s_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # out = x / s where s is a 0-d DEVICE tensor.
def int_div_kernel(x_ptr, y_ptr, output_ptr, n_elements, FLOOR: tl.constexpr, BLOCK_SIZE: tl.constexpr)
    # out = x // y on integers, computed in the integers
```

`nbxtensor.ops.dot_op`

```python
def dot_kernel_small(x_ptr, y_ptr, out_ptr, N, BLOCK_SIZE: tl.constexpr)
    # Single-block dot product for small vectors (N < 4096).
def dot_kernel_partial(x_ptr, y_ptr, mid_ptr, N, BLOCK_SIZE: tl.constexpr)
    # Phase 1
def dot_kernel_reduce(mid_ptr, out_ptr, M, BLOCK_MID: tl.constexpr)
    # Phase 2
```

`nbxtensor.ops.dropout`

```python
def dropout_inference_kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # Dropout at inference = identity copy.
```

`nbxtensor.ops.dtype_convert`

```python
def bf16_to_fp16_kernel(src_ptr, dst_ptr, N, BLOCK: tl.constexpr)
    # Convert bf16 → fp16 on GPU via fp32 intermediate.
```

`nbxtensor.ops.elementwise_launch`

```python
def ew_launch_kernel(x_ptr, y_ptr, n_elements, N_BUCKET, BLOCK_SIZE: tl.constexpr)
    # y = x over n_elements
def ew_meta(n_elements: int)
    # The tile and warps of an element-wise launch of `n_elements`
def ew_grid(n_elements: int, meta: dict)
    # The 1-D grid of an element-wise launch at its configuration.
```

`nbxtensor.ops.elu`

```python
def elu_forward_kernel(input_ptr, output_ptr, n_elements, alpha, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.embedding_pool` - an embedding model's pooling, on the host (numpy, torch-free; both engines hand it
the flow's hidden states as an array)

```python
POOLING_KINDS = ("mean", "cls", "last")
def pool_hidden(hidden, mask, kind) -> np.ndarray
    # [B, T, H] and its [B, T] mask -> [B, H] float32: mean over the kept positions, position 0, or each sequence's last
    # kept position (either padding side); an unknown kind, an empty sequence or shapes that disagree refused by name
def l2_normalize(x) -> np.ndarray
    # each row to unit L2 norm; a zero row refused by name
```

`nbxtensor.ops.embedding`

```python
def embedding_kernel(output_ptr, indices_ptr, weight_ptr, V, fault_ptr, FAULT_CODE: tl.constexpr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr)
    # Embedding forward
```

`nbxtensor.ops.eq`

```python
def eq_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
def eq_scalar_kernel(x_ptr, output_ptr, n_elements, scalar, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.erf`

```python
def erf_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.exp`

```python
def exp_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.exp2`

```python
def exp2_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.fft_op`

```python
def bit_reverse_rows_kernel(real_in, imag_in, real_out, imag_out, n, total, log2n, BLOCK_SIZE: tl.constexpr)
    # Bit-reversal permutation of EVERY row of a [rows, n] pair in one launch
def fft_stage_rows_kernel(real_ptr, imag_ptr, n, pairs, stage, INVERSE: tl.constexpr, BLOCK_SIZE: tl.constexpr)
    # One butterfly stage of the Cooley-Tukey FFT on EVERY row of a [rows, n] pair, in place, one butterfly pair per lane (`pairs` = rows * n // 2 lanes).
def scale_kernel(real_ptr, imag_ptr, n_elements, scale, BLOCK_SIZE: tl.constexpr)
    # Scale all elements by 1/N after inverse FFT.
```

`nbxtensor.ops.fill_op`

```python
def fill_kernel(output_ptr, value, n_elements, BLOCK_SIZE: tl.constexpr)
    # Fill output with a scalar value.
```

`nbxtensor.ops.flash_attention`

```python
def flash_attention_forward_kernel(Q, K, V, Bias, Out, Lse, TMP, softmax_scale, stride_qb, stride_qh, stride_qm, stride_kb, stride_kh, stride_kn, stride_vb, stride_vh, stride_vn, stride_bb, stride_bh, stride_bm, stride_ob, stride_oh, stride_om, nheads, seqlen_q, seqlen_k, seqlen_q_rounded, headdim, CACHE_KEY_SEQLEN_Q, CACHE_KEY_SEQLEN_K, BIAS_TYPE: tl.constexpr, BLOCK_HEADDIM: tl.constexpr, EVEN_M: tl.constexpr, EVEN_N: tl.constexpr, EVEN_HEADDIM: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, GQA_GROUPS: tl.constexpr, QK_CHUNK: tl.constexpr=0)
def flash_configs()
    # The tiles the certifier proves per key (workstream 1) where the profile declares no hand table of tiles (`launch_keys.flash_tiles_certified`)
```

`nbxtensor.ops.flash_attention_m8n8k4`

```python
def unit_flash_configs()
    # The tiles the certifier proves per key (workstream 1)
def flash_attention_m8n8k4_kernel(Q, K, V, Bias, Out, Lse, softmax_scale, stride_qb, stride_qh, stride_qm, stride_kb, stride_kh, stride_kn, stride_vb, stride_vh, stride_vn, stride_bb, stride_bh, stride_bm, stride_ob, stride_oh, stride_om, nheads, seqlen_q, seqlen_k, seqlen_q_rounded, headdim, Q_BUCKET, K_BUCKET, MB: gl.constexpr, NS: gl.constexpr, DA: gl.constexpr, DB: gl.constexpr, GQA_GROUPS: gl.constexpr, HAS_BIAS: gl.constexpr, SPLIT: gl.constexpr, HI_EXP: gl.constexpr, LO_SHIFT: gl.constexpr, KSA: gl.constexpr, KSB: gl.constexpr)
def p_layout(MB: int, NS: int, NBO: int, WM: int)
    # P as [MB, 2, 8, 4, BN/4] = (mb, mi3, mi, k, j)
def staged_shared_bytes(BM: int, BN: int, DA: int, DB: int, split: bool)
    # The shared memory the kernel above allocates by name for one program
def head_parts(headdim: int)
    # The head dim as DA + DB, each a power of two >= 16 (DB may be 0)
def flash_layouts(MB: int, NS: int, DA: int, DB: int, WM: int)
    # Every layout the kernel takes, for MB 16-row bands over WM warps (WN = 1).
def flash_layout(name, MB, NS, DA, DB, WM)
    # One of the kernel's layouts (`flash_layouts`), evaluated at compile time from its constexprs.
```

`nbxtensor.ops.flash_decode`

```python
def flash_decode_reduce_kernel(opart_ptr, mpart_ptr, lpart_ptr, out_ptr, stride_oh, stride_os, stride_og, stride_mh, stride_ms, stride_outh, stride_outg, SPLIT: tl.constexpr, GROUPS: tl.constexpr, BLOCK_G: tl.constexpr, BLOCK_D: tl.constexpr, D: tl.constexpr)
    # Combine the split partials via log-sum-exp correction.
```

`nbxtensor.ops.flip_op`

```python
def flip_1d_kernel(src_ptr, dst_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # Reverse a 1D contiguous tensor
def flip_strided_kernel(src_ptr, dst_ptr, n_elements, dim_size, stride_dim, stride_post, BLOCK_SIZE: tl.constexpr)
    # Flip along a single dimension of an N-D contiguous tensor.
```

`nbxtensor.ops.floor`

```python
def floor_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
def ceil_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
def round_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
def trunc_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.full_op`

```python
def full_kernel(output_ptr, fill_value, n_elements, BLOCK_SIZE: tl.constexpr)
    # Fill output tensor with a constant scalar value.
```

`nbxtensor.ops.fused_moe`

```python
def fused_moe_kernel(a_ptr, expert_ptrs_ptr, c_ptr, topk_weights_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_post_padded_ptr, N, K, EM, num_valid_tokens, NV_BUCKET, NUM_EXPERTS, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, BLOCK_SIZE_M: tl.constexpr, MUL_ROUTED_WEIGHT: tl.constexpr, top_k: tl.constexpr, compute_type: tl.constexpr, TOPK_DIVIDE: tl.constexpr=True, BLOCK_SIZE_N: tl.constexpr=64, BLOCK_SIZE_K: tl.constexpr=32, GROUP_SIZE_M: tl.constexpr=8)
    # Grouped GEMM with absolute expert pointer table.
def fused_moe_wna16_kernel(a_ptr, qw_ptrs_ptr, sc_ptrs_ptr, mn_ptrs_ptr, c_ptr, topk_weights_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_post_padded_ptr, N, K, EM, num_valid_tokens, stride_am, stride_ak, stride_qk, stride_qn, stride_sg, stride_sn, stride_cm, stride_cn, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr, MUL_ROUTED_WEIGHT: tl.constexpr, top_k: tl.constexpr, compute_type: tl.constexpr, QGROUP: tl.constexpr, QPACK: tl.constexpr, TOPK_DIVIDE: tl.constexpr=True)
    # Grouped GEMM over int4-g128-asym experts: in-register dequant.
def fused_moe_fp32b_kernel(a_ptr, expert_ptrs_ptr, c_ptr, topk_weights_ptr, sorted_token_ids_ptr, expert_ids_ptr, num_tokens_post_padded_ptr, N, K, EM, num_valid_tokens, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, BLOCK_SIZE_M: tl.constexpr, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr, GROUP_SIZE_M: tl.constexpr, MUL_ROUTED_WEIGHT: tl.constexpr, top_k: tl.constexpr, compute_type: tl.constexpr, TOPK_DIVIDE: tl.constexpr=True)
    # The wna16 kernel's BYTE ORACLE
def silu_and_mul_kernel(input_ptr, output_ptr, M, N, stride_im, stride_in, stride_om, stride_on, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Fused SwiGLU
def silu_mul_split_kernel(gate_ptr, up_ptr, output_ptr, M, N, stride_gm, stride_gn, stride_um, stride_un, stride_om, stride_on, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Fused SwiGLU with split gate/up tensors
```

`nbxtensor.ops.fused_moe_m8n8k4`

```python
def fused_moe_m8n8k4_kernel(A, expert_ptrs, C, topk_w, sorted_ids, expert_ids, num_post_padded, N, K, EM, num_valid, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, MUL_ROUTED_WEIGHT: gl.constexpr, TOP_K: gl.constexpr, TOPK_DIVIDE: gl.constexpr, B_K_CONTIG: gl.constexpr, MB: gl.constexpr, NB: gl.constexpr, BK: gl.constexpr, GROUP_M: gl.constexpr, L: gl.constexpr, LA: gl.constexpr, LB: gl.constexpr, GA: gl.constexpr, GB: gl.constexpr)
    # the fused MoE grouped GEMM on the m8n8k4 matrix unit: fused_moe_kernel's contract, fp16 experts
```


`nbxtensor.ops.fused_upsample_conv`

```python
class BroadcastClonePyroxy
    # Sentinel returned by an intercepted aten.clone op whose input is a broadcast-view (stride=0 on some dim from a preceding aten.expand) and whose consumer chain is `aten.view -> aten.pixel_shuffle`.
def make_upsample_proxy_interceptor()
    # Return an interceptor that turns an upsample into a FusionUpsampleProxy (no compute, no allocation of the full upsampled tensor).
```

`nbxtensor.ops.gather_op`

```python
def gather_kernel(inp, index, out, N, inp_dim_stride, idx_stride_outer, idx_stride_dim, idx_stride_inner, inp_stride_outer, inp_stride_inner, out_stride_outer, out_stride_dim, out_stride_inner, outer_size, dim_size, inner_size, BLOCK_SIZE: tl.constexpr)
    # Gather kernel: works for any tensor rank via pre-computed strides.
```

`nbxtensor.ops.gated_delta_rule`

```python
GATED_DELTA_RULE_INPUT_DTYPES = (float16, bfloat16, float32)   # the dtypes q, k, v, beta may arrive in
GATED_DELTA_RULE_COMPUTE_DTYPES = (float32,)                   # the compute dtype this release runs in
GATED_DELTA_RULE_MIN_LENGTH = 1                                # one token; L is symbolic above it (no token: refused by name)
def gated_delta_rule_scan_kernel(q_ptr, k_ptr, v_ptr, g_ptr, beta_ptr, s_in_ptr, o_ptr, ...)
    # serial scan, grid (B, Hv, cdiv(dv, BV)); a dk x BV float32 state tile stays on chip; BV and warps are certified candidates
def gated_delta_rule_shapes(q, k, v, g, beta, state=None) -> tuple
def gated_delta_rule_dtypes(q, k, v, g, beta, state, compute_dtype) -> DType   # on the operands' DTypes (state None: zeros)
def gated_delta_rule_wrapper(q, k, v, g, beta, state=None, *, qk_l2norm: bool, eps: float, scale: float, compute_dtype)
    # The gated delta rule over q, k [B, L, Hk, dk], v [B, L, Hv, dv], g, beta [B, L, Hv] from state [B, Hv, dk, dv]
    # float32 (None: zeros) -> (o [B, L, Hv, dv] at v's dtype, state_out float32), at any length L >= 1: the state
    # handed back is the next call's start (a prompt in two calls, or then one token at a time, is one recurrence).
    # Refuses by name: compute dtype not float32, g or state not float32, inputs not float16/bfloat16/float32, bad
    # shapes, Hv % Hk != 0, L < 1. No chunk size anywhere: not an argument, not in the launch key.
# The census beside the module (gated_delta_rule_census.json: every call of the op, by its dimensions) is read by
# private names (_GATED_DELTA_RULE_CENSUS, _GATED_DELTA_RULE_CENSUS_FORMAT, _gated_delta_rule_census: format and cells
# checked, a file that does not hold refused by name with RuntimeError); they are not API.
GATED_DELTA_RULE_PATHS = ("serial", "chunked")
    # length above one token); a file that does not hold is refused by name (RuntimeError)
def gated_delta_rule_path(B: int, L: int, Hk: int, Hv: int, dk: int, dv: int, dtype: DType) -> str
    # "serial" for one token; otherwise the call's cell: "chunked" when its chunked_from_length is a length <= L,
    # "serial" when null or longer; dimensions in no cell: ValueError naming them and the measurement tool
def gated_delta_rule_op(q, k, v, g, beta, state=None, *, qk_l2norm: bool, eps: float, scale: float, compute_dtype)
    # the serial scan or the chunked form, as gated_delta_rule_path answers; the same contract and state either way.
    # Dispatch name: "gated_delta_rule".
```

`nbxtensor.ops.gated_delta_rule_chunked` (ported from flash-linear-attention, MIT; `THIRD_PARTY_NOTICES.md`)

```python
GATED_DELTA_RULE_SUB_BLOCK = 16                      # the sub-block of the fused triangular solve
GATED_DELTA_RULE_CHUNK = 64                          # 4 sub-blocks: the tokens solved together
def gated_delta_rule_chunk_prepare_kernel(...)       # grid (chunks, B * Hv): gc, W, U of each chunk
def gated_delta_rule_chunk_state_kernel(...)         # grid (cdiv(dv, BV), B * Hv): the serial loop over chunks, V' and the states
def gated_delta_rule_chunk_output_kernel(...)        # grid (cdiv(dv, BV), chunks, B * Hv): the output
def gated_delta_rule_chunked_workspace(B: int, L: int, Hv: int, dk: int, dv: int) -> Dict[str, Tuple[int, ...]]
    # the float32 workspace by name: w [B, L, Hv, dk], u [B, L, Hv, dv], gc [B, L, Hv], states [B, cdiv(L, 64), Hv, dk, dv]
def gated_delta_rule_chunked_launch(q, k, v, g, beta, state, out, state_out, ws, *, qk_l2norm: bool, eps: float, scale: float) -> None
    # the three launches over buffers already formed (the workspace by name)
def gated_delta_rule_chunked_wrapper(q, k, v, g, beta, state=None, *, qk_l2norm: bool, eps: float, scale: float, compute_dtype)
    # the contract of gated_delta_rule_wrapper (shapes, dtypes, refusals, the state in and out float32), chunked
```

Its cost: `nbxtensor.ops._cost.gated_delta_rule(q, k, v, g, beta, state, *, qk_l2norm, compute_dtype) -> Cost` on
`operand.Spec`s, refused where the wrapper refuses: the output and the state out (both returned, no workspace), every
operand read once, both outputs written once, the recurrence's flops at L tokens.
The chunked form's: `nbxtensor.ops._cost.gated_delta_rule_chunked(q, k, v, g, beta, state, *, qk_l2norm,
compute_dtype) -> Cost`, the same refusals: the output and the state out (returned), then the float32 workspace
`gated_delta_rule_chunked_workspace` names; the bytes of its three launches; its products' flops per 64-token chunk.

`nbxtensor.ops.ge`

```python
def ge_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
def ge_scalar_kernel(x_ptr, output_ptr, n_elements, scalar, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.gelu`

```python
def gelu_forward_kernel(input_ptr, output_ptr, n_elements, approximate: tl.constexpr, BLOCK_SIZE: tl.constexpr)
    # GELU forward.
```

`nbxtensor.ops.gemv_vec`

```python
def gemv_vec_kernel(A_ptr, B_ptr, C_ptr, N, K, N_BUCKET, K_BUCKET, stride_an, stride_am, stride_bm, stride_cn, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr)
```

`nbxtensor.ops.glu`

```python
def glu_forward_kernel(input1_ptr, input2_ptr, output_ptr, size, act_func: tl.constexpr, BLOCK_SIZE: tl.constexpr)
    # GLU forward
```

`nbxtensor.ops.grid_sampler`

```python
def grid_sampler_2d_kernel(inp_ptr, grid_ptr, out_ptr, C, H, W, OUT_SPATIAL, stride_in, stride_ic, stride_ih, stride_iw, stride_gn, stride_gs, stride_gc, stride_on, stride_oc, stride_os, MODE: tl.constexpr, PAD_BORDER: tl.constexpr, ALIGN: tl.constexpr, BLOCK_C: tl.constexpr)
```

`nbxtensor.ops.group_norm_tiled`

```python
def group_norm_stats_kernel(X, Mean, Rstd, group_size, C, HW, num_groups, eps, BLOCK_SIZE: tl.constexpr)
def group_norm_apply_kernel(X, Y, W, B, Mean, Rstd, group_size, C, HW, num_groups, scale_by_weight: tl.constexpr, add_bias: tl.constexpr, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.groupnorm`

```python
def group_norm_forward_kernel(X, Y, W, B, Mean, Rstd, group_size, C, HW, num_groups, eps, PROG_BUCKET, HIDDEN_BUCKET, scale_by_weight: tl.constexpr, add_bias: tl.constexpr, BLOCK_SIZE: tl.constexpr)
    # One program handles one (batch, group) pair.
```

`nbxtensor.ops.gt`

```python
def gt_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
def gt_scalar_kernel(x_ptr, output_ptr, n_elements, scalar, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.hardsigmoid`

```python
def hardsigmoid_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.hardswish`

```python
def hardswish_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.im2col`

```python
def im2col_kernel(inp_ptr, out_ptr, C, IH, IW, OW, L, KH: tl.constexpr, KW: tl.constexpr, stride_h: tl.constexpr, stride_w: tl.constexpr, pad_h: tl.constexpr, pad_w: tl.constexpr, dil_h: tl.constexpr, dil_w: tl.constexpr, in_sn, in_sc, in_sh, in_sw, out_sn, out_sc, out_sl, BLOCK_L: tl.constexpr)
```

`nbxtensor.ops.index_add`

```python
def index_add_gather_kernel(x, src, index, out, dim_size, inp_shape_dim, inner_size, alpha, src_stride_outer, src_stride_dim, src_stride_inner, INNER_BLOCK: tl.constexpr)
    # One program == one (outer, dest, inner-tile) output cell.
```

`nbxtensor.ops.index_put_op`

```python
def index_put_kernel(out_ptr, idx_ptr, val_ptr, T, N, R, fault_ptr, FAULT_CODE: tl.constexpr, VAL_SCALAR: tl.constexpr, ACCUMULATE: tl.constexpr, BLOCK_SIZE: tl.constexpr)
    # out[idx[off // T], off % T] {=|+=} values[off] for off < N.
```

`nbxtensor.ops.index_select`

```python
def index_select_kernel(inp, out, M, N, index, index_len, fault_ptr, FAULT_CODE: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # `debug=True` keeps the `tl.device_assert` below in the compiled kernel regardless of TRITON_DEBUG
def index_select_mid_kernel(inp, out, outer, N, inner, index, index_len, fault_ptr, FAULT_CODE: tl.constexpr, BLOCK: tl.constexpr)
    # Gather along a MIDDLE axis of a contiguous input read as (outer, N, inner)
```

`nbxtensor.ops.isfinite`

```python
def isfinite_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.isinf`

```python
def isinf_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.isnan`

```python
def isnan_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.layernorm`

```python
def layer_norm_forward_kernel(input_ptr, weight_ptr, bias_ptr, mean_ptr, inv_std_ptr, output_ptr, batch_dim, feat_dim, BATCH_BUCKET, FEAT_BUCKET, input_batch_stride, input_feat_stride, output_batch_stride, output_feat_stride, eps, scale_by_weight: tl.constexpr, add_bias: tl.constexpr, save_stats: tl.constexpr, BLOCK_SIZE_BATCH: tl.constexpr, BLOCK_SIZE_FEAT: tl.constexpr)
    # Layer normalization forward.
```

`nbxtensor.ops.le`

```python
def le_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
def le_scalar_kernel(x_ptr, output_ptr, n_elements, scalar, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.leaky_relu`

```python
def leaky_relu_forward_kernel(input_ptr, output_ptr, n_elements, negative_slope, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.lerp`

```python
def lerp_tensor_forward_kernel(input_ptr, end_ptr, weight_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # Lerp with tensor weight
def lerp_scalar_head_kernel(input_ptr, end_ptr, output_ptr, n_elements, weight, BLOCK_SIZE: tl.constexpr)
    # Lerp with scalar weight < 0.5
def lerp_scalar_tail_kernel(input_ptr, end_ptr, output_ptr, n_elements, weight, BLOCK_SIZE: tl.constexpr)
    # Lerp with scalar weight >= 0.5
```

`nbxtensor.ops.linspace_op`

```python
def linspace_kernel(out_ptr, out_stride0, start, mid, end, step_size, steps, BLOCK_SIZE: tl.constexpr)
    # Generate evenly spaced values from start to end.
```

`nbxtensor.ops.log`

```python
def log_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.log10`

```python
def log10_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.log2`

```python
def log2_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.log_sigmoid`

```python
def log_sigmoid_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.logical_and`

```python
def logical_and_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.logical_not`

```python
def logical_not_forward_kernel(x_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.logical_or`

```python
def logical_or_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.logical_xor`

```python
def logical_xor_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # Logical XOR
```

`nbxtensor.ops.loss_wrappers`

```python
def mse_loss_wrapper(input, target, reduction: int=1)
    # MSE Loss.
def nll_loss_wrapper(input, target, weight=None, reduction: int=1, ignore_index: int=-100)
    # NLL Loss.
def cross_entropy_wrapper(input, target, weight=None, reduction: int=1, ignore_index: int=-100, label_smoothing: float=0.0)
    # Cross entropy loss
```

`nbxtensor.ops.lt`

```python
def lt_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
def lt_scalar_kernel(x_ptr, output_ptr, n_elements, scalar, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.masked_fill`

```python
def masked_fill_forward_kernel(input_ptr, mask_ptr, output_ptr, n_elements, fill_value, BLOCK_SIZE: tl.constexpr)
    # out = fill_value where mask is True, else input.
```

`nbxtensor.ops.matmul`

```python
def matmul_kernel(a_ptr, b_ptr, c_ptr, M, N, K, M_BUCKET, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, IEEE_PRECISION: tl.constexpr=False, PROMOTE_B: tl.constexpr=False, PROMOTE_A: tl.constexpr=False, EPILOGUE: tl.constexpr=0, BLOCK_M: tl.constexpr=64, BLOCK_N: tl.constexpr=64, BLOCK_K: tl.constexpr=32, GROUP_M: tl.constexpr=8)
    # C = A @ B where A is [M, K], B is [K, N], C is [M, N].
def addmm_kernel(a_ptr, b_ptr, bias_ptr, c_ptr, M, N, K, M_BUCKET, stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn, alpha, beta, IEEE_PRECISION: tl.constexpr=False, PROMOTE_B: tl.constexpr=False, PROMOTE_A: tl.constexpr=False, PROMOTE_BIAS: tl.constexpr=False, EPILOGUE: tl.constexpr=0, BLOCK_M: tl.constexpr=64, BLOCK_N: tl.constexpr=64, BLOCK_K: tl.constexpr=32, GROUP_M: tl.constexpr=8)
    # C = beta * bias + alpha * (A @ B) where bias is [N].
```

`nbxtensor.ops.matmul_m8n8k4`

```python
def matmul_m8n8k4_kernel(A, B, Bias, C, M, N, K, stride_az, stride_am, stride_ak, stride_bz, stride_bk, stride_bn, stride_cz, stride_cm, stride_cn, stride_xz, stride_xm, stride_xn, alpha, beta, HAS_BIAS: gl.constexpr, PROMOTE_BIAS: gl.constexpr, EPILOGUE: gl.constexpr, B_K_CONTIG: gl.constexpr, SPLIT_A: gl.constexpr, SPLIT_B: gl.constexpr, HI_EXP: gl.constexpr, LO_SHIFT: gl.constexpr, MB: gl.constexpr, NB: gl.constexpr, BK: gl.constexpr, GROUP_M: gl.constexpr, L: gl.constexpr, LA: gl.constexpr, LB: gl.constexpr, GA: gl.constexpr, GB: gl.constexpr)
def split_exponent(m, HI_EXP: gl.constexpr)
    # The exponent s of the power-of-two scale 2^s that brings a largest magnitude m (fp32) into [2^HI_EXP, 2^(HI_EXP+1))
def hi_lo(x, LO_SHIFT: gl.constexpr)
    # fp32 x (already scaled) as hi = fp16(x) and lo = fp16((x - hi) 2^LO_SHIFT)
def mm_layouts(MB: int, NB: int, WM: int, WN: int, BK: int, b_k_contig: bool)
    # Every layout the kernel takes for a tile of 16 MB x 16 NB x BK over WM x WN warps.
```

`nbxtensor.ops.matrix_units` - the matrix unit a device declares, checked against the kernels the library builds

```python
def matrix_unit(vendor_profile: dict | None = None) -> dict
    # The profile's `matrix_unit` (shape, operand and accumulator dtypes, measured tiles), `{}` when it declares none;
    # a unit, dtype or tile the library has no kernel for is refused by name (ValueError). `vendor_profile`: a profile
    # to read (a planner's, for a device that is not this process's); the profile in force when None.
    # The one decision point: the wrappers, the launch keys and `_configs`' tile choices read it.
```

`nbxtensor.ops.max_pool2d`

```python
def max_pool2d_forward_kernel(input_ptr, output_ptr, indices_ptr, in_stride_n, in_stride_c, in_stride_h, in_stride_w, in_c, in_h, in_w, out_h, out_w, kernel_h: tl.constexpr, kernel_w: tl.constexpr, stride_h: tl.constexpr, stride_w: tl.constexpr, padding_h: tl.constexpr, padding_w: tl.constexpr, dilation_h: tl.constexpr, dilation_w: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr)
```

`nbxtensor.ops.max_pool3d`

```python
def max_pool3d_forward_kernel(input_ptr, output_ptr, indices_ptr, in_stride_n, in_stride_c, in_stride_t, in_stride_h, in_stride_w, in_c, in_t, in_h, in_w, out_t, out_h, out_w, kernel_t: tl.constexpr, kernel_h: tl.constexpr, kernel_w: tl.constexpr, stride_t: tl.constexpr, stride_h: tl.constexpr, stride_w: tl.constexpr, padding_t: tl.constexpr, padding_h: tl.constexpr, padding_w: tl.constexpr, dilation_t: tl.constexpr, dilation_h: tl.constexpr, dilation_w: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_W: tl.constexpr)
```

`nbxtensor.ops.max_reduce`

```python
def max_kernel_mid(inp, mid, M, BLOCK_SIZE: tl.constexpr)
    # Pass 1
def max_kernel_result(mid, out, mid_size, BLOCK_MID: tl.constexpr)
    # Pass 2
def max_kernel(inp, out_value, out_index, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Max reduction along compressed inner dim N.
```

`nbxtensor.ops.maximum`

```python
def maximum_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.mean`

```python
def mean_forward_kernel(input_ptr, output_ptr, batch_dim, feat_dim, BATCH_BUCKET, FEAT_BUCKET, input_batch_stride, input_feat_stride, BLOCK_SIZE_BATCH: tl.constexpr, BLOCK_SIZE_FEAT: tl.constexpr)
    # Mean reduction over the last dimension
```

`nbxtensor.ops.min_reduce`

```python
def min_kernel_mid(inp, mid, M, BLOCK_SIZE: tl.constexpr)
    # Pass 1
def min_kernel_result(mid, out, mid_size, BLOCK_MID: tl.constexpr)
    # Pass 2
def min_kernel(inp, out_value, out_index, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Min reduction along compressed inner dim N.
```

`nbxtensor.ops.minimum`

```python
def minimum_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.mish`

```python
def mish_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.mma_m8n8k4`

```python
def acc_layout(MB: int, NB: int, WM: int, WN: int)
    # The [MB, 2, 8, NB, 2, 2, 4] accumulator over WM x WN warps (WM | MB, WN | NB, all powers of two).
def frag_a_layout(MB: int, NB: int, WM: int, WN: int)
    # One k-step of the A operand, [16 MB, 4] = (row, k), in the registers acc_layout(MB, NB, WM, WN) needs.
def frag_b_layout(MB: int, NB: int, WM: int, WN: int)
    # One k-step of the B operand, [16 NB, 4] = (column, k), in the registers acc_layout(MB, NB, WM, WN) needs.
def acc_rows_cols(L: gl.constexpr, MB: gl.constexpr, NB: gl.constexpr)
    # Row and column index of every accumulator element, broadcastable over L ([.., 1, 1, 1, 1] / [1, 1, 1, ..]).
def row_layout_rows(L: gl.constexpr, MB: gl.constexpr)
    # Row index [MB, 2, 8] in the layout of a row statistic of L (L with its four column dims reduced).
def row_max(x)
def row_sum(x)
def bcast_rows(r, L: gl.constexpr)
    # A [MB, 2, 8] row statistic -> broadcastable over accumulator L (any NB
def stage_k_inner(smem, tile, R: gl.constexpr, KK: gl.constexpr)
    # tile [R, KK] whose k runs along its columns -> smem [(KK/4) R, 4] laid out [k-step, R, 4].
def stage_k_outer(smem, tile, KK: gl.constexpr, C: gl.constexpr)
    # tile [KK, C] whose k runs along its rows -> smem [(KK/4) C, 4] laid out [k-step, C, 4].
def mma_k4(sa, a_row0, sb, b_row0, acc, MB: gl.constexpr, NB: gl.constexpr, LA: gl.constexpr, LB: gl.constexpr, L: gl.constexpr)
    # acc += A[:, 4j:4j+4] @ B[4j:4j+4, :] for the k-step whose rows start at a_row0 / b_row0 of the staged operands (16 MB rows of sa, 16 NB rows of sb).
```

`nbxtensor.ops.moe_align`

```python
def moe_align_count_kernel(topk_ids_ptr, counts_ptr, n, N_BUCKET, BE: tl.constexpr, E: tl.constexpr, CH: tl.constexpr, BT: tl.constexpr, BF: tl.constexpr)
    # Grid over chunks
def moe_align_scan_kernel(counts_ptr, base_ptr, offsets_ptr, padded_ptr, num_post_pad_ptr, P, N_BUCKET, BS: tl.constexpr, BE: tl.constexpr, E: tl.constexpr, BP: tl.constexpr, BF: tl.constexpr)
    # Single program
def moe_align_stage2_kernel(offsets_ptr, padded_ptr, sorted_ids_ptr, expert_ids_ptr, n, max_total, BS: tl.constexpr, BE: tl.constexpr, E: tl.constexpr, BLK: tl.constexpr, BF: tl.constexpr)
    # Grid over output positions
def moe_align_scatter_kernel(topk_ids_ptr, base_ptr, offsets_ptr, sorted_ids_ptr, n, N_BUCKET, BE: tl.constexpr, E: tl.constexpr, CH: tl.constexpr, BLKT: tl.constexpr, BN: tl.constexpr)
    # Grid over tiles of pairs
def launch(ids, counts, base, offsets, padded, sorted_ids, expert_ids, num_post_pad, n, max_total, BS, BE, E, nb, CH=CHUNK)
    # The four launches of the alignment on the caller's buffers
```

`nbxtensor.ops.moe_decode_vec`

```python
def moe_gateup_vec_kernel(x_ptr, topk_ids_ptr, gate_qw_tab, gate_sc_tab, gate_mn_tab, up_qw_tab, up_sc_tab, up_mn_tab, h_ptr, K, N, stride_wk, stride_wn, stride_sg, stride_sn, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP: tl.constexpr, PACK: tl.constexpr)
def moe_down_combine_vec_kernel(h_ptr, topk_ids_ptr, topk_w_ptr, down_qw_tab, down_sc_tab, down_mn_tab, out_ptr, Kd, N, stride_wk, stride_wn, stride_sg, stride_sn, TOP_K: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP: tl.constexpr, PACK: tl.constexpr)
    # The combine IS the kernel
def moe_down_split_vec_kernel(h_ptr, topk_ids_ptr, topk_w_ptr, down_qw_tab, down_sc_tab, down_mn_tab, part_ptr, Kd, N, stride_wk, stride_wn, stride_sg, stride_sn, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP: tl.constexpr, PACK: tl.constexpr)
    # ADOPTED second pass (2026-08-25)
def moe_part_reduce_kernel(part_ptr, out_ptr, N, TOP_K: tl.constexpr, BLOCK_N: tl.constexpr)
    # Fixed-order sum of the TOP_K weighted partials: deterministic (the same contract as flash_decode_reduce
def moe_gateup_vec_half_kernel(x_ptr, topk_ids_ptr, gate_tab, up_tab, h_ptr, K, N, stride_wk, stride_wn, TOP_K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, W_BF16: tl.constexpr)
def moe_down_split_vec_half_kernel(h_ptr, topk_ids_ptr, topk_w_ptr, down_tab, part_ptr, Kd, N, stride_wk, stride_wn, TOP_K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, W_BF16: tl.constexpr)
```

`nbxtensor.ops.moe_device_residency`

```python
def expert_slot_assign_kernel(ids_ptr, slot_of_ptr, owner_ptr, stamp_ptr, clock_ptr, slot_out_ptr, miss_out_ptr, layer_base, S, TOP_K: tl.constexpr, BLOCK_S: tl.constexpr)
def expert_miss_copy_kernel(miss_ptr, slot_ptr, host_g, host_u, host_d, slot_g, slot_u, slot_d, layer_base, n_g, n_u, n_d, BLOCK: tl.constexpr, W_BF16: tl.constexpr)
def measure_miss_copy(nbytes: int, reps: int, blocks, warps, experts: int)
    # `expert_miss_copy_kernel` on this device, launched as the engine's expert store launches it
```

`nbxtensor.ops.moe_wrappers`

```python
def launch_fused_moe(hidden_states, expert_ptrs, output, topk_weights, aligned_at, N, K, stride_bk, stride_bn, top_k, mul_routed_weight=False, topk_divide=True)
    # One grouped-GEMM pass on the kernel the rule gives it (the matrix unit at its tile, else the FMA kernel), whatever share of the layer it computes; `aligned_at(block_m)`: the share's routing aligned at that row block
def invoke_fused_moe(hidden_states, expert_ptrs, output, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded, N, K, stride_bk, stride_bn, top_k, mul_routed_weight=False, topk_divide=True)
    # Launch fused MoE grouped GEMM kernel (absolute pointer table).
def fused_moe_unit_tiles(hidden_states)
    # the matrix-unit tiles a fused MoE launch on these activations can run at (fp16 only): its certification's candidates
def fused_moe_unit_tile(hidden_states, expert_ptrs, output, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded, N, K, stride_bk, stride_bn, top_k, mul_routed_weight=False, topk_divide=True)
    # the matrix unit's tile a fused MoE launch runs at (fp16 experts on a profile that declares a unit), else None
def invoke_fused_moe_m8n8k4(hidden_states, expert_ptrs, output, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded, N, K, stride_bk, stride_bn, top_k, tile, mul_routed_weight=False, topk_divide=True)
    # invoke_fused_moe on the m8n8k4 matrix unit at `tile`, the routing aligned at the tile's rows
def invoke_fused_moe_wna16(hidden_states, qw_ptrs, sc_ptrs, mn_ptrs, output, topk_weights, sorted_token_ids, expert_ids, num_tokens_post_padded, N, K, stride_qk, stride_qn, stride_sg, stride_sn, top_k, mul_routed_weight=False, topk_divide=True)
    # Launch the W4 fused MoE grouped GEMM (int4-g128-asym experts, in-register dequant: byte-gated vs fused_moe_fp32b_kernel).
def moe_align_block_size(topk_ids_flat, block_size, num_experts, device_idx, pairs=None)
    # Sort a layer's (token, expert) pairs by expert and pad each expert's run to `block_size`, ON the device (the three `moe_align` stages): (sorted_token_ids, expert_ids, num_tokens_post_padded); `pairs` is the layer's pair count when the ids are one device's share of it (the launch key's length class)
def moe_decode_vec_half_pass(hidden_states, tables, dev, flat_indices, flat_scores, top_k, K, N_gate, bf16)
    # One token through a routed layer of half-precision experts: gate/up with SwiGLU, the down partials weighted by the scores, their fixed-order sum; [1, K] -> [1, K]. `tables` carries the pointer tables and strides per device, indexed by what `flat_indices` holds (an expert's number, or its slot)
def moe_decode_vec_int4_pass(hidden_states, tables, dev, flat_indices, flat_scores, top_k, K, N_gate, split_down)
    # One token through a routed layer of int4-g128 experts: gate/up with SwiGLU, then the down projection: `split_down`: the expert axis on the grid and the partials' fixed-order sum, else the fused down combine; [1, K] -> [1, K]. `tables`: the quantized pointer tables per device (`q_tables`). Launch settings: the module's named constants (hand-measured 2026-08-25, not certified)
MOE_BLOCK_M
    # The row block the grouped kernel runs at: the block a caller aligns the routing by
MOE_INT4_GROUP
    # The quantization group the int4 one-token band reads (128): experts take the band only when their scales say so
```

`nbxtensor.ops.moe_fused`

```python
def fused_moe(gate_scores, hidden_states, gate_weights, up_weights, down_weights, top_k: int, num_experts: int, *, norm_topk_prob: bool = True, topk_indices=None, topk_weights=None, weights_per_call: bool = False, store=None, layer=None, int4_band: bool = True, split_down: bool = True, dump=None, label: str = "", log_memory: bool = False)
    # One mixture-of-experts layer: [tokens, K] (or [B, S, K]) -> the routed SwiGLU sum, on the activations' device (current again on return). Routing: the router's scores (`gate_scores`, any softmax already run, top-k then renormalised when `norm_topk_prob`), or a blended `topk_indices` + `topk_weights` pair taken verbatim. Experts: one weight per expert and projection (dense [N, K] / [K, N], or int4-g128 `QuantizedTensor`), on devices or on the host (promoted for the call); `weights_per_call` when the caller promoted them for this call; `store` an `ExpertSlotStore` serving `layer`. Path: the one-token SIMT band (int4 when `int4_band`, its down split when `split_down`; half precision), the grouped GEMMs on one device, the store's runs of experts, or the split-layer op. Refuses by name, before any device, missing activations, half a blended routing, no routing, and a backend that cannot read through a pointer loaded from memory. `dump(label, tensor)`: called with the intermediate values (and the placement and stride lines logged under `label`); `log_memory`: the device's live bytes logged around a host promotion
class StackedSlabPromotion(fetch, device_idx: int)
    # A fetch wrapper for a stacked expert slab reader: a host-resident slab brought to `device_idx` once and whole; `.per_call` True once one was (the call's weights then live for it alone)
```

`nbxtensor.ops.moe_multi_device`

```python
def fused_moe_across_devices(hidden_states, flat_indices, flat_scores, tables, top_k: int, num_experts: int, n_gate: int, act_dev: int)
    # The routed SwiGLU sum of a layer whose experts sit on several devices, [M, K] on `act_dev`: for each device of `tables.device_experts`, the pairs routed to its experts are aligned there and mapped back to their flat positions, the three grouped passes run against the device's own table, and its per-token share crosses back and is added. `tables`: the layer's `PtrTables`; `n_gate`: the experts' intermediate width; `block_m`: the alignment's block (`moe_wrappers.MOE_BLOCK_M`)
```

`nbxtensor.ops.moe_route`

```python
MOE_ROUTE_INPUT_DTYPES = (float16, bfloat16, float32)   # the dtypes hidden and router_weight may arrive in
MOE_ROUTE_SCORE_FNS = ("sigmoid", "softmax")
MOE_ROUTE_GROUP_SCORES = ("top2_sum", "max")
MOE_ROUTE_MAX_EXPERTS = 256                             # one row of experts per program
MOE_ROUTE_TOKENS = (1,)                                 # the token step; more tokens are refused by name
def moe_route_kernel(x_ptr, w_ptr, bias_ptr, idx_ptr, wt_ptr, E, H, TOP_K, N_GROUP, TOPK_GROUP, ...)
    # one program per token row: the fp32 router product over BLOCK_H tiles, scores, bias, groups, two selections, gather, renorm, scale in registers; BLOCK_H and warps are certified candidates
def moe_route_shapes(hidden, router_weight, choice_bias) -> tuple   # (T, H, E)
def moe_route_dtypes(hidden, router_weight, choice_bias) -> None
def moe_route_attributes(E, *, score_fn, top_k, n_group, topk_group, group_score, fill, renorm_eps, scale) -> None
def moe_route(hidden, router_weight, *, choice_bias, score_fn, top_k, n_group, topk_group, group_score, fill, renorm_eps, scale)
    # The routing of hidden [T, H] over router_weight [E, H] (+ choice_bias [E] float32 or None) -> (indices [T, top_k]
    # int64, weights [T, top_k] float32): s = sigmoid|softmax(fp32 product), choice c = s + bias, the topk_group best of
    # n_group groups by top2_sum|max of c (the others at `fill`), top_k of c, weights = s at the chosen ids, then
    # / (sum + renorm_eps) when renorm_eps is not None, then * scale. n_group 1 = the ungrouped routing. Slots largest
    # first, the slot order not part of the contract. No attribute has a default. Refuses by name: bad shapes or dtypes,
    # E > 256, T != 1, groups that do not cut E, topk_group or top_k out of range, fill NaN or +inf, bad renorm_eps.
```

`nbxtensor.ops.mse_loss`

```python
def mse_loss_partial_kernel(inp, target, mid, M, BLOCK_SIZE: tl.constexpr, reduction: tl.constexpr)
    # Pass 1
def mse_loss_reduce_kernel(mid, out, mid_size, BLOCK_MID: tl.constexpr)
    # Pass 2
def mse_loss_none_kernel(inp_ptr, target_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # Pointwise (no reduction)
```

`nbxtensor.ops.mul`

```python
def mul_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # out = x * y (tensor * tensor)
def mul_scalar_kernel(x_ptr, output_ptr, n_elements, scalar, BLOCK_SIZE: tl.constexpr)
    # out = x * scalar
def mul_scalar_dev_kernel(x_ptr, s_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # out = x * s where s is a 0-d DEVICE tensor.
```

`nbxtensor.ops.nan_to_num`

```python
def nan_to_num_forward_kernel(input_ptr, output_ptr, n_elements, nan_val, posinf_val, neginf_val, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.ne`

```python
def ne_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
def ne_scalar_kernel(x_ptr, output_ptr, n_elements, scalar, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.neg`

```python
def neg_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.nllloss`

```python
def nll_loss_forward_kernel(inp_ptr, tgt_ptr, wgt_ptr, out_ptr, ignore_index, N, C, reduction: tl.constexpr, BLOCK_N: tl.constexpr)
    # NLL Loss forward for 1D/2D input [N, C].
def nll_loss_backward_kernel(out_grad_ptr, tgt_ptr, wgt_ptr, inp_grad_ptr, ignore_index, total_weight, N, C, reduction: tl.constexpr, BLOCK_N: tl.constexpr)
    # NLL Loss backward for 1D/2D input [N, C].
```

`nbxtensor.ops.nonzero`

```python
def nonzero_1d_kernel(mask_ptr, out_ptr, count_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.ones_op`

```python
def ones_kernel(output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # Fill output with ones.
```

`nbxtensor.ops.oracles.conv2d_fp64`

```python
def conv2d_reference(x: np.ndarray, w: np.ndarray, *, stride: Sequence[int], padding: Sequence[int], dilation: Sequence[int], groups: int)
    # `[N, Cin, H, W]` ⊛ `[Cout, Cin//groups, KH, KW]` → `[N, Cout, Ho, Wo]`, fp64.
def receptive_slab(h: int, wd: int, k_h: int, k_w: int, *, stride, padding, dilation, window)
    # The input slab an output window `(r0, r1, c0, c1)` reads, and the padding it still needs.
def conv2d_reference_window(x, w: np.ndarray, *, stride: Sequence[int], padding: Sequence[int], dilation: Sequence[int], groups: int, window=None, shape: Optional[Sequence[int]]=None, slab_of=None)
    # `conv2d_reference` on one output block only
def conv2d_rows(named: dict, slab_of, weight_f64, rows)
    # The reference for the flat output rows `rows = (r0, r1)` of `conv2d_forward_kernel`, the output read as `[N*Cout*Ho, Wo]`: the form the runtime screen windows every kernel in.
def depthwise_rows(named: dict, slab_of, weight_f64, rows)
    # The same for `depthwise_conv2d_kernel` (`groups == C`, weight `[C, KH, KW]`).
class RowOracle(NamedTuple)
    # One kernel's row-windowed reference
def oracle_row_bytes(kernel: str, named: dict)
    # What one flat output row costs `kernel`'s reference, or None for a kernel this table does not window.
def depthwise_reference(x: np.ndarray, w: np.ndarray, *, stride: Sequence[int], padding: Sequence[int])
    # `[N, C, H, W]` ⊛ `[C, KH, KW]` → `[N, C, Ho, Wo]`, fp64.
def conv2d_from_args(named: dict, to_f64)
    # The reference output for `conv2d_forward_kernel`, or None.
def depthwise_from_args(named: dict, to_f64)
    # The reference output for `depthwise_conv2d_kernel`, or None.
ORACLES: dict
    # What a provider's `ORACLES` table absorbs: kernel short name -> (reference from the live named arguments, the
    # name of its OUTPUT argument)
ROW_ORACLES: dict   # The same kernels on FLAT OUTPUT ROWS, for the runtime screen's windows
```

`nbxtensor.ops.operand` - an operand as plain data, what a cost declaration (`ops._cost`, the wrappers' `*_cost`) reads

```python
@dataclass(frozen=True)
class Spec(shape: tuple[int, ...], strides: tuple[int, ...], dtype: str)   # strides in elements, dtype a name
    @staticmethod
    def contiguous(shape, dtype: str) -> Spec      # the row-major operand
    nbytes: int                                    # property: numel(shape) * itemsize(dtype)
```

`nbxtensor.ops.pad_op`

```python
def constant_pad_2d_kernel(x_ptr, output_ptr, total, in_h, in_w, out_h, out_w, channels_times_batch, x_stride_n, x_stride_c, x_stride_h, x_stride_w, out_stride_n, out_stride_c, out_stride_h, out_stride_w, pad_left, pad_top, pad_value, BLOCK_SIZE: tl.constexpr, WIDE: tl.constexpr=True)
    # Constant pad for 4D tensors (N,C,H,W).
def constant_pad_1d_kernel(x_ptr, output_ptr, total, in_size, out_size, batch_size, pad_left, pad_value, BLOCK_SIZE: tl.constexpr, WIDE: tl.constexpr=True)
    # Constant pad for 2D/3D tensors along last dim.
def constant_pad_nd_kernel(x_ptr, output_ptr, total, in0, in1, in2, in3, in4, out0, out1, out2, out3, out4, xs0, xs1, xs2, xs3, xs4, pb0, pb1, pb2, pb3, pb4, pad_value, BLOCK_SIZE: tl.constexpr, WIDE: tl.constexpr=True)
    # Constant pad of up to 5 dims in ONE pass
def replication_pad_nd_kernel(x_ptr, output_ptr, total, in0, in1, in2, in3, in4, out0, out1, out2, out3, out4, xs0, xs1, xs2, xs3, xs4, pb0, pb1, pb2, pb3, pb4, BLOCK_SIZE: tl.constexpr, WIDE: tl.constexpr=True)
    # Replication pad of up to 5 dims in ONE pass (PyTorch `replicate`)
```

`nbxtensor.ops.paged_decode_attn`

```python
def paged_kv_append_kernel(new_ptr, pool_ptr, slot_ptr, page_tokens, stride_nt, stride_nh, stride_pp, stride_ph, stride_ps, BLOCK_D: tl.constexpr, D: tl.constexpr)
    # One program per (new token, KV head)
def paged_decode_splits(longest: int) -> int
    # The splits one decode launch makes for its longest sequence: the grid, the autotune key's length class, a replayed step's bucket
def paged_decode_attn_split_kernel(q_ptr, k_pool_ptr, v_pool_ptr, block_table_ptr, seq_lens_ptr, opart_ptr, mpart_ptr, lpart_ptr, n_seqs, page_tokens, SPLITS, sm_scale, H_Q, stride_qh, stride_kp, stride_kh, stride_ks, stride_vp, stride_vh, stride_vs, stride_bt, stride_oh, stride_os, stride_mh, GQA_GROUPS: tl.constexpr, BLOCK_D: tl.constexpr, D: tl.constexpr, D_V: tl.constexpr, SPLIT_ALIGN: tl.constexpr, Q_TO: tl.constexpr=None, Q_SATURATE: tl.constexpr=False, BLOCK_N: tl.constexpr=32)
def paged_kv_append_step_kernel(k_new_ptr, v_new_ptr, k_pool_ptr, v_pool_ptr, block_table_ptr, lens_ptr, page_tokens, stride_kb, stride_kh, stride_vb, stride_vh, stride_kp, stride_kph, stride_ks, stride_vp, stride_vph, stride_vs, stride_bt, BLOCK_D: tl.constexpr, D_K: tl.constexpr, D_V: tl.constexpr)
    # A decode step's append with no host input
def paged_kv_gather_kernel(pool_ptr, table_ptr, out_ptr, page_tokens, T, groups, stride_pp, stride_ph, stride_ps, stride_tb, stride_ob, stride_oh, stride_ot, BLOCK_D: tl.constexpr, D: tl.constexpr)
    # One program per (sequence and position, output head): the position copied from its page, KV head h // groups
def paged_lens_advance_kernel(lens_ptr, n)
    # lens[b] += n for every sequence
```

`nbxtensor.ops.pixel_shuffle`

```python
def pixel_shuffle_kernel(input_ptr, output_ptr, n_elements, C_out, H, W, r, OH, OW, stride_in_n, stride_in_c, stride_in_h, stride_in_w, stride_out_n, stride_out_c, stride_out_h, stride_out_w, BLOCK_SIZE: tl.constexpr)
    # Pixel shuffle
def pixel_shuffle_broadcast_aware_kernel(bcast_view_ptr, output_ptr, n_elements, C_out, OH, OW, r, bcast, stride_v_n, stride_v_c, stride_v_b, stride_v_h, stride_v_w, stride_out_n, stride_out_c, stride_out_h, stride_out_w, BLOCK_SIZE: tl.constexpr)
    # Pixel shuffle that reads through an unmaterialized NBX broadcast view.
```

`nbxtensor.ops.pixel_unshuffle`

```python
def pixel_unshuffle_kernel(input_ptr, output_ptr, n_elements, C, IH, IW, r, C_out, H, W, stride_in_n, stride_in_c, stride_in_h, stride_in_w, stride_out_n, stride_out_c, stride_out_h, stride_out_w, BLOCK_SIZE: tl.constexpr)
    # Pixel unshuffle
```

`nbxtensor.ops.pow`

```python
def pow_forward_kernel(input_ptr, output_ptr, n_elements, exponent, BLOCK_SIZE: tl.constexpr, INT_EXP: tl.constexpr=0)
```

`nbxtensor.ops.prelu`

```python
def prelu_forward_kernel(input_ptr, slope_ptr, output_ptr, n_elements, channels, inner, BLOCK_SIZE: tl.constexpr)
    # out[i] = x[i] where positive, slope[(i // inner) % channels] * x[i] elsewhere.
```

`nbxtensor.ops.prod`

```python
def reduce_mul(a, b)
def prod_kernel_mid(inp, mid, M, BLOCK_SIZE: tl.constexpr)
    # Pass 1
def prod_kernel_result(mid, out, mid_size, BLOCK_MID: tl.constexpr)
    # Pass 2
def prod_kernel(inp, out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Reduce product along the compressed inner dimension N.
```

`nbxtensor.ops.rand_op`

```python
def rand_kernel(output_ptr, n_elements, seed, BLOCK_SIZE: tl.constexpr)
    # Fill output with uniform random values in [0, 1).
def randn_kernel(output_ptr, n_elements, seed, BLOCK_SIZE: tl.constexpr)
    # Fill output with standard normal random values N(0, 1).
```

`nbxtensor.ops.random_wrappers`

```python
def dropout_wrapper(x, p: float=0.5, train: bool=False)
    # Dropout at inference = identity.
def rand_wrapper(*args, generator=None, **kwargs)
    # rand(size, ...) → uniform [0, 1) via Triton kernel.
def randn_wrapper(*args, generator=None, **kwargs)
    # randn(size, ...) → standard normal N(0,1) via Triton kernel.
def rand_like_wrapper(x, *, generator=None, **kwargs)
    # rand_like(tensor) → uniform [0, 1) same shape/dtype/device.
def randn_like_wrapper(x, *, generator=None, **kwargs)
    # randn_like(tensor) → standard normal N(0,1) same shape/dtype/device.
def uniform_wrapper(x, low: float=0.0, high: float=1.0, *, generator=None)
    # uniform_(tensor, low, high) → fill with uniform [low, high).
def multinomial_wrapper(x, num_samples: int, replacement: bool=False, *, generator=None)
    # multinomial(probs, num_samples) → sampled indices.
```

`nbxtensor.ops.reciprocal`

```python
def reciprocal_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.relu`

```python
def relu_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.remainder`

```python
def remainder_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
def remainder_scalar_kernel(x_ptr, output_ptr, n_elements, divisor, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.repeat_interleave`

```python
def repeat_interleave_tensor_kernel(repeats_ptr, cumsum_ptr, out_ptr, size, BLOCK_SIZE: tl.constexpr)
    # Write source indices for tensor-based repeat_interleave.
```

`nbxtensor.ops.repeat_op`

```python
def repeat_1d_kernel(in_ptr, out_ptr, in_stride0, out_stride0, out_shape0, in_shape0, num_tasks, BLOCK_SIZE: tl.constexpr)
    # Repeat kernel for 1D tensors.
def repeat_2d_kernel(in_ptr, out_ptr, in_stride0, in_stride1, out_stride0, out_stride1, out_shape0, out_shape1, in_shape0, in_shape1, num_tasks, BLOCK_SIZE: tl.constexpr)
    # Repeat kernel for 2D tensors.
def repeat_3d_kernel(in_ptr, out_ptr, in_stride0, in_stride1, in_stride2, out_stride0, out_stride1, out_stride2, out_shape0, out_shape1, out_shape2, in_shape0, in_shape1, in_shape2, num_tasks, BLOCK_SIZE: tl.constexpr)
    # Repeat kernel for 3D tensors.
def repeat_4d_kernel(in_ptr, out_ptr, in_stride0, in_stride1, in_stride2, in_stride3, out_stride0, out_stride1, out_stride2, out_stride3, out_shape0, out_shape1, out_shape2, out_shape3, in_shape0, in_shape1, in_shape2, in_shape3, num_tasks, BLOCK_SIZE: tl.constexpr)
    # Repeat kernel for 4D tensors.
```

`nbxtensor.ops.residual_chain`

```python
class ChainSentinel
    # Zero-allocation sentinel returned by chain intermediate interceptors.
def resolve_chain_weights(chain_spec: Dict[str, Any], dag: Dict[str, Any], weights: Dict[str, Any])
    # Look up the weight tensors each chain op needs.
def band_streamed_chain_nbx(t_base: 'Any', chain_weights: Dict[str, Any], tile_factor: int, halo: int)
    # A residual chain run in bands over its spatial axis, on Tensor (torch-free).
```

`nbxtensor.ops.rmsnorm`

```python
def rms_norm_forward_kernel(input_ptr, weight_ptr, output_ptr, batch_dim, feat_dim, BATCH_BUCKET, FEAT_BUCKET, input_batch_stride, input_feat_stride, output_batch_stride, output_feat_stride, eps, scale_by_weight: tl.constexpr, BLOCK_SIZE_BATCH: tl.constexpr, BLOCK_SIZE_FEAT: tl.constexpr, SATURATE_F16: tl.constexpr=False)
    # RMS normalization forward.
```

`nbxtensor.ops.rope`

```python
def rope_forward_kernel(q_ptr, q_row_stride, k_ptr, k_row_stride, cos, cos_row_stride, sin, sin_row_stride, sl, bs: tl.constexpr, cos_bs: tl.constexpr, n_qh: tl.constexpr, n_kh: tl.constexpr, hd: tl.constexpr, pad_n_qh: tl.constexpr, pad_n_kh: tl.constexpr, pad_hd: tl.constexpr, BLOCK_SIZE: tl.constexpr, BACKWARD_PASS: tl.constexpr=False)
    # Fused RoPE kernel: applies rotary embedding in-place to Q and K.
```

`nbxtensor.ops.rsqrt`

```python
def rsqrt_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.scaled_softmax`

```python
def scaled_softmax_kernel(output_ptr, input_ptr, scale_factor, query_seq_len, key_seq_len, stride_b, stride_h, stride_q, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr)
    # Scaled softmax
```

`nbxtensor.ops.scatter_op`

```python
def scatter_kernel(src, index, out, N, out_dim_stride, src_stride_outer, src_stride_dim, src_stride_inner, idx_stride_outer, idx_stride_dim, idx_stride_inner, out_stride_outer, out_stride_inner, outer_size, dim_size, inner_size, BLOCK_SIZE: tl.constexpr)
    # Scatter
def scatter_add_kernel(src, index, out, N, out_dim_stride, src_stride_outer, src_stride_dim, src_stride_inner, idx_stride_outer, idx_stride_dim, idx_stride_inner, out_stride_outer, out_stride_inner, outer_size, dim_size, inner_size, BLOCK_SIZE: tl.constexpr)
    # Scatter add
def scatter_reduce_amax_kernel(src, index, out, N, out_dim_stride, src_stride_outer, src_stride_dim, src_stride_inner, idx_stride_outer, idx_stride_dim, idx_stride_inner, out_stride_outer, out_stride_inner, outer_size, dim_size, inner_size, BLOCK_SIZE: tl.constexpr)
    # scatter_reduce with reduce='amax'
def scatter_reduce_amin_kernel(src, index, out, N, out_dim_stride, src_stride_outer, src_stride_dim, src_stride_inner, idx_stride_outer, idx_stride_dim, idx_stride_inner, out_stride_outer, out_stride_inner, outer_size, dim_size, inner_size, BLOCK_SIZE: tl.constexpr)
    # scatter_reduce with reduce='amin'
```

`nbxtensor.ops.screen_oracle`

```python
def oracle_row_bytes(tuner, meta)
    # What one flat output row costs THIS kernel's float64 reference on the host, or None for a kernel the row table does not window (the default
def fp64_footprint(buffers)
    # The host bytes a FULL reference would hold for these device buffers
def windowed_reference(tuner, meta, rows)
    # The fp64 reference for flat `rows` of the output, or None if this kernel cannot be windowed.
def provider(tuner, key, buffers, meta=None)
    # The correct contents of every screened buffer, or None.
def set_last_refusal(why: str)
def last_refusal()
def record_oracle_ms(key, ms: float)
def oracle_ms_of(key)
    # The oracle's measured CPU time for this key, or None if it never ran.
def announce_no_oracle(kernel_name: str, key, why: str='no oracle is registered for this kernel')
    # Say, once per process, that a screen ran on a consensus alone.
```

`nbxtensor.ops.selu`

```python
def selu_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.sigmoid`

```python
def sigmoid_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.silu`

```python
def silu_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.sin`

```python
def sin_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.softmax`

```python
def softmax_forward_kernel(input_ptr, output_ptr, batch_dim, feat_dim, BATCH_BUCKET, FEAT_BUCKET, input_batch_stride, input_feat_stride, output_batch_stride, output_feat_stride, log: tl.constexpr, BLOCK_SIZE_BATCH: tl.constexpr, BLOCK_SIZE_FEAT: tl.constexpr)
    # Softmax forward (or log_softmax if log=True).
def softmax_forward_looped_kernel(input_ptr, output_ptr, feat_dim, BATCH_BUCKET, FEAT_BUCKET, input_batch_stride, input_feat_stride, output_batch_stride, output_feat_stride, log: tl.constexpr, TILE_FEAT: tl.constexpr)
    # Online two-pass softmax for rows too large for one register tile.
```

`nbxtensor.ops.softplus`

```python
def softplus_forward_kernel(x_ptr, output_ptr, n_elements, beta, threshold, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.sort_op`

```python
def uint_to_uint(x, descending: tl.constexpr=False)
    # Unsigned → unsigned
def int_to_uint(x, descending: tl.constexpr=False)
    # Signed int → unsigned, preserving sort order.
def floating_to_uint(x, descending: tl.constexpr=False)
    # Float → unsigned, preserving sort order (handles sign bit correctly).
def convert_to_uint_preserve_order(x, descending: tl.constexpr=False)
    # Convert any numeric type to unsigned, preserving sort order.
def radix_sort_histogram_kernel(arr_ptr, out_ptr, num_passes, m, n, tiles_n_per_cta, TILE_N: tl.constexpr, TILE_R: tl.constexpr, num_bits_per_pass: tl.constexpr, descending: tl.constexpr)
    # Compute per-bin histograms for radix sort.
def radix_sort_tile_counts_kernel(arr_ptr, counts_ptr, m, N, OUT_N, TILE_N: tl.constexpr, TILE_R: tl.constexpr, k_bits: tl.constexpr, bit_offset, descending: tl.constexpr)
    # How many elements of each bin this TILE holds.
def radix_sort_tile_prefix_kernel(counts_ptr, prefix_ptr, num_tiles, OUT_N, TILES_POW2: tl.constexpr)
    # Exclusive scan of the per-tile counts, along the TILE axis.
def radix_sort_scatter_kernel(arr_ptr, associate_arr_ptr, out_ptr, associate_out_ptr, excumsum_bins_ptr, tile_prefix_ptr, n_passes, pass_id, bit_offset, m, N, OUT_N, TILE_N: tl.constexpr, TILE_R: tl.constexpr, k_bits: tl.constexpr, descending: tl.constexpr)
    # Scatter elements to their sorted positions.
```

`nbxtensor.ops.spectral_wrappers`

```python
def fft_c2c_wrapper(x, dim: int=-1, norm: str=None, forward: bool=True)
    # _fft_c2c
def fft_rfft_wrapper(x, n: int=None, dim: int=-1, norm: str=None)
    # rfft equivalent via Triton kernel.
def fft_irfft_wrapper(x, n: int=None, dim: int=-1, norm: str=None)
    # irfft equivalent via Triton kernel.
```

`nbxtensor.ops.sqrt`

```python
def sqrt_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.stack_op`

```python
def stack_copy_kernel(out_ptr, in_ptr_a, in_ptr_b, in_ptr_c, in_ptr_d, dim_size_in_a, dim_size_in_b, dim_size_in_c, dim_size_in_d, dim_size_out, dim_prod_post, dim_offset_a, dim_offset_b, dim_offset_c, dim_offset_d, total_elements_a, total_elements_b, total_elements_c, total_elements_d, BLOCK_X: tl.constexpr)
    # Copies up to 4 tensors into stacked output at correct offsets.
```

`nbxtensor.ops.std`

```python
def std_map_kernel(X, Tmp_sum, Tmp_sum_sq, N, BLOCK_N: tl.constexpr)
    # Pass 1
def std_reduce_kernel(Tmp_sum, Tmp_sum_sq, Out, N, correction, BLOCK_NUM, BLOCK_SIZE: tl.constexpr)
    # Pass 2
def std_dim_kernel(X, Out, stride_x_row, stride_x_col, M, N, correction, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Compute std along compressed inner dim N.
```

`nbxtensor.ops.strided_copy`

```python
def strided_copy_kernel(src_ptr, dst_ptr, n_elements, shape_ptr, stride_ptr, BLOCK_SIZE: tl.constexpr, NDIM: tl.constexpr, WIDE: tl.constexpr=True)
    # Copy strided src → contiguous dst.
def strided_scatter_kernel(src_ptr, dst_ptr, n_elements, shape_ptr, stride_ptr, BLOCK_SIZE: tl.constexpr, NDIM: tl.constexpr, WIDE: tl.constexpr=True)
    # Scatter contiguous src → strided dst.
def strided_copy_nd_kernel(src_ptr, dst_ptr, n_elements, shape_ptr, src_stride_ptr, dst_stride_ptr, BLOCK_SIZE: tl.constexpr, NDIM: tl.constexpr, WIDE: tl.constexpr=True, SATURATE_F16: tl.constexpr=False)
    # Copy strided src → strided dst, casting on the store.
```

`nbxtensor.ops.sub`

```python
def sub_forward_kernel(x_ptr, y_ptr, output_ptr, n_elements, alpha, BLOCK_SIZE: tl.constexpr)
    # out = x - alpha * y
def rsub_forward_kernel(x_ptr, output_ptr, n_elements, scalar, BLOCK_SIZE: tl.constexpr)
    # out = scalar - x (reverse subtraction)
```

`nbxtensor.ops.sum`

```python
def sum_forward_kernel(input_ptr, output_ptr, batch_dim, feat_dim, BATCH_BUCKET, FEAT_BUCKET, input_batch_stride, input_feat_stride, BLOCK_SIZE_BATCH: tl.constexpr, BLOCK_SIZE_FEAT: tl.constexpr)
    # Sum reduction over the last dimension
```

`nbxtensor.ops.tan`

```python
def tan_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.tanh`

```python
def tanh_forward_kernel(input_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.threshold`

```python
def threshold_forward_kernel(input_ptr, output_ptr, n_elements, threshold_val, value, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.topk`

```python
def topk_stage1_kernel(y_ptr, index_ptr, x_ptr, k, N: tl.constexpr, CHUNK_SIZE: tl.constexpr, DESCENDING: tl.constexpr)
def argsort(x, ids, dim: tl.constexpr, descending: core.constexpr)
def topk_stage2_kernel(y_ptr, index_ptr, chunk_x, chunk_index, sort_dim: tl.constexpr, k: tl.constexpr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr, DESCENDING: tl.constexpr)
```

`nbxtensor.ops.trace_op`

```python
def trace_kernel(inp_ptr, out_ptr, num_diag, stride0, stride1, BLOCK_SIZE: tl.constexpr)
    # Sum diagonal elements of a 2D matrix.
```

`nbxtensor.ops.tril`

```python
def tril_kernel(X, Y, M, N, diagonal, M_BLOCK_SIZE: tl.constexpr, N_BLOCK_SIZE: tl.constexpr)
def tril_batch_kernel(X, Y, batch, MN, N, diagonal, BATCH_BLOCK_SIZE: tl.constexpr, MN_BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.triu`

```python
def triu_kernel(X, Y, M, N, diagonal, M_BLOCK_SIZE: tl.constexpr, N_BLOCK_SIZE: tl.constexpr)
def triu_batch_kernel(X, Y, batch, MN, N, diagonal, BATCH_BLOCK_SIZE: tl.constexpr, MN_BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.unfold_op`

```python
def unfold_backward_1d_kernel(grad_ptr, out_ptr, N_frames, size, step, L, MAX_OVERLAP: tl.constexpr, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.unique_op`

```python
def simple_unique_flat_kernel(sorted_data_ptr, sorted_indices_ptr, data_out_ptr, inverse_indices_ptr, idx_ptr, unique_size_ptr, return_inverse: tl.constexpr, return_counts: tl.constexpr, num_tasks, tile_size: tl.constexpr)
    # Single-block unique on pre-sorted data (for small inputs <= 8192).
def output_counts_kernel(idx_ptr, origin_num_tasks, counts_ptr, num_tasks, tile_size: tl.constexpr)
    # Compute counts from boundary indices.
```

`nbxtensor.ops.upsample_bilinear2d`

```python
def upsample_bilinear2d_kernel(input_ptr, output_ptr, N, C, IH, IW, OH, OW, scale_h, scale_w, offset, BLOCK_X: tl.constexpr, BLOCK_Y: tl.constexpr)
    # Bilinear interpolation upsampling.
```

`nbxtensor.ops.upsample_nearest2d`

```python
def upsample_nearest2d_kernel(ptr_o, ptr_i, N, C, OH, OW, IH, IW, s_n, s_c, s_h, s_w, reciprocal_scale_h, reciprocal_scale_w, BLOCK_SIZE: tl.constexpr)
```

`nbxtensor.ops.upsample_nearest3d`

```python
def upsample_nearest3d_kernel(ptr_o, ptr_i, N, C, OD, OH, OW, ID, IH, IW, reciprocal_scale_d, reciprocal_scale_h, reciprocal_scale_w, BLOCK_SIZE: tl.constexpr)
    # Nearest-neighbor 3D upsample.
```

`nbxtensor.ops.var`

```python
def welford_func(mean_x, count_x, M_x, mean_y, count_y, M_y)
    # Combine two Welford partial aggregates.
def var_kernel_1(X, Acc, Average, Count, N, BLOCK_N: tl.constexpr)
    # Pass 1
def var_kernel_2(Acc, Average, Count, Var, N, correction, BLOCK_NUM, BLOCK_N: tl.constexpr)
    # Pass 2
def var_welford_kernel(X, Var, M, N, correction, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Welford variance along compressed inner dim N.
```

`nbxtensor.ops.vector_norm`

```python
def l2_norm_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # L2 norm per row
def l1_norm_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # L1 norm per row
def linf_norm_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # L-infinity norm per row
def l0_norm_kernel(X, Out, M, N, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # L0 norm per row
def lp_norm_kernel(X, Out, M, N, ord, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # General Lp norm per row
def l2_norm_pass1_kernel(X, Mid, M, BLOCK_SIZE: tl.constexpr)
    # First pass of flat L2 norm
def l2_norm_pass2_kernel(Mid, Out, MID_SIZE, BLOCK_MID: tl.constexpr)
    # Second pass
def linf_norm_pass1_kernel(X, Mid, M, BLOCK_SIZE: tl.constexpr)
    # First pass of flat Linf norm
def linf_norm_pass2_kernel(Mid, Out, MID_SIZE, BLOCK_MID: tl.constexpr)
    # Second pass
```

`nbxtensor.ops.weight_norm`

```python
def weight_norm_kernel_first(output_ptr, norm_ptr, v_ptr, g_ptr, M, N, eps, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Weight norm forward, normalizing along dim=0 (rows).
def weight_norm_kernel_last(output_ptr, norm_ptr, v_ptr, g_ptr, M, N, eps, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr)
    # Weight norm forward, normalizing along last dim (columns).
```

`nbxtensor.ops.where`

```python
def where_forward_kernel(cond_ptr, x_ptr, y_ptr, output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # out = where(cond, x, y)
```

`nbxtensor.ops.wrappers`

```python
def has_native_bf16()
    # Expose the cached hardware capability flag for non-kernel callers.
def get_hardware_profile()
    # The hardware profile given to set_hardware_profile, or None.
def get_compute_dtype()
    # Return the active per-component compute dtype, or None if not set.
```

`nbxtensor.ops.zeros_op`

```python
def zeros_kernel(output_ptr, n_elements, BLOCK_SIZE: tl.constexpr)
    # Fill output with zeros.
```

### `nbxtensor.backend.frozen_plan`: a device step recorded once, replayed as direct launches or device graphs

```python
STATE                       # the recording interceptor (allocator copies/sets/syncs, launcher launches) -> STATE.records
STATE.site_of(filename) -> bool   # the caller's predicate: which stack frame names where a recording broke
install_seams() -> None    # once: Triton's launch property, the allocator interceptor, Tensor.item's guard
arm_launch_recorder(on: bool) -> None
KERNEL, MEMCPY, MEMSET, SETDEV, SYNC, H2D   # the action tags
BOUND                       # a KERNEL action the driver resolved once (`prepare_launch`): the direct replay's, never recorded
class FrozenPlan(records, slab, arena_list, input_slots, scan_limit=None, extra_scan=(), scan_slots=None)
    .replay(arena) -> None  # rebound inputs copied in, the actions run (graphs or direct), arena restored, outputs fresh
                            # (the direct replay runs each launch as the driver resolved it once, where it can)
    .crosses_cards() -> bool
plan_of(state) / drop_plan(plans, sig)    # a plan's resources, and their release (slabs retired, graph destroyed)
def heap_copy(t) -> Tensor                # the copy by logical values (views kept in order)
def copy_into(frozen: Tensor, new: Tensor) -> None   # `new`'s logical values written into `frozen`, in place
FrozenPlan.hand_out_outputs(arena) -> None   # the plan's outputs handed to the arena as fresh heap copies
STATE.open_measurement() -> None             # a fresh watermark window
StepSlab.for_carved(carved_bytes, dev_idx) -> StepSlab   # a decode step's slab (margin: MARGIN_RATIO, MARGIN_BYTES)
DeviceAllocator.register_idle_reclaimer(reclaim) -> None  # reclaim(dev) -> bytes, called on a refused malloc
measure(run, device_idx) -> (slab_bytes, {other card: slab_bytes}, live_peak)   # run() under the watermark counter
room_for(dev, slab_bytes, verify_bytes) -> (fits, free)   # cached memory given back, then whether both fit
slabs(slab_bytes, device_idx, others) -> (SlabAllocator, {card: SlabAllocator})  # nothing held on a failure
record(run, slab, others) -> (actions, exception or None, broken reason or None)  # run() recorded into the slabs
retire(plan) -> None                         # a rejected plan's slabs and captured graph released
head_values(t, nbytes=64) -> numpy float16   # a diagnostic's look at a buffer's first bytes
values_sha256(t) -> str                      # sha256 of a tensor's shape and logical values (a verify's comparison)
carved_from(t, slab) -> bool                 # whether t's memory starts inside the slab
```

### `nbxtensor.ops.oracles.attention_fp64`: the attention family's float64 reference

```python
def attention_fp64(q, k, v, scale, windows, mask=None, widen=np.asarray) -> List[((r0, r1), np.ndarray)]
    # softmax(q k^T * scale + mask) v in float64 on the given query-row windows; K and V widened once, BLAS products
```

### `nbxtensor.ops.oracles.fp64`: the kernel families' float64 references for a certification, and the deviation

Whole while a reference costs at most `ORACLE_MAX_MACS` multiply-adds (bytes of float64 for a row-wise family), on
windows of the output above it (first, middle and last rows; a convolution's corners and centre). Each `*_oracle`
returns a LAZY callable: an array, or a windowed oracle whose `describe` names its windows.

```python
ORACLE_MAX_MACS = 2_000_000_000              # read at call time
ROW_F64_ARRAYS = 3                           # the float64 arrays a row-wise reference holds per element
def values(a) -> np.ndarray                  # an operand's numbers (a bf16 operand's bits decoded exactly)
def f64(a) -> np.ndarray                     # values(a) in float64
def row_windows(m, n, k, cap=None) -> Optional[List[(r0, r1)]]   # None when whole; else first / middle / last rows
def conv_windows(n, oh, ow, ci_g, co, kh, kw) -> Optional[List[(batch, r0, r1, c0, c1)]]
def gemv_rows(n, k) -> int                   # the matrix rows the GEMV reference widens at once
class Exact(ref)                             # an integer reference met exactly (deviation 0 or inf)
class WindowedOracle(blocks, oh, ow, n)      # a convolution's windows: .slices(out), .device_slices(t), .describe
class RowWindowedOracle(blocks, m)           # row windows of [..., M, N]: .slices(out), .device_slices(t), .describe
class HostWindows(x, wins)                   # only the rows of a host draw a row-windowed reference reads
def oracle_rows(x)                           # x itself when read whole, else HostWindows of its windows
def conv_out_hw(h, wd, kh, kw, stride, padding, dilation) -> (oh, ow)
def conv2d_oracle(x, w, stride, padding, dilation, groups, window=None) -> np.ndarray
def matmul_oracle(a, b, bias=None)           # (..., M, K) @ (..., K, N) (+ bias)
def moe_oracle(x, ws, score, route, mul)     # each (token, expert) pair's row times its expert's [N, K] weights
def attention_oracle(q, k, v, mask, scale)   # softmax(q k^T * scale + mask) v on query-row windows
def softmax_oracle(x, log)                   # a row softmax / log-softmax
def gemv_oracle(mat, vec, bias=None)
def rownorm_oracle(x, w, b, layer, round_to: Optional[str]=None)           # layer norm (eps 1e-5) or RMS norm (eps 1e-6)
def row_reduce_oracle(x, red)                # "mean" / "sum" / "amax" over rows
def groupnorm_oracle(x, w, b)                # one channel per group, eps 1e-5
def conv_oracle(x, wt, stride, padding, dilation, groups)
def head_windows(batch: int, heads: int, per_head: int) -> Optional[List[(batch row, h0, h1)]]   # None when whole; a head is never cut
class HeadWindowedOracle(blocks, head_axis, batch, heads)   # windows over batch rows x independent heads, whole length kept
def delta_rule_oracle(q, k, v, g, beta, state=None, *, qk_l2norm, eps, scale)   # (out, state) float64 of the gated delta rule
def causal_conv1d_oracle(x, weight, bias=None, state=None) -> (y, state_out)   # the state joined, one shifted product a tap
def moe_route_oracle(hidden, router_weight, choice_bias, *, score_fn, top_k, n_group, topk_group, group_score, fill, renorm_eps, scale)   # (indices, weights, choice values, group scores) float64 of the routing op
def host_values(t) -> np.ndarray             # a kernel's output as numbers (bf16 decoded)
def materialise(piece)                       # a device cut made contiguous before it crosses
def deviation_against(out_tensor, oracle) -> float   # read off the device only where the oracle measures
def oracle_deviation(out, oracle) -> float   # max |out - ref| / max |ref|; inf when finiteness or shapes differ
def sum_in_fp32(a, b) -> np.ndarray
    # `a + b` as a fused residual kernel forms it: each operand widened to float32 (exact for fp16, bf16 and fp32),
    # the sum rounded to float32 once, the result returned in float64
class Bracketed(np.ndarray)
    # A reference row block (its values: the float64 reference) that also carries the band `[lo, hi]` an output may
    # sit in where the reference is a step function of a value the kernel computes in float32: a narrow-dtype rounding
def delta_rule_prepare_oracle(k, v, g, beta, *, qk_l2norm: bool, eps: float, chunk: int)
    # The chunked gated delta rule's first stage (`gated_delta_rule_chunk_prepare_kernel`) in float64, from k [B, L,
    # Hk, dk], v [B, L, Hv, dv], g and beta [B, L, Hv]: per chunk of `chunk` tokens, A = strictly-lower(beta_i k_i.k_j
    # exp(gc_i - gc_j)) of the normalised keys, U = (I + A)^-1 diag(beta) V and W = (I + A)^-1 diag(beta exp(gc)) K,
    # gc the gate summed inside the chunk: (W [B, L, Hv, dk], U [B, L, Hv, dv], gc [B, L, Hv])
def delta_rule_state_oracle(k, w, u, gc, state=None, *, qk_l2norm: bool, eps: float, chunk: int)
    # The second stage (`gated_delta_rule_chunk_state_kernel`) in float64, from k [B, L, Hk, dk] and the first stage's
    # W, U, gc, from `state` [B, Hv, dk, dv] (None: zeros): per chunk, its starting state s, V' = U - W s, then s
    # exp(gc_last) + K^T (V' exp(gc_last - gc)): (the starting states [B, NT, Hv, dk, dv], V' [B, L, Hv, dv], the
    # final state [B, Hv, dk, dv])
def delta_rule_output_oracle(q, k, vp, gc, starts, *, qk_l2norm: bool, eps: float, scale: float, chunk: int)
    # The third stage (`gated_delta_rule_chunk_output_kernel`) in float64, from q, k [B, L, Hk, dk], V' [B, L, Hv,
    # dv], gc [B, L, Hv] and the starting states [B, NT, Hv, dk, dv]: per chunk, (q exp(gc)) s + causal(q.k exp(gc_i -
    # gc_j)) V', q normalised then scaled: out [B, L, Hv, dv]
class LaunchVariant
    # Another launch of the SAME key a configuration is served at, proven beside the one timed: the kernel's arguments
    # of the launch under test with `kwargs` replaced (a constexpr outside the key: the gated delta rule's HAS_STATE)
    # and each argument of `alias` {argument: other argument} given the other's buffer (as the wrapper launches that
    # call), judged against `oracle` (a reference, or a `WithOutputs` with its own other outputs) at the same
    # tolerances
class WithOutputs
    # The reference of a kernel that writes MORE THAN ONE output: `main`, the reference of the output its key is filed
    # and judged under (the argument the family names); `also`, {argument name: (dtype, reference)} of every other
    # output it writes, each judged at ITS dtype's tolerance (`autotune_harness.LaunchUnderTest.sweep`): a
    # configuration is accepted only when every output meets its own
```

### `nbxtensor.ops.autotune_harness`: the kernel-level harness of a certification

A key's operands drawn at the kernel's width, the launch that forms it, its reference; every candidate configuration
launched on a poisoned output, measured and timed. The caller keeps which keys, the tolerance, the timing protocol, the
memory budget and the files.

```python
CONTRACT_HALF_FAMILIES: frozenset   # the families whose keys store the half width their caller passes
NP_DTYPES: Dict[str, np.dtype]               # the array a key's dtype is drawn into (bf16 as uint16 bits)
INTEGRAL: Set[str]                           # the dtypes drawn as zeros and ones (a mask, an index)
class Synth(np.ndarray)                      # an operand tagged with its dtype name (`key_dtype`)
class ArgSpec(shape, dtype_name)             # an operand known by shape and dtype only
def draw(rng, shape, dtype_name, scale=0.1) -> Synth   # at the kernel's width through a 1 MB chunk; unknown dtype refused
def spec(rng, shape, dtype_name, scale=0.1) -> ArgSpec
def upload(a) -> Tensor                   # the tensor the kernel receives, at the dtype the key names
class KeyTooLargeForClass(asked, card, what, usable=None)   # refused before any draw
class Room(card=None, usable=None)           # .refuse(specs, what), .row_shape(rows, feat, in_dt, out_dt, what,
                                             # reduced=False, ladder=None), .ew_count(top, dt, what); Room() unbounded.
                                             # row_shape: the class's top, else its shortest row, else that row at the
                                             # fewest rows of their class on `ladder` (None: the rows are exact)
def shortest_row(feat) -> Optional[int]      # the shortest row forming the padded-row class, or None
def gemm_rows(key, dts, unit_keyed=False) -> int   # the row count a GEMM key is drawn at
def key_operands(qual, tuner, key) -> Optional[dict]   # the operands synthesize draws: family, inputs, out, geometry
def synthesize(qual, tuner, key, rng, room=None, values=True, filed_key=None, out_dt=None)
    # (call, lazy oracle_fn, output argument name), or None for a kernel with no synthesis
def launch_oracle(qual, tuner, meta, out_tensor) -> Optional[RowWindowedOracle]   # the reference of the launch seen
class LaunchUnderTest(tuner, args, kwargs, out_name, label)
    # .sweep(configs, oracle, tolerance) -> (accepted, excluded, unrun); .sweep_units(runs, oracle, tolerance, bench,
    # excluded, unrun) -> [(tile, deviation, ms)]; .time(cfg, bench); .final(cfg); .poison(); .launch(cfg)
def launch_and_measure(tuner, args, kwargs, cfg, out, oracle) -> (ret, deviation)
def unit_runs(tuner, args, kwargs) -> [(tile, run)]          # the matrix unit's candidates (GEMM and fused MoE)
def fused_moe_unit_runs(tuner, args, kwargs) -> [(tile, run)]
def time_launch(fn, warmup, rep) -> float    # launcher.do_bench
def timer() -> str                           # how a time is taken (launcher.timer), for the certificate to state
def witness_ms(M, N, K, dtype, warmup, rep) -> float   # a fixed matmul, fixed inputs, the sweep's timer
def candidate_configs(tuner, kwargs) -> list # the autotuner's candidates after Triton's own pruning
def stored_config(d)                         # a recorded configuration back as a Triton config
def config_dict(cfg) -> dict                 # a Triton config as a certified directory records it
def conv_widths(key: tuple, x_dt: str, w_dt: str) -> Tuple[int, int]
    # The (input, output) widths a conv key is drawn at (`launch_keys.conv_width_representative`): a one-row conv's
    # key holds its W bucket's top, where the matrix unit may take it; drawn there the FMA kernel the key names never
    # ran
def gdr_drawn_at(dk: int, dv: int, v_dt: str) -> Dict[str, int]
    # The call a gated delta rule scan key (dk, dv, v's dtype) is drawn at: the heads (Hk, Hv) and the smallest batch
    # of the op's census cell of those dimensions (`ops/gated_delta_rule_census.json`), at the cell's shortest
    # measured prompt (the length is the kernel's loop bound, never its key; the grid is B x Hv x dv tiles, so the
    # heads are the model's, never invented)
def output_tolerance(dtype: str, name: str, label: str) -> float
    # The tolerance a further output of `dtype` is judged at: the device file in force's `autotune_screen_rtol` of
    # that dtype (`launcher._screen_rtol`, the table the certifier reads the main output's from, `_tolerance_for`); a
    # dtype the file states none for is refused by name: a certification never invents a tolerance
```

### `nbxtensor.backend.cuda_launch`: a CUDA launch's refusals, dimensions and argument cells

```python
def refuse(param_counts, function, params, names, trailing) -> None   # the live launch's refusals, by name
def dims(grid, block) -> Optional[tuple]      # (gx, gy, gz, bx, by, bz); None for an empty grid
def cells(kinds) -> (storage, pointer_array)  # one C cell per parameter kind, the array over them
class BoundCudaLaunch                         # .run(stream): one cuLaunchKernel over its own cells
def prepare(launch, check, param_counts, function, grid, block, shared, params, trailing) -> Optional[BoundCudaLaunch]
```

### `nbxtensor.backend.launcher_contract`: the contract a launch driver meets (BACKENDS.md section 1)

`nbxtensor.backend.launcher_contract`

```python
class ArgSlot
    # One argument the launcher must supply, in binding order.
class CompiledKernel(Protocol)
    # The result of compiling once, launched many times.
class LauncherDriver(Protocol)
    # What the launcher needs from a backend, and nothing more.
def verify_driver_contract(driver, jit_fn, signature, constexprs, make_buffer, read_buffer, free_buffer, grid, args_builder, expected)
    # Exercise a driver against the contract.
SCALAR_DTYPES: tuple   # Scalar kinds a launcher may be asked to pack
```

### `nbxtensor.interop`: another library's array taken in through DLPack (never torch)

`nbxtensor.interop`

```python
def from_dlpack(obj, device=None) -> Tensor
    # The elements `obj` exports through DLPack: host memory copied in the order it shows (strides, bfloat16), this
    # backend's own device memory wrapped in place, another vendor's device memory refused by name.
def copy_to_address(tensor, address: int) -> None
    # The values, in C order, copied into a buffer another library owns on the same device heap (`interop.handoff`).
def host_bytes(tensor) -> bytearray
    # The values, in C order, as host bytes for another library to type itself (`interop.handoff`).
```

### `nbxtensor.backend.metal_dispatch`: Triton's compiled Metal kernels, run on nbxtensor's own stream

`nbxtensor.backend.metal_dispatch`

```python
class Pipeline(NamedTuple)
    # A kernel ready to dispatch: its compute pipeline state and the function name it was compiled under.
def pipeline(binary, name) -> Pipeline
    # The pipeline of `name` in a metallib, built once per (binary, name).
def bind_pointer(rt, encoder, index, address, kernel)
    # Bind an address as (buffer, offset) of the allocation holding it; one in no allocation is refused by name.
def check_launch(pipe, n_buffers, grid, block, barrier)
    # The launch-ABI checks, refused by name before encoding: thread limit, Metal's 31 buffer slots, co-residency.
def gpu_cores() -> int
    # This GPU's core count, read from the IORegistry; refused by name when it does not say.
def assert_block(pipe, layout)
    # The zeroed status block an asserting kernel writes, checked later, never by a wait after the launch.
def drop_assert_blocks() -> None
    # Drop every kernel's status block and the pending ones: the runtime that allocated them is being dropped.
def raise_landed_asserts() -> None
    # Before a launch: raise for an earlier failed assert the host already sees.
def raise_failed_asserts() -> None
    # After a flush: raise for the first launch whose assert failed.
def dispatch(pipe, stream, pointers, scalars, trailing, grid, block, exposes=False, reads=False, shared=0, barrier=False)
    # Encode one launch on the stream's serial compute encoder.
def bind(pipe, pointers, scalars, grid, block, exposes=False, reads=False, shared=0, barrier=False) -> BoundLaunch
    # A launch with no trailing buffer resolved once (the checks, each pointer's allocation), refused by name as
    # bind_pointer refuses.
class BoundLaunch
    # .run(stream): encode the resolved launch only (a frozen plan's replay: its addresses never move)
BUFFER_SLOTS: int = 31   # Metal's buffer argument table: indices 0..30 (31 entries) for a compute function
```

`nbxtensor.backend.metal_device`

```python
def host_reads() -> None
    # Before the host reads memory it did not copy: the kernels encoded so far retire first.
```

### `nbxtensor.quant`: quantized tensors

`nbxtensor.quant.quantized_tensor`

```python
class QuantizedTensor
    # int4-g128-asym weight triplet under one graph-facing handle.
def assemble_quantized(weights: dict)
    # Fold `.qweight`/`.scales`/`.qmins` triplets in a loaded weights dict into QuantizedTensor entries under the graph key `<base>.weight`.
ENCODING: str = 'int4-g128-asym'   # the one weight encoding: 4-bit integers, a scale and a minimum per group
GROUP: int = 128   # the weights that share a scale and a minimum
STORAGE_LEAVES: tuple
    # The leaves an encoded `X.weight` is stored under, in fold order (packed values, per-group scales, per-group
    # minimums)
PACK: int = 8   # the weights a packed 32-bit word holds
```

### `nbxtensor.backend.device_measure`: a device's speeds, timed through the library's own kernels and copies

```python
def matmul_tflops(dtype, sizes=(2048, 4096, 8192), warmup=50, rep=200) -> dict
    # {"best", "per_size": {n: TFLOP/s}}: a square GEMM (linalg_wrappers.mm) on device 0, 2*n^3 / time; bfloat16 is
    # drawn float32 and cast on the device
def gemv_gbps(dtype, k, n, reps) -> float           # GB/s of W's bytes one x[1, k] @ W[n, k]^T streams, device 0
def copies(nbytes=1 << 30, reps=10) -> dict
    # {"memory_gbps" (device to device, read + write), "h2d_gbps", "d2h_gbps" (page-locked host),
    #  "h2d_pageable_gbps"}
```

The operands come from `numpy.random.default_rng(0)`: two machines time the same values.

### `nbxtensor.profile`: where a real run's GPU time goes, kernel by kernel

```python
def ranked_call(fn, path=None, out=print)       # fn() inside a session, its table to `out` (and `path` as JSON)
def kernel_times() -> ContextManager[KernelTimes]
    # a profiling session around the caller's work (Metal; another backend refused by name; one per process): every
    # launch and every copy runs alone and is timed on the GPU at its own boundaries: the table RANKS kernels, it is
    # not the production step's time (the batching changes)
class KernelTimes
    # rows: {kernel name: [launches, total ms, max ms]} ('blit' for the copies); wall_s, gpu_ms, unsampled;
    # ranked() -> [(name, launches, total ms, max ms)] heaviest first; format(top=25) -> the printed table; as_dict();
    # report(path=None, top=25) -> the table, and the whole of it written to `path` as JSON
```

`nbxtensor.backend.metal_profile` - the Metal mechanism behind it

```python
SESSION                       # the open session or None: the one flag the stream reads
POOL_ASK                      # the sample buffers a first session asks the device for (it keeps what is granted)
class Session(device, per_buffer)
    # open_encoder(command_buffer, kind, index, label): a launch's own encoder, sampled at 2 x index and 2 x index + 1;
    # retired(command_buffer): its samples read into the table; close() -> KernelTimes; granted_pool()
def open_session(device, per_buffer, flush) -> KernelTimes
def close_session(flush) -> KernelTimes
```

`MetalRuntime.open_kernel_times()`, `close_kernel_times()`; `encoder_for(stream, kind, label=None)` names the launch.

### `nbxtensor.io.read_rate`: how fast the machine reads its weight files, by parallel reads

```python
PIECE = 16 << 20                                   # the loaders' read piece
def pieces(files, max_bytes) -> (list, int)        # (path, offset, bytes) pieces over `files`, and their total
def trial(pieces, workers) -> float                # bytes/s reading them with `workers` threads, the cache evicted first
def read_seconds(directory, nbytes, sample=256 << 20) -> float   # seconds to read nbytes at one worker's rate on the weight files under directory, measured now
def can_bypass_the_cache() -> bool                 # the system lets a measure read past its page cache (macOS, Linux; not Windows)
def choose(rates, within) -> int                   # the smallest count within `within` of the best rate
def measure(files, max_bytes, max_workers, within=0.05) -> dict
    # {'rates': {1: .., 2: .., 4: ..}, 'workers': choose(...), 'steady': bool, 'bytes': .., 'last_one_worker': ..}
WITNESS_BYTES = 1 << 30                           # the witness written when the storage holds no weight file
START_BYTES = 2 << 30                             # the first trial: one shard's read, at most this
def evict(paths) -> None                          # every file out of the page cache (an empty file: nothing to do)
def cold_read_gbps(path) -> float                 # GB/s of one sequential read of the whole file, evicted first
def mount_of(path) -> str                         # the mount point a file is read through
def workers_for(directory, witness_dir=None, max_workers=None, pattern='*/components/*/weights/*.safetensors') -> dict
    # {'workers': n, 'storage': the mount point read, 'read': 'shards' | 'witness'}: measured on the directory's
    # largest weight files, else on a witness written in witness_dir (never in the cache, which may be shared);
    # the first trial reads one shard (at most START_BYTES = 2 GiB), then the trials grow while the measure is
    # not stable; two steady draws decide (a third breaks a tie); refused by name when no size is stable -
    # never None, never a default
```

The cache is evicted before each trial and bypassed during it (macOS `msync(MS_INVALIDATE)` + `F_NOCACHE`, Linux
`posix_fadvise(DONTNEED)`): the rate is the storage path's, never the page cache's. A measure whose first and last
one-worker trials disagree is not steady and is not to be recorded.

### `nbxtensor.io.reader`: a process's weight reads, in parallel, their width grown by their own measure

```python
class Reader(ceiling: int, start: Optional[int] = None)
    # one reader serves every weight load of a process; `start`: the width an earlier load settled on, as the CALLER
    # kept it (the library keeps nothing), from which it starts settled and goes on measuring
    .ceiling -> int   .width -> int
    def io(self)                                    # (width, executor) for safetensors.read_bytes / convert_into /
                                                    # split_across_workers
    def read_bytes(self, fd: int, offset: int, nbytes: int, out=None)   # nbytes of the file at offset, read across
                                                    # the width, timed; into `out` (a uint8 array of nbytes) when given
    def map(self, fn, items, nbytes) -> Iterator   # fn(item) for every item, `width` in flight, results as they complete
    def close(self) -> None                         # the read threads ended; the reader's maker owns its life
    def measured(self) -> Dict[str, object]         # the width settled on, or, unsettled, what the loads measured
    def said(self) -> str                           # the launch line's words for measured()
class Growth(ceiling: int, start: Optional[int] = None)   # the width rule alone: one first, doubled while the measure
    # is the best so far, else settled on the best width measured
```

### `nbxtensor.io.mapped_shards`: weight files mapped once, the views' spans in them, their pages given back

```python
class ShardMaps(access=mmap.ACCESS_COPY, no_cache=False)
    # map(shard) -> the shard's one mapping (ACCESS_COPY: views a framework may wrap; ACCESS_READ: pages the GPU
    # reads in place; no_cache=True drops cached file pages at map time and evicts span pages via advise_no_cache
    # on give_back); note(view, shard, offset, nbytes): the span a host view is over; give_back(view, *,
    # forget=False) -> (start, length): that span's pages given back after a copy, found by the view's address
    # (refused by name for a tensor over no noted span; forget=True also drops the noted span record in finally); len()
def advise_no_cache(target, offset=0, length=0, *, strict=False) -> bool
    # path: evict cached pages (msync(MS_INVALIDATE) on macOS, posix_fadvise(POSIX_FADV_DONTNEED) elsewhere);
    # fd or file-like: F_NOCACHE on macOS (reads through that fd skip the cache) or posix_fadvise elsewhere;
    # read-only mmap.mmap: MADV_DONTNEED (refuses writable/ACCESS_COPY mappings); returns whether a hint was applied
def drop_pages(m: mmap.mmap, offset, nbytes) -> (start, length)
    # the page-aligned range given back to the kernel (madvise MADV_DONTNEED); refused by name where mmap cannot advise
```

### `nbxtensor.io.direct`: safetensors files read by positioned reads into the memory the tensors end in

```python
MERGE_GAP: int = 65536    # the widest gap, in bytes, two adjacent tensors are still read across in one run
READ_ALIGN: int = 4096    # what a direct read's offset and length are multiples of
class Entry                # one tensor of a file: code, dtype, shape, begin, end, `nbytes`
class Run                  # one read of the file: begin, end, and the keys it covers
class DirectStorageStatus(NamedTuple)   # available, used, reason
def read_safetensors(path, keys=None, device="cpu", *, reader, chunk_bytes: int, slots: int, hold_as=None)
        -> Dict[str, Tensor]
    # {key: Tensor} for `keys` (all when None; a key the file lacks is not returned), never mapping the file. Host:
    # a tensor held as stored is a view of its run's read buffer, a converted one owns its bytes (the two read in runs
    # apart). A card with its own memory: a ring of `slots` page-locked slots of the bound, each chunk read straight
    # into a slot and uploaded non-blocking; a slot is reused only once the event after its copies completed; bfloat16
    # held as float16 narrowed on the card in its own bytes (saturating), another conversion made on the host into the
    # slot. A card drawing on host memory (unified): read or converted straight into its bytes, no ring.
    # `reader`: the process's io.Reader; `chunk_bytes`, `slots`: integers >= 1, the caller's; `hold_as(stored)`: the
    # held DType (a non-DType, or a pair the library cannot convert, refused before any read). Refusals:
    # errors.ReadRefused, by name.
class ShardLayout(path, header=None, data_start=None)
    # a file's tensors (`entries`: key -> Entry(code, dtype, shape, begin, end), absolute byte ranges) from its header,
    # read once; a range outside the payload or not its shape's size, an overlap, a truncated file: ReadRefused
def coalesce(layout, keys, max_run: int, gap: int = MERGE_GAP) -> List[Run]
    # runs of adjacent tensors (at most `gap` = 64 KiB apart) within `max_run` bytes, in file order
def read_bound(largest: int, chunk_bytes: int) -> int
    # chunk_bytes, never above the largest tensor read, rounded up to READ_ALIGN (4096)
def direct_storage_status(path) -> DirectStorageStatus(available, used, reason)
    # whether GPUDirect Storage (cuFile) could read `path` into device memory, and the named reason when not; the
    # reader has no cuFile read path (`used` is False), a staged load logs the reason once per file system type
```

### `nbxtensor.io.safetensors`: the host conversions of a loaded weight, split across the loader's workers

```python
PAGE: int   # the host's memory page (`mmap.PAGESIZE`): what the split of a file read is aligned to
class ShardRef(NamedTuple)      # path, name: one stored tensor
class ShardConcat(NamedTuple)   # sources, axis: the sources joined along an axis they already have
class ShardStack(NamedTuple)    # sources, axis: the sources joined along a new axis
def mapped_view(mapping, offset: int, shape: tuple, sf_dtype: str) -> Tensor
    # A host tensor over one weight's stored bytes inside a read-only mapped shard, no byte copied, the mapping its base.
def convert_into(raw, stored: DType, held: DType, out: np.ndarray, io=None) -> np.ndarray
    # the elements stored as `stored` in `raw` written into `out` (uint8, the held bytes) as `held`: the one host
    # conversion of every loader (bfloat16 -> float16 saturating at +-65504, a float -> bfloat16 to nearest even,
    # numpy's cast otherwise; another pair refused by name), split across the workers when `io` is given
def read_bytes(fd: int, offset: int, nbytes: int, io, out=None) -> np.ndarray
    # nbytes of the file at offset, read by the loader's workers into one buffer, or into `out` (a writable
    # contiguous uint8 array of nbytes) when given (page-aligned spans, each read until full: preadv may return short)
def spans(n: int, unit: int, align: int, workers: int)
    # [start, end) element spans of an n-element run, one per worker, each a multiple of `align`; a run under one page
    # per worker stays whole
def split_across_workers(src: np.ndarray, out: np.ndarray, convert, io) -> np.ndarray
    # `convert(src[a:b], out=flat_out[a:b])` over the workers' spans: one conversion of the library, in parallel
def host_weight_layout(arr: np.ndarray, krsc: bool)
    # the host array to copy to the device and the element strides of the logical tensor over it
def load_to_pinned_host(raw: bytes, shape: tuple, source_dtype: DType, target_dtype: DType, io,
                        host_arena: Optional[HostPinnedArena] = None) -> Tensor
    # safetensors raw bytes decoded into a pinned-host Tensor
def place_in_arena(raw, shape: tuple, nbx_dtype: DType, np_dtype, target_dtype: DType, krsc: bool,
                   arena: ComponentArena, target_dev: int, io) -> Tensor
    # one safetensors tensor's raw bytes placed in a component's device arena at its target dtype
def load_into_arenas(path, header: dict, data_offset: int, *, reader, arenas: WeightArenas, held_dtype,
                     devices: Mapping[str, int], default_device: int, chunk_bytes: int, slots: int,
                     host_keys=frozenset(), only=None, krsc=None, keep=None, weights=None) -> Dict[str, Tensor]
    # one shard's tensors read into the arenas by the direct reader (io.direct: runs, the staging ring, no mapping):
    # each at held_dtype(stored), on devices.get(name, default_device) or in page-locked host memory (host_keys);
    # every decision the caller's, passed as data; a bad range, an overlap, an unknown dtype, a held dtype that is not
    # a DType or has no conversion from the stored one: ReadRefused by name
def stack_shards(sources: Sequence[ShardRef | ShardConcat | ShardStack], axis: int, out_dtype=None) -> Tensor
def concat_shards(sources, axis: int, out_dtype=None) -> Tensor
    # ONE host tensor from stored tensors (ShardRef(path, name)), bit-equal to nbxtensor.stack / cat; peak memory =
    # result + one source; a source may itself be a ShardConcat / ShardStack (concat per expert, then stack, no
    # intermediate); dtype kept (out_dtype other than the stored one, mixed dtypes or shapes, a byte range that is
    # not its shape's size: ShardsRefused by name)
def half_in_place(ptr: int, count: int, device_idx: int)
    # the loader's raw bf16 buffer at `ptr` rewritten in place as float16 by the library's one device conversion
    # (ops.wrappers.bf16_to_fp16_gpu with `out=` the same buffer, saturating at +-65504)
def bf16_abs_maxima(path, header: dict, data_start: int)
    # (key, element count, largest magnitude) of every bfloat16 tensor of a safetensors file, read from its stored
    # 16-bit patterns by positioned reads a fixed step at a time, never mapped; no tensor built
class Fp16RangeScan(NamedTuple)   # What `fp16_range_scan` found
ShardSource: Union[ShardRef, ShardConcat, ShardStack]
    # a tensor's source: one shard's tensor, or several joined along an axis (`ShardConcat`) or stacked on a new one
    # (`ShardStack`)
```

### `nbxtensor.io.constants`: a graph constant's stored bytes as a host array, without a tensor library

```python
def archived_storage(blob: bytes) -> bytes | None
    # the first storage (`archive/data/` member) of the archive `torch.save` writes; None when it holds none
def constant_array(raw: bytes, stored: str, shape, compute: str, stores_fp64: bool) -> (np.ndarray, DType | None)
    # the stored bytes as the array of the dtype `dtype.operands.constant_load_dtype` binds the constant in (bfloat16
    # widened exactly or narrowed to float16; float64 held as the store holds it), and the dtype its bits are when numpy
    # cannot name it (bfloat16 kept as uint16 bits: pass it to `Tensor.from_numpy(dtype=)`)
def read_stored_constants(path, keys=None) -> dict[str, StoredConstant]
    # the constants a container keeps in one safetensors file, read in ONE positioned read of the range covering
    # `keys` (all when None): each its raw bytes (a view into that one buffer), stored dtype and shape
def read_pickled_tensors(path) -> dict[str, StoredConstant]          # nbxtensor.io.pickled
    # the tensors of a file `torch.save` wrote, by their names ("" for one alone), its description read by a reader that
    # knows a tensor, a parameter, a dictionary and the storage types and refuses every other name; nothing is run
```

`io = (workers, executor)` is the application's pool (DESIGN rule 14: its size is the profile's).

### `nbxtensor.dtype.policy`: precision by policy (DESIGN rule 12)

```python
@dataclass(frozen=True)
class Policy:                      # plain data: three dtype names, a flag, the op classes
    param: str = "float32"; compute: str = "float32"; output: str = "float32"
    float32_ops_half_io: bool = False
    classes: Tuple[Tuple[str, FrozenSet[str]], ...]          # default: policy.yml (PyTorch's autocast tables)
    def ops(self, cls: str) -> FrozenSet[str]                # an op class's names
    def op_class(self, op: str) -> Optional[str]             # "float32" / "lower" / "promote" / None
    def compute_dtype(self, op: str, input_dtypes: Sequence[str]) -> Optional[str]
    def fill_value(self, op: str, value, dtype: str)         # a fill scalar clamped to the dtype's finite range
    def replace(self, **changes) -> Policy; def as_dict(self) -> dict
def get_policy(spec: str, classes=None) -> Policy           # "params=float32,compute=float16,output=float32"
def default_classes() -> Dict[str, FrozenSet[str]]
CLASSES = ("float32", "lower", "promote", "float32_half_io", "scalar_fill", "creation_fill")
# the process's compute settings the kernel wrappers read at call time: ONE frozen record, replaced whole
@dataclass(frozen=True)
class Compute:   # dtype (the component's compute dtype, None: the input's), native_bf16 (the device computes
    # bfloat16 natively), hardware_profile (as the application gave it), decode_rows_full_precision, graph_dtype
# a product's fp16 store is not a setting: each matrix product, convolution and attention takes `contract_half=True`
# from its caller (False, the default: the conservative store)
def compute() -> Compute                                    # the settings now
def set_compute(**changes) -> Compute                       # replaced by a copy with `changes`; the record replaced
def set_compute_dtype(dt) -> None; def get_compute_dtype()  # Compute.dtype (also `ops.wrappers`' names: the same functions)
def has_native_bf16() -> bool
# ops.wrappers.set_hardware_profile / get_hardware_profile (section 11: going back to the engine) write and read
# Compute.hardware_profile and Compute.native_bf16
def shipped_decode_rows_full_precision() -> int
    # The decode-row count the library ships (`policy.yml`, with the evidence that set it): a matrix product with at
    # most this many rows keeps a float32 result from half inputs, unless `set_compute(decode_rows_full_precision=N)`
    # declared another
```

## 3. `nbxtensor.shape`: pure functions on integers

Each one is the code that runs today, moved and exported unchanged. Each is a pure function from ints to
ints, so a Rust port is mechanical.

```python
def numel(shape) -> int                                   # Tensor.numel; replaces triton/expert_store.py:42 and core/prism/work.py:56
def contiguous_strides(shape) -> tuple[int, ...]          # nbx_tensor.py:3161 _contiguous_strides
def is_contiguous(shape, strides) -> bool                 # nbx_tensor.py:3140 _is_dense_row_major (extent-1 dims carry any stride)
def view_strides(old_shape: Sequence[int], old_strides: Sequence[int], new_shape) -> tuple[int, ...] | None   # kernels/dispatch.py:156 _view_strides (ATen computeStride)
def broadcast_shapes(*shapes) -> tuple[int, ...]          # nbx_tensor.py:3170 _broadcast_shapes; refuses by name
def broadcast_strides(shape, strides, target) -> tuple[int, ...]        # the rule `expand` applies, as a function
def slice_bounds(start: int | None, stop: int | None, size: int, step: Optional[int]=None) -> tuple[int, int]   # both bounds clamped to the axis; another step is refused
def max_linear_offset(shape, strides) -> int              # nbx_tensor.py:2976
```

## 4. `nbxtensor.Tensor`

Read-only metadata, all of it plain data:

```python
class Tensor(data_ptr: int, shape, strides, dtype: DType, device: str='cuda', offset: int=0, owns_data: bool=False,
             device_idx: int=0, base=None, pinned: bool=False)   # strides and offset in elements
t.shape: tuple[int, ...]     t.strides: tuple[int, ...]    t.offset: int        # elements
t.dtype: DType               t.device: Device              t.itemsize: int
t.numel: int                 t.nbytes: int                 t.is_contiguous: bool
t.memory_layout() -> (address, device kind, device index, dtype, shape, strides)   # what a kernel reads
t.is_same_memory(other) -> bool   # the very same elements in the same order (two view objects of one layout); not an overlap test
t.bits() -> Tensor                # the same bytes as the integer of the element width (uint8/int16/int32/int64); bool as itself
t.same_bits(other) -> bool        # shape, dtype, device and every bit equal, compared on the device (+0.0 != -0.0, NaN == same NaN)
t.storage_root() -> Tensor        # the allocation a view reads (its chain's root); a host tensor over numpy is its own root
t.storage_address() -> int        # the address that allocation starts at (data_ptr() less the view's offset)
t.shares_storage(other) -> bool   # one start address, or one root of the two view chains
t.saturated(dtype) -> Tensor      # a one-element f32/f64 tensor beyond a half dtype's finite range: a new one holding the clamped value; else itself
t.data_ptr() -> int          t.__cuda_array_interface__    # kept (nbx_tensor.py:3514)
t.__dlpack__(stream=None)    t.__dlpack_device__()         # new: the only exchange protocol (rule 6)
```

`t.dtype` returns a `DType`, not a `triton.language` dtype. Today `.dtype` returns the Triton dtype
(nbx_tensor.py:3328) because the Triton JIT reads `arg.dtype` to specialize a kernel. In v1 every kernel
launch goes through the library's launcher, which already passes pointer integers and a signature
(triton/launcher_contract.py). The Triton dtype is then derived there, in `_tl_dtype(DType)`. This is a
precondition of M2; the reference GPU host owns the launcher.

**Constructors** are module functions with an explicit device and dtype. There is no implicit current
device and no float32 default.

```python
nbxtensor.empty(shape, dtype: DType, device: Device) -> Tensor
nbxtensor.zeros(shape, dtype, device);  nbxtensor.ones(...);  nbxtensor.full(shape, value: float, dtype, device)
nbxtensor.empty_like(t, dtype: DType | None = None, device: Device | None = None)   # None: t's own
nbxtensor.from_numpy(a: np.ndarray, device: Device, dtype: DType | None = None)      # dtype given: a's bytes reinterpreted, sizes checked (bf16 from uint16 bits)
Tensor.from_numpy_as(a, dtype, device=None)   # a's VALUES at `dtype`; float64 narrowed to float32 on the host unless dtype is float64 (Metal misreads float64)
t.new_tensor(data)                                 # torch's new_tensor: data's values at t's dtype on t's card; the current device unchanged
nbxtensor.to_numpy(t) -> np.ndarray      # bfloat16 comes back as uint16 bits; widen with convert.bf16_bits_to_f32
nbxtensor.from_dlpack(obj) -> Tensor     # any producer; the producer's library imports itself
nbxtensor.from_pointer(ptr: int, shape, strides, dtype, device, owner: object | None) -> Tensor   # Tensor.from_raw; `owner` keeps the memory alive
```

**Views.** No copy is made, and each view is a new Tensor sharing the storage. The rules they follow are
section 3's functions.

```python
view(t, shape)  reshape(t, shape)  permute(t, dims)  transpose(t, a, b)  expand(t, shape)
narrow(t, dim, start, length)  select(t, dim, index)  unsqueeze(t, dim)  squeeze(t, dim | None)
flatten(t, start, end)  unflatten(t, dim, sizes)  movedim(t, src, dst)  unfold(t, dim, size, step)
as_strided(t, shape, strides, offset)  view_as_real(t)  view_as_complex(t)
```

The same operations remain methods on `Tensor`, taking exactly these arguments: `t.view(shape)` takes a
tuple, not `*shape`. `t[...]` remains as sugar defined by `narrow` and `select` alone, with step 1 only, as
today.

**Copies, casts and transfers** are explicit verbs. The overloaded `.to(*args, **kwargs)` (nbx_tensor.py:4407)
is replaced:

```python
contiguous(t)        clone(t)        copy_(dst, src)
astype(t, dtype: DType) -> Tensor        # the device cast; narrowing to float16 saturates finite values (nbx_tensor.py:2821) - stated, not a flag
to_device(t, device: Device, *, pinned: bool = False, stream: int | None = None) -> Tensor   # to_cuda / to_cuda_async / to_cpu
pin(t) -> Tensor                         # pin_host
```

## 5. `nbxtensor.device` and capabilities

```python
nbxtensor.device.devices() -> list[Device]          # detection (nbx_tensor.py:2668 gpu_backend)
nbxtensor.device.capabilities(kind: str) -> Capabilities
@dataclass(frozen=True)
class Capabilities:          # one record per backend, today five dicts (nbx_tensor.py:345-490)
    traps_on_device_assert: bool; loads_pointers_from_memory: bool; memory_is_host_readable: bool
    has_fp64: bool; fa_min_tile: int; reduce_tile_max: int; reduce_per_thread: bool; threads_per_warp: int
nbxtensor.device.synchronize(device)    nbxtensor.device.mem_info(device) -> (free: int, total: int)
```

**In the library today (`nbxtensor/device.py`, the application's door; each name answers from
`memory.allocator.DeviceAllocator`):**

```python
def count() -> int                       # devices this process sees
def current() -> int                     # the runtime's current device
def select(index: Union[int, str, Device]) -> None           # make `index` (ordinal, Device, or "kind[:N]" / "mps" / "rocm") current; DeviceNotNamed on invalid/mismatch
def select_for_launch(index: Union[int, str, Device]) -> None    # current for the next kernel launch too (the launcher's context); DeviceNotNamed on invalid/mismatch
def synchronize() -> None                # the current device finished, through the interceptor in force
def drain(index: Optional[int] = None) -> None   # every stream of a device drained; the current device restored
def unified_memory_limit(key: str) -> int      # one Apple GPU limit in bytes ("working_set_bytes" | "max_buffer_bytes"), each judged on its own; BackendUnavailable
def mem_info(index: Optional[int] = None) -> Tuple[int, int]   # (free, total) bytes, as the runtime reports them
def most_free() -> int                   # the device with the most free memory; the current device restored
def release_device_context(index: int) -> ContextRelease   # everything the process holds on a device given back (memory.device_context): "released" | "nothing_held" | "refused", never raised
def target_name() -> str                 # what the process compiles for, `<backend>-<arch>` (cuda-70); a driver's refusal raised
class DeviceQueryFailed(RuntimeError)     # a device question the runtime refused: the call, the device, its code
NoGpuRuntime                             # (backend.runtime) no GPU runtime on this host: the one refusal meaning no device
def declare_target(maker: str, capability: str) -> None   # the compile target bound with no driver asked
class TargetNotDeclarable(ValueError)    # declare_target refused: a maker other than nvidia / amd, or no capability number
@dataclass(frozen=True)
class Device(kind: str, index: int)      # a device as plain data (section 1): kind a backend the library reads (cuda, hip,
    # metal, xpu) or "cpu", index the runtime's ordinal; str() "kind:index"; re-exported as `nbxtensor.Device`;
    # naming one opens no runtime
    @classmethod
    def parse(cls, text: str) -> Device  # "kind:index" or bare "kind" (aliases "mps"->"metal", "rocm"->"hip"); a placement over several devices,
    # an index that is not digits or a kind the library has no backend for refused by name
class DeviceNotNamed(ValueError)         # what was given names no device of the library (Device, parse, the doors below)
def available(kind: Optional[str] = None) -> bool   # the backend in force is `kind` (None: any) and the driver counts a
    # device; no GPU runtime is False, "cpu" True; any other refusal of the runtime raised, never read as False
def properties(index: Optional[int] = None) -> DeviceProperties   # read from the driver now (backend.device_facts.read)
@dataclass(frozen=True)
class DeviceProperties:   # device: Device; target: str (target_name); facts {fact: int | bool} the driver answered;
    # documented {fact: value} the backend's stated constants; refused {fact: the driver's words}; read-only mappings
def cpu_blas()   # Return the CPU BLAS backend helper module
def host_measure()   # Return the host memory/bandwidth measurement module
def frozen_plan()   # Return the frozen device-plan replay module
def install_launcher(*args, **kwargs)   # Install the active backend kernel launcher hooks
```

**A device with no driver asked (2026-11-13).** Two doors serve an application that derives what a run would launch
without running it. `nbxtensor.inspect.enable_shadow_devices(device_count)` turns the process into a shadow: allocations hand out addresses that
address nothing, no kernel launches, a value read answers a benign value (a value born on the host answers its own).
After it, `count()` answers `device_count` and `current()` answers the device `select` named last. It is refused with
`nbxtensor.inspect.DevicesVisible` while the runtime sees a device, and with `ValueError` for a count below one.
`declare_target(maker, capability)` binds the compile target a hardware description states, so that
`backend.launcher.target()` and the device description answer as on that device: `"nvidia"` is cuda with 32
threads a warp, `"amd"` is hip with 64, and `"7.0"` becomes 70. It is refused with `TargetNotDeclarable` for any other
maker, since a device whose architecture is a name keeps its driver's answer, and for a capability that is not
"major" or "major.minor".

No device is a fact, a refusal is an error: `count()` is 0 only on a host with no GPU runtime
(`nbxtensor.backend.runtime.NoGpuRuntime`) or when the runtime answers its own "no device" code (the backend table's
`no_device_rc`); any other refusal of a device question raises `DeviceQueryFailed` - the one-device memory reads
included (`mem_info`, and `nbxtensor.memory`'s `free_memory_mb`, `device_free_bytes`, `device_total_bytes`: a device
the process does not see, a refused selection or read, a failed restore of the current device).

`set_backend_has_fp64` and `declare_backend_capability` (nbx_tensor.py:420,519) mutate module globals
today. In v1 the record is built once, when the backend is detected. A device's fp64 is a fact the
backend states (Metal: none). It is not something the engine sets afterwards.

**Metal note for `mem_info`.** `total` is `recommendedMaxWorkingSetSize` and `used` is the allocator's own
live count. `MTLDevice.currentAllocatedSize` is cumulative and cannot be read as live
(kernels/metal_device.py:381). The docstring must state this, so that no caller reads `total - free` as
the runtime's footprint.

### `nbxtensor.backend.cpu.pool`: every core (DESIGN rule 13)

```python
def measured_threads() -> int                     # Apple silicon: performance cores; else physical cores allowed
def threads() -> int                              # the set size, else the measurement
def set_threads(n: Optional[int]) -> None         # an application's size; None = the measurement
def numa_nodes() -> Dict[int, Tuple[int, ...]]    # Linux /sys/devices/system/node; {} elsewhere
def pieces(n: int, parts: int) -> List[Tuple[int, int]]          # contiguous, in order, sizes within one
def split_threshold(kind: str, probe=None, *, up_to: Optional[int]=None) -> int                # set, or measured once (inline vs split)
def set_split_threshold(kind: str, n: Optional[int]) -> None
def parallel_for(n: int, run: Callable[[int, int], object], kind: str, probe=None) -> Sequence[object]
def set_probe_seconds(seconds: Optional[float]) -> None
    # The seconds the threshold search of each kind may take (the application's, e.g. from its hardware profile), or
    # `None` for no time cap (the search is then bounded by the asking call alone)
def on_measured(observer: Optional[Callable[[str, int], object]]) -> None
    # `observer(kind, n)` is called once per kind whose threshold this process settles (measured, or stopped at the
    # time given); `None` removes it
```

`nbxtensor.backend.cpu.blas` - the BLAS numpy calls, held to the pool's cores:

```python
ACCELERATE_UNCONTROLLED = "accelerate_uncontrolled"   # Accelerate before macOS 15: no BLASSetThreading, threads not set
def blas() -> Tuple[str, object]               # ("accelerate" | ACCELERATE_UNCONTROLLED | "openblas", the library); refused by name otherwise
def uncontrolled_note() -> str                 # the line doctor prints for ACCELERATE_UNCONTROLLED (VECLIB_MAXIMUM_THREADS: the user's choice)
def set_blas_threads(n: int) -> None           # OpenBLAS: the process's count; Accelerate: 1 = single-threaded here
def blas_threads_of_this_thread() -> Optional[int]   # 1 single-threaded, a count (OpenBLAS), None (Accelerate's own)
```

## 6. `nbxtensor.memory`

The allocator becomes one interface with one instance per device, not a class holding process-wide
dicts (`DeviceAllocator._cuda_live_bytes`, `_cuda_peak_bytes`, `_pool_free`, nbx_tensor.py:1040-2600).

```python
nbxtensor.memory.allocator(device: Device) -> Allocator
class Allocator:
    def allocate(self, nbytes: int, *, pooled: bool = True) -> int     # alloc_device; OutOfDeviceMemory on refusal
    def free(self, ptr: int) -> None
    def stats(self) -> AllocatorStats    # live, peak, pool_cached, pool_peak, host_pinned, host_pinned_peak: plain ints
    def reset_peak(self) -> None
    def empty_pool(self) -> int          # release_cached
    def holds(self, ptr: int) -> bool
nbxtensor.memory.plan(buffers: Sequence[tuple[int, int, int]]) -> Plan   # (nbytes, first_use, last_use) -> offsets + peak (static planner, M3)
nbxtensor.memory.copy(dst: int, src: int, nbytes: int, kind: str, stream: int | None)  # memcpy / memcpy_async
class OutOfDeviceMemory(RuntimeError): requested: int; device: Device; live: int; pool_cached: int; driver_free: int | None; driver_total: int | None
def reset_for_test() -> None
    # Reset allocator pool state between unit tests without touching private allocator attributes
```

The replay `SlabAllocator`, the arena and the pool sit behind this interface. That is the reference GPU host's M2 work;
this section only names the surface.

## 7. `nbxtensor.ops`

```python
nbxtensor.ops.get(name: str) -> Op       # kernels/dispatch.py:1213 dispatch(op_type); unknown name: KeyError naming it
op(*tensors, **attrs) -> Tensor | tuple[Tensor, ...]   # attrs: plain values only
op.launch_keys(shapes, dtypes, attrs, device) -> list[tuple]   # launch_keys.py functions, pure
op.cost(shapes, dtypes, attrs, device) -> Cost                 # M3: outputs, workspace and scratch with lifetimes, bytes moved, flops
```

Process-wide state stays out of `ops`. Today the wrappers carry a compute dtype, an fp16-safe flag and a
hardware profile set per run (`wrappers.set_compute_dtype`, `set_hardware_profile`). A v1 op receives
every dtype it computes in as arguments. The compute dtype is the DtypeEngine's decision, so it stays in
the engine and is passed in.

## 8. `nbxtensor.random`

```python
class Generator(seed: int)        # nbxtensor/random/generator.py: one seeded host generator, torch's CPU Generator's
    # stream (MT19937, `algorithm`): the same seed, the same draws on every backend; NumPy arrays on the host, placed by
    # the caller (`nbxtensor.tensor`)
    .initial_seed -> int   .algorithm = "mt19937"
    def normal(self, shape) -> np.ndarray                 # float32, torch's `randn`
    def uniform(self, shape) -> np.ndarray                # float32 in [0, 1), torch's `rand`
    def integers(self, low, high, shape) -> np.ndarray    # int64 in [low, high), torch's `randint`; a range of 2^32 or
        # more refused
```

The run-scoped stream (`rng_stream`, `rng_pin`) stays for the graphs' seeded draws; an application that holds its
own draws holds a `Generator`.

### 8.1 `nbxtensor.audio`: what a sound goes through before a model

Three fixed filters, computed on the host (one sound, once, before the first launch): the same numbers on every backend,
no kernel key. The answer is fp32, on the input's device. No parameter of a filter has a default: the caller states what
the model's own preprocessing uses.

```python
nbxtensor.audio.resample(waveform, source_rate, target_rate, *, lowpass_filter_width, rolloff, method, beta=None)
nbxtensor.audio.mel_spectrogram(waveform, *, sample_rate, n_fft, win_length, hop_length, n_mels, f_min, f_max)
nbxtensor.audio.kaldi_fbank(waveform, *, sample_rate, mel_bins, frame_length_ms, frame_shift_ms, low_freq, high_freq,
                            preemphasis, window, snip_edges, remove_dc_offset)

sound_16k = nbxtensor.audio.resample(sound, 24000, 16000, lowpass_filter_width=6, rolloff=0.99, method="sinc_interp_hann")
power = nbxtensor.audio.mel_spectrogram(sound_16k, sample_rate=16000, n_fft=512, win_length=400, hop_length=160,
                                        n_mels=80, f_min=0.0, f_max=8000.0)
features = nbxtensor.audio.kaldi_fbank(sound_16k, sample_rate=16000, mel_bins=80, frame_length_ms=25.0,
                                       frame_shift_ms=10.0, low_freq=20.0, high_freq=0.0, preemphasis=0.97, window="povey",
                                       snip_edges=True, remove_dc_offset=True)
```

`resample` takes `[.., time]` and gives `[.., ceil(time * target_rate / source_rate)]`, the length torchaudio gives (its
fp32 quotient past 2 ** 23 samples included). `mel_spectrogram` takes `[.., time]` and gives `[.., n_mels,
frames]`, torchaudio's `MelSpectrogram` in its usual form: centred frames reflected at the ends, a periodic Hann window,
the squared magnitude, HTK mel triangles of height 1, no logarithm. `kaldi_fbank` takes one sound `[time]` and gives `[frames, mel_bins]`: no
dither, no energy column, the floor before the logarithm is fp32's epsilon. The mean of each bin, when a model
wants it removed, is the caller's.

### 8.2 `nbxtensor.vision`: what a picture goes through before a model

torchvision's antialiased bicubic change of size, computed on the host in numpy: a host array in, a host array out, the
same numbers on every backend.

```python
nbxtensor.vision.resize_bicubic(pixels, height, width, *, in_float32)

small = nbxtensor.vision.resize_bicubic(picture, 448, 448, in_float32=False)   # uint8 [3, H, W] -> [3, 448, 448]
```

`pixels` is `[.., H, W]`, uint8 or float32, and the answer has its dtype. `in_float32` says in what an 8-bit picture is
computed, because torchvision's two functions differ by a level here and there. `False` is
`torchvision.transforms.v2.functional.resize` on the host: whole numbers, rounded to 8 bits after each axis, the same
bytes on every processor. `True` is `torchvision.transforms.functional.resize`: fp32, clamped to 0..255, rounded once. A
float32 picture is computed in fp32 either way, neither clamped nor rounded. There is no default: the caller states
which of the two the model's own preparation calls. At an output width of one pixel, torchvision's own answer can leave
the definition; this function keeps to it.

### 8.3 `nbxtensor.host_ops`: a table computed on the host

What a graph computes from its shapes alone (a position table: a range, its powers, their sines) needs no device, and on
a device whose kernels hold no float64 the host is where it is exact. ATen's operations, on numpy arrays:

```python
nbxtensor.host_ops.evaluate(op, args=(), kwargs=None)   # one operation, by its ATen name with or without `aten::`
nbxtensor.host_ops.supports(op) -> bool
nbxtensor.host_ops.operations() -> frozenset            # the names it computes
nbxtensor.host_ops.host_decode_partial(q, k, v, n_tokens, groups, scale, scores_bytes=None) -> (acc, m, l)
    # attention over the positions kept in host memory, float32: q [H, D], k [H / groups, cap, D],
    # v [H / groups, cap, D_v]; acc [H, D_v] = sum of exp(s - m) v, m [H] the highest score,
    # l [H] = sum of exp(s - m), to join with the device's share

t = nbxtensor.host_ops.evaluate("aten::arange", (0, 56, 2), {"dtype": "float64"})
t = nbxtensor.host_ops.evaluate("aten::div", (t, 56))
```

A number beside an array takes the array's dtype, and so does an array of no dimension beside one that has some; two
arrays take the wider of the two. An operation outside the table,
or floating arithmetic asked of whole numbers, is refused by name.

### 8.4 float64 on a device

On a card whose kernels hold float64 (NVIDIA, AMD), an element-wise operation, a range, a fill, a sum, a mean, a standard
deviation or a running sum over float64 elements is computed in float64, the numbers given beside them included, and
`complex128` follows as pairs. The other kernels (matrix products, attention, norms, convolutions, quantised formats)
compute in fp32: launched over float64 elements they raise `Fp64Refused` and name the kernel, where they stored an fp32
result as float64.

## 9. What v1 does not keep (rule 11), from today's code

| today | where | v1 |
|---|---|---|
| `.to(*args, **kwargs)`: a dtype, a device string or a tensor, guessed from `str()` | `nbxtensor/src/nbxtensor/tensor.py` `to` | `astype`, `to_device` |
| `.dtype` returns a `triton.language` dtype | `nbxtensor/src/nbxtensor/tensor.py` `dtype` | `DType`; Triton dtype derived inside the launcher |
| `.device` returns the tensor itself | `nbxtensor/src/nbxtensor/tensor.py` `device` | `Device` |
| `parse_dtype(d)` takes any object through `str(d)`, `"torch."` stripped | `nbxtensor/src/nbxtensor/dtype/nbx_dtype.py` `parse_dtype` | `dtype(name: str)`; torch spellings normalised at the engine's graph boundary |
| `canonical_name` accepts a torch dtype by its `__module__` | `nbxtensor/src/nbxtensor/dtype/itemsize.py` `canonical_name` | the engine's mirror keeps it; the library takes `DType` or `str` |
| `empty(shape, dtype=None, device='cuda')`: float32 and the current device by default | `nbxtensor/src/nbxtensor/tensor.py` `empty` | dtype and device required |
| capability dicts mutated by `set_backend_has_fp64` / `declare_backend_capability` | `nbxtensor/src/nbxtensor/backend/capabilities.py` | frozen `Capabilities` |
| allocator state in class-level dicts | `nbxtensor/src/nbxtensor/memory/allocator.py` `DeviceAllocator` | `Allocator` per device |
| device fault channel in module globals (`_FAULT_MESSAGES`, `_FAULT_BUFFERS`) | `nbxtensor/src/nbxtensor/backend/faults.py` | a field of the device runtime object |
| current device cached in `threading.local` | `nbxtensor/src/nbxtensor/backend/runtime.py` | explicit `Device` everywhere |
| `numpy_staging_dtype(dt)` falls back to float32 for any dtype it does not list | gone (it was triton/dtype.py) | done: `to_numpy` / `from_numpy` own the host mapping and refuse by name |
| torch hand-off (`nbx_to_torch`, `nbx_dtype_to_torch`, `set_torch_device`, `torch_device_str`) | the engine: `src/neurobrix/kernels/torch_interop.py` | stays in the engine until DLPack replaces it (rule 6) |
| torch-style conveniences (`float()`, `half()`, `long()`, `type_as`, `new_zeros`, `item`, `size()`, `dim()`) | Tensor | engine compatibility only, not exported; they disappear with their callers |
| arithmetic dunders (`__add__`, `__mul__` …) launching kernels | Tensor | `nbxtensor.ops`; the dunders stay as sugar calling the op |

## 10. Open points

1. **The enum and the table disagree (still, 2026-11-02).** The table carries `uint16`, `uint32`, `uint64`, `float8_e4m3fn`,
   `float8_e5m2` and `tfloat32`, which the enum lacks. This proposal appends the storage dtypes to the enum.
   `tfloat32` is a compute format with no storage of its own, so it is not a `DType`.
2. **Policy mixed with mechanism in triton/dtype.py - done.** The AMP op sets and `TritonDtypeEngine` stay in the
   engine (rule 3); `contraction_accumulator_dtype` and `matrix_unit_representation` are in `nbxtensor.dtype.operands`,
   `saturate_scalar` in `nbxtensor.dtype.convert`.
3. **Dependency on the launcher (still open, 2026-11-02).** The `.dtype` change (section 4) needs the launcher to stop
   reading the Triton dtype off the argument (`backend/launcher.py` reads `arg.dtype` to bind and to key).
4. **Two device questions answered through a fallback - done (2026-11-13).** `DeviceAllocator.device_count`
   answered 0 for any failure of the runtime, and `most_free_device` / `visible_device_memory` skipped a device whose
   query failed and did not raise a failed restore. They now raise `DeviceQueryFailed`
   (nbxtensor/tests/test_a_device_question_the_runtime_refuses_is_raised_by_name.py).

## 11. The boundary: every host service is generic in the library or goes back to the engine (Hocine Benkelaya 29/10 16:28)

nbxtensor is the alternative to torch, and only that: the published library holds nothing of NeuroBrix. M1 passed
every fact the library did not hold yet through `nbxtensor.host`: the application provided a service by name and the
library refused a missing one by name. That was right for the move. A library published that way does nothing alone.

Each service now takes one of two fates:

- **(a) GENERIC, in the library.** Either a fact nbxtensor measures on the device itself (capabilities, the
  allocator's envelope, rates), or an optional setting whose default comes from a measurement (an autotune store at
  the user's standard cache location, a memory limit the user MAY impose). A setting is plain data set through the
  public API (rule 11), never a callback into the application.
- **(b) BACK IN THE ENGINE**, when it is NeuroBrix's own (NeuroBrix profiles and vendor files, rungs, the
  certification census, the classification of container graphs). The engine applies it by calling the public API; the
  library no longer knows it.

**Exit criterion.** `nbxtensor.host` disappears, or keeps only documented optional hooks; the README examples pass in
an environment where NeuroBrix is NOT installed, on CUDA and on Metal; a guard
(`tests/unit/nbxtensor_boundary/test_the_public_api_names_nothing_of_neurobrix.py`) refuses a NeuroBrix name
(vendor file, rung, census, NeuroBrix profile, memory class) in the public API, its list of today's offenders
shrinking only.

| service today | what it answers | fate | the library after | state, owner |
|---|---|---|---|---|
| `memory_state` | the host's free memory | (a) fact, measured | `nbxtensor.backend.host_memory` reads the operating system | **landed** (Mac, be3acf2b); the service goes |
| `host_shares_memory_with_device` | unified memory | (a) fact, measured | `backend.device_facts`: Metal `hasUnifiedMemory`, CUDA `cudaDevAttrIntegrated`, Level Zero `ZE_DEVICE_PROPERTY_FLAG_INTEGRATED` | **landed** (Mac); the service goes |
| `profile_triton_has_fp64` | the device computes float64 | (a) fact | `backend.device_facts.kernels_carry_fp64()` - the backend's answer, no profile argument | **landed** (fact: Mac; the last reader, `ops.wrappers.set_hardware_profile`: reference GPU host) - the service is gone; an application that states the capability otherwise declares it with `backend.capabilities.set_backend_has_fp64` (NeuroBrix: `triton.dtype.declare_hardware_profile`, from its vendor files) |
| `certified_dir` | where proven kernel settings live | (a) setting, default measured | default: the user's cache (`$XDG_CACHE_HOME`/`~/.cache` `/nbxtensor/certified/`), filled by the autotune; `nbxtensor.ops.autotune.set_store(path)` for another | default **landed** (Mac); the setter replaces the service (Mac) |
| `tiling_policy` | the split sizes the tiling rules read | (a) setting, default | the library's table (`ops/tiling.yml`); `nbxtensor.ops.set_tiling(dict)` to replace values | table **landed** (Mac); the setter replaces the service (Mac) |
| `vendor_config`, `vendor_param` | the kernel-relevant device description (tiles, shared memory, registers, warp size, matrix unit, dispatch limits, identification) | (a) fact, per device | `nbxtensor.backend.device_files`: the library's device files `backend/devices/<vendor>/<name>.yml` hold every key the census lists (`nbxtensor/docs/device_keys.txt`: static ast, string literals, a recorded run); a device is found and described with no application | **landed**: `nbxtensor.backend.device_files.describe` / `param` read the library's device files directly; `vendor_config`, `vendor_param`, and `vendors_dir` services are removed |
| `device_arch_string` | the key a device file is found by | (a) fact | `backend.device_names.arch_string` | **landed** (Mac, M2) |
| `imposed_rung_mb` | a memory ceiling imposed on the allocator | (a) setting, optional | `nbxtensor.memory.set_limit(bytes)` - a limit the user MAY impose (default: none, the device's own budget); the engine sets its rung through it (`core.prism.memory_budget.apply_imposed_rung`, at start when `NBX_PRISM_BUDGET_MB` is set) | **landed** (reference GPU host, 0fb617eb); the service goes, the library reads no NeuroBrix variable |
| `deferred_drain_policy_of` | when deferred frees go back | (b) engine | the deferred dead-tensor queue is the engine's Triton hot loop (`triton.sequence`), not the library's: no library code read the policy but its own reader, which only the engine called - no setter is needed; the engine reads its vendor file itself (`core.prism.memory_budget.deferred_drain_policy`, refused by name with no profile declared, where the library's reader returned 2 GB in silence) | **landed** (reference GPU host); the service and `ops.elementwise_wrappers.deferred_drain_policy` go |
| `attention_operand_dtypes`, `attention_operand_alignment` | the dtypes and alignment an attention's operands run at | (a) default + explicit arguments | default: the operands' common dtype by `dtype.promotion.binary_result`, the device's own alignment; the engine's DtypeEngine passes its decision as the op's arguments | Mac (dtype zone) with the reference GPU host (attention wrappers) |
| `matrix_unit_representation`, `matrix_unit_flash_representation`, `matrix_unit_split_scale` | how the matrix unit carries a GEMM's or an attention's operands | (a) default + explicit arguments | default from the device file's matrix-unit section and the dtype table; the DtypeEngine's choice passed as arguments | Mac (dtype) with the reference GPU host (linalg, attention wrappers) |
| `canonical_aten` | an op name's canonical ATen spelling | (b) engine | the library's ops have their own names; the container graph's spelling is the engine's dispatch (`neurobrix.kernels.classification.kernel_for`; `ops.dispatch.dispatch` maps the library's own names only) | **landed** (reference GPU host, 504de8d5); the service goes |
| `memory_class_gb`, `memory_class_from_profile_id` | the memory a certified entry is served for | (a) fact + (b) engine | the library's certified store keys entries by its OWN device's memory: `backend.device_facts.memory_gb(mb)` (the one rounding), `device_memory_gb(idx)` (declared, else the driver's total, read once), `declare_device_memory(idx, bytes)` for an application (a census shadow, a plan's profile - NeuroBrix: `triton.dtype.declare_hardware_profile`); store functions renamed `proof_memory_gb`, `entry_for_memory_gb`, `executing_memory_gb`, `covered_memory_gbs`, keyword `memory_gb=`; the profile-NAME parse stays in the engine (no committed proof needs it: 76 133 of 76 133 carry their device record) | **landed** (reference GPU host); both services go |
| `census`, `census_table` | the certification census | (b) engine, through two documented optional hooks | `ops.launch_observer.set_launch_observer(obs)` - a dry run: while `obs.active()`, an autotuned kernel launches nothing, hands its key to `obs.record(tuned, key)` and calls `obs.shadow_run`, and a count read back from the device is taken from the op's contract; `ops.autotune_settings.set_miss_explainer(fn)` - an application's account of a key a confirmation run misses, appended to `KeyNotCertified`. NeuroBrix installs its census as both (`kernels/census.py`, `kernels/census_table.census_row`, moved out of the library) | **landed** (reference GPU host); both services go |
| `installation_refusals` | NeuroBrix's workshop rule on where a backend build may live | (b) engine | none | Mac (its one reader is the Metal backend selection) |

A service still refused in the environment without NeuroBrix names its row here.

## 12. The rest of the public surface, module by module (dtype, shape, random, host, backends)

Every public name of these modules, with its signature and what it answers (the first line of its docstring);
the guard `tests/test_every_exported_name_is_documented.py` keeps this complete.

### `nbxtensor.backend.c_compiler`: the C compiler Triton's own driver builds with, found ahead or refused by name

```python
class NoCCompiler(RuntimeError)         # no C compiler for Triton to build its driver's C helper with
TRITON_NAMES: Tuple[str, ...]           # ("gcc", "clang"): the names Triton tries on PATH without CC, in its order
def ensure(target=None, environ=None) -> None
    # refuse by name a process with no C compiler where Triton's own driver will build one (a foreign kernel handed back
    # by the launcher's seam, the differential arm's device selection); answered once per process; a backend whose
    # driver never builds with triton/runtime/build.py, or a registered triton.knobs.build.impl, needs none; with no
    # compiler the refusal is registered as triton.knobs.build.impl (reached only on a Triton cache miss) and the active
    # driver is made at once: a cache holding the helper loads it, a miss is refused by name there
def resolve(environ=None) -> Tuple[Optional[str], str]
    # (executable or None, what was asked for): CC when set (it must resolve), else gcc then clang on PATH, as
    # triton/runtime/build.py `_find_compiler` resolves it
def builds_with_a_c_compiler(target=None) -> bool
    # the Triton backend serving the target (default: launcher.target()) has a driver that builds with runtime/build.py
def reset() -> None                     # forget the answer (tests)
```

### `nbxtensor.backend.triton_floor`: the Triton floor the library declares, checked against the installed one

```python
class TritonBelowFloor(RuntimeError)    # the installed Triton is older than the declared floor
def ensure(installed: Optional[str]=None) -> None
    # refuse by name a Triton below the floor (the dependency line of pyproject.toml beside the source, else the installed
    # metadata: one declaration); answered once per process, the launcher's `prepare` calls it; no floor declared, no check
def parse_version(text: str) -> Tuple[Tuple[int, ...], bool]    # `3.8.0+git4a15f415.nbx1` -> ((3, 8, 0), False)
def reset() -> None                     # forget the answer (tests)
def declared_floor_str() -> Optional[str]
    # The declared minimum Triton version string from pyproject/metadata, or None
def install_hint(want: Optional[str]=None) -> str
    # Platform-specific install guidance naming triton-windows>=<floor> on Windows
```

### `nbxtensor.backend.launcher`: compile, load and launch a Triton kernel; time and screen autotune candidates

```python
def target()                               # the compile target of this process: vendor, architecture, warp size
def driver() -> Driver                     # the driver the process launches through
def launch(kernel, grid, *args, **kwargs)  # the one entry point of a launch; a grid with a 0 launches nothing
def install(force: Optional[bool] = None) -> bool
    # route `kernel[grid](...)` through this launcher; False when it is not routed (no Triton, or NBX_LAUNCHER=triton,
    # which keeps upstream's launcher)
class Driver                   # what a backend implements: load a binary, launch it, name the compile target it wants
class ModuleDriver(Driver)     # the base of the drivers that load a vendor binary as a module (CUDA, HIP, Level Zero)
def ctypes_slot(kind: str)     # the C cell one launch parameter of this kind lives in
class CudaDriver(Driver)       # libcuda through ctypes
    # .prepare_launch(function, grid, block, shared, params, ...) -> a launch resolved once (one cuLaunchKernel at
    # replay) or None where .launch would refuse; the Metal driver's prepare_launch answers the same (BoundLaunch)
class HipDriver(Driver)        # the HIP runtime's module API (hsaco code objects, profile-driven by design)
class CudaCompiledKernel       # the result of compiling once, launched many times (contract object)
def register_driver(driver: Optional[Driver]) -> None   # install the driver this process launches through
def active_driver() -> Driver  # the driver in force, resolved once from the detected backend
def nbx_binder(kernel, args, kwargs)
    # (bound_args, specialization, options): the triple Triton's generated binder returns, from the kernel's parameters
def specialize_arg(arg, specialize: bool = True, align: bool = True)
    # (type, attr) of one runtime argument, exactly as Triton's binder: a pointer `*<dtype>` with 'D' when 16-byte
    # aligned; an int i32 / i64 / u64 by range
def prepare(kernel, args, kwargs) -> Tuple[_Prepared, Dict[str, Any]]
    # specialise (the binder above), compile (Triton's compiler, the engine's target), load (the driver): once per
    # specialisation and device
def reset_caches() -> None     # drop every compiled kernel this launcher holds
def set_launch_recorder(fn) -> None
    # record every launch issued: fn(prepared, grid, params), the launch as the DRIVER takes it
def max_shared_memory_per_block() -> Optional[int]   # the executing device's shared-memory ceiling per block, or None
def do_bench(fn, warmup=25, rep=100, grad_to_none=None, quantiles=None, return_mode='mean', budget_ms=None, size_repetitions_by='repetition', **_)
    # triton.testing.do_bench's contract (milliseconds; quantiles or a mean/min/max), with the L2 flush. One stopwatch for
    # the first launch, the certification and the measuring tools: the stream is held until the start event, the launches
    # and the end event are submitted (`DeviceAllocator.hold_stream(stream, bound)`), so the host's submission is not in the
    # time; an interval lasts what the device file states (`autotune.timed_interval`) and the caches are emptied before the first only
def bench_would_swap(total_bytes: int)   # (True, available_mb) when timing candidates would measure the swap
class CandidateOverTimeBudget(Exception)   # one autotune candidate exceeded the sweep's measured time budget
# backend.completion_bound.CandidateWaitedForTheDevice: a candidate that waits for the device while it is submitted; refused
def autotune_shape_key(tuner, kwargs)    # the key Triton's Autotuner stores this call's choice under
# the correctness screen: every candidate configuration checked against an oracle before it may be seated
def set_screen_oracle(provider) -> None  # install (or clear, with None) the screen's oracle provider
def screen_configs(tuner, configs, key, meta=None, record_key=None)
    # screen a key's candidates, then RELEASE what the sweep cached
def configs_agreeing_with_oracle(results, oracle, dtype_name)
    # the configurations an oracle does not contradict, or None if there is none
class ScreenedOut(NamedTuple)  # one configuration the screen refused, and why
class Unscreened(NamedTuple)   # one key whose configuration was seated WITHOUT an oracle
def screened_out() -> List[ScreenedOut]   # every configuration the screen excluded, in order
def unscreened() -> List[Unscreened]      # every key whose seated configuration no oracle adjudicated
def adjudicated() -> dict      # the keys the oracle did adjudicate (a copy of the screen's record)
def screen_windows_of(key)     # the windows a key was screened on, for the proof
def clear_screened() -> None   # forget the screen's records (screened out, unscreened, its cache)
```

### `nbxtensor.ops.autotune_refusals`: what a sweep refuses to time, and says so

```python
def begin_sweep() -> None                  # reset the per-sweep state
def exclude_refused_configs(bench: Callable, say: Callable[[str], None] | None = None)
    # wrap a per-config bench so a refusal scores inf instead of raising
def exclude_over_footprint(bench, arg_bytes, config_scratch_bytes=0, say=None)
    # wrap it so an over-footprint config scores inf WITHOUT running, said with its numbers
def config_footprint_fits(arg_bytes: int, config_scratch_bytes: int = 0, available_mb: 'float | None' = None)
    # (fits, available_mb, footprint_mb) for one candidate
def exclude_slow_candidates(bench, say=None, candidate: str='a candidate')   # wrap it so an over-budget candidate scores inf
def current_budget_ms()                    # the budget the bench enforces for the CURRENT candidate, or None
def note_candidate_time(single_launch_ms: float) -> None   # a completed candidate's probe time, fed back to the sweep
def all_refused(timings: Dict) -> bool     # did EVERY config score infinite?
def note_sweep_swap_baseline() -> None     # the swap usage at the sweep's start, from our own reading
def sweep_grew_the_swap() -> int           # MB of swap growth since that baseline, 0 when unknown or quiet
def mark_sweep_unmeasured(at, key, grew_mb: int, say=None) -> None
    # mark this sweep's choice as timed against the swap, and say it once
def reset_announcements() -> None          # forget what has been said
def install() -> bool   # Wrap `Autotuner._bench` so a refused config is excluded, once
def upstream_prune(prune)
    # Triton's own `prune_configs` below every wrapper of this library (each points at the one it wraps by
    # `_nbx_upstream`)
```

### `nbxtensor.ops.autotune_cache`: the local record of what this machine measured

```python
def arch_fingerprint() -> Optional[str]   # the architecture key a record is filed under: device.target_name(), None when the driver cannot say
def key_of(at, args, kwargs) -> tuple     # the Autotuner's cache key for a call, as Autotuner.run forms it
def capture() -> int                      # merge every selected config into the local artifact; the count merged
def seed() -> int                         # give the tuners the stored configs their declared space still holds; the count
def forget(qual: str, key: tuple) -> bool # drop one key's setting (one a launch refuses): `capture` never replaces it
def note_timings(at, key: tuple, timings) -> None
    # keep a key's bench just measured: the best time, the second best and the margin between them
def mark_unmeasured(at, key) -> None      # this tuner's choice for `key` was not a clean measurement (see above)
def is_unmeasured(at, key) -> bool        # was it marked so?
def record_screen_exclusions(entries) -> int   # persist the configs the screen refused, for later sweeps and readers
def screen_exclusions() -> Dict[str, Dict]     # everything the screen has refused on this machine
def seed_late(at) -> int                  # a tuner imported after the first seed: its stored settings, once; the count
def qual_of(at) -> Optional[str]          # a loaded tuner's qualified name `module.attr`
def config_to_dict(cfg) -> Dict           # a Triton config as the store and a certified directory record it
def config_from_dict(d)                   # ... and back
def set_replay_cache_dir(where) -> None   # the application gives the replay cache directory (a path, or a callable read
    # when used; None forgets it); it wins over every default
def register_kernel_module_prefix(prefix: str) -> None
    # the application names the module prefix its autotuned kernels live under; the walk covers `nbxtensor.ops.` and
    # the prefixes registered
COMPILE_DID_NOT_END: str = 'compile did not end'
    # the kind of an exclusion whose candidate's compile did not end within the profile's bound (C18)
def record_compile_timeout(kernel: str, key, config: str, stamp: str) -> int
    # Keep a candidate whose compile did not end within the bound, under the proofs' stamp (device class, compiler
    # identity, assembler build: a new compiler tries it again), beside the screen's other exclusions; a later sweep
    # in this home skips it by name instead of paying the bound again (coordinator 18:30 23/11)
def compile_timed_out(kernel: str, key, config: str, stamp: str) -> bool
    # Whether this candidate's compile was recorded as not ending within the bound, under this stamp
def artifact_path()
    # Return the `Path` of the process replay artifact that `seed()` and `capture()` read and write, or `None`
```

### `nbxtensor.ops.autotune_bucket`: the autotune keys' size classes, from the profile's ladders

```python
Ladder = Sequence[Tuple[Optional[int], Union[int, PerOctave]]]   # (bound, step) rows, the last bound None
def bucket(value: int, ladder: Ladder) -> int   # the top of the bucket `value` falls in; a value <= 0 as it is
GEMM_ROWS: str = "gemm_rows"               # the ladder of the matrix products' rows
SOFTMAX_ROWS: str = "softmax_rows"         # of the softmaxes'
LAYER_NORM_ROWS: str = "layer_norm_rows"   # of the layer norms'
RMS_NORM_ROWS: str = "rms_norm_rows"       # of the RMS norms'
REDUCE_ROWS: str = "reduce_rows"           # of the reductions' (sum, mean, amax)
SPLITS: str = "splits"                     # of the splits a paged decode reads its keys in
def parse_ladder(rows: Any) -> Ladder     # parsed once per distinct row list (every launch's key reads a ladder)
def ladder_for(dim: str, profile: Optional[Dict[str, Any]] = None) -> Ladder
    # the profile's ladder for `dim` ("M", "N", "gemm_rows", "splits", "batch", "height", "width"), else exact
    # the rows of one kernel family: GEMM_ROWS "gemm_rows" (matrix products), SOFTMAX_ROWS "softmax_rows", LAYER_NORM_ROWS
    # "layer_norm_rows", RMS_NORM_ROWS "rms_norm_rows", REDUCE_ROWS "reduce_rows" (sum, mean, amax): a profile without one
    # answers by its "M" ladder, then "default". SPLITS "splits": a paged decode's splits, else "default"
def bucket_of(dim: str, value: int, profile: Optional[Dict[str, Any]] = None) -> int
    # the class `value` falls in on `dim`'s ladder (bucket(value, ladder_for(dim, profile)))
def class_floor(dim: str, top: int, profile: Optional[Dict[str, Any]] = None) -> int
    # the fewest `dim` that form the class whose top is `top`: bucket_of's inverse floor
def class_end(length: int, profile: Optional[Dict[str, Any]] = None) -> int
    # the last length keyed as `length` is on every ladder a sequence length meets: a census's walk steps one past it
NO_DEFAULT: frozenset
    # Dimensions that are NOT a tensor dimension and never take the profile's `default` ladder: an element-wise
    # launch's element count is classed by the launch-overhead and bandwidth regimes (four classes on volta and
    # apple_m4_pro), and answered by the dimension ladder it became 27 868 classes on apple_m4_pro (the reference
    # Apple Silicon host's census, 2026-10-24 12:26) - five days of certification for one launch tile
class PerOctave   # The step of a GEOMETRIC row: `n` classes an octave
def class_tops(dim: str, largest: int, profile: Optional[Dict[str, Any]]=None) -> Iterator[int]
    # The top of every class of `dim` whose floor is at most `largest`, in ascending order: what a census walks when
    # it must name every class a dimension up to `largest` can form (`launch_keys.elementwise_classes`)
def clear_ladder_cache() -> None   # Clear the cached profile bucket ladders
```

### `nbxtensor.ops.certified_index`: a certified file's compiled index, per memory class

```python
MAGIC: bytes                      # the index's first eight bytes
class IndexedEntries(Mapping)     # {key text: certification} from an index: keys at open, a certification parsed when asked
def fingerprint(source: bytes, tolerance, tuner) -> str   # what validating a file reads: its bytes, the validator, tolerance, spaces
def directory() -> Path           # where indexes live: beside the machine's replay cache
def path_for(source: Path, memory_gb: int, fp: str) -> Path   # the index of one file, class and fingerprint
def write(path: Path, memory_gb: int, entries) -> None          # length-prefixed keys and JSON certifications, a SHA-256 trailer
def read(path: Path) -> Optional[IndexedEntries]                 # None when absent; refused by name when corrupt
```

### `nbxtensor.ops.autotune_certified`: the certified directory: serve, refuse, prove, file

```python
def files(root: Optional[Path] = None) -> Iterator[Path]   # the certified tables under `root`, the shipped directory by default
def entries(vendor: str, profile: str, kernel_qual: str, dtype: str, tuner=None) -> Optional[Dict[str, Dict]]
    # one kernel's certified entries by key text; None when no table states the kernel
def served() -> Dict[str, int]   # how many launches of this process were served certified, swept, local
def proof_records_clock(proof) -> bool   # `proof_records_regime`, under the name it was first given
def say_once(msg: str) -> None   # a DEBUG line said once a process (a refusal or a notice repeated per launch)
BITS_EPOCH: int   # raised by every change that moves a kernel's bits; a certificate of another epoch (or none) is refused
def entry_epochs(entry) -> set   # the bits epochs an entry's proofs were made under (None for a proof that carries none)
def epoch_refusal(entries) -> Optional[str]
    # why a file's entries are not of this library's bits epoch (naming theirs and the library's), or None; `validate`
    # gives it first, the loader refuses the file by name and its keys autotune
# serving a run
def enabled() -> bool   # False under NBX_AUTOTUNE_CERTIFIED=off: every key sweeps at run time (the proof's runtime-sweep arm)
def active_profile() -> Optional[Tuple[str, str]]   # (vendor, profile) in force, from the profile files themselves
def certified_only() -> bool
    # a CONFIRMATION run (--certified-only, NBX_AUTOTUNE_CERTIFIED_ONLY=1): every key served from the directory or
    # the run fails, never a runtime sweep
def apply(kernel_qual: str, tuner, key: tuple, lookup_key: Optional[tuple] = None,
          memory_gb: Optional[int] = None) -> bool
    # put the certified config in the tuner's cache for `key`: no sweep, no screen
def served_certification(vendor: str, profile: str, kernel_qual: str, dtype: str, key_text: str, memory_gb: Optional[int], generator: Any=...) -> Optional[Dict[str, Any]]
    # the certification served one key on a memory class, read by a planner holding no tuner (Prism's prefill chunk)
def computed_key(tuner, key: tuple, kwargs: Optional[Dict[str, Any]] = None) -> Optional[tuple]
    # the key with every pointer a set promotion flag widens on load tagged fp32 (the dtype it is computed in)
def override_seeded(tuners=None) -> int
    # the directory first, even warm: a key the local replay cache seeded that the directory certifies takes the
    # certified config
def reseed_evicted(kernel_qual: str, tuner, key: tuple) -> bool
    # put back a local config override_seeded evicted, when the directory does not cover the card's class
def served_evicted(kernel_qual: str, key: tuple) -> None   # an evicted key the launch site served certified
def note_local(n: int) -> None   # keys the local replay cache seeded into the autotuners (an earlier sweep here)
def announce_missing(kernel_qual: str, tuner, key: tuple) -> None   # said once per key: the runtime is about to sweep
def refuse_missing(kernel_qual: str, tuner, key: tuple) -> None
    # the certified-only answer to a miss: raised before any bench, naming the key, the profile, why an entry is not
    # served and what the census says
def certified_config_for(kernel_name: str, key_fields: tuple) -> Optional[Dict[str, Any]]
    # for the screen: the certified entry of a kernel whose key starts with these fields, on the profile in force
def unit_choice(tuner, args, kwargs) -> Optional[Tuple[str, Optional[Dict[str, int]]]]
    # what the certificate of this FMA GEMM launch NAMES on the card's class: ("unit", tile) when it carries a unit
    # tile, ("fma", None) when it carries none, or None when no certificate serves the key. A reading, not a decision
def ruled_unit_tile(tuner, args, kwargs, rule_tile, rows) -> Dict[str, int]
    # the tile a launch the rule gave to the matrix unit runs at: the certificate's when it is one of `rows` (the
    # profile's tiles, all of one set of bits), else `rule_tile`; an entry naming the FMA kernel or an undeclared tile
    # is refused by name (said once)
def refused_unit_entries() -> Dict[Tuple[str, tuple], str]    # the entries refused so, with why
def certifying(on: Optional[bool] = None) -> bool
    # True while a certifier sweeps a key: a GEMM the matrix unit could take runs its FMA kernel; `on` sets it
def report_contradictions(tuner, dropped) -> List[Dict[str, Any]]
    # with the configs the screen just excluded: any the directory certifies here is printed as a CONTRADICTION
def contradictions() -> List[Dict[str, Any]]   # every such contradiction this process saw
def generator_refusals() -> Dict[str, int]    # how many keys each kernel was refused for, by generator
def generator_aliased() -> Dict[str, int]     # how many keys each kernel was served through a generator alias
GENERATOR_ALIASES = "generator_aliases.json"   # a profile directory's aliases: a build proven to compile the same code
def generator_aliases(profile_dir: Path) -> Dict[str, str]          # {from label: to label}; a refused file serves nothing
def say_aliased(kernel_qual: str, frm: str, to: str) -> None      # the alias line, to the DEBUG log (never the terminal)
def through_generator_alias(cert, gen, profile_dir) -> Optional[Tuple[Dict[str, Any], Tuple[str, str]]]   # ONE hop
def validate_generator_aliases(doc, profile_dir: Path) -> List[str]  # the gate: identities, evidence, no chain/duplicate
def reset() -> None                            # forget what this process loaded, refused, announced and served
# keys
def describe_key(tuner, key: tuple) -> str     # "M=1500 N=1280 K=1280 IEEE_PRECISION=True … fp32,fp16,fp32"
def key_dtypes(key: tuple) -> List[str]        # the dtype names the launcher appended to the key, in argument order
def output_dtype(tuner, key: tuple) -> str     # the dtype of the buffer the kernel WRITES (the file's, the tolerance's)
def degenerate_extent(qual: str, key: tuple) -> Optional[str]
    # the name and value of the first key position that cannot be a launch, or None
def key_repr(key: tuple) -> str                # the key as a file stores it: repr of the tuple
def parse_key(text: str) -> Optional[tuple]    # its inverse (a literal tuple), None when the text is not one
def kernel_short(qual: str) -> str             # a kernel's short name: the last part of its qualified name
# the files and their proofs
def directory() -> Path                         # the certified store directory in force (`NEUROBRIX_AUTOTUNE_CERTIFIED_DIR`, `set_store`, or cache)
def file_for(vendor: str, profile: str, kernel_qual: str, dtype: str, root: Optional[Path] = None) -> Path
    # <directory>/<vendor>/<profile>/<kernel short name>.<dtype>.json
def validate(doc: Any, path: Path, tuner=None) -> List[str]   # every reason a file cannot be trusted; empty if it re-reads
def format_for(entries: Dict[str, Dict]) -> str
    # the format a file may claim: /2 only when EVERY certification in it carries `built`, /1 otherwise
def document_text(doc: Dict[str, Any]) -> str          # a certified table's text: one line for each key
def write_document(path: Path, doc: Dict[str, Any]) -> None   # the one writer of a certified table, whole or not at all
def restamp(path: Path) -> Optional[str]       # repair a file's format claim to what its entries satisfy
def file_certification(entries: Dict[str, Dict[str, Any]], ktext: str, cert: Dict[str, Any]) -> None
    # place a fresh certification in a file's entries by the memory class its proof names, then by its generator:
    # another generator's proof is never replaced (same configuration: added to `also_proven`; another: an alternate)
def entry_covers(entries: Dict[str, Dict[str, Any]], ktext: str, cls: Optional[int], need_clock: bool = False,
                 need_generator: Optional[str] = None) -> bool
    # --only-missing's question, per PROFILE: a proof of any memory class of the file (under the generator asked)
    # covers the key on every class, as the runtime serves it
def coverage_asked(entries: Dict[str, Dict[str, Any]], ktext: str, cls: Optional[int], only_missing: bool,
                   reprove_unclocked: bool, reprove_generator: bool, running_generator: Optional[str]) -> bool
    # the certifier's one question: is this key to be (re)certified on this run?
def entry_for_memory_gb(entry: Optional[Dict[str, Any]], cls: Optional[int], other_class: bool = False,
                        refused: bool = False) -> Optional[Dict[str, Any]]
    # strict (default, the certifier's question): the head proven at memory class `cls`, or None. With `other_class`
    # (the serving question): that head first, else a head proven at the profile's other class, unless `refused`.
    # One file = one profile = one die at one clock: a proof made on one memory class serves the other (owner
    # 2026-12-05; the V100 16 GB and 32 GB proofs agree, winners' best_ms ratio median 1.015). This REVERSES
    # register 56 (2026-09-13), which served an entry only on the class it was proven on.
def serving_heads(entry, cls, other_class: bool = True, refused: bool = False) -> List[Dict[str, Any]]
    # the class heads serving class `cls`, in serving order: its own class first, then the profile's other classes
def served_for_memory_gb(entry, cls, gen, refused: bool = False) -> Optional[Dict[str, Any]]
    # the first head in serving order holding a certification under generator `gen` (the generator rule unchanged)
def refused_path(vendor: str, profile: str, memory_class: int, root: Optional[Path] = None) -> Path
    # a memory class's size-refusal register, `refused.<cls>g.jsonl`, beside the profile's proof files
def read_refused(path: Path) -> Dict[Tuple[str, str], Dict[str, Any]]
    # THE one public reader of a size-refusal register: {(kernel qual, key text): its refusal}; the key text is
    # `key_repr` of the launcher key, the text entries are filed under. Absent file = empty register; a line that does
    # not parse is a ValueError naming `<path>:<line>`. A line: {"kernel": "nbxtensor.ops.matmul.matmul_kernel",
    # "key": "(61440, 131072, 3072, True, True, 'fp32', 'fp16', 'fp32')", "asked_bytes": ..., "usable_bytes": ...,
    # "card_bytes": ..., "date": ..., "reason": ...}
def size_refused(vendor, profile, kernel_qual, ktext, memory_class) -> bool
    # the class's register names this key: no other class's proof is served for it on that class
def entry_for_generator(entry: Optional[Dict[str, Any]], gen: Optional[str]) -> Optional[Dict[str, Any]]
    # the certification proven under THIS generator, over every class: the primary's, a variant's, or None
def generator_identity() -> Dict[str, Any]     # the compiler's identity, one door for the stamp writer and the gate
def running_generator() -> Optional[str]       # the code generator about to run, as a proof's `backend` records it
def proof_backend(proof: Optional[Dict[str, Any]]) -> Optional[str]
    # the generator a proof was made with, as one label (triton <version>, plus the backend when not cuda)
def proof_backends(entry: Dict[str, Any]) -> set   # every generator label an entry carries a proof from
# one certification, one proof per generator: `proof`, then `also_proven` (the same configuration under other
# generators); `alternates` (another configuration of the same class, for a generator the head's failed under)
ALSO_PROVEN = "also_proven"
ALTERNATES = "alternates"
def certification_proofs(cert: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]   # `proof` first, then `also_proven`
def class_certifications(cert: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]   # a class's head, then its alternates
def entry_certifications(entry: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]
    # every certification of an entry: each class's head (primary, variants) and its alternates
def entry_proofs(entry: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]   # every proof of an entry, every class
def certification_for_generator(cert: Optional[Dict[str, Any]], gen: Optional[str]) -> Optional[Dict[str, Any]]
    # within ONE class (`cert` its head): the certification a proof under `gen` names, its `proof` that one; or None
def class_proven_since(cert: Optional[Dict[str, Any]], since: str) -> bool   # any proof of the class dated >= since
def reproof_source(cert: Optional[Dict[str, Any]], gen: Optional[str]) -> Optional[str]
    # the generators a class head is re-proven FROM under `gen`, or None when there is nothing to re-prove
def proof_records_regime(proof: Optional[Dict[str, Any]]) -> bool
    # True when the proof records the stability regime its timings were measured under (a clock lock or a witness)
FORMAT: str = 'nbx-autotune-certified/2'   # the format a certified file states; a file of another one is not read
EXTENT_POSITIONS: Dict[str, tuple]
    # Key positions that are TENSOR EXTENTS or divisors - every one of them must be at least 1 for the key to name a
    # launch that can exist
def proof_memory_gb(proof: Optional[Dict[str, Any]]) -> Optional[int]
    # The memory (GB) of the card a proof was made on, from its device record (`machine.device.memory_mb`); None when
    # the proof has none (it then serves no card: a size is never reconstructed from a name)
def covered_memory_gbs(entry: Dict[str, Any]) -> set
    # Every memory class this entry carries a proof for: its primary proof's class and each variant's
def reset_refused_unit_entries() -> None   # Forget what was refused and said
def executing_memory_gb(args=None, device_idx: Optional[int]=None) -> Optional[int]
    # The memory (GB) of the card a launch executes on: the device of its first device-resident tensor argument (or
    # the index given), as the application declared it or the driver reports it (`device_facts.device_memory_gb`, read
    # once per device - never a driver query in the hot path)
def not_certificates() -> Tuple[str, ...]
    # The files of a certified profile directory that are NOT certificates, each named by its owner: the generator
    # alias file (this module) and the element-wise tile proof table (`ew_proof`)
def aliased_identity(ident: Dict[str, Any], profile_dir: Path) -> Dict[str, Any]
    # The generator identity `ident` is proven byte-identical to through ONE alias hop of this directory, else `ident`
    # itself: what a proof keyed by the compiled binaries (the element-wise tile proof's stamp) names
def lookup(kernel_qual: str, tuner, key: tuple, ignore_switch: bool=False, memory_gb: Optional[int]=None, any_class:
        bool=False) -> Optional[Dict[str, Any]]
    # The certification for this profile, kernel, dtype, shape AND the memory class of the executing card, or None
def lookup_keys(kernel_qual: str, tuner, key: tuple, kwargs: Optional[Dict[str, Any]]=None) -> List[tuple]
    # The keys the directory is read at, in order, when it holds nothing for the launch's own: the operand widened on
    # load (`computed_key`), then the kernel's certified default of each (`launch_keys.square_default_key`)
def variant_slot(memory_class: int) -> str   # Return the certified entry slot name (e.g. `'16g'`) for `memory_class`
```

### `nbxtensor.backend.capabilities`

```python
def backend_has_fp64() -> bool   # Whether the backend's kernels handle float64 elements, as declared by
def backend_kernels_read_data_ptr() -> bool   # True where a tensor's `data_ptr()` is the address a kernel dereferences (a table of them can be launched on).
def backend_loads_pointers_from_memory() -> bool   # True where a kernel may dereference an address it LOADED from a tensor.
def backend_traps_on_device_assert() -> bool   # True where `tl.device_assert` actually stops the kernel.
def reduced_extent_max(num_warps: int) -> Optional[int]   # The largest reduced extent a program of `num_warps` stages on this backend, or None when its lowering bounds
def set_backend_has_fp64(value: bool) -> None
    # Declare whether this process's backend kernels compute float64 / complex128 elements
def fa_min_tile() -> int   # The smallest attention tile dimension this backend computes correctly
def reduce_tile_max() -> int   # The largest 2-D reduction tile this backend stages correctly
def declare_backend_capability(backend: str, **capabilities: bool) -> None
    # The engine states a capability of the launcher it selected for `backend` (`loads_pointers_from_memory=True` for
    # Metal's triton_ext, proven through its pinned scope)
```

### `nbxtensor.backend.cpu_backend`

```python
class TritonCPUNotInstalledError   # Raised when `--triton` is invoked on a CPU-only profile and the
def triton_cpu_installed() -> bool   # upstream triton-cpu is installed (asked without importing it)
def ensure_triton_cpu_or_raise() -> None   # Verify `triton-cpu` is installed when we're on a CPU-only profile.
def get_install_instructions() -> str   # Return the install instructions string. Useful for CLI `--help`
def is_cpu_triton_active() -> bool   # True iff triton-cpu has been selected for this process.
TRITON_CPU_FP16_UPSTREAM_BLOCKED: bool = True
    # Marker constants - read by the triton-CPU dispatcher path to gate launches that are known to fail or drift on
    # the current upstream
TRITON_CPU_MASKED_BLOCKPTR_GEMM_BLOCKED: bool = True   # triton-cpu #222
```

### `nbxtensor.backend.faults`

```python
def check_device_faults() -> None   # Raise if any kernel reported a broken contract since the last check.
def device_fault_buffer(device_idx: int) -> 'Tensor'   # This device's zeroed one-word status buffer.
def device_fault_code(message: str, *, armed: bool=None) -> int   # The code a kernel should be compiled with: its own where the backend
def device_fault_code_cached(message: str) -> int   # `device_fault_code` memoised per message - it runs at every launch of
def drop_device_fault_buffers() -> None   # Drop every device's status word: the runtime that allocated them is
def fault_channel(message: str, spare: 'Tensor') -> tuple   # `(pointer_argument, FAULT_CODE)` for a kernel that carries the channel.
def register_device_fault(message: str) -> int   # Reserve a fault code for `message`. Called at import by the kernel
KERNEL_FAULTS: frozenset
    # the driver statuses a KERNEL's own execution raises (CUDA's sticky launch faults: an illegal address, a hardware
    # stack error, an illegal or misaligned instruction or address, an invalid address space or program counter, a
    # launch failure) - what the element-wise tile proof counts as a device fault of a tile, and nothing else
class DeviceStatusError(RuntimeError)
    # A device runtime or driver call that answered a non-zero status: the call's name (`call`) and the status
    # (`status`) kept as values, so a caller tells a kernel's fault (`KERNEL_FAULTS`) from any other refusal without
    # reading the text; the library primitive that made the call (`primitive`) and the backend (`backend`) when known
def device_fault_code_cached_armed(message: str) -> int
    # The non-zero code of `message`, memoised: it runs at every launch of a bounded kernel
```

### `nbxtensor.backend.host_memory`

```python
class MemoryState   # One reading of the machine, at one instant.
def memory_state() -> MemoryState   # Read the machine now
```

### `nbxtensor.backend.metal_backend`

```python
class BackendSelectionRefused   # This seam refused to choose a Metal backend, and said why.
class TritonMetalBindingMissingError   # Raised when Triton for Metal is installed but pyobjc's Metal binding, through which the device is opened, is
class TritonMetalNotInstalledError   # Raised when `--triton` is invoked on an Apple GPU and no Metal Triton
class TritonMetalShaderCompilerMissingError   # Raised when the Metal backend IS installed but Apple's offline shader
def backend_compiler_class()   # The selected backend's Triton backend class - the object a driver patches.
def backend_fallback_markers()   # Phrases that mean the selected backend did not emit for the device.
def backend_module(name: str) -> str   # The top-level module Metal backend `name` is installed as (what an application inspects to judge where the
def backend_refusal_types() -> tuple   # The exception types a Metal backend raises to say 'I cannot compile this
def backend_target_name() -> str   # The Triton GPUTarget backend NAME the selected implementation answers to.
def ensure_metal_toolchain_selected() -> None   # Work around Xcode 26/27's broken default-toolchain delegation, once.
def ensure_triton_metal_or_raise() -> None   # Verify a Metal Triton backend is present before the triton path starts.
def is_apple_silicon() -> bool   # True on an Apple-Silicon Mac.
def is_backend_refusal(exc: BaseException) -> bool   # True when `exc` is a Metal backend saying it cannot compile this config -
def metal_binding_available() -> bool   # pyobjc's Metal binding, through which the device is opened, is installed (asked without importing it).
def metal_shader_compiler_available() -> bool   # True when Apple's offline shader compiler (`xcrun metal`) can be run.
def metal_target()   # The Triton target for this machine, without activating a driver.
def nbx_driver_module() -> str   # The library's launcher driver module implementing the SELECTED backend's
def selected_metal_backend() -> str   # WHICH Metal backend this machine runs, decided by the PROFILE.
def triton_metal_available() -> bool   # Probe for a Metal Triton backend without importing it.
TRITON_METAL_BATCHED_MATMUL_BLOCKED: bool = True   # Batched 3-D matmul is not implemented upstream
TRITON_METAL_BF16_ATTENTION_BLOCKED: bool = True   # bf16 inputs are refused by the backend's FlashAttention path
TRITON_METAL_FP64_UNAVAILABLE: bool = True   # Metal GPUs have NO double precision
TRITON_METAL_NEEDS_OFFLINE_SHADER_COMPILER: bool = True
    # The Metal backend's compile pipeline ends in `xcrun metal` + `xcrun metallib` (MSL -> AIR -> metallib), so it
    # needs Apple's OFFLINE shader compiler
METAL_BACKENDS: dict   # The Metal backends NeuroBrix can target
```

### `nbxtensor.backend.metal_device`

```python
def runtime() -> MetalRuntime   # the process's Metal runtime, refused by name when there is none; NoGpuRuntime in a census
class MetalRuntime   # One Metal device, presented as the runtime object the seam expects.
class BackendUnavailable   # Metal, or its Python bindings, are not usable on this machine.
def declare_new_family_ownership() -> None   # Tell pyobjc that the `new*` Metal selectors return an already-retained object.
def metal_device_available() -> bool   # True when a Metal device can actually be opened.
def device_limits() -> dict[str, int]   # The Apple GPU's two memory limits in bytes, asked of the device; refused by name when it cannot be asked.
    # {"working_set_bytes": recommendedMaxWorkingSetSize(), "max_buffer_bytes": maxBufferLength()}, from
    # Metal.MTLCreateSystemDefaultDevice() alone: the library's Metal runtime is not opened (hardware detection, before
    # any device is selected). No bindings, no device, a device that raises or a limit not positive: BackendUnavailable,
    # its text the reason alone ("MTLCreateSystemDefaultDevice() returned no device", "maxBufferLength() = 0", or the
    # exception's "Type: text"). Never a guess.
def reset_runtime_for_tests() -> None   # Drop the cached runtime - and everything compiled against it.
METAL_BACKEND: dict   # The entry-point name table for this implementation
HEAP_ALIGN_LENGTHS: tuple
    # the lengths the heap alignment is asked at: every power of two from 1 B to 1 MiB, and the odd lengths around a
    # page
def device_answers(lengths=HEAP_ALIGN_LENGTHS) -> Dict[str, object]
    # The Apple GPU's own answers to the facts the library reads at first launch, asked of the system device as
    # `device_limits` asks it (no runtime opened; refused as it is when no device answers at all):
    # `has_unified_memory` (`hasUnifiedMemory`), `max_threadgroup_memory` (`maxThreadgroupMemoryLength`),
    # `working_set_bytes` (`recommendedMaxWorkingSetSize`), `max_buffer_bytes` (`maxBufferLength`) and `heap_aligns`,
    # the alignment `heapBufferSizeAndAlignWithLength:options:` gives a shared-storage buffer, by length
def device_limit(key: str) -> int
    # One of the Apple GPU's limits (`working_set_bytes` or `max_buffer_bytes`), in bytes, judged on its own: refused
    # by name (`BackendUnavailable`, the reason alone) when the device cannot be asked or THIS limit reads not
    # positive ("maxBufferLength() = 0"); the other limit is not lost with it
```

### `nbxtensor.backend.replay_graph`

```python
class CapturedPlan   # One bucket's action list as an instantiated replay graph.
class GraphReplayError   # 
class SegmentedPlan   # A multi-card plan's action list as one replay graph per stretch of actions on one card (S3, 2026-10-28).
def capable() -> bool   # The backend offers stream capture (the driver's cuGraph API this module binds): CUDA today. HIP, Metal and Level
```

### `nbxtensor.backend.runtime`

```python
def device_label(tensor) -> str   # How a tensor's placement should READ in a message, e.g. "metal:0".
def device_memory()   # The memory primitives of the backend in force (`memory.device_memory.DeviceMemory`): the account
def invalidate_current_device_cache() -> None   # Drop the ensure_launch_device fast-path cache (this thread).
```

### `nbxtensor.backend.triton_ext_driver`

```python
class TritonExtDriver   # Loads a metallib and launches it the way triton-ext's own launcher does.
class pinned_addresses   # Pin the Metal wraps behind these tensors, so an address a kernel CAPTURES
def pinned_gpu_address(addr: int) -> int   # The address a SHADER may read at `addr`, valid while its pin is held.
def kernel_name(function) -> str
    # The name a Metal kernel was compiled under (`metal_dispatch.Pipeline.name`): the counter's rows
def driver() -> TritonExtDriver   # The process's one `TritonExtDriver`, made at the first call
```

### `nbxtensor.dtype.convert`

```python
def bf16_abs_max(bits: np.ndarray) -> float   # The largest magnitude among bfloat16 patterns, NaN ignored (an infinity is infinite): what a caller compares to
def bf16_bits(a: np.ndarray) -> np.ndarray   # The `uint16` patterns of a bfloat16 host carrier: the array itself when it already is `uint16`, a view when
def f32_to_bf16_bits(a: np.ndarray, out: Optional[np.ndarray]=None) -> np.ndarray
    # float32 values narrowed to bfloat16, returned as their `uint16` patterns: round to nearest, ties to even - the
    # rounding `torch.Tensor.to(torch.bfloat16)` applies and the device cast applies
def bf16_bits_to_f16(bits: np.ndarray, out: Optional[np.ndarray]=None, saturate: bool=False) -> np.ndarray
    # bfloat16 patterns narrowed to float16, exactly as widening to float32 then numpy's float32 -> float16 cast
    # (round to nearest even; past the float16 range: infinity)
```

### `nbxtensor.dtype.itemsize`

```python
def dtype_table() -> Dict[str, Any]   # The whole table as written (`dtypes`, `packed`, and every other section), a copy: the reader a client keeps of
def from_autotune_key(key: str) -> str   # The dtype name of a launch-key spelling ("fp16" -> "float16", "int1" -> "bool").
def itemsize_table() -> Dict[str, int]   # {name: bytes per element} over every dense dtype (a copy: the caller may not edit the table).
def known_dtypes() -> Tuple[str, ...]   # Every dense dtype the table carries, sorted.
def finfo(dtype) -> FInfo   # a floating dtype's limits from the table's bits, max, digits, min_exp; other kinds refused
@dataclass(frozen=True)
class FInfo:   # torch's finfo fields: dtype (name), bits, eps (2^(1-digits)), max, min (-max), tiny (2^min_exp; also
    # .smallest_normal), resolution (10^-floor((digits - 1) log10 2))
def itemsize(dtype: Any) -> int   # Bytes per element of `dtype`, refused by name when the table does not carry it
def finite_max(dtype: Any) -> float
    # The largest finite value of a floating `dtype` (the table's `max`); any other kind is refused by name
FP16_MAX: float = 65504.0   # 65504.0, read once from the dtype table: the range a narrow-loaded model must fit
def from_safetensors(code: str) -> str
    # The dtype name of a safetensors header code ("BF16" -> "bfloat16"), refused by name
def storage_dtype(dtype: Any, stores_fp64: bool) -> str
    # The dtype a tensor of `dtype` is STORED in by a store that does (`stores_fp64`) or does not hold 64-bit floats:
    # float64 -> float32 and complex128 -> complex64 without, unchanged with
def representation_bytes(dtype: Any, numel: int, split: bool=False) -> int
    # Bytes `numel` elements of `dtype` occupy as represented: a dense dtype at its itemsize, a hi+lo SPLIT operand as
    # two tensors of `dtype` (its low dtype), a packed encoding as its packed values plus one scale and one minimum
    # per group
```

### `nbxtensor.dtype.nbx_dtype`

```python
def dtype_size(dtype: DType) -> int   # 
```

### `nbxtensor.host`

```python
SERVICES: Dict[str, str]   # the services this library reads from the application, by name -> what each one answers
def provided() -> Dict[str, Callable]   # a copy of the services the application provided so far
def need(name: str) -> Callable   # Service `name` as the application provided it; refused by name when none did.
def provide(name: str, fn: Callable) -> None   # The application provides service `name` (one of `SERVICES`). Providing it again replaces it.
```

### `nbxtensor.random.mt19937`

```python
class MT19937   # The generator as torch's CPU `Generator` runs it: `manual_seed(s)` = `init_genrand(s & 0xffffffff)`.
def mt_randn(seed: int, shape: Iterable[int], dtype: Any = "float32") -> np.ndarray   # A fresh generator seeded with `seed`, its first `prod(shape)` normals reshaped - the vendor's
```

### `nbxtensor.random.device_rng`

```python
def device_rng_state(device=None) -> Tensor   # Return the persistent `int64[2]` device-resident `[seed, offset]` tensor for `device`.
def manual_seed(seed: int, device=None) -> None   # Seed the device-resident RNG state [seed mod 2^31, 0] in place (device state only, not run stream/pin).
def is_rng_graph_capturable() -> bool   # Return True when device RNG draws use the persistent device state without host run-stream or pin overrides.
def drop_device_states() -> None
    # Drop every device's state: the runtime that allocated them is being dropped
    # (`metal_device.reset_runtime_for_tests`)
```

### `nbxtensor.random.rng_pin`

```python
def pinned_normal(shape)   # Standard-normal N(0,1) float32 array of the given shape.
def pinned_seed()   # Return the configured seed (int) or None when pinning is disabled.
def pinned_uniform(shape)   # Uniform [0,1) float32 array of the given shape.
```

### `nbxtensor.random.rng_stream`

```python
def active() -> bool   # the run stream is armed (set_run_seed with a seed): a seeded run's draws are its next values
def init_draw(shape, dtype='float32')   # The run's next initial-noise draw as a float32 numpy array of `shape` - the vendor's CPU draw for
def next_normal(shape, dtype='float32')   # The run stream's next standard normals as a float32 numpy array of `shape` (torch's CPU `randn` for the
def next_seed() -> int   # Next per-draw kernel seed: splitmix64 of (run_seed, counter), 31-bit.
def next_uniform(shape)   # The run stream's next [0, 1) uniforms as a float32 numpy array of `shape` (torch's CPU `rand`, continued).
def set_run_seed(seed)   # Arm (or disarm with None) the run stream; resets the draw counter and the init-draw generator.
```

### `nbxtensor.random.seeded_draw`

```python
class SeededDrawStream   # One seeded uniform stream; the draw ORDER is the R30 contract.
def apply_repetition_penalty(logits: np.ndarray, seen_ids, penalty: float) -> np.ndarray   # RepetitionPenaltyLogitsProcessor semantics on fp64 logits (in place).
def seeded_gaussian(seed: int, shape) -> np.ndarray   # Seeded fp32 standard-normal draw - the latent-init twin of
def draw_from_probabilities(logits, temperature, *, top_p=1.0, seen_ids=None, repetition_penalty=1.0, rng=None) -> int
    # one id from a 1-D host row in its own dtype: penalty, argmax at temperature 0, else softmax(logits / temperature)
    # with the nucleus kept and renormalised, one rng.choice (numpy's global stream when rng is None)
def draw_from_masked_logits(logits, temperature, *, top_p=1.0, min_p=0.0, seen_ids=None, repetition_penalty=1.0,
                            rng=None) -> int
    # the same, the min-p and top-p cuts written as -inf on the logits, the softmax renormalised once more
```

### `nbxtensor.shape`

```python
MAX_NDIM = ...   # (constant)
def view_shape(count: int, shape: Sequence[int]) -> Tuple[int, ...]
    # The shape a view or reshape of `count` elements to `shape` takes: one entry of -1 is inferred from the others,
    # as ATen's `infer_size` does; a shape that does not hold exactly `count` elements, or more than one -1, or a -1
    # the others do not divide, is refused by name (`ShapeRefused`)
```

### `nbxtensor.backend.device_names`: the names a device is known by

```python
def arch_string(model) -> str                       # "Apple M4 Pro" -> "apple-m4-pro": its device file's key
ACCELERATOR_PREFIXES      # cuda, hip, xpu, mps, tt, musa, npu: a device name's prefixes that name an accelerator
def accelerator_index(device) -> int | None
    # the ordinal an accelerator's name carries ("hip:2" -> 2, "mps" -> 0); None for "cpu" or a compound placement
def to_named_device(tensor, device)
    # "cpu" -> to_host(), an accelerator -> to_device(ordinal), any other name -> the tensor itself
def synchronize_named(device=None) -> None
    # wait for the named device (the current one when none is named); the current device restored, even on a raise
```

### `nbxtensor.backend.device_files`: the library's device files (API.md section 11)

```python
DEVICES: Path                                         # nbxtensor/backend/devices: <vendor>/<name>.yml
def names() -> Iterator[Tuple[str, str, Path]]        # every device described, by the library or the application
def read(vendor: str, name: str) -> dict              # the library's half of one device ({} when none)
def merge(library: dict, application: dict, where="") -> dict   # one description; a key in both refused
def merged(file, facts=None, measured=None, policies=None, *, backend=None, required=(), where: Optional[str]=None) -> dict
    # ONE resolution of a device's keys: stated > read (device_facts.read) > measured once > launch fact >
    # documented > policy (the application's, else backend_constants.POLICIES); file = (vendor, name) or a merged description ({} for a card no file covers); pure
    # (no driver call); a required key nothing answers: DeviceKeyUnresolved. Library and Triton branch only.
class DeviceKeyUnresolved(LookupError)               # .key, .where, .why (the driver's words where it refused)
def describe(vendor: str, name: str) -> dict          # the device whole, refused by name when nothing describes it
def param(vendor, name, section, key, default)        # one key of it (the per-op reader: merged once per process)
def in_force() -> dict                                # the device the launch target names ({} when none matches)
def for_arch(arch: str) -> dict                       # the device an arch string names, read without a target
def for_pci_id(vendor: str, device_id: int)           # (name, description) of the file listing this PCI id, or None
def forget() -> None                                  # the next reader resolves the device in force again
UNBOUND: Path
    # the one generic entry read when no device file is in force: outside the <vendor>/<name>.yml tree, never a device
def unbound() -> Dict[str, Any]
    # The library's generic entry (a copy): the sourced, uncertified values a launch reads when no device file is in
    # force
```

### `nbxtensor.backend.launcher.arch`

```python
def arch() -> int                                     # the target's arch as an int (70 for sm_70): target().arch
def arch_name(compile_target=None) -> str             # what device files key on: the capability or arch string, Intel's dict["arch"]
def bind_target(compile_target) -> None               # the target stated without a driver (a derivation that launches nothing)
def prewarm_compiler() -> None                          # Triton's cache key (triton_key, ~1.3 s) computed in a daemon thread while the caller loads
def multiprocessor_count() -> Optional[int]
    # The executing device's multiprocessor count (SMs on CUDA, compute units on HIP, GPU cores on Metal), or None
def grid_refusal(name: str, grid, block, count_bits: Optional[int], item_bits: Optional[int]) -> Optional[str]
    # None when `grid` groups of `block` threads fit the dispatch's counters on every axis; else the refusal naming
    # the kernel, the axis and the numbers
def refuse_a_wide_grid(kernel, grid, block, drv: 'Driver') -> None
    # Raise `LaunchTooWide` when `grid_refusal` refuses the launch on the driver in force (the seam's one check)
def option_default(kernel, name: str) -> int
    # The warps or stages the backend compiles when the launch names none (its own option defaults)
def drop_op_plans() -> None
    # Drop every native op plan with what goes with them: the buffers they keep alive and the memo of calls that gave
    # no plan
def compile_only(kernel, args, kwargs) -> None
    # Compile `kernel` for this launch as `prepare` would, and stop there: Triton's on-disk cache is filled, nothing
    # is loaded, no device context is opened
def record_op_plan(op_id: int, dev_idx: int, dt_id: int, shape_extra: tuple, in_tensors: list, fn)
    # Run `fn()` once; if it issues a single native-capable kernel launch, register it in _NATIVE OP_CACHE
SCREEN_WINDOWS: dict   # What each windowed screen verified, so a proof can name it
BENCH_FLUSH_CACHE_MULTIPLE: int = 2
    # The bench flush is this many times the device's last-level cache (`memory.last_level_cache_bytes`, a fact of the
    # device file)
class BenchFlushUndeclared(RuntimeError)
    # The bench flush cannot be sized: the device file in force states no `memory.last_level_cache_bytes`, or the
    # device's driver reports a cache larger than the file states
def bench_flush_bytes() -> int
    # The bench flush's size in bytes: `BENCH_FLUSH_CACHE_MULTIPLE` times the last-level cache the device file in
    # force states (with no device file in force, the library's generic entry `device_files.unbound`)
def bench_flush_to_allocate() -> int
    # What the next `do_bench` on the current device allocates for its flush: 0 once the device holds its scratch at
    # the size in force, else `bench_flush_bytes()`
def timer() -> str   # How a time is taken, as a certificate states it
def driver_identity() -> str
    # The backend and its driver's version (`Driver.version`), as one text: what a fact proven on this device was
    # proven under
```

### `nbxtensor.backend.level_zero`: Intel GPUs: the runtime over Level Zero (torch- and SYCL-free)

```python
class LevelZeroRuntime            # the C ABI of a CUDA-style runtime (malloc, memcpy, streams, events) served over Level Zero
def level_zero_device_available() -> bool   # the loader opens and reports a GPU: the backend probe
class IntelDeviceError(RuntimeError)   # a Level Zero call the device or its driver refused: .call, .result (the ze_result_t by name), .log (a module's build log), .device (the runtime's index of the device, or None)
def load_library()                # the Level Zero loader (libze_loader), or None
def device_extensions(device_id: int, lib=None) -> list   # the GPU's OpenCL extensions (what Intel's compiler is told)
def device_file_for(device_id: int)          # (name, description) of the Intel device file listing this PCI id, or refused
def gpu_facts(lib=None) -> Optional[list]    # per GPU, in the runtime's order: pci_device_id, name, integrated
                                             # (ZE_DEVICE_PROPERTY_FLAG_INTEGRATED), memory_bytes (its heaps),
                                             # max_allocation_bytes (maxMemAllocSize); None when no loader is installed
def result_name(rc: int) -> str   # a ze_result_t's name
def runtime() -> LevelZeroRuntime # the process-wide runtime
# the launch driver's operations (LevelZeroRuntime methods; the only place a ze struct of a module's life is built):
#   build_module(spirv, flags) -> ModuleBuilt     create_kernel(module, name) -> KernelBuilt
#   kernel_properties(kernel) -> KernelFacts      destroy_kernel(kernel) / destroy_module(module) -> ze result
#   set_argument(kernel, index, size, cell | None) / set_group_size(kernel, x, y, z) / append_launch(stream, kernel,
#   x, y, z) -> ze result                         current_device -> the index this thread selected
class ModuleBuilt(NamedTuple)     # result (0: built), module, log - a failed build is answered, never raised
class KernelBuilt(NamedTuple)     # result, kernel
class KernelFacts(NamedTuple)     # result, declared_args, spill_bytes
RESULT_NAMES: dict   # ze_result_t names (ze_api.h), for a refusal that says what Level Zero said
XPU_BACKEND: dict
    # the runtime table of the `xpu` backend: the contract's names, served by `LevelZeroRuntime`'s methods of the same
    # names (the allocator calls `getattr(runtime, table[key])`, as on Metal)
EXTENSION_FACTS: dict
    # target facts Intel's compiler reads (intel/backend/compiler.py `parse_target`) -> the OpenCL extension that
    # states each, as Intel's own query does (intel/backend/extension_utils.py `query_device_extensions`; cl_khr_fp64
    # for fp64)
```

### `nbxtensor.backend.level_zero_driver`: Intel GPUs: the launch driver

```python
class LevelZeroDriver(ModuleDriver)   # SPIR-V modules from Intel's Triton, Intel's argument ABI, an in-order immediate list as
                                    # stream; its one decision: the 256-register rebuild above 1000 spilled bytes
```

### `nbxtensor.terminal`: the terminal rule of a command line built on the library (`python -m nbxtensor`, `neurobrix`)

```python
ENV: str = "NBX_LOG"         # the environment variable the level is read from
LEVELS: Dict[str, int]       # "debug", "info", "warning", "error" -> the logging levels
class LogLevelRefused(ValueError)            # NBX_LOG names no level
def env_level(environ=None) -> Optional[int] # the level NBX_LOG asks for, None when unset
def verbosity(argv) -> int                   # how many -v (-v, -vv, --verbose) a command line holds
def resolve(verbose=0, environ=None, quiet_default=False) -> (int, bool)   # (level, tracebacks): -v DEBUG, -vv + tracebacks, else NBX_LOG, else INFO (WARNING under --json)
def configure(level, tracebacks=False, roots=("nbxtensor",), stream=None)  # the one stderr handler, `roots` at `level`
def set_level(level, roots, tracebacks=None) -> None
def tracebacks() -> bool                     # an error's traceback is printed
```

The library installs no handler at import; its modules log on their own loggers (`nbxtensor.*`).

### `nbxtensor.backend.install_help`: what to install when a GPU is present and unusable

```python
def pci_gpus(root=...) -> list    # [(vendor, vendor id, device id)] of the NVIDIA, AMD and Intel display devices on the PCI bus
def pci_display_devices(root=...) -> list   # [(vendor id, device id, PCI address)] of every display controller (class 0x03), any vendor
def diagnose(root=..., visible=None) -> list    # per vendor found: what is missing (runtime library, Triton backend) and the steps
def report(root=..., visible=None) -> str       # the diagnosis as text (python -m nbxtensor doctor prints it)
def no_runtime_message(root=...) -> str   # the refusal when no runtime answers, with the steps for a GPU on the bus
def hidden_gpus(root=...) -> Optional[tuple]   # (variable, value, GPUs on the bus) when the runtime's visibility variable (the backend table's visible_env) hides devices the bus holds
def compiler_missing(exc) -> Optional[str]   # the one line for a failure whose chain passes through Triton's _find_compiler (no C/C++ compiler), else None
def main() -> int                 # python -m nbxtensor.backend.install_help
# diagnose/report list only the devices this process's runtime sees (by PCI bus id); the host's others are counted
def visible_env_read(table: dict, env) -> tuple
    # (the backend's visibility variables outermost first, the innermost one its runtime READS in `env` or None): the
    # one a child is narrowed on
def one_device_env(device: int, environ=None) -> dict
    # The environment of a child process that sees ONE device: this process's `device` (an index in what THIS process
    # sees), through the variable the backend's runtime reads to hide devices (its table's `visible_env`, listed
    # outermost first: ROCm's ROCR_ filters what HIP_/CUDA_ then index)
```

### `nbxtensor.backend.install_metal`: Triton for the Apple GPU (`python -m nbxtensor install-metal`)

```python
RELEASES                          # the only place the wheels come from: github.com/NeuroBrix/triton-ext's releases
METAL_WHEELS                      # {CPython tag: ((release asset URL, sha256), ...)}, Triton first, then nbx-triton-apple
class InstallMetalRefused         # not an Apple-silicon Mac, or a Python the table does not cover
def wheels(version: str) -> list  # [(url, sha256)] this machine installs, or InstallMetalRefused
def pip_command(requirements: str) -> list   # pip --no-deps --require-hashes --no-index -r <requirements>
def requirements_text(entries) -> str        # one "<url> --hash=sha256:<sha>" line per wheel
def main(version: str, dry_run: bool = False) -> int   # install (or print, --dry-run) the wheels; 1 on a refusal
```

### `nbxtensor.backend.runtime`: the backend in force

```python
def gpu_backend() -> str          # "cuda", "hip", "xpu" or "metal": the vendor runtime this process can load (or NBX_GPU_BACKEND)
def gpu_runtime()                 # that backend's runtime: Metal's runtime object, or the vendor library through its C ABI
def backend_table() -> dict       # the backend's entry-point name table (CUDA and HIP share one C ABI; Metal has its own)
def set_device(t) -> None    # bind the driver's current device to the tensor's before a launch
def device_memory()               # the memory primitives of the backend in force (memory.device_memory.DeviceMemory)
```

### `nbxtensor.backend.backend_constants`: the backend table

```python
FACT_SOURCES: dict
    # the driver call behind each fact a backend reads, by backend (the source written beside the value)
DOCUMENTED: dict
    # facts a backend has no driver call for, stated once for the backend with the vendor page they come from (ranked
    # below a read fact)
DESCRIPTION_KEYS: dict
    # the device-description key each fact answers (`device_files.merged`); the facts not listed are the device's own
    # (its memory budget, its compute units, ...) and are read, never written into a description
LAUNCH_KEYS: dict   # the description key each launch fact answers (`device_files.merged`)
LAUNCH: dict   # how the library launches on each backend, a fact of the library and not of a chip
HOST_READS_DEVICE_ADDRESS: dict
    # whether the host reads a device tensor at its device address, with no copy (`Tensor.host_view`): a fact of how
    # the library allocates on each backend, read by `device_facts.launch_facts`
POLICIES: dict
    # the library's own policies: {description key: policy} (`device_files._policy_value` forms, each with its
    # `source`), the last level of `device_files.merged`, below every stated, read, measured, launch and documented
    # answer
```

### `nbxtensor.backend.compile_bound`: a sweep candidate is compiled under a bound

```python
class CompileUnbounded(RuntimeError)
    # A candidate whose compile did not end within the profile's bound: excluded, with its text
class CompileRefused(RuntimeError)
    # A candidate Triton's compiler refused in the worker (its own error, e.g. out of resources): the candidate cannot
    # run, as an in-process compile that raises
class CompileTargetUnknown(TypeError)
    # What a sweep handed to be compiled holds no Triton kernel, even past its `triton.heuristics` wrappers, and does
    # not declare `compiles_nothing` (a host stand-in's own word): a fault of this library, refused by the object's
    # type, never a candidate left to compile in-process with no bound
class CompileWorkerDied(RuntimeError)
    # The worker died on the compile for a reason that is not the candidate's (a fault of this library): raised with
    # the worker's text, never read as an exclusion
IN_WORKER: bool = False
    # True in a process that is itself a worker (a compile child, a proof child): its launches never ask another
class CompileBoundUndeclared(RuntimeError)
    # The device file in force states no `autotune.compile_bound_s`: a missing value is added at its source, never
    # read as "no bound"
def peak_rss_bytes() -> int
    # The process's peak resident memory in bytes: `getrusage` on Unix (bytes on macOS, KiB on Linux, getrusage(2)),
    # the working-set peak of `GetProcessMemoryInfo` on Windows, which has no `resource` module
def bound_s() -> Optional[float]   # The device file's compile bound in seconds
def jit_of_or_none(obj)   # `jit_of(obj)`, or None when `obj` holds no @triton.jit function
def candidate_text(kernel, kwargs: Dict[str, Any]) -> str
    # The candidate a line names: the kernel's constexpr settings and the launch options, as `name=value` (the
    # pointers, sizes and strides left out: they are the launch's, not the candidate's)
def through_heuristics(kernel, args: tuple, kwargs: Dict[str, Any]) -> Tuple[Any, Dict[str, Any]]
    # The function a launch of `kernel` compiles and the keywords it compiles with: each `triton.heuristics` wrapper
    # on the way adds its constexprs exactly as its own `run` does (from the positional arguments by name and the
    # keywords), then hands on to what it wraps
def precompile(kernel, args: tuple, kwargs: Dict[str, Any]) -> None
    # Compile `kernel` for this launch in the run's worker, under the profile's bound; raise CompileUnbounded when it
    # does not end in time
def spec_of(kernel, args: tuple, kwargs: Dict[str, Any]) -> Tuple[bytes, tuple]
    # The compile spec a worker rebuilds the launch from (pickled) and the key its outcome is settled under: an
    # outcome holds for the on-disk cache the compile filled, nothing wider
def settled(key: tuple) -> Any
    # What this process settled for the spec key (`spec_of`): True, the candidate's exclusion, or None (not asked)
def ask_and_settle(where, kernel, kwargs: Dict[str, Any], spec: bytes, key: tuple, bound: float, worker) -> None
    # The spec written in `where`, `worker` asked under `bound`, the outcome settled under `key`; raises the
    # candidate's exclusion (settled) or the worker's death (never settled: a fault of this library)
def compile_worker()
    # The run's compile child every bounded compile asks (`compile_pool.child`): no device, the profile's target
def jit_of(obj)
    # The `@triton.jit` function a module-level name holds: itself, or the one an autotuner or heuristics wrapper
    # holds as `.fn`, followed to the end (`moe_route_kernel` is an `Autotuner` around it)
PEAK: str = 'peak.txt'
    # what a compile child (`compile_pool`) writes after its compile: its own peak resident bytes, for the pool's
    # width
COMPILE_CHILD: str = 'NBX_COMPILE_CHILD'
    # the environment flag of a compile child: it sees no device, binds the target it is handed, and asserts it opened
    # none
class CompileChildOpenedADevice(RuntimeError)
    # A compile child (no visible device) resolved a device driver: its compile asked the card, which it must never
def compile_in_worker(where: str, target=None) -> None
    # The worker's side: rebuild the arguments (pointers at an address of the same alignment) and compile; a refusal
    # by Triton's compiler (an exception of a `triton` module) is written for the parent, anything else kills the
    # worker with its traceback
```

### `nbxtensor.backend.compile_pool`: a screen's candidates compiled side by side

```python
class CompilePoolUndeclared(RuntimeError)
    # A host fact the pool's width needs (free host memory) could not be read: refused by name, never guessed
COMPILE_IDLE_SECONDS: float = 30.0
    # A compile child's idle bound (s): it holds no device context, so the 2 s bound of the proof worker
    # (`ew_proof_child.IDLE_SECONDS`, which gives a context back to the card) does not apply; it costs only its host
    # memory (one compile's peak, said in the width line)
def cores() -> int   # The cores this process may run on (its affinity where the OS has one), read now
def free_host_bytes() -> int
    # The host's available memory now (`host_memory.memory_state`); refused by name when unreadable
def width(jobs: int, peak: Optional[int]=None, n_cores: Optional[int]=None, free: Optional[int]=None) -> int
    # N for `jobs` candidates: 1 while one child's peak is unknown; else min(cores, free // peak, jobs), at least 1
def compile_target() -> Tuple[str, Any, int]
    # The compile target handed to a child (it sees no device): the profile's, as (backend, arch, warp size)
def child()
    # The run's first compile child (made at the first ask, kept to its idle bound): what one bounded compile asks
def settle(kernel, args: tuple, kwargs_list: Sequence[Dict[str, Any]], child: Callable[[], Any]=_CompileChild) -> int
    # Every candidate (`kwargs_list`, one per candidate) of `kernel` at these arguments compiled and settled, N at a
    # time; answers N (1 = nothing done here: the serial path asks each candidate itself)
```

### `nbxtensor.backend.completion_bound`: a sweep candidate's first launch ends within a bound, or is refused by name

```python
class CompletionBoundUndeclared(RuntimeError)
    # The device file in force states no `autotune.completion_bound_s`: added at its source, never read as "no bound"
class CandidateDidNotComplete(RuntimeError)
    # A sweep candidate whose first launch did not complete within the device file's bound: refused, with its name
class CandidateWaitedForTheDevice(CandidateDidNotComplete)
    # A candidate that waits for the device while it is launched: its time cannot be told from the host's
class DeviceDidNotDrain(RuntimeError)
    # The work a refused candidate left on the device did not end within the bound either: the device is held, the run
    # ends with this name instead of waiting for ever
def bound_s() -> Optional[float]
    # The completion bound in seconds of the device in force; `None` when its file states `null`
def timed_interval() -> Tuple[float, int]
    # (what one timed interval lasts at least, in ms; the most launches it holds) on the device in force
def wait(sync: Callable[[], None], bound: Optional[float], what: str) -> None
    # `sync` completed within `bound` seconds, or `CandidateDidNotComplete` (its waiter kept for `drain`)
def drain(refused: CandidateDidNotComplete, candidate: str) -> None
    # The refused candidate's work ended within one more bound, or `DeviceDidNotDrain` naming `candidate`
def forget_pending() -> None   # Drop the waits kept for `drain` (tests)
```

### `nbxtensor.backend.cuda_profile`: per-kernel GPU time on CUDA, each launch between two timing events

```python
NAMES: Dict[int, str]
    # kernel function handle -> its name, told by the driver when it loads the function (`launcher.CudaDriver.load`)
POOL_PAIRS: int = 4096
    # launches a device's pool times before the session waits for the device and reads them (two events each)
COPY_ROWS: dict
    # a copy's row, by its kind (the allocator's: 1 host to device, 2 device to host, 3 device to device)
SET_ROW: str = 'set'   # the row of a fill, a memory set between two timing events
NOTE: str   # what a table of such a session is: said in the table itself
MEASURES: str
    # what an interval of such a session is, and by how much at most it overstates its kernel: said in the table
    # itself
class RuntimeEvents
    # The runtime's event calls, bound once with their signatures (a launch pays two records) and checked: a call the
    # runtime refuses is an error that names it
class Session   # One profiling session
def open_session() -> KernelTimes   # Open the process's one session on the CUDA runtime in force
def close_session() -> KernelTimes
    # Every launch of the session read into its table; the flag cleared whatever happens
```

### `nbxtensor.backend.device_facts`: what the library reads of a device itself, with no application around it

```python
def read(device_index: 'int | None'=0) -> dict
    # The facts of device `device_index` (None: the current device) of the backend in force, read from its driver now
    # (no cache: an application reads them once, at the card's first launch, and keeps them)
def facts_from(backend: str, answers) -> dict
    # The facts of one device of `backend` from its raw driver answers (`answers`: the backend's wrappers, or a
    # recording of them): {"facts", "documented", "refused"} (the module's docstring), each fact judged on its own
def launch_facts(backend: 'str | None'=None) -> dict
    # How the library launches on `backend` (None: the backend in force): {"async_release": {"value", "source"},
    # "host_reads_device_address": {"value", "source"}}
def driver_cache_bytes(device_index: int) -> 'int | None'
    # The largest cache device `device_index`'s driver reports, in bytes, asked now; None where the backend's driver
    # reports none (Metal: no query) or answers 0
class DeviceFactUnreadable(RuntimeError)
    # A fact the backend offers and could not answer: `fact`, `backend`, and `why` (the driver's own words)
def host_shares_memory_with_device() -> bool
    # Does the current device draw from the host's memory pool? (`unified_memory`, through the one reader)
def kernels_carry_fp64(profile=None) -> bool
    # Do the backend's kernels compute float64? (`profile`: an application's hardware profile; for XPU, resolves
    # dynamically from `profile`, `device_files.in_force()`, or Level Zero `cl_khr_fp64` capability.)
def certified_dir() -> Path   # The library's own store of certified kernel settings, in the user's cache
def memory_gb(memory_mb) -> 'int | None'
    # Memory in MB, rounded to GB (`round(mb / 1024)`); None when unknown or not positive
def declare_device_memory(device_idx: int, nbytes) -> None
    # An application states device `device_idx`'s memory in bytes (None forgets it): a census shadow, which sees no
    # card, or a plan made for a profile whose card is not the one in this process
def device_memory_gb(device_idx: int) -> 'int | None'
    # Device `device_idx`'s memory in GB: the declared one, else the driver's total (read once); None when neither
    # answers (no card visible and none declared)
def declared_device_memory() -> dict   # The declared devices' memory, by index (a copy)
```

### `nbxtensor.backend.host_measure`: the host's speeds, measured beside the device's

```python
def host_matmul_gflops(n: int=4096) -> float   # GFLOP/s of an n x n float32 GEMM on the host
def host_memory_gbps(nbytes: int=1 << 30) -> float
    # GB/s of a host-memory copy of `nbytes` bytes ((read + write) bytes / time)
```

### `nbxtensor.backend.hsa`: the agent questions the HIP runtime has no call for (`libhsa-runtime64`, ROCm on Linux)

```python
class HsaAgents   # The HSA runtime's GPU agents; `lib`: the runtime library (a recording in a test), loaded when None
class HsaUnavailable(RuntimeError)   # The HSA runtime could not answer: the reason alone
```

### `nbxtensor.backend.install_metal`: `python -m nbxtensor install-metal`, the Metal backend's install

```python
RELEASE_READ_TIMEOUT_S: int = 20
    # seconds one publication check of a wheel URL may take before it is refused by name: a network bound, not a
    # hardware fact; long enough for a slow link to answer a HEAD request, short enough that setup never hangs on it
PUBLISHED_STATUSES: frozenset
    # what the releases' download URL answers a HEAD request, redirects NOT followed (the same URL pip fetches; no
    # API, so no API rate limit): an uploaded asset redirects to its storage, an asset not uploaded yet is not found
NOT_PUBLISHED_STATUS: int = 404
    # what the releases' download URL answers for an asset not uploaded yet: the one answer that means absent
MACOS_SYSTEM_CA: str = '/etc/ssl/cert.pem'
    # the certificate authorities macOS itself ships: the python.org installer's Python trusts no authority until its
    # "Install Certificates" step is run (pip carries its own), so the read trusts the system's bundle too on macOS
class MetalReleaseUnreadable(InstallMetalRefused)
    # A wheel's publication could not be read: which Pythons have published wheels cannot be said on this machine
def published_tags() -> Tuple[str, ...]
    # The CPython tags of `METAL_WHEELS` whose every asset is published, ascending by version: the Pythons the Metal
    # branch covers
```

### `nbxtensor.backend.libnames`: the vendor libraries opened through ctypes, named as each system names them

```python
WINDOWS: bool   # this process runs on Windows: the libraries are looked for under their DLL names
CUDA_RUNTIME: list
    # the CUDA runtime, after the one the environment's wheel carries (`runtime._environment_runtime_libs`)
CUDA_RUNTIME_IN_WHEEL: tuple
    # the CUDA runtime file inside the nvidia-cuda-runtime wheel, and the wheel's directory that holds it
CUDA_DRIVER: list   # the CUDA driver API
NVML: list   # NVIDIA's management library
HIP_RUNTIME: list   # the HIP runtime
LEVEL_ZERO: list   # the Level Zero loader
OPENCL: list   # the OpenCL ICD loader
```

### `nbxtensor.backend.stream_hold`: a stream held while the host submits to it, so an interval is the device's time

```python
class Hold   # One hold of one stream: `expired` is True when the bound opened it
def host_waits() -> None
    # The host is about to wait for the device: every hold still closed opens, and says it did not last
def held(stream: int, bound: Optional[float])
    # `stream` held until the context ends, or for `bound` seconds; yields the `Hold`
```

### `nbxtensor.kernel_names`: the stable name each kernel's records are filed under

```python
def declared() -> Dict[str, str]
    # {stable name: the module path of the function that declares it}, for every kernel of the library
def traits(name: str) -> KernelTraits
    # The traits the kernel declared under `name` declares (`KernelTraits`); a name no kernel declares is refused
    # (`KernelNameMissing`)
class KernelTraits   # What a kernel's declaration says about its launch key, for whoever certifies its settings
def renames() -> Dict[str, str]
    # {a name data recorded a kernel under: its stable name}: for every declared kernel, its function's name and
    # module path, and the attribute and path of every tuner that holds it
def rename_records(directory: Union[str, os.PathLike], apply: bool=False) -> Dict[str, List]
    # Plan, and with `apply` make, the move of every record under `directory` to the stable names (`renames`), at the
    # positions each record format declares as a kernel name and nowhere else:
class RenameRefused(RuntimeError)
    # A rename the rewrite cannot make: two recorded names onto one stable name, or onto a file that exists
```

### `nbxtensor.memory.chunk_rule`: the expandable range's chunk by a rule per memory class

```python
class ThisRunOnly(int)
    # A chunk for this run only (0: the driver segments): the rule could not answer on the card as it stands, so the
    # value is neither the class's rule nor a measurement, and no caller keeps it
class RoomTooSmall(RuntimeError)
    # The class's reference run does not fit the room this card leaves now: the rule cannot bound a chunk
def bound_bytes(trace: str, room_bytes: int) -> int
    # The largest chunk the allocator can strand without refusing the carried run `trace` on a card that leaves
    # `room_bytes` to the allocator: (room - the run's live peak) / (2 (B + 1) + 1), B = the large-class blocks live
    # at that peak
def rule_chunk_bytes(card_bytes: int, granularity: int, room_bytes: int, architecture: str) -> Optional[int]
    # The chunk the rule gives a card of `card_bytes` and `architecture` whose VMM maps `granularity`-byte units and
    # which leaves `room_bytes` to the allocator; None when its memory class has no entry, the entry's grid was
    # measured on another architecture (review 1232-4: the grid is the V100's; a 16 GB card of another make is not
    # proven by it), or no measured chunk passes the rule - the class is then measured once and kept
def vmm_chunk_bytes(device: int, card_bytes: int) -> Optional[int]
    # The rule's chunk for `device` of `card_bytes`, or None: no VMM, or no rule entry for its memory class and
    # architecture - the caller measures once (`trace_replay.chunk_by_replay`) and keeps the result
```

### `nbxtensor.memory.device_context`: give back to the driver everything this process holds on one device

```python
RELEASED: str = 'released'   # the device's context was given back to the driver by this call
NOTHING_HELD: str = 'nothing_held'   # this process holds no context on the device: nothing to give back
REFUSED: str = 'refused'             # the device's context was not given back, and the reason is stated
class ContextRelease   # What one `release_device_context` did
def release_device_context(device: int) -> ContextRelease
    # Give back to the driver everything this process holds on `device` (module docstring): a named `ContextRelease`,
    # never an exception on a backend's or a driver's answer
```

### `nbxtensor.memory.gathered_pin`: A held piece gathered into one host block and page-locked by one call

```python
def gather_and_pin(held: MutableMapping) -> HostPin
    # Gather the held piece `held` ({key: (bytes, shape, dtype)}) into one page-aligned host block laid out as an
    # arena, point each entry at its slice (the same bytes), and page-lock the block: `pin_host_buffer`'s named answer
```

### `nbxtensor.memory.guarded`: device buffers whose end faults or reports an access past it

```python
MADE_OF: tuple   # the modules a guarded buffer is made of: a canary's verdict is a fact of exactly these files
UNIT: int = 16
    # Triton's divisibility unit: a pointer is 'D' when its address is divisible by it, an integer when its value is
def place(end: int, nbytes: int, elem: int, aligned: bool) -> int
    # The start of a buffer of `nbytes` bytes (elements of `elem` bytes) whose end is as close to `end` as its
    # alignment allows: `end - nbytes`, moved down to a multiple of UNIT when `aligned`, or down by one element when
    # it must NOT be a multiple of UNIT and is; never more than UNIT - 1 bytes of slack
def guard_kind() -> Optional[str]
    # What guards a buffer's end on this process's device: 'vmm' (CUDA with the VMM attribute), 'metal-validation'
    # (Metal: dedicated buffers checked by shader validation), or None - no guard can be made here
def guarded(nbytes: int, elem: int, aligned: bool)
    # A guarded buffer of `nbytes` bytes on this process's device: an object with `.address` (its first byte),
    # `.nbytes` and `.free()`
```

### `nbxtensor.memory.host_tensors`: the host tensors of a weight table

```python
def host_tensor_bytes(table: MutableMapping, skip: Collection=()) -> int
    # The bytes of `table`'s host tensors, keys in `skip` left out (a quantized weight counts its packed bytes)
def pin_host_tensors(table: MutableMapping, skip: Collection=()) -> int
    # Page-lock `table`'s host tensors in place (each replaced by its pinned twin), keys in `skip` left out; returns
    # how many were replaced
```

### `nbxtensor.memory.pinned_pool`: page-locked host buffers kept and reused

```python
DEFAULT_MIN_BUCKET_BYTES: int = 4096
    # Minimum bucket granularity (one 4 KiB OS page, matching page-lock granularity)
def host_pinned_pool() -> HostPinnedPool   # Return the process-wide default ``HostPinnedPool``
def set_host_pinned_pool(allocator: Optional[HostPinnedPool]) -> Optional[HostPinnedPool]
    # Install a custom process-wide ``HostPinnedPool`` (or ``None`` to reset)
def release_host_pinned() -> int   # Release all cached buffers held by the default ``HostPinnedPool``
def host_pinned_pool_stats() -> Dict[str, Optional[int]]   # Return ``stats()`` for the default ``HostPinnedPool``
```

### `nbxtensor.memory.tied`: a weight that is another table's tensor

```python
KEY: str = '_tied'   # the record's place in a table's "_arenas"
def record_of(weights)   # The ties of a loaded table, or of a released one waiting for its reload; None without any
def tied_params(weights) -> frozenset
    # The entries of `weights` that are another table's tensor, aliased now or due at the next bind or reload
def bind_tied(weights: dict, param: str, source_weights: dict, source_key: str, *, shape=None, dtype=None)
    # Make `weights[param]` the tensor `source_weights[source_key]` (another table's loaded weight, or this table's
    # own): the same tensor, no copy, no allocation; the source's arenas kept alive while the alias is loaded
def weight_bytes(*tables) -> int
    # The bytes the tables hold, each allocation counted once across them: their own weights (the bookkeeping
    # "_arenas" is not a weight); a tied entry 0 while its source is loaded (the bytes are the source's), and once the
    # source is released the arenas its alias keeps alive, counted once where they are
def before_release(weights: dict)
    # `release_weights`'s first step on a library table: its record taken out of its bookkeeping (so the arenas the
    # release reads are the table's own), nothing dropped yet
def after_release(weights: dict, rec) -> None
    # `release_weights`'s last step, once the devices are synchronised and the table cleared: as a consumer, its
    # aliases dropped (the source arenas they kept go if they were the last); as a source, its name withdrawn from
    # every tie (a loaded consumer keeps its alias and arenas); the record kept for the table's reload
def rejoin(held: dict, joined: dict) -> dict
    # `join_weights`'s last step: `joined` (what `held` is updated with, or replaced by on a reload) with `held`'s
    # record in its bookkeeping
```

### `nbxtensor.ops.launch_observer`: an optional observer of kernel launches, and a dry-run mode behind it

```python
def set_launch_observer(observer: Optional[Any]) -> None
    # Install `observer` (an object with `active()`, `record(tuned, key)` and `shadow_run(*args, **kwargs)`), or
    # remove it (None)
def launch_observer()   # The observer in force (the no-observer when none is installed)
```

### `nbxtensor.ops.oracles.delta_rule_rows`: the chunked gated delta rule's references, by row windows

```python
Reader: Callable[[Any, tuple], np.ndarray]
    # what an oracle reads an argument through: `read(argument, index)` -> its values on the host
def prepare_rows(named: Dict[str, Any], rows, read: Reader) -> np.ndarray
    # The float64 rows `rows` of the prepare stage's output, from the kernel's `named` arguments read through `read`
def output_rows(named: Dict[str, Any], rows, read: Reader) -> np.ndarray
    # The float64 rows `rows` of the output stage, from the kernel's `named` arguments read through `read`
def state_rows(named: Dict[str, Any], rows, read: Reader) -> np.ndarray
    # The float64 rows `rows` of the state stage's final state, from the kernel's `named` arguments read through
    # `read`
ROWS: dict   # kernel identity -> its row oracle (named, rows, read) -> [rows, last]
def row_bytes(kernel: str, named: Dict[str, Any]) -> int
    # What one main-output row costs its reference on the host, in float64 bytes: a token row (prepare, output) its
    # operands' and its output's elements plus its share of a chunk's state (output) - a window aligned to a chunk may
    # add a chunk; a state row the whole length of its head's operands over the dk rows of that head
```

### `nbxtensor.ops.tiling_policy`: the table of split sizes the tiling rules read

```python
def tiling_table() -> Dict[str, Any]
    # The policy in force: the table a caller set, else the library's file (a copy: the caller may not edit it)
def set_tiling(table: Optional[Dict[str, Any]]) -> None
    # Set the split sizes the tiling rules read (a whole table, as `tiling.yml` writes it); `None` restores the
    # library's own
```

### `nbxtensor.tensor`: the constructors and joins behind `nbxtensor`'s own

```python
def empty(shape, dtype=None, device=None) -> 'Tensor'
    # A tensor of `shape` on a device, its values not written (float32 and the current device by default)
def zeros(shape, dtype=None, device=None) -> 'Tensor'   # A tensor of `shape` filled with 0
def ones(shape, dtype=None, device=None) -> 'Tensor'   # A tensor of `shape` filled with 1
def empty_like(other: 'Tensor', dtype=None, device=None) -> 'Tensor'
    # `empty` with the shape, dtype and device of `other`, each replaced when given
def zeros_like(other: 'Tensor', dtype=None, device=None) -> 'Tensor'
    # `zeros` with the shape, dtype and device of `other`, each replaced when given
def ones_like(other: 'Tensor', dtype=None, device=None) -> 'Tensor'
    # `ones` with the shape, dtype and device of `other`, each replaced when given
def cat(tensors: list, dim: int=0) -> 'Tensor'
    # The tensors joined along `dim`; dtypes of two kinds meet in the higher one, of one kind in the first's
def stack(tensors: list, dim: int=0) -> 'Tensor'   # The tensors, all of one shape, joined along a new axis `dim`
```
