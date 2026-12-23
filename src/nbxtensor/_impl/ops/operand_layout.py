"""How the library's operations read an operand that does not lie row-major, and how their result lies.

A view (a transpose, a cut, an expand) holds no memory of its own, and some kernels read it where it lies while others
bring it to one row-major run first: a copy as large as the view, alive until the operation returns. A planner that does
not know which counts too little. The two functions say it from the layouts alone, no device and no tensor, and
`tests/test_an_operation_says_which_operands_it_copies.py` holds them to what the allocator hands out."""
from __future__ import annotations

from typing import FrozenSet, Optional, Sequence, Tuple

from nbxtensor._impl.ops.operand import Spec
from nbxtensor.shape import is_contiguous, is_one_run

__all__ = ["ONE_OPERAND", "copied_operands", "result_strides"]

#: the element-wise functions of one operand (`elementwise_wrappers._flat_unary`): an operand that fills one run of memory
#: in another order of its axes is read there, and the result lies as it does
ONE_OPERAND: FrozenSet[str] = frozenset({
    "abs", "bitwise_not", "ceil", "celu", "clamp", "clamp_min", "cos", "elu", "erf", "exp", "exp2", "floor", "gelu",
    "hardsigmoid", "hardswish", "leaky_relu", "log", "log10", "log2", "log_sigmoid", "mish", "neg", "reciprocal", "relu",
    "round", "rsqrt", "selu", "sigmoid", "silu", "sin", "softplus", "sqrt", "tan", "tanh", "threshold", "trunc",
})
#: read at any strides, the result row-major: a cast, and what makes the row-major tensor itself (its result, no copy beside)
_BY_STRIDES = frozenset({"to", "_to_copy", "clone", "contiguous", "reshape", "add", "mul", "copy",
                         "upsample_nearest2d", "_upsample_nearest_exact2d", "replication_pad1d", "replication_pad2d",
                         "replication_pad3d"})
#: they read the operand's shape, never its elements
_READ_NOTHING = frozenset({"fill", "zeros_like", "ones_like", "empty_like", "full_like", "rand_like", "randn_like", "new_zeros",
                           "new_ones", "new_full", "new_empty"})
#: the kernels walk the axes they run over last: the operand is turned that way first, and copied unless it then lies
#: row-major. A row-major operand run over another axis is copied, and one turned so already is not.
_ALONG_AXES = frozenset({"softmax", "sum", "mean", "amax", "argmax", "argmin", "all", "any", "prod", "std", "var", "cumsum",
                         "linalg_vector_norm"})
#: read at any strides between two tensors; beside a number, the tensor is brought to one run
_BY_STRIDES_IN_PAIRS = frozenset({"sub", "div"})
_PRODUCTS = frozenset({"mm", "addmm", "linear"})
#: the operands before the mask, which is read block by block
_ATTENTIONS = frozenset({"scaled_dot_product_attention", "_scaled_dot_product_efficient_attention",
                         "_scaled_dot_product_flash_attention", "_scaled_dot_product_attention_math",
                         "_scaled_dot_product_cudnn_attention"})


def _bare(op: str) -> str:
    return op.split("::")[-1].split(".")[0]


def copied_operands(op: str, operands: Sequence[Optional[Spec]], transposed: bool = False,
                    over: Optional[Sequence[int]] = None) -> Tuple[int, ...]:
    """The positions of the `operands` that `op` (an ATen name) copies to one row-major run before it reads them. An
    operand that already lies so is not named, but for the one of a function that runs along axes (`over`: a softmax's, a
    sum's, a norm's; None: all of them) other than its last; an operation this table does not know copies each of the
    others. `transposed`: a convolution's own argument. A rank-5 convolution's workspace is `conv3d_cost`'s."""
    from nbxtensor._impl.ops.conv_wrappers import _reads_strided
    name = _bare(op)
    if name in _ALONG_AXES:
        return () if _axes_lie_last(operands[0], over) else (0,)
    apart = [i for i, x in enumerate(operands) if x is not None and not is_contiguous(x.shape, x.strides)]
    if not apart or name in _READ_NOTHING:
        return ()
    if name in ONE_OPERAND:
        return tuple(i for i in apart if not is_one_run(operands[i].shape, operands[i].strides))
    if name in _BY_STRIDES or (name in _BY_STRIDES_IN_PAIRS and sum(x is not None for x in operands) > 1):
        # a tensor of no axis is a number to these kernels, and only the add and the product by a host number read by strides
        beside_a_number = any(x is not None and not x.shape for x in operands)
        return tuple(apart) if beside_a_number else ()
    if name in _ATTENTIONS:
        return tuple(i for i in apart if i < 3)
    if name in _PRODUCTS:
        right = 2 if name == "addmm" else 1
        return tuple(i for i in apart if i != right or _product_copies_its_right_operand(name, operands))
    if name in ("convolution", "conv1d", "conv2d", "conv3d") and not transposed:
        shape, strides = tuple(operands[0].shape), tuple(operands[0].strides)
        if len(shape) == 5:
            return ()
        if len(shape) == 3:                                    # one axis: an image one row high (`conv1d_wrapper`)
            shape, strides = (*shape[:2], 1, shape[2]), (*strides[:2], 0, strides[2])
        return tuple(i for i in apart if i or not _reads_strided(shape, strides))
    return tuple(apart)


def _axes_lie_last(x: Spec, over: Optional[Sequence[int]]) -> bool:
    """Whether `x` lies row-major once the axes `over` are moved last, in their order."""
    last = [int(d) % len(x.shape) for d in over or ()] if x.shape else []
    order = [d for d in range(len(x.shape)) if d not in last] + last
    return is_contiguous([x.shape[d] for d in order], [x.strides[d] for d in order])


def _product_copies_its_right_operand(name: str, operands: Sequence[Optional[Spec]]) -> bool:
    """`linalg_wrappers.mm`: the right operand is walked by its strides, but for a broadcast one, and for the product of
    a few rows (`launch_keys.gemv_takes`), which reads it along the axis it sums. A linear's weight is written turned."""
    right = operands[2 if name == "addmm" else 1]
    rows = operands[1 if name == "addmm" else 0].shape
    summed = -1 if name == "linear" else 0
    few = len(rows) < 2 or max(1, _count(rows[:-1])) <= 4
    return any(int(s) == 0 for s in right.strides) or (few and int(right.strides[summed]) != 1)


def _count(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def result_strides(op: str, x: Spec) -> Optional[Tuple[int, ...]]:
    """The strides of the result of `op` on its first operand `x` when they are the operand's own, None when the result
    lies row-major: an element-wise function of one operand keeps the order `x` fills its run in."""
    if _bare(op) in ONE_OPERAND and not is_contiguous(x.shape, x.strides) and is_one_run(x.shape, x.strides):
        return tuple(x.strides)
    return None
