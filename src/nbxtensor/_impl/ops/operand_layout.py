"""How the library's operations read an operand that does not lie row-major, and how their result lies.

A view (a transpose, a cut, an expand) holds no memory of its own, and some kernels read it where it lies while others
bring it to one row-major run first: a copy as large as the view, alive until the operation returns. A planner that does
not know which counts too little. The two functions say it from the layouts alone, no device and no tensor, and
`tests/test_an_operation_says_which_operands_it_copies.py` holds them to what the allocator hands out."""
from __future__ import annotations

from typing import Any, FrozenSet, Optional, Sequence, Tuple

from nbxtensor._impl.ops.operand import Spec
from nbxtensor.shape import broadcast_strides, is_contiguous, is_one_run, numel, view_strides

__all__ = ["ONE_OPERAND", "copied_operands", "result_strides", "writes_in_its_copy"]

#: the element-wise functions of one operand (`elementwise_wrappers._flat_unary`): an operand that fills one run of memory
#: in another order of its axes is read there, and the result lies as it does
ONE_OPERAND: FrozenSet[str] = frozenset({
    "abs", "bitwise_not", "ceil", "celu", "clamp", "clamp_min", "cos", "elu", "erf", "exp", "exp2", "floor", "gelu",
    "hardsigmoid", "hardswish", "leaky_relu", "log", "log10", "log2", "log_sigmoid", "mish", "neg", "reciprocal", "relu",
    "round", "rsqrt", "selu", "sigmoid", "silu", "sin", "softplus", "sqrt", "tan", "tanh", "threshold", "trunc",
})
#: read at any strides, the result row-major: a cast, and what makes the row-major tensor itself (its result, no copy beside)
_BY_STRIDES = frozenset({"to", "_to_copy", "clone", "contiguous", "reshape", "add", "mul", "copy",
                         "slice_scatter", "select_scatter", "upsample_nearest2d", "_upsample_nearest_exact2d",
                         "replication_pad1d", "replication_pad2d", "replication_pad3d"})
#: read at any strides whatever lies beside: a number or a tensor of no axis is spread by a view, never laid out
_BY_STRIDES_BESIDE_ANYTHING = frozenset({"where", "masked_fill"})
#: they read the operand's shape, never its elements
_READ_NOTHING = frozenset({"fill", "zeros_like", "ones_like", "empty_like", "full_like", "rand_like", "randn_like", "new_zeros",
                           "new_ones", "new_full", "new_empty"})
#: the kernels walk the axes they run over last: the operand is turned that way first, and copied unless it then lies
#: row-major. A row-major operand run over another axis is copied, and one turned so already is not.
_ALONG_AXES = frozenset({"softmax", "sum", "mean", "amax", "argmax", "argmin", "all", "any", "prod", "std", "var", "cumsum",
                         "linalg_vector_norm"})
#: read at any strides between two tensors; beside a number, the tensor is brought to one run
_BY_STRIDES_IN_PAIRS = frozenset({"sub", "div"})
#: a matmul by a matrix is one of them (`linalg_wrappers.matmul_wrapper`); by a batch of matrices it is a `bmm`
_PRODUCTS = frozenset({"mm", "addmm", "linear", "matmul"})
#: their last two operands are batches of matrices, one of them spread over the batch laid once
#: (`linalg_wrappers._product_operand`)
_BATCHED_PRODUCTS = frozenset({"bmm", "baddbmm", "matmul"})
#: the operations whose result is the copy they made of their first operand, when both are of one width
#: (`norm_wrappers.rms_norm`; a view no strides can say): one buffer, not two
_IN_THE_COPY = frozenset({"rms_norm", "view", "_unsafe_view", "flatten"})
#: the operands before the mask, which is read block by block
_ATTENTIONS = frozenset({"scaled_dot_product_attention", "_scaled_dot_product_efficient_attention",
                         "_scaled_dot_product_flash_attention", "_scaled_dot_product_attention_math",
                         "_scaled_dot_product_cudnn_attention"})


#: the views that keep the strides of what they show
_SAME_STRIDES = frozenset({"split", "split_with_sizes", "chunk", "narrow", "alias", "detach"})
#: another shape over the same elements in the same order: a view when strides can say it (`Tensor.view`), else a copy
_RESHAPED = frozenset({"view", "_unsafe_view", "flatten"})
_VIEWS = _SAME_STRIDES | {"t", "transpose", "permute", "slice", "select", "unbind", "expand", "broadcast_to",
                          "as_strided", "squeeze", "unsqueeze"}


def _bare(op: str) -> str:
    return op.split("::")[-1].split(".")[0]


def copied_operands(op: str, operands: Sequence[Optional[Spec]], transposed: bool = False,
                    over: Optional[Sequence[int]] = None, shape: Optional[Sequence[int]] = None) -> Tuple[int, ...]:
    """The positions of the `operands` that `op` (an ATen name) copies to one row-major run before it reads them, each as
    many times as it is copied. An operand that already lies so is not named, but for the one of a function that runs along
    axes (`over`: a softmax's, a sum's, a norm's; None: all of them) other than its last, and the matrix a few rows are
    multiplied by; an operation this table does not know copies each of the others. `transposed`: a convolution's own
    argument. `shape`: the result's, which decides whether an `aten::view` of a strided operand is one or a copy; None
    counts the copy. One matrix spread over a batch that does not lie row-major itself is named as the whole batch, though
    it alone is copied: the operand is what a planner prices. A rank-5 convolution's workspace is `conv3d_cost`'s."""
    from nbxtensor._impl.ops.conv_wrappers import _reads_strided
    name = _bare(op)
    if name in _VIEWS:
        return ()
    if name in _RESHAPED:
        return (0,) if _is_copied_to(operands[0], shape) else ()
    if name in _ALONG_AXES:
        return () if _axes_lie_last(operands[0], over) else (0,)
    if name == "matmul" and len(operands[1].shape) == 1:
        if len(operands[0].shape) == 2:
            return _copied_by_a_matrix_vector_product(*operands)
        if len(operands[0].shape) > 2:                          # the vector is the one column of a matrix
            operands = (operands[0], Spec((*operands[1].shape, 1), (*operands[1].strides, 1), operands[1].dtype))
    apart = [i for i, x in enumerate(operands) if x is not None and not is_contiguous(x.shape, x.strides)]
    if name in _PRODUCTS and len(operands[_right(name)].shape) == 2:
        return (*(i for i in apart if i != _right(name)), *([_right(name)] * _copies_of_the_right_operand(name, operands)))
    if name in _BATCHED_PRODUCTS:
        apart = [i for i in apart if i < len(operands) - 2 or not _is_one_dense_matrix(operands[i])]
    if not apart or name in _READ_NOTHING or name in _BY_STRIDES_BESIDE_ANYTHING:
        return ()
    if name in ONE_OPERAND:
        return tuple(i for i in apart if not is_one_run(operands[i].shape, operands[i].strides))
    if name in _BY_STRIDES or (name in _BY_STRIDES_IN_PAIRS and sum(x is not None for x in operands) > 1):
        # a tensor of no axis is a number to these kernels, and only the add and the product by a host number read by strides
        beside_a_number = any(x is not None and not x.shape for x in operands)
        return tuple(apart) if beside_a_number else ()
    if name in _ATTENTIONS:
        return tuple(i for i in apart if i < 3)
    if name in ("convolution", "conv1d", "conv2d", "conv3d") and not transposed:
        shape, strides = tuple(operands[0].shape), tuple(operands[0].strides)
        if len(shape) == 5:
            return ()
        if len(shape) == 3:                                    # one axis: an image one row high (`conv1d_wrapper`)
            shape, strides = (*shape[:2], 1, shape[2]), (*strides[:2], 0, strides[2])
        return tuple(i for i in apart if i or not _reads_strided(shape, strides))
    return tuple(apart)


def writes_in_its_copy(op: str) -> bool:
    """Whether `op` writes its result in the copy `copied_operands` names of its first operand, when both have one width:
    nothing is held beside the result."""
    return _bare(op) in _IN_THE_COPY


def _is_copied_to(x: Spec, shape: Optional[Sequence[int]]) -> bool:
    """Whether `Tensor.view` copies `x` to give it `shape` (None: not told, so yes): it does not lie row-major and no
    strides show its elements so."""
    return not is_contiguous(x.shape, x.strides) and (shape is None or view_strides(x.shape, x.strides, shape) is None)


def repeats_inside(shape: Sequence[int], strides: Sequence[int]) -> bool:
    """Whether a matrix [..., rows, columns] shows one row or one column several times by a step of 0: a product kernel
    walks it only once it is laid out."""
    return any(int(n) > 1 and int(s) == 0 for n, s in zip(shape[-2:], strides[-2:]))


def a_few_rows_copy(op: str, shape: Sequence[int], strides: Sequence[int]) -> bool:
    """Whether the product `op` ("mm" or "addmm") of a few rows by the matrix `shape` [K, N] copies it: each row is a
    GEMV by its transpose, read where it lies when that transpose is row-major (the step of an axis of one element does
    not count), and by `mm` as soon as K is walked one by one (`linalg_wrappers.mv_wrapper`; `addmv_wrapper` asks for
    the whole of it)."""
    return not ((op != "addmm" and int(strides[0]) == 1) or is_contiguous(tuple(shape)[::-1], tuple(strides)[::-1]))


def _is_one_dense_matrix(x: Spec) -> bool:
    """Whether `x` is one row-major matrix spread over the axes before its last two."""
    return (all(n == 1 or s == 0 for n, s in zip(x.shape[:-2], x.strides[:-2]))
            and is_contiguous(x.shape[-2:], x.strides[-2:]))


def _axes_lie_last(x: Spec, over: Optional[Sequence[int]]) -> bool:
    """Whether `x` lies row-major once the axes `over` are moved last, in their order."""
    last = [int(d) % len(x.shape) for d in over or ()] if x.shape else []
    order = [d for d in range(len(x.shape)) if d not in last] + last
    return is_contiguous([x.shape[d] for d in order], [x.strides[d] for d in order])


def _copied_by_a_matrix_vector_product(matrix: Spec, vector: Spec) -> Tuple[int, ...]:
    """The operands `linalg_wrappers.mv_wrapper` copies: a matrix whose rows are not runs of memory, whatever lies between
    two of them, and a vector that repeats one element, which no step walks. Another vector is read by its step."""
    strided = matrix.shape[1] > 1 and int(matrix.strides[1]) != 1
    return (0,) * strided + (1,) * (vector.shape[0] > 1 and int(vector.strides[0]) == 0)


def _right(name: str) -> int:
    return 2 if name == "addmm" else 1


def _copies_of_the_right_operand(name: str, operands: Sequence[Optional[Spec]]) -> int:
    """How many times a product by a matrix copies it. `linalg_wrappers.mm` and `addmm` walk it by its strides, but for a
    repeated row or column, and for the product of a few rows, whose rows are GEMVs (`a_few_rows_copy`). How many rows
    is `launch_keys.gemv_takes`' for an `mm`, 4 for an `addmm`. `matmul_wrapper` spreads it over a batch of matrices,
    laid row-major once for all of them. A linear's weight is turned first."""
    from nbxtensor.dtype.nbx_dtype import DType
    from nbxtensor.ops import launch_keys
    left, right = operands[_right(name) - 1], operands[_right(name)]
    if name == "linear":
        right = Spec(tuple(right.shape[::-1]), tuple(right.strides[::-1]), right.dtype)
    if name != "addmm" and launch_keys.matmul_route(len(left.shape), 2) == "batched":
        return int(not is_contiguous(right.shape, right.strides))
    rows = numel(left.shape[:-1])
    if rows <= 4 if name == "addmm" else launch_keys.gemv_takes(DType[left.dtype], DType[right.dtype], rows):
        return int(a_few_rows_copy(name, right.shape, right.strides))
    return int(repeats_inside(right.shape, right.strides))


def result_strides(op: str, x: Spec, shape: Optional[Sequence[int]] = None, **asked: Any) -> Optional[Tuple[int, ...]]:
    """The strides of the result of `op` on its first operand `x` when they follow the operand's own, None when the result
    lies row-major. An element-wise function of one operand keeps the order `x` fills its run in. A view moves the strides
    of what it shows: `shape` is its result's, `asked` what ATen's schema names (`dim0`, `dim1`, `dims`, `dim`, `step`,
    `stride`); an `aten::view` no strides can say is a row-major copy (`copied_operands`)."""
    name, strides, rank = _bare(op), [int(s) for s in x.strides], len(x.shape)
    if name in ONE_OPERAND:
        return tuple(strides) if not is_contiguous(x.shape, strides) and is_one_run(x.shape, strides) else None
    if name in _RESHAPED:
        moved = None if shape is None or is_contiguous(x.shape, strides) else view_strides(x.shape, strides, shape)
        return None if moved is None else tuple(moved)
    if name not in _VIEWS:
        return None
    if name in ("t", "transpose"):
        a, b = (0, 1) if name == "t" else (int(asked["dim0"]) % rank, int(asked["dim1"]) % rank)
        if rank > 1:
            strides[a], strides[b] = strides[b], strides[a]
    elif name == "permute":
        strides = [strides[int(d) % rank] for d in asked["dims"]]
    elif name == "slice":
        strides[int(asked["dim"]) % rank] *= int(asked["step"])
    elif name in ("select", "unbind"):
        del strides[int(asked["dim"]) % rank]
    elif name in ("expand", "broadcast_to"):
        strides = list(broadcast_strides(x.shape, strides, shape)[1])
    elif name == "as_strided":
        strides = [int(s) for s in asked["stride"]]
    elif name in ("squeeze", "unsqueeze"):                      # an axis of one element is never walked: any stride
        walked = iter([s for n, s in zip(x.shape, strides) if n != 1])
        strides = [1 if n == 1 else next(walked) for n in shape]
    return tuple(strides)
