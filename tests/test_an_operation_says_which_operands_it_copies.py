"""`nbxtensor.tuning.copied_operands` and `result_strides`: what an operation copies of an operand that does not lie in one
run, as a planner reads it, held to the bytes the allocator hands out.

What this test would do if the code were wrong: an operation that copies an operand it is said to read where it lies takes
more memory than the declaration (red); one that reads it in place and is declared to copy takes less (red); a result laid
as its operand and said row-major has other strides (red)."""
import numpy as np
import pytest

from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.shape import contiguous_strides, is_one_run
from nbxtensor.tensor import Tensor
from nbxtensor.tuning import OperandSpec, copied_operands, result_strides, writes_in_its_copy


def _has_gpu() -> bool:
    try:
        DeviceAllocator.set_device(0)
        return True
    except Exception:
        return False


def _on(shape):
    """A tensor of ones of `shape`; an array: that array."""
    return Tensor.from_numpy(shape if isinstance(shape, np.ndarray) else np.ones(shape, np.float16)).to_device(0)


def _laid(shape, how):
    """A view of `shape` that does not lie row-major: its last two axes turned, or cut across the rows, or stretched."""
    if how == "turned":
        return _on((*shape[:-2], shape[-1], shape[-2])).transpose(-2, -1)
    if how == "cut":
        return _on((*shape[:-1], 2 * shape[-1])).narrow(-1, 0, shape[-1])
    if how == "planes":                                          # the axes before the last one turned
        return _on((shape[0], shape[2], shape[1], shape[3])).transpose(1, 2)
    if how == "spread":                                          # one matrix over the first axis
        return _on((1, *shape[1:])).expand(*shape)
    return _on((*shape[:-2], 1, shape[-1])).expand(*shape)


def _specs(operands):
    return [None if x is None else OperandSpec(tuple(x.shape), tuple(x.stride()), x.nbx_dtype.name) for x in operands]


def _bytes(spec):
    return int(np.prod(spec.shape)) * 2


M = (40, 48)                                                      # a matrix, a batch of them, an image
B, I, H = (3, 40, 48), (2, 8, 24, 32), (2, 4, 40, 16)
#: op: (the shapes of its tensors, the position laid otherwise, what follows them)
CASES = {
    **{f"aten::{op}": ([B], 0, rest) for op, rest in {
        "gelu": (), "silu": (), "relu": (), "neg": (), "exp": (), "sigmoid": (), "tanh": (), "abs": (), "sqrt": (), "rsqrt": (),
        "sin": (), "cos": (), "clamp": (-0.5, 0.5), "softplus": (1.0, 20.0), "reciprocal": (), "leaky_relu": (0.1,), "elu": (),
        "reflection_pad1d": ([1, 1],), "replication_pad1d": ([1, 1],), "zeros_like": (), "ones_like": (), "fill": (1.0,), "clone": (), "add": (2.0,), "mul": (2.0,), "sub": (2.0,),
        "div": (2.0,), "pow": (3.0,), "constant_pad_nd": ([1, 1], 0.0)}.items()},
    **{f"aten::{op}, along {axes}": ([I if rest is None else B], 0, (*first, axes, *(rest or ())))
       for op, first, along, rest in [("softmax", (), (-1, 0, 1), ()), ("cumsum", (), (-1, 1), ()), ("argmax", (), (-1, 1), ()),
                                      ("sum", (), ([-1], [1], [0, 2], [1, 2]), ()), ("mean", (), ([-1], [1], [0, 1]), ()),
                                      ("sum", (), ([2, 3], [1, 2]), None), ("mean", (), ([2, 3], [1]), None),
                                      ("amax", (), ([-1], [1]), ()), ("var", (), ([-1], [1]), ()), ("std", (), ([-1], [1]), ()),
                                      ("prod", (), (-1, 1), ()), ("any", (), (-1, 1), ()), ("all", (), (-1, 1), ()),
                                      ("linalg_vector_norm", (2.0,), ([-1], [1]), ()), ("linalg_vector_norm", (2.0,), ([1],), None)]
       for axes in along},
    "aten::replication_pad3d": ([(1, 2, 3, 20, 32)], 0, ([1, 1, 1, 1, 1, 1],)),
    "aten::replication_pad2d": ([I], 0, ([1, 1, 1, 1],)), "aten::reflection_pad2d": ([I], 0, ([1, 1, 1, 1],)),
    "aten::copy, its source": ([B, B], 1, ()), "aten::repeat": ([B], 0, ([2, 1, 1],)),
    "aten::add, a pair": ([B, B], 1, ()), "aten::mul, a pair": ([B, B], 0, ()), "aten::sub, a pair": ([B, B], 0, ()),
    "aten::div, a pair": ([B, B], 1, ()),
    "aten::mm": ([M, (48, 24)], 0, ()), "aten::mm, the right one": ([(24, 40), M], 1, ()),
    "aten::mm, few rows": ([(2, 40), M], 1, ()), "aten::addmm, few rows": ([(48,), (1, 40), M], 2, ()),
    "aten::linear, few rows": ([(2, 48), M], 1, ()), "aten::matmul, a matrix": ([(3, 24, 40), M], 1, ()), "aten::linear, a batch": ([(3, 24, 48), M], 1, ()),
    "aten::matmul, a batch of one": ([(1, 24, 40), M], 1, ()), "aten::linear, a batch of one": ([(1, 24, 48), M], 1, ()),
    "aten::matmul, few rows": ([(2, 40), M], 1, ()), "aten::matmul, a batch": ([(3, 24, 40), B], 1, ()), "aten::bmm": ([B, (3, 48, 24)], 0, ()),
    "aten::bmm, the right one": ([(3, 24, 40), B], 1, ()), "aten::linear": ([(24, 48), M], 1, ()),
    "aten::addmm": ([(48,), (24, 40), M], 2, ()),
    "aten::convolution": ([I, (8, 8, 3, 3)], 0, (None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1)),
    "aten::convolution, its weight": ([I, (8, 8, 24, 32)], 1, (None, [1, 1], [12, 16], [1, 1], False, [0, 0], 1)),
    "aten::convolution, one axis": ([B, (8, 40, 3)], 0, (None, [1], [1], [1], False, [0], 1)),
    "aten::convolution, depthwise": ([I, (8, 1, 3, 3)], 0, (None, [1, 1], [1, 1], [1, 1], False, [0, 0], 8)),
    "aten::upsample_nearest2d": ([I], 0, ([48, 64], None, None)),
    "aten::_upsample_nearest_exact2d": ([I], 0, ([48, 64], None, None)),
    "custom::rms_norm": ([B, (48,)], 0, ()), "aten::native_layer_norm": ([B, (48,), (48,)], 0, None),
    "aten::native_group_norm": ([I, (8,), (8,)], 0, None), "aten::upsample_nearest3d": ([(1, 2, 3, 20, 32)], 0, ([6, 40, 64], None, None, None)),
    "aten::where": ([np.ones(B, bool), B, B], 1, ()), "aten::masked_fill": ([B, np.zeros(B, bool)], 0, (0.0,)),
    "aten::gather": ([B, np.zeros(B, np.int64)], 0, None), "aten::index_select": ([B, np.arange(3)], 0, None),
    "aten::baddbmm": ([(3, 24, 48), (3, 24, 40), B], 2, ()), "aten::baddbmm, the left one": ([(3, 40, 20), B, (3, 48, 20)], 1, ()),
    "aten::avg_pool2d": ([I], 0, ([2, 2], [2, 2])), "aten::upsample_linear1d": ([B], 0, ([96], False, None)),
    "aten::cat": ([B, B], 1, None), "aten::stack": ([B, B], 0, None),
    "aten::view, the rows folded": ([B], 0, ([3, 1920],)), "aten::view, the width split": ([B], 0, ([3, 40, 6, 8],)),
    "aten::_unsafe_view, the batch folded": ([B], 0, ([120, 48],)), "aten::flatten": ([I], 0, (0, 1)),
    "aten::slice_scatter": ([B, (3, 20, 48)], 0, (1, 0, 20, 1)), "aten::select_scatter": ([B, (3, 48)], 0, (1, 0)),
    "aten::slice_scatter, what it writes": ([B, (3, 20, 48)], 1, (1, 0, 20, 1)),
    **{f"aten::scaled_dot_product_attention, {name}": ([H, H, H], i, ()) for i, name in enumerate("qkv")},
}


#: the ones whose tensors are not simply first
CALLS = {"aten::native_layer_norm": lambda f, x, w, b: f(x, [48], w, b, 1e-5),
         "aten::native_group_norm": lambda f, x, w, b: f(x, w, b, 2, 8, 768, 2, 1e-5),
         "aten::gather": lambda f, x, i: f(x, 1, i), "aten::index_select": lambda f, x, i: f(x, 1, i),
         "aten::cat": lambda f, x, y: f([x, y], 1), "aten::stack": lambda f, x, y: f([x, y], 0)}
COPIES_EVEN_A_DENSE_ONE = {"aten::mm, few rows", "aten::addmm, few rows", "aten::matmul, few rows", "aten::matmul, a matrix",
                           "aten::linear, a batch", "aten::linear, a batch of one"}
RESHAPED = {"aten::view", "aten::_unsafe_view", "aten::flatten"}


@pytest.mark.skipif(not _has_gpu(), reason="needs a device")
@pytest.mark.parametrize("how", ["turned", "cut", "planes", "stretched", "spread"])
@pytest.mark.parametrize("case", CASES)
def test_the_declaration_is_what_the_allocator_hands_out(counted_allocations, case, how):
    from nbxtensor._impl.ops.dispatch import dispatch
    shapes, at, rest = CASES[case]
    if how == "planes" and len(shapes[at]) != 4:
        pytest.skip("three axes or fewer")
    if how == "spread" and len(shapes[at]) < 3:
        pytest.skip("no axis to spread a matrix over")
    op = case.split(",")[0]
    operands = [_on(s) for s in shapes]
    dense = list(operands)
    operands[at] = _laid(shapes[at], how)

    def taken(tensors):
        for _ in range(2):                                         # a process's first launch allocates once beside
            sizes = counted_allocations()
            out = CALLS[op](dispatch(op), *tensors) if rest is None else dispatch(op)(*tensors, *rest)
            out = out[0] if isinstance(out, (tuple, list)) else out
        return sum(n for n in sizes if n >= 256), out               # the axes' own small buffers are none of a plan's

    along = case.split("along ")[1:]
    axes = [int(d) for d in along[0].strip("[]").split(",")] if along else None
    (laid, out), (plain, _) = taken(operands), taken(dense)
    declared, plain_too = (copied_operands(op, _specs(tensors), over=axes, shape=tuple(out.shape)) for tensors in (operands, dense))
    assert set(declared) <= {at} and (along or plain_too == () or case in COPIES_EVEN_A_DENSE_ONE)
    if writes_in_its_copy(op) and op not in RESHAPED:                # the copy is the result, which a dense view never takes
        declared = ()
    said = [sum(_bytes(_specs(tensors)[i]) for i in named) for tensors, named in ((operands, declared), (dense, plain_too))]
    assert abs((laid - plain) - (said[0] - said[1])) < 256, (declared, plain_too, laid, plain)
    if at == 0 and not along:
        first = _specs(operands)[0]
        said = result_strides(op, first, tuple(out.shape)) or contiguous_strides(tuple(out.shape))
        assert tuple(out.stride()) == tuple(said) or (tuple(out.shape) != first.shape and op not in RESHAPED)


@pytest.mark.skipif(not _has_gpu(), reason="needs a device")
@pytest.mark.parametrize("name", ["std", "var", "prod", "any", "all"])
@pytest.mark.parametrize("axis", [0, 1, 2, -1])
def test_a_reduction_turns_its_operand_once_and_gives_the_dense_one_s_numbers(name, axis):
    from nbxtensor._impl.ops.dispatch import dispatch
    host = np.random.default_rng(5).uniform(0.9, 1.1, (4, 5, 6)).astype(np.float32)
    host[1, 2] = 0
    host[:, 3] = 0
    turned, dense = Tensor.from_numpy(host).to_device(0).permute(2, 0, 1), Tensor.from_numpy(host.transpose(2, 0, 1).copy()).to_device(0)
    a, b = (dispatch(f"aten::{name}")(x, axis).numpy() for x in (turned, dense))
    assert a.tobytes() == b.tobytes()
    if name in ("any", "all"):
        assert np.array_equal(a, getattr(np, name)(host.transpose(2, 0, 1) != 0, axis=axis))


@pytest.mark.skipif(not _has_gpu(), reason="needs a device")
def test_a_norm_whose_result_is_wider_than_its_operand_holds_the_copy_beside_it(counted_allocations):
    from nbxtensor._impl.ops.norm_wrappers import rms_norm
    x, weight = _laid(B, "turned"), _on((48,))
    for dtype, held in ((None, 1), ("float32", 3)):               # the copy alone; the copy and a result twice as wide
        for _ in range(2):
            sizes = counted_allocations()
            rms_norm(x, weight, out_dtype=None if dtype is None else getattr(__import__("nbxtensor").DType, dtype))
        assert sum(n for n in sizes if n >= 256) == held * 2 * 3 * 40 * 48
    assert copied_operands("custom::rms_norm", _specs([x, weight])) == (0,) and writes_in_its_copy("custom::rms_norm")
    assert not writes_in_its_copy("aten::native_layer_norm")


@pytest.mark.skipif(not _has_gpu(), reason="needs a device")
@pytest.mark.parametrize("op, rest", [("aten::view", ([120, 48],)), ("aten::_unsafe_view", ([120, 48],)), ("aten::flatten", (0, 1))])
def test_a_reshape_no_strides_can_say_is_its_own_copy(op, rest, counted_allocations):
    """The operand is named as copied and the result is that copy: one buffer, not a copy and a result."""
    from nbxtensor._impl.ops.dispatch import dispatch
    x = _laid((3, 40, 48), "turned")                             # its first two axes do not fold
    sizes = counted_allocations()
    out = dispatch(op)(x, *rest)
    assert tuple(out.shape) == (120, 48) and sum(n for n in sizes if n > 64) == _bytes(_specs([out])[0])
    assert copied_operands(op, _specs([x]), shape=(120, 48)) == (0,) and writes_in_its_copy(op)


@pytest.mark.skipif(not _has_gpu(), reason="needs a device")
def test_a_linear_over_a_batch_copies_its_weight_once(counted_allocations):
    from nbxtensor._impl.ops.dispatch import dispatch
    x, weight = _on((3, 24, 48)), _on((40, 48))
    for _ in range(2):
        sizes = counted_allocations()
        out = dispatch("aten::linear")(x, weight)
    declared = copied_operands("aten::linear", _specs([x, weight]))
    assert declared == (1,) and sum(sizes) == _bytes(_specs([out])[0]) + _bytes(_specs([weight])[0])


def _vector(how, count=512):
    """A vector of `count` ones: its own run, one column of a matrix (a step of 2), or one element spread."""
    if how == "strided":
        return _on((count, 2)).select(1, 0)
    return _on((1,)).expand(count) if how == "spread" else _on((count,))


@pytest.mark.skipif(not _has_gpu(), reason="needs a device")
@pytest.mark.parametrize("vector", ["dense", "strided", "spread"])
@pytest.mark.parametrize("beside, lies", [((512,), "dense"), ((512,), "strided"), *(
    (shape, lies) for shape in [(40, 48), (3, 40, 48)] for lies in ("dense", "turned", "cut"))])
@pytest.mark.parametrize("vector_first", [False, True])
def test_a_matmul_by_a_vector_copies_what_it_declares(counted_allocations, beside, lies, vector, vector_first):
    """A vector is the one row, or the one column, of a product: what is copied is what that product copies."""
    from nbxtensor._impl.ops.dispatch import dispatch
    count = beside[0] if len(beside) == 1 else 512
    shape = beside if len(beside) == 1 else (*beside[:-2], count, 24) if vector_first else (*beside[:-1], count)

    def pair(vector, lies):
        other = _vector(lies, count) if len(shape) == 1 else _on(shape) if lies == "dense" else _laid(shape, lies)
        return [_vector(vector, count), other] if vector_first else [other, _vector(vector, count)]

    def taken(operands):
        for _ in range(2):                                         # a process's first launch allocates once beside
            sizes = counted_allocations()
            dispatch("aten::matmul")(*operands)
        specs = _specs(operands)
        return sum(n for n in sizes if n >= 256), sum(_bytes(specs[i]) for i in copied_operands("aten::matmul", specs))

    (laid, said), (plain, plain_too) = taken(pair(vector, lies)), taken(pair("dense", "dense"))
    assert abs((laid - plain) - (said - plain_too)) < 256, (laid, plain, said, plain_too)


def _spec(shape, strides):
    return OperandSpec(shape, strides, "float16")


@pytest.mark.parametrize("left, right, copied", [
    (_spec((8,), (2,)), _spec((8,), (1,)), (0,)),                  # a dot reads two runs
    (_spec((8,), (2,)), _spec((8,), (0,)), (0, 1)),
    (_spec((6, 8), (16, 1)), _spec((8,), (2,)), ()),               # a matrix by a vector walks the rows and the vector
    (_spec((6, 8), (1, 6)), _spec((8,), (0,)), (0, 1)),            # but not a broken row, nor one element spread
    (_spec((6, 1), (4, 7)), _spec((1,), (0,)), ()),                # an axis of one element is never walked
    (_spec((8,), (2,)), _spec((8, 6), (1, 8)), (0,)),              # one row by a matrix: its transpose is read in place
    (_spec((8,), (1,)), _spec((8, 6), (6, 1)), (1,)),
    (_spec((8,), (2,)), _spec((3, 8, 6), (48, 6, 1)), (0,)),       # one row, or one column, spread over the batch
    (_spec((3, 6, 8), (48, 8, 1)), _spec((8,), (2,)), (1,)),
    (_spec((3, 6, 8), (48, 8, 1)), _spec((8,), (1,)), ()),
])
def test_a_matmul_by_a_vector_names_what_its_product_copies(left, right, copied):
    assert copied_operands("aten::matmul", [left, right]) == copied


@pytest.mark.parametrize("name, beside", [("aten::where", [_spec((), ()), _spec((), ())]), ("aten::masked_fill", [_spec((), ())]),
                                          ("aten::where", [None, _spec((4, 8), (8, 1))]), ("aten::masked_fill", [None])])
def test_a_choice_by_a_mask_reads_every_operand_by_its_strides(name, beside):
    """Beside a tensor of no axis or a number too: it is spread by a view, and the operand that is cut is not laid out."""
    turned = _spec((4, 8), (1, 4))
    assert copied_operands(name, [turned, turned, *beside]) == ()


@pytest.mark.skipif(not _has_gpu(), reason="needs a device")
@pytest.mark.parametrize("op, operands", [("aten::where", lambda x, mask: (mask, x, _on(np.array(2.0, np.float16)))),
                                          ("aten::where", lambda x, mask: (mask, _on(np.array(2.0, np.float16)), x)),
                                          ("aten::masked_fill", lambda x, mask: (x, mask, _on(np.array(2.0, np.float16))))])
def test_a_choice_by_a_mask_beside_a_tensor_of_no_axis_takes_its_result_alone(counted_allocations, op, operands):
    from nbxtensor._impl.ops.dispatch import dispatch
    args = operands(_laid(B, "turned"), _on(np.tri(40, 48, dtype=bool)[None].repeat(3, 0)))
    for _ in range(2):                                             # a process's first launch allocates once beside
        sizes = counted_allocations()
        out = dispatch(op)(*args)
    assert sum(n for n in sizes if n >= 256) - int(np.prod(B)) * 2 < 256, sizes
    chosen = [a.numpy() for a in args]
    want = np.where(*chosen) if op == "aten::where" else np.where(chosen[1], chosen[2], chosen[0])
    np.testing.assert_array_equal(out.numpy(), want)


def test_an_operand_in_one_run_is_never_named_and_an_unknown_operation_copies():
    dense, turned = _spec((4, 8), (8, 1)), _spec((4, 8), (1, 4))
    assert copied_operands("aten::softmax", [dense, None]) == ()
    assert copied_operands("custom::made_up", [turned, None, dense, turned]) == (0, 3)
    assert copied_operands("aten::add", [turned, _spec((), ())]) == (0,)            # beside a number held on the card
    assert result_strides("aten::gelu", turned) == (1, 4) and result_strides("aten::gelu", dense) is None
    assert result_strides("aten::add", turned) is None and result_strides("aten::gelu", _spec((4, 8), (16, 1))) is None


@pytest.mark.parametrize("most", [4, 5])
def test_the_rows_that_are_few_are_the_product_s_own_rule(monkeypatch, most):
    """A V100 runs five rows as GEMVs, an M4 Pro four: the statement follows `launch_keys.gemv_takes`, as the kernel does."""
    from nbxtensor.ops import launch_keys
    monkeypatch.setattr(launch_keys, "gemv_rows_max", lambda: most)
    monkeypatch.setattr(launch_keys, "matrix_unit_takes", lambda *_: False)
    row_major, turned, cut = _spec((64, 48), (48, 1)), _spec((64, 48), (1, 64)), _spec((64, 48), (96, 1))
    for rows in (1, 4, 5, 6):
        left = _spec((rows, 64), (64, 1))
        few = (1,) if rows <= most else ()
        assert [copied_operands("aten::mm", [left, right]) for right in (row_major, turned, cut)] == [few, (), few]
        few = (2,) if rows <= 4 else ()
        assert [copied_operands("aten::addmm", [_spec((48,), (1,)), left, right]) for right in (row_major, turned, cut)] == [few, (), few]


@pytest.mark.parametrize("name, ahead", [("aten::mm", []), ("aten::addmm", [_spec((48,), (1,))])])
def test_a_step_of_0_over_one_element_is_no_copy_of_the_right_operand(name, ahead):
    """An axis of one element repeats nothing whatever its step; a row or a column shown several times is laid out."""
    at = len(ahead) + 1
    for right, copied in ((_spec((1, 48), (0, 1)), ()), (_spec((64, 1), (1, 0)), ()),
                          (_spec((64, 48), (0, 1)), (at,)), (_spec((64, 48), (1, 0)), (at,))):
        left = _spec((33, right.shape[0]), (right.shape[0], 1))
        assert copied_operands(name, [*ahead, left, right]) == copied, right


#: (the view's name, what is asked of the tensor, what its schema names)
VIEWS = [("t", lambda x: x[0, :, 0].t(), {}), ("transpose", lambda x: x.transpose(1, -1), {"dim0": 1, "dim1": -1}),
         ("permute", lambda x: x.permute(2, 0, 3, 1), {"dims": [2, 0, -1, 1]}), ("narrow", lambda x: x.narrow(-1, 2, 3), {}),
         ("select", lambda x: x.select(1, 0), {"dim": 1}), ("unbind", lambda x: x.unbind(-1)[1], {"dim": -1}),
         ("expand", lambda x: x.expand(5, 2, 4, 3, 6), {}), ("unsqueeze", lambda x: x.unsqueeze(2), {}),
         ("squeeze", lambda x: x.narrow(0, 0, 1).squeeze(0), {}), ("as_strided", lambda x: x.as_strided((4, 2), (18, 72)), {"stride": [18, 72]}),
         ("alias", lambda x: x, {}), ("split", lambda x: x.narrow(1, 0, 1), {}), ("chunk", lambda x: x.narrow(3, 0, 3), {})]


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("name, view, asked", VIEWS, ids=[v[0] for v in VIEWS])
def test_a_view_lies_as_the_tensor_library_lays_it(name, view, asked, turned):
    x = Tensor.from_numpy(np.zeros((2, 4, 3, 6), np.float16))
    if turned:
        x = x.transpose(1, 2).transpose(1, 2) if name == "as_strided" else Tensor.from_numpy(np.zeros((2, 3, 4, 6), np.float16)).transpose(1, 2)
    source = {"t": lambda: x[0, :, 0], "squeeze": lambda: x.narrow(0, 0, 1)}.get(name, lambda: x)()
    out = view(x)
    said = result_strides(f"aten::{name}", _specs([source])[0], tuple(out.shape), **asked)
    walked = [(s, a) for n, s, a in zip(out.shape, out.stride(), said) if n != 1]
    assert len(said) == len(out.shape) and all(s == a for s, a in walked)
    assert copied_operands(f"aten::{name}", _specs([source])) == ()


def test_a_slice_by_steps_and_a_reshape():
    x = _spec((4, 8), (1, 4))
    assert result_strides("aten::slice", x, (4, 3), dim=-1, step=3) == (1, 12)
    for name in ("aten::view", "aten::_unsafe_view", "aten::flatten"):
        assert copied_operands(name, [x]) == copied_operands(name, [x], shape=(32,)) == (0,)      # not told: the copy is counted
        assert result_strides(name, x, (32,)) is None and result_strides(name, x) is None
        assert copied_operands(name, [x], shape=(4, 2, 4)) == () and result_strides(name, x, (4, 2, 4)) == (1, 16, 4)
        assert result_strides(name, _spec((4, 8), (8, 1)), (32,)) is None


def test_one_matrix_spread_over_the_batch_is_no_copy_unless_it_lies_turned():
    left, dense, turned = _spec((3, 24, 40), (960, 40, 1)), _spec((3, 40, 48), (0, 48, 1)), _spec((3, 40, 48), (0, 1, 40))
    assert copied_operands("aten::bmm", [left, dense]) == copied_operands("aten::matmul", [left, dense]) == ()
    assert copied_operands("aten::bmm", [left, turned]) == (1,)
    assert copied_operands("aten::baddbmm", [_spec((3, 24, 48), (0, 48, 1)), left, dense]) == (0,)


def test_a_transposed_convolution_copies_the_input_a_convolution_walks():
    image, weight = _spec((2, 8, 24, 32), (6144, 32, 256, 1)), _spec((8, 8, 3, 3), (72, 9, 3, 1))
    assert copied_operands("aten::convolution", [image, weight]) == ()
    assert copied_operands("aten::convolution", [image, weight], transposed=True) == (0,)


@pytest.mark.parametrize("shape, strides, one", [((2, 3, 4), (12, 4, 1), True), ((4, 2, 3), (1, 12, 4), True),
                                                 ((2, 3), (4, 1), False), ((2, 3), (0, 1), False), ((1, 3), (99, 1), True)])
def test_a_run_in_another_order_of_its_axes_is_one_run(shape, strides, one):
    assert is_one_run(shape, strides) is one
