"""`cat` (and `concat`, `stack`) joins tensors whose every size but the axis's is the same, and refuses the others by their
two shapes: they were joined all the same, the first one's sizes taken for the others', and the answer held memory no
tensor had written. The
rule itself (`tensor._joined`) reads shapes and types alone: its cells need no card."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor import device as D
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.functional import creation
from nbxtensor.shape import contiguous_strides
from nbxtensor.tensor import Tensor, _joined, cat as tensor_cat

ENTRIES = pytest.mark.parametrize("join", [nt.cat, nt.concat, tensor_cat], ids=["cat", "concat", "tensor.cat"])
card = pytest.mark.skipif(not D.available(), reason="a device runs the copy kernel")


HELD = np.zeros(64, np.int64)


def _t(*shape, dtype=DType.float32, on="cpu"):
    """A host tensor over bytes of this file: no device is needed to be refused. `on="cuda"` names the device, the only
    tensors the short path takes; its bytes are never read by the cells that ask it."""
    return Tensor(HELD.ctypes.data, shape, contiguous_strides(shape), dtype, on, owns_data=False)


@ENTRIES
@pytest.mark.parametrize("shapes, dim, said", [
    (((1, 3, 8), (2, 1, 8)), 1, r"along dim 1: tensor 1 of shape \[2, 1, 8\] does not fit tensor 0 of shape \[1, 3, 8\]"),
    (((2, 3), (2, 3), (2, 4)), 0, r"tensor 2 of shape \[2, 4\] does not fit"),
    (((2, 3), (2, 3, 1)), 0, r"tensor 1 of shape \[2, 3, 1\] does not fit"),
    (((2, 3), (0, 4)), 0, r"tensor 1 of shape \[0, 4\] does not fit"),
    (((0,), (2, 3), (1, 3)), -1, r"tensor 2 of shape \[1, 3\] does not fit tensor 1 of shape \[2, 3\]"),
])
def test_sizes_that_do_not_fit_are_refused_by_the_two_shapes(join, shapes, dim, said):
    with pytest.raises(ValueError, match=said):
        join([_t(*shape) for shape in shapes], dim)


@ENTRIES
def test_an_axis_no_tensor_has_is_refused(join):
    for dim in (2, -3):
        with pytest.raises(IndexError, match=f"dim {dim} of a tensor of 2 dimensions"):
            join([_t(2, 3), _t(2, 3)], dim)
    with pytest.raises(ValueError, match="no tensor is given"):
        join([], 0)
    with pytest.raises(ValueError, match=r"no dimension \(number 1\)"):
        join([_t(2), _t()], 0)


def test_a_stack_of_two_shapes_is_refused():
    with pytest.raises(ValueError, match="does not fit"):
        nt.stack([_t(3), _t(4)], 0)


@pytest.fixture(params=[("nvidia", 0), ("amd", 1), ("intel", 2), ("apple", -1), ("processor", -1)], ids=lambda p: p[0])
def maker(request, monkeypatch):
    """`nt.cat` as it goes on this maker's device, its launcher and its encoder replaced: a native copy that answered
    would be sent to no driver. The short path is open only once the process's memory pool is, which a file run alone
    never opened: it is opened here, so the cells take the short path whatever ran before them. The value holds
    the native copies asked, and those this maker's join along `dim` asks."""
    name, code = request.param
    creation._init_fast()
    launcher = SimpleNamespace(native_replay_allowed=lambda: True, _stream=lambda: 0, _ze_cmd_list=lambda stream: 1,
                               _fast_op_stream=lambda: (0, None), record_op_plan=lambda *a: a[-1]())
    for attribute, value in (("_IS_METAL_CAT", name == "apple"), ("_CAT_BACKEND_CODE", code), ("_launcher", launcher),
                             ("_CAT_METAL_RT", SimpleNamespace(fast_encoder_ptr=lambda kind: 1))):
        monkeypatch.setattr(creation, attribute, value)
    pool = creation._DA
    for owner, attribute, value in ((pool, "_interceptor", None), (pool, "_pool_enabled", True),
                                    (pool, "_pool_enabled_init", True), (pool._POOL, "ranges", {}),
                                    (creation._alloc, "_MALLOC_TRACE_FILE", None)):
        monkeypatch.setattr(owner, attribute, value)
    asked, native = [], creation._NATIVE

    def copy(entry):
        def ask(*args):
            asked.append(entry)
            # the Metal copy is built on macOS alone: elsewhere it is stood in by the answer the rule waits for
            return None if entry.startswith("metal_") and sys.platform != "darwin" else getattr(native, entry)(*args)
        return ask

    copies = {entry: copy(entry) for entry in ("metal_op_cat_dim0_fast", "op_cat_dim0_memcpy_fast", "op_cat_fast")}
    monkeypatch.setattr(creation, "_NATIVE", SimpleNamespace(NativeTensorBase=native.NativeTensorBase, **copies))
    along_the_first = {"apple": ["metal_op_cat_dim0_fast"], "processor": []}.get(name, ["op_cat_dim0_memcpy_fast"])
    return SimpleNamespace(asked=asked, expected=lambda dim: (along_the_first if dim == 0 else []) + ["op_cat_fast"])


@pytest.mark.parametrize("shapes, dim", [(((1, 3, 8), (2, 1, 8)), 1), (((2, 3), (2, 4)), 0), (((2, 3), (2, 3), (2, 3, 1)), 0)])
def test_the_short_path_of_every_maker_leaves_the_refusal_to_the_rule(maker, shapes, dim):
    with pytest.raises(ValueError, match="does not fit"):
        nt.cat([_t(*shape, on="cuda") for shape in shapes], dim)
    assert maker.asked == maker.expected(dim), "the short path was not the one taken"
    with pytest.raises(ValueError, match="does not fit"):
        nt.concat([_t(*shape, on="cuda") for shape in shapes], dim)


@pytest.mark.parametrize("dim", [0, 1])
def test_the_short_path_of_every_maker_leaves_two_kinds_to_the_rule(maker, monkeypatch, dim):
    ruled = lambda name: lambda tensors, dim: name
    monkeypatch.setattr(creation, "_op", ruled)
    monkeypatch.setattr(creation, "_ORIG_OP", ruled)
    assert nt.cat([_t(2, 3, dtype=DType.int64, on="cuda"), _t(2, 3, on="cuda")], dim) == "cat"
    assert maker.asked == maker.expected(dim), "the short path was not the one taken"


@pytest.mark.parametrize("shapes, dim, shape", [
    (((2, 0, 3), (2, 0, 5)), 2, (2, 0, 8)), (((0, 4), (0, 4)), 0, (0, 4)), (((0,), (0,)), 0, (0,)), (((0,), (2, 0)), 1, (2, 0))])
def test_a_join_of_nothing_has_the_shape_of_a_join(shapes, dim, shape):
    assert tuple(nt.cat([_t(*s) for s in shapes], dim).shape) == shape


def test_a_tensor_of_no_element_adds_nothing_and_not_even_its_type():
    held = _t(2, 3, dtype=DType.int64)
    joined = nt.cat([_t(0), held], 1)
    assert tuple(joined.shape) == (2, 3) and joined.dtype == held.dtype


@card
@pytest.mark.parametrize("first, second, met", [
    (np.int64, np.float32, np.float32), (np.float32, np.int64, np.float32), (np.bool_, np.int32, np.int32), (np.uint8, np.int8, np.int16)])
def test_two_kinds_meet_in_the_higher_one(first, second, met):
    a, b = np.array([0, 1], first), np.array([1.5, 2.5]).astype(second)
    got = nt.cat([Tensor.from_numpy(x).to_device(D.current()) for x in (a, b)], 0).to_host().numpy()
    assert got.dtype == met and np.array_equal(got, np.concatenate([a.astype(met), b.astype(met)]))


@card
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_sizes_that_differ_along_the_axis_alone_are_joined(dim):
    shape, other = [2, 3, 4], [2, 3, 4]
    other[dim] = 5
    a, b = np.arange(24, dtype=np.float32).reshape(shape), -np.arange(np.prod(other), dtype=np.float32).reshape(other)
    got = nt.cat([Tensor.from_numpy(x).to_device(D.current()) for x in (a, b)], dim).to_host().numpy()
    assert np.array_equal(got, np.concatenate([a, b], dim))


def _said(shape, dtype=DType.float32):
    return SimpleNamespace(_shape=shape, _dtype=dtype)


#: (the shapes, the axis, the shape of the join or None for a refusal), ATen's shape contract
RECORDED = [(((1, 3, 8), (2, 1, 8)), 1, None), (((1, 3, 8), (1, 1, 8)), 1, (1, 4, 8)), (((2, 3), (2, 3, 1)), 0, None),
            (((0,), (2, 3), (4, 3)), 0, (6, 3)), (((2, 3), (0, 4)), 0, None), (((2, 3), (0, 3)), -2, (2, 3)),
            (((0,), (0,)), 5, (0,)), (((2, 3), (0,)), 2, None), (((3,), ()), 0, None), ((), 0, None)]


@pytest.mark.parametrize("shapes, dim, want", RECORDED)
def test_the_rule_answers_what_pytorch_answers(shapes, dim, want):
    if want is not None:
        assert _joined([_said(shape) for shape in shapes], dim)[1] == want
    else:
        with pytest.raises((ValueError, IndexError), match="^cat"):
            _joined([_said(shape) for shape in shapes], dim)


@pytest.mark.parametrize("types, met", [
    (("float16", "float32"), "float16"), (("float32", "float16"), "float32"), (("int32", "int64"), "int32"), (("int64", "float16"), "float16"),
    (("float32", "complex64"), "complex64"), (("bool_", "uint8", "float32"), "float32")])
def test_kinds_meet_in_the_higher_and_widths_in_the_first(types, met):
    assert _joined([_said((1,), DType[name]) for name in types], 0)[2] == DType[met]
    assert _joined([_said((0,), DType.float32), *(_said((1,), DType[name]) for name in types)], 0)[2] == DType[met]


def _expected_cat_shape(shapes, dim):
    """Exact ATen concatenation shape rule: empty 1D (0,) tensors are ignored unless all tensors are (0,)."""
    if not shapes or any(len(s) == 0 for s in shapes):
        return None
    non_empty = [s for s in shapes if s != (0,)]
    if not non_empty:
        return (0,)
    base = non_empty[0]
    ndim = len(base)
    if dim < -ndim or dim >= ndim:
        return None
    axis = dim % ndim
    if any(len(s) != ndim or any(s[i] != base[i] for i in range(ndim) if i != axis) for s in non_empty[1:]):
        return None
    return base[:axis] + (sum(s[axis] for s in non_empty),) + base[axis + 1:]


def test_what_is_refused_and_what_is_joined_is_pytorch_s():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        shapes = [tuple(map(int, rng.choice([0, 1, 2], rng.integers(0, 4)))) for _ in range(rng.integers(1, 4))]
        shapes = [shapes[0] if rng.random() < 0.6 else shape for shape in shapes]
        dim = int(rng.integers(-3, 3))
        want = _expected_cat_shape(shapes, dim)
        try:
            got = _joined([_said(shape) for shape in shapes], dim)[1]
        except (ValueError, IndexError):
            got = None
        assert got == want, (shapes, dim)
