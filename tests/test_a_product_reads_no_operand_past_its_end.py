"""No product of matrices reads past the end of an operand, whatever shapes it is given.

The kernels take the extents of a product from some of its operands and walk the others with them. A bias, a vector or
a batch shorter than that was read past its end: a wrong value and no error. Each public product now takes the shapes
ATen takes, gives exact linear-algebra values for them, and refuses the others by name before anything is copied,
allocated or launched, an empty product included."""
import itertools
import json
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("triton")

from _library_path import child_env  # noqa: E402
from _no_device import fake_tensor, forbid_the_device  # noqa: E402
from _product_shape_cases import SHAPE_CASES, shape_case  # noqa: E402
from nbxtensor._impl.ops import elementwise_wrappers as E  # noqa: E402
from nbxtensor._impl.ops import linalg_wrappers as W  # noqa: E402
from nbxtensor.backend import runtime  # noqa: E402
from nbxtensor.dtype.nbx_dtype import DType  # noqa: E402
from nbxtensor.tensor import Tensor  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent


class Started(Exception):
    """The product passed its shape rule: it was about to copy, allocate or launch."""


@pytest.fixture
def stopped(monkeypatch):
    """Every operand is shapes alone: the first copy, conversion, allocation or launch raises `Started`. The backend is
    named here, so the shape rules are judged the same on a host with no GPU runtime."""
    def start(*_a, **_k):
        raise Started
    forbid_the_device(monkeypatch)
    monkeypatch.setattr(runtime, "gpu_backend", lambda: "cuda")
    for door in ("contiguous", "to", "copy_"):
        monkeypatch.setattr(Tensor, door, start)
    monkeypatch.setattr(W._nt, "empty", start)
    for wrappers in (W, E):
        monkeypatch.setattr(wrappers, "set_device", start)
    monkeypatch.setattr(W._core, "_ensure_cuda", start)
    monkeypatch.setattr(W._core, "_compute", lambda: SimpleNamespace(native_bf16=True))


def _taken(product, *shapes, **options):
    """Whether `product` takes operands of these shapes; a refusal is a ValueError that names an operation."""
    try:
        product(*(fake_tensor(s) for s in shapes), **options)
    except Started:
        return True
    except ValueError as refusal:
        assert str(refusal).split(":")[0] in ("mm", "bmm", "mv", "dot", "addmv", "baddbmm", "addmm", "matmul",
                                              "addr"), refusal
        return False
    raise AssertionError(f"{shapes}: neither started nor refused")


def _can_broadcast(src, dst):
    if len(src) > len(dst):
        return False
    try:
        return np.broadcast_shapes(src, dst) == dst
    except ValueError:
        return False


def _aten_takes(product, *shapes):
    """Exact ATen shape contract for each linear-algebra product, evaluated without external frameworks."""
    if product == "mm":
        a, b = shapes
        return len(a) == 2 and len(b) == 2 and a[1] == b[0]
    if product == "bmm":
        a, b = shapes
        return len(a) == 3 and len(b) == 3 and a[0] == b[0] and a[2] == b[1]
    if product == "mv":
        a, b = shapes
        return len(a) == 2 and len(b) == 1 and a[1] == b[0]
    if product == "dot":
        a, b = shapes
        return len(a) == 1 and len(b) == 1 and a[0] == b[0]
    if product == "addmv":
        bias, mat, vec = shapes
        return len(mat) == 2 and len(vec) == 1 and mat[1] == vec[0] and _can_broadcast(bias, (mat[0],))
    if product == "baddbmm":
        bias, a, b = shapes
        if not (len(a) == 3 and len(b) == 3 and a[0] == b[0] and a[2] == b[1]):
            return False
        return _can_broadcast(bias, (a[0], a[1], b[2]))
    if product == "addr":
        bias, v1, v2 = shapes
        if not (len(v1) == 1 and len(v2) == 1):
            return False
        return _can_broadcast(bias, (v1[0], v2[0]))
    if product == "matmul":
        a, b = shapes
        if len(a) < 1 or len(b) < 1:
            return False
        if len(a) == 1 and len(b) == 1:
            return a[0] == b[0]
        if len(a) == 1:
            return a[0] == b[-2]
        if len(b) == 1:
            return a[-1] == b[0]
        if a[-1] != b[-2]:
            return False
        try:
            np.broadcast_shapes(a[:-2], b[:-2])
            return True
        except ValueError:
            return False
    raise ValueError(f"unknown product: {product}")


class _NumPyArray:
    """Thin float64 wrapper whose `.numpy()` returns float32 for `_product_shape_cases`."""

    def __init__(self, arr):
        self._arr = np.asarray(arr, dtype=np.float64)

    @property
    def T(self):
        return _NumPyArray(self._arr.T)

    def __matmul__(self, other):
        rhs = other._arr if isinstance(other, _NumPyArray) else np.asarray(other, dtype=np.float64)
        return _NumPyArray(self._arr @ rhs)

    def numpy(self):
        return self._arr.astype(np.float32)


class _NumPyRef:
    """Pure NumPy float64 oracle implementing the product methods `_product_shape_cases` calls."""

    @staticmethod
    def from_numpy(x):
        return _NumPyArray(x)

    @staticmethod
    def baddbmm(bias, a, b, *, beta=1.0, alpha=1.0):
        return _NumPyArray(beta * bias._arr + alpha * (a._arr @ b._arr))

    @staticmethod
    def addmv(bias, mat, vec, *, beta=1.0, alpha=1.0):
        return _NumPyArray(beta * bias._arr + alpha * (mat._arr @ vec._arr))

    @staticmethod
    def addr(bias, x, y, *, beta=1.0, alpha=1.0):
        return _NumPyArray(beta * bias._arr + alpha * np.outer(x._arr, y._arr))

    @staticmethod
    def mv(mat, vec):
        return _NumPyArray(mat._arr @ vec._arr)

    @staticmethod
    def dot(x, y):
        return _NumPyArray(np.dot(x._arr, y._arr))

    @staticmethod
    def matmul(a, b):
        return _NumPyArray(np.matmul(a._arr, b._arr))


def _of_ranks(dims, *ranks):
    return [s for rank in ranks for s in itertools.product(dims, repeat=rank)]


MATRICES, BATCHES = _of_ranks((0, 1, 2, 3), 2), _of_ranks((0, 1, 2), 3)
GRID = {
    "mm": [*itertools.product(MATRICES, MATRICES), ((2,), (2, 3)), ((2, 3), (3,)), ((1, 2, 3), (3, 2))],
    "bmm": [*itertools.product(BATCHES, BATCHES), ((2, 3), (3, 2)), ((1, 2, 3), (3, 2)), ((2, 3), (1, 3, 2))],
    "mv": [*itertools.product(MATRICES, _of_ranks((0, 1, 2, 3), 0, 1)), ((2, 3), (1, 3)), ((3,), (3,))],
    "dot": [*itertools.product(_of_ranks((1, 2, 3), 0, 1, 2), repeat=2)],
    "addmv": [(bias, (n, 3), (k,)) for bias in _of_ranks((0, 1, 2, 4), 0, 1, 2) for n in (1, 4) for k in (1, 2, 3, 4)],
    "baddbmm": [(bias, (2, 3, 5), (2, 5, 4)) for bias in _of_ranks((1, 2, 3, 4), 0, 1, 2, 3, 4)]
    + [((1,), a, b) for a, b in itertools.product(BATCHES, BATCHES)],
    "addr": [(bias, (m,), (n,)) for bias in _of_ranks((0, 1, 2, 5, 6), 0, 1, 2) for m in (0, 1, 5) for n in (0, 1, 6)]
    + [((1, 5, 6), (5,), (6,)), ((5, 6), (5, 1), (6,)), ((5, 6), (5,), (1, 6)), ((), (), (6,)), ((), (5,), ())],
    "matmul": [((*la, 3, 5), (*lb, k, 4)) for k in (1, 5)
               for la, lb in itertools.product(_of_ranks((1, 2, 3), 0, 1, 2), repeat=2)],
}
PRODUCTS = {"mm": W.mm, "bmm": W.bmm, "mv": W.mv_wrapper, "dot": W.dot_wrapper, "addmv": W.addmv_wrapper,
            "baddbmm": W.baddbmm_wrapper, "addr": E.addr_wrapper, "matmul": W.matmul_wrapper}


@pytest.mark.cardless
@pytest.mark.parametrize("name", list(GRID))
def test_a_product_takes_the_shapes_aten_takes_and_no_other(name, stopped):
    ours = {shapes: _taken(PRODUCTS[name], *shapes) for shapes in GRID[name]}
    assert {True, False} == set(ours.values())
    assert [s for s, taken in ours.items() if taken != _aten_takes(name, *s)] == []


@pytest.mark.cardless
@pytest.mark.parametrize("name, shapes", [
    ("mm", ((5, 3), (4, 2))), ("bmm", ((2, 5, 3), (2, 4, 6))), ("bmm", ((2, 5, 3), (3, 3, 6))),
    ("baddbmm", ((4,), (2, 5, 3), (2, 3, 6))), ("baddbmm", ((6,), (2, 5, 3), (1, 3, 6))),
    ("addmm", ((6,), (5, 3), (4, 6))), ("addmm", ((4,), (5, 3), (3, 6)))])
def test_the_shape_is_refused_before_an_operand_is_converted(name, shapes, stopped):
    product = W.addmm if name == "addmm" else PRODUCTS[name]
    assert not _taken(product, *shapes, out_dtype=DType.float16)


@pytest.mark.cardless
@pytest.mark.parametrize("dtype", [DType.float16, DType.bfloat16, DType.float32])
@pytest.mark.parametrize("name, shapes, product", [("baddbmm", ((4,), (2, 5, 3), (2, 3, 4)), (2, 5, 4)),
                                                   ("addr", ((4,), (5,), (4,)), (5, 4))])
def test_a_product_and_its_bias_is_allocated_in_the_library_s_own_dtype(name, shapes, product, dtype, monkeypatch):
    asked = []

    def empty(shape, *, dtype, **_k):
        asked.append((tuple(shape), type(dtype), dtype))
        raise Started
    forbid_the_device(monkeypatch)
    monkeypatch.setattr(runtime, "gpu_backend", lambda: "cuda")
    monkeypatch.setattr(W._core, "_ensure_cuda", lambda *_a, **_k: None)
    monkeypatch.setattr(W._nt, "empty", empty)
    with pytest.raises(Started):
        PRODUCTS[name](*(fake_tensor(s, dtype) for s in shapes))
    assert asked == [(product, DType, dtype)]


@pytest.mark.cardless
@pytest.mark.parametrize("m, n", [(0, 4), (5, 0), (0, 0)])
def test_an_empty_outer_product_launches_nothing(m, n, stopped, monkeypatch):
    monkeypatch.setattr(Tensor, "contiguous", lambda self: self)
    monkeypatch.setattr(W._nt, "empty", lambda shape, **_k: fake_tensor(shape))
    assert E.addr_wrapper(fake_tensor((n,)), fake_tensor((m,)), fake_tensor((n,))).shape == (m, n)


@pytest.mark.cardless
def test_the_cost_of_a_product_refuses_what_the_product_refuses(stopped):
    from nbxtensor._impl.ops import _cost as C

    def text(call, *shapes):
        try:
            call(*shapes)
        except Started:
            return None
        except ValueError as e:
            return str(e)

    def priced(cost):
        return lambda *shapes: (cost(*(C.Spec.contiguous(s, "float32") for s in shapes)), None)[1]

    for name, op, cost, grid in (
            ("mm", W.mm, W.mm_cost, [((5, k), (3, 6)) for k in (1, 2, 3)]),
            ("bmm", W.bmm, W.bmm_cost, [((b, 5, k), (2, 3, 6)) for b in (1, 2, 3) for k in (1, 3)]),
            ("addmm", W.addmm, W.addmm_cost, [((6,), (*a, k), (3, 6)) for a in ((5,), (2, 5)) for k in (1, 2, 3)])):
        for shapes in grid:
            refusal = text(lambda *s: op(*map(fake_tensor, s)), *shapes)
            assert (refusal is None) == (shapes[-2][-1] == 3 and (name != "bmm" or shapes[0][0] == 2)), (name, shapes)
            assert text(priced(cost), *shapes) == (refusal and refusal.replace(f"{name}:", f"{name}_cost:", 1))


@pytest.mark.cardless
@pytest.mark.parametrize("mat, vecs, out, dtype, taken", [
    ((6, 7), (2, 7), (2, 6), DType.float32, True), ((6, 7), (8, 7), (8, 6), DType.float32, True),
    ((6, 7), (2, 1), (2, 6), DType.float32, False), ((6, 7), (2, 8), (2, 6), DType.float32, False),
    ((6, 7), (1, 7), (1, 6), DType.float32, False), ((6, 7), (9, 7), (9, 6), DType.float32, False),
    ((6, 7), (7,), (7, 6), DType.float32, False), ((6, 7), (3, 7), (2, 6), DType.float32, False),
    ((6, 7), (2, 7), (2, 5), DType.float32, False), ((6, 7), (2, 7), (2, 6), DType.float16, False)])
def test_the_rows_of_a_gemv_are_vectors_of_its_matrix(mat, vecs, out, dtype, taken, stopped):
    def run():
        W.gemv_rows_wrapper(fake_tensor(mat), fake_tensor(vecs), fake_tensor(out, dtype))
    with pytest.raises(Started if taken else ValueError, match=None if taken else "^gemv_rows: "):
        run()


@pytest.mark.cardless
@pytest.mark.parametrize("out, dtype, taken", [
    ((6,), DType.float32, True), ((5,), DType.float32, False), ((1, 6), DType.float32, False),
    ((6,), DType.float16, False)])
def test_a_vector_product_is_written_into_its_own_shape_and_dtype(out, dtype, taken, stopped):
    with pytest.raises(Started if taken else ValueError, match=None if taken else "^mv: out is "):
        W.mv_wrapper(fake_tensor((6, 7)), fake_tensor((7,)), out=fake_tensor(out, dtype))


@pytest.mark.cardless
@pytest.mark.parametrize("a, taken", [((3, 256), True), ((1, 256), True), ((256,), True), ((3, 128), False),
                                      ((128,), False), ((2, 3, 256), False)])
def test_a_packed_weight_is_multiplied_by_rows_of_its_columns(a, taken, stopped, monkeypatch):
    from nbxtensor.quant.quantized_tensor import QuantizedTensor
    weight = object.__new__(QuantizedTensor)
    monkeypatch.setattr(QuantizedTensor, "shape", (256, 128))
    weight.qweight = fake_tensor((256, 128))
    weight.transposed = True
    assert _packed(a, weight) is taken


def _packed(a, weight):
    try:
        W.mm(fake_tensor(a), weight)
    except Started:
        return True
    except ValueError as refusal:
        assert str(refusal).startswith("mm: ")
        return False


@pytest.fixture(scope="module")
def interpreted():
    child = subprocess.run([sys.executable, str(HERE / "_matrix_product_interpreter_run.py"), "shapes"],
                           capture_output=True, text=True, timeout=900,
                           env=child_env(HERE, TRITON_INTERPRET="1"))
    assert child.returncode == 0, child.stderr[-3000:]
    return {row["name"]: row for row in map(json.loads, filter(lambda x: x.startswith("{"), child.stdout.splitlines()))}


def _is_aten_s(name, got):
    wanted = shape_case(name)[1](_NumPyRef).numpy()
    assert got.shape == wanted.shape
    np.testing.assert_allclose(got, wanted, rtol=0, atol=2e-5)


@pytest.mark.parametrize("name", list(SHAPE_CASES))
def test_a_shape_aten_takes_gives_aten_s_values(interpreted, name):
    assert "refused" not in interpreted[name], interpreted[name]
    _is_aten_s(name, np.asarray(interpreted[name]["values"], np.float32))


@pytest.mark.usefixtures("needs_device")
@pytest.mark.parametrize("name", list(SHAPE_CASES))
def test_on_a_device_a_shape_aten_takes_gives_aten_s_values(name):
    _is_aten_s(name, shape_case(name)[0](lambda x: Tensor.from_numpy(x).to_device(0)).numpy())
