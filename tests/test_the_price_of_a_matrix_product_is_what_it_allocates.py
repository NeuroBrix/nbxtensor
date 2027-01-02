"""`mm_cost` and `addmm_cost` announce, byte for byte and in order, what `mm` and `addmm` ask the allocator for, for
every layout of the matrix `b` [K, N]: row-major, transposed, a row or a column shown several times, cut out of a wider
one, and K = 1, N = 1 or both (the step of an axis of one element being anything, 0 included), at one row, a few (GEMVs)
and many (the GEMM); `copied_operands` names `b` exactly when it is copied.

On the host, with no card: the operands are host tensors, the wrappers run whole, their kernels launch nothing, and each
tensor they make is counted. On a device: the same cases against the allocator itself.

What this test would do if the code were wrong: a cost that calls a dense [1, N] matrix not contiguous announces a copy
nobody makes (red); one that forgets the copy of a repeated row or column announces too little (red); an `mm` that
lays a transposed `b` row-major before its GEMM allocates what its cost does not say (red)."""
import types

import numpy as np
import pytest

from nbxtensor._impl.ops import _cost as C, linalg_wrappers as W
from nbxtensor._impl.ops.operand_layout import copied_operands
from nbxtensor.tensor import Tensor

#: the layout of `b`: (the array held, the view of it [K, N] the product is given)
LAYOUTS = {
    "row-major": ((7, 6), lambda t: t), "transposed": ((6, 7), lambda t: t.t()),
    "one row stretched": ((1, 6), lambda t: t.expand(7, 6)), "one column stretched": ((7, 1), lambda t: t.expand(7, 6)),
    "one number stretched": ((1, 1), lambda t: t.expand(7, 6)),
    "one row stretched, then transposed": ((1, 7), lambda t: t.expand(6, 7).t()),
    "rows cut": ((7, 9), lambda t: t.narrow(1, 0, 6)), "transposed rows cut": ((6, 9), lambda t: t.narrow(1, 0, 7).t()),
    "K=1": ((1, 6), lambda t: t), "K=1 transposed": ((6, 1), lambda t: t.t()),
    "K=1 cut out of a column": ((6, 3), lambda t: t.narrow(1, 0, 1).t()),
    "K=1 stretched": ((1, 1), lambda t: t.expand(1, 6)),
    "N=1": ((7, 1), lambda t: t), "N=1 transposed": ((1, 7), lambda t: t.t()),
    "N=1 cut out of a row": ((7, 3), lambda t: t.narrow(1, 0, 1)), "N=1 stretched": ((1, 1), lambda t: t.expand(7, 1)),
    "K=1 N=1": ((1, 1), lambda t: t),
    "K=1 made of a vector": ((6,), lambda t: t.expand(1, 6)),
    "N=1 made of a vector": ((7,), lambda t: t.expand(1, 7).t()),
}
#: the layouts the GEMV of a few rows reads where they lie: the transpose is row-major
READ_BY_A_FEW_ROWS = {"transposed", "K=1", "K=1 transposed", "N=1", "N=1 transposed", "K=1 N=1",
                      "K=1 made of a vector", "N=1 made of a vector"}
#: those `mm` reads there too, as K is walked one by one, and `addmm` copies
K_ONE_BY_ONE = {"transposed rows cut", "one column stretched", "one row stretched, then transposed",
                "K=1 cut out of a column"}
#: the layouts the GEMM lays out: a row or a column shown several times
LAID_BY_MANY_ROWS = {name for name in LAYOUTS if "stretched" in name}
ROWS = (1, 2, 4, 33)
CELLS = [(op, M, name) for op in ("mm", "addmm") for M in ROWS for name in LAYOUTS]
#: the bias of an `addmm` whose one column stands for N: (its rows, its shape, the bytes of its dense copy)
SPREAD = [(M, s, 24) for M in ROWS for s in ((), (1,), (1, 1))] + [(M, (M, 1), 24 * M) for M in (2, 4)]


def _copies(op, M, name):
    """How many times the product copies `b`: a `mm` at most once, an `addmm` of a few rows once a row."""
    if M > 4:
        return int(name in LAID_BY_MANY_ROWS)
    read = READ_BY_A_FEW_ROWS | (K_ONE_BY_ONE if op == "mm" else set())
    return (M if op == "addmm" else 1) * (name not in read)


def _operands(op, M, name, on):
    held, view = LAYOUTS[name]
    b = view(on(np.ones(held, np.float32)))
    K, N = b.shape
    bias = () if op == "mm" else (on(np.ones(N, np.float32)),)
    return (*bias, on(np.ones((M, K), np.float32)), b)


def _specs(operands):
    return [C.Spec(tuple(t.shape), tuple(t.stride()), t.nbx_dtype.name) for t in operands]


def _announced(op, M, name, operands):
    """The bytes the cost announces, held to the copies and the output the layout calls for."""
    specs = _specs(operands)
    K, N = specs[-1].shape
    buffers = getattr(W, f"{op}_cost")(*specs).buffers
    assert sum("b broadcast" in x.name or "the weight" in x.name for x in buffers) == _copies(op, M, name)
    assert [x.nbytes for x in buffers if x.returned] == [M * N * 4]
    named = copied_operands(f"aten::{op}", specs)
    assert named == (len(specs) - 1,) * bool(_copies(op, M, name))
    return [x.nbytes for x in buffers]


class _Unlaunched:
    """A tuned kernel that launches nothing, on any grid."""

    def __getitem__(self, _grid):
        return lambda *_args, **_kwargs: None


@pytest.fixture
def made_on_the_host(monkeypatch):
    """The byte sizes of the tensors the products make, their kernels launching nothing: `Tensor.contiguous`'s copies
    and `empty`'s results, on the host."""
    made = []

    def empty(shape, device=None, dtype=None):
        out = Tensor.empty_host(shape if isinstance(shape, tuple) else (shape,), dtype)
        made.append(out.nbytes())
        return out

    def contiguous(x):
        if x.is_contiguous():
            return x
        made.append(x.nbytes())
        return x._contiguous_cpu()

    monkeypatch.setattr(Tensor, "contiguous", contiguous)
    monkeypatch.setattr(Tensor, "__setitem__", lambda *_a: None)
    for kernel in ("matmul_kernel", "addmm_kernel", "addmv_kernel"):
        monkeypatch.setattr(W, kernel, _Unlaunched())
    for kernel in ("gemv_vec_kernel", "gemv_rows_kernel"):
        monkeypatch.setattr(W._gemv_vec, kernel, _Unlaunched())
    tile = types.SimpleNamespace(kwargs={"BLOCK_N": 8, "BLOCK_K": 8}, num_warps=1, num_stages=1)
    monkeypatch.setattr(W, "certified_config", lambda *_a: tile)
    monkeypatch.setattr(W, "set_device", lambda *_a: None)
    monkeypatch.setattr(W, "_gemm_unit_tile", lambda *_a: None)
    monkeypatch.setattr(W, "_gemm_route", lambda *_a, **_k: None)
    monkeypatch.setattr(W, "_lk", types.SimpleNamespace(**dict(vars(W._lk), gemv_takes=lambda _a, _b, M: M <= 4)))
    monkeypatch.setattr(W, "_nt", types.SimpleNamespace(**dict(vars(W._nt), empty=empty)))
    monkeypatch.setattr(W, "_core", types.SimpleNamespace(**dict(
        vars(W._core), _ensure_cuda=lambda t: t, refuse_apart=lambda *_a, **_k: None,
        _autotune_headroom_guard=lambda f: f,
        _compute=lambda: types.SimpleNamespace(native_bf16=True))))
    monkeypatch.setattr("nbxtensor.ops.launch_keys.gemv_takes", lambda _a, _b, M: M <= 4)
    return made


@pytest.mark.parametrize("op, M, name", CELLS)
def test_the_announced_bytes_are_those_the_product_makes(op, M, name, made_on_the_host):
    operands = _operands(op, M, name, lambda x: Tensor.from_numpy(x, device="cpu"))
    want = _announced(op, M, name, operands)
    made_on_the_host.clear()
    getattr(W, op)(*operands)
    assert made_on_the_host == want


def _spread_bias(M, shape, copied, on):
    """The operands of an `addmm` by a transposed `b`, which no product copies, and the bytes its cost announces: the
    bias laid N columns wide before the output."""
    operands = on(np.ones(shape, np.float32)), *_operands("mm", M, "transposed", on)
    buffers = W.addmm_cost(*_specs(operands)).buffers
    assert [x.nbytes for x in buffers][:2] == [copied, M * 6 * 4]
    return operands, [x.nbytes for x in buffers]


@pytest.mark.parametrize("M, shape, copied", SPREAD)
def test_a_bias_of_one_column_is_laid_over_the_columns(M, shape, copied, made_on_the_host):
    operands, want = _spread_bias(M, shape, copied, lambda x: Tensor.from_numpy(x, device="cpu"))
    made_on_the_host.clear()
    W.addmm(*operands)
    assert made_on_the_host == want


@pytest.mark.usefixtures("needs_device")
@pytest.mark.parametrize("M, shape, copied", SPREAD)
def test_on_a_device_a_bias_of_one_column_is_laid_over_the_columns(M, shape, copied, counted_allocations):
    operands, want = _spread_bias(M, shape, copied, lambda x: Tensor.from_numpy(x).to_device(0))
    W.addmm(*operands)          # a first launch may sweep its key: its buffers are not the op's
    sizes = counted_allocations()
    W.addmm(*operands)
    assert list(sizes) == want


@pytest.mark.usefixtures("needs_device")
@pytest.mark.parametrize("op, M, name", CELLS)
def test_on_a_device_the_allocator_hands_out_the_announced_bytes(op, M, name, counted_allocations):
    operands = _operands(op, M, name, lambda x: Tensor.from_numpy(x).to_device(0))
    product = getattr(W, op)
    product(*operands)          # a first launch may sweep its key: its buffers are not the op's
    want = _announced(op, M, name, operands)
    sizes = counted_allocations()
    product(*operands)
    assert list(sizes) == want


class _Refused:
    """A kernel a product of no term has no reason to launch."""

    def __getitem__(self, _grid):
        raise AssertionError("a product of no term launched its kernel")


@pytest.fixture
def made_of_no_term(made_on_the_host, monkeypatch):
    """`made_on_the_host` for the products no kernel computes: a zeroed tensor, a dtype change and an element-wise
    operation make one tensor each, and a product's own kernel is refused."""
    made, to = made_on_the_host, Tensor.to

    def counted_to(x, *args, **kwargs):
        out = to(x, *args, **kwargs)
        if out is not x:
            made.append(out.nbytes())
        return out

    def made_like(x, *_args, **_kwargs):
        return W._nt.empty(tuple(x.shape), dtype=x.nbx_dtype)

    monkeypatch.setattr(Tensor, "to", counted_to)
    monkeypatch.setattr(Tensor, "copy_", lambda x, _other: x)
    monkeypatch.setattr(W._nt, "zeros", W._nt.empty)
    monkeypatch.setattr(W, "_ew", types.SimpleNamespace(**dict(
        vars(W._ew), **dict.fromkeys(("mul", "silu", "gelu", "relu", "tanh_wrapper", "sigmoid_wrapper"), made_like))))
    for home, kernel in ((W, "matmul_kernel"), (W, "addmm_kernel"), (W, "addmv_kernel"),
                         (W._gemv_vec, "gemv_vec_kernel"), (W._gemv_vec, "gemv_rows_kernel")):
        monkeypatch.setattr(home, kernel, _Refused())
    return made


@pytest.mark.parametrize("held", [np.float16, np.float32])
@pytest.mark.parametrize("epilogue", [0, 1, 6])
@pytest.mark.parametrize("op, bias", [("mm", None), ("addmm", "N"), ("addmm", ()), ("addmm", (1, 1))])
@pytest.mark.parametrize("M, K, N", [(M, 0, 6) for M in ROWS] + [(0, 7, 6), (1, 7, 0), (33, 7, 0), (0, 0, 6), (1, 0, 0),
                                                                 (0, 0, 0)])
def test_a_product_of_no_term_makes_what_its_cost_announces(M, K, N, op, bias, epilogue, held, made_of_no_term):
    """No term to sum, or no value to write: the output, the bias weighted, the epilogue's output, and nothing else -
    what the product makes, in order, is what its cost announces and what those steps hold."""
    shapes = (*(() if bias is None else ((N,) if bias == "N" else bias,)), (M, K), (K, N))
    operands = [Tensor.from_numpy(np.ones(shape, held), device="cpu") for shape in shapes]
    buffers = getattr(W, f"{op}_cost")(*_specs(operands), epilogue=epilogue).buffers
    made_of_no_term.clear()
    out = getattr(W, op)(*operands, _epilogue=epilogue)
    assert tuple(out.shape) == (M, N)
    made = [n for n in made_of_no_term if n]
    assert made == [x.nbytes for x in buffers if x.nbytes]
    assert [x.nbytes for x in buffers if x.returned] == [out.nbytes()]
    if M * N:
        value = 4 if M <= 4 else np.dtype(held).itemsize              # a few rows are stored in fp32
        count = int(np.prod(shapes[0]))
        weighted = [] if bias is None else [4 * count] * (1 + (held == np.float16))
        assert made == [M * N * value] + weighted + [M * N * value] * bool(epilogue)


@pytest.mark.usefixtures("needs_device")
@pytest.mark.parametrize("held", [np.float16, np.float32])
@pytest.mark.parametrize("epilogue", [0, 1, 6])
@pytest.mark.parametrize("op, bias", [("mm", None), ("addmm", (6,)), ("addmm", ()), ("addmm", (1, 1))])
@pytest.mark.parametrize("M", ROWS)
def test_on_a_device_a_product_of_no_term_makes_what_its_cost_announces(M, op, bias, epilogue, held,
                                                                       counted_allocations):
    shapes = (*(() if bias is None else (bias,)), (M, 0), (0, 6))
    operands = [Tensor.from_numpy(np.ones(shape, held)).to_device(0) for shape in shapes]
    getattr(W, op)(*operands, _epilogue=epilogue)
    buffers = getattr(W, f"{op}_cost")(*_specs(operands), epilogue=epilogue).buffers
    sizes = counted_allocations()
    out = getattr(W, op)(*operands, _epilogue=epilogue)
    assert [n for n in sizes if n] == [x.nbytes for x in buffers if x.nbytes]
    assert [x.nbytes for x in buffers if x.returned] == [out.nbytes()]
