"""A reduction over a tensor that holds no entry, by the public names, on the host and on a device.

aten answers it without reading anything: the reduction of nothing (0 for a sum, 1 for a product, True for `all`, False
for `any`, not a number for a mean and a spread, 0 for a norm) wherever an axis of size zero is reduced, an empty tensor
where it is not, and a refusal by name for what nothing cannot answer (a largest entry, its index, a norm of infinite or
negative order). The wrappers divided the entry count by the row length instead, or launched a grid of no program:
`sum` over the last axis of a (1, 1, 0) piece of audio ended a stream on a ZeroDivisionError."""
import math

import pytest

import nbxtensor
from nbxtensor import DType
from nbxtensor.errors import DTypeRefused

FLOATS = ["float16", "bfloat16", "float32"]
WHOLES = ["int32", "int64"]
REAL = FLOATS + WHOLES + ["bool"]
#: (shape, dim, shape kept with keepdim)
CASES = [((1, 1, 0), 2, (1, 1, 1)), ((2, 0, 3), 1, (2, 1, 3)), ((2, 0, 3), 2, (2, 0, 1)), ((2, 0, 3), -3, (1, 0, 3)),
         ((0, 0), 1, (0, 1)), ((0,), 0, (1,)), ((2, 0, 3), None, (1, 1, 1))]
#: the same with several axes, one of them of size zero or none
SEVERAL = [((2, 0, 3), (1, 2), (2, 1, 1)), ((2, 3, 0), (1, 2), (2, 1, 1)), ((2, 0, 3), (0, 2), (1, 0, 1)),
           ((2, 0, 3), (-1, 0), (1, 0, 1)), ((2, 0, 3), [1], (2, 1, 3))]


def _device_in_force():
    d = nbxtensor.device.properties().device
    return f"{d.kind}:{d.index}"


@pytest.fixture(params=[pytest.param("host", marks=pytest.mark.cardless), "device"])
def device(request):
    """Where the tensor of the test is: the host, then the device in force."""
    if request.param == "host":
        return "cpu"
    request.getfixturevalue("needs_device")
    return _device_in_force()


def _nothing(shape, dtype, device):
    return nbxtensor.zeros(shape, dtype=dtype, device=device)


def _axes(shape, dim):
    if dim is None:
        return set(range(len(shape)))
    return {d % len(shape) for d in (dim if isinstance(dim, (tuple, list)) else (dim,))}


def _answered(shape, dim, kept, keepdim):
    return kept if keepdim else tuple(s for d, s in enumerate(kept) if d not in _axes(shape, dim))


def _flat(t):
    """The entries of `t` as Python numbers, read through a dtype numpy has."""
    return (t.to(DType.float32) if t.nbx_dtype is DType.bfloat16 else t).numpy().ravel().tolist()


def _check(out, shape, dtype, device, value):
    assert tuple(out.shape) == shape
    assert out.nbx_dtype == getattr(DType, {"bool": "bool_"}.get(dtype, dtype))
    assert (str(out.device).startswith("cpu")) == (device == "cpu")
    count = math.prod(shape)
    assert out.numel() == count
    if count:
        entries = _flat(out)
        assert len(entries) == count
        for e in entries:
            parts = (e.real, e.imag) if isinstance(e, complex) else (e,)
            assert all(map(math.isnan, parts)) if value != value else e == value, entries


def _summed(dtype):
    return "int64" if dtype in WHOLES + ["bool", "uint8"] else dtype


OPS = {
    "sum": (nbxtensor.sum, 0, REAL + ["uint8", "complex64"], _summed, True),
    "prod": (nbxtensor.prod, 1, REAL + ["uint8", "complex64"], _summed, False),
    "all": (nbxtensor.all, True, REAL + ["uint8", "complex64"], lambda d: "uint8" if d == "uint8" else "bool", True),
    "any": (nbxtensor.any, False, REAL + ["uint8", "complex64"], lambda d: "uint8" if d == "uint8" else "bool", True),
    "mean": (nbxtensor.mean, math.nan, FLOATS + ["complex64"], lambda d: d, True),
    "std": (nbxtensor.std, math.nan, FLOATS + ["complex64"], lambda d: "float32" if d == "complex64" else d, True),
    "var": (nbxtensor.var, math.nan, FLOATS + ["complex64"], lambda d: "float32" if d == "complex64" else d, True),
}
MATRIX = [(op, dtype) for op, (_, _, dtypes, _, _) in OPS.items() for dtype in dtypes]


def test_the_sum_of_an_empty_piece_of_audio_is_zero(device):
    x = nbxtensor.zeros((1, 1, 0), device=device)
    _check(nbxtensor.sum(x, dim=2, keepdim=True), (1, 1, 1), "float32", device, 0.0)
    _check(nbxtensor.sum(x, dim=2), (1, 1), "float32", device, 0.0)


@pytest.mark.parametrize("op,dtype", MATRIX)
def test_the_reduction_of_nothing_is_the_identity_of_the_operation(op, dtype, device):
    call, value, _, answer, several = OPS[op]
    for shape, dim, kept in CASES + (SEVERAL if several else []):
        for keepdim in (False, True):
            out = call(_nothing(shape, dtype, device), dim=dim, keepdim=keepdim)
            _check(out, _answered(shape, dim, kept, keepdim), answer(dtype), device, value)


def test_a_dtype_asked_for_is_the_answers(device):
    whole, half = _nothing((2, 0), "int32", device), _nothing((2, 0), "float16", device)
    for op, value in (("sum", 0), ("prod", 1)):
        for dtype in (DType.float16, DType.float32, DType.int32):
            _check(OPS[op][0](whole, dim=1, dtype=dtype), (2,), dtype.name, device, value)
    _check(nbxtensor.mean(whole, dim=1, dtype=DType.float32), (2,), "float32", device, math.nan)
    _check(nbxtensor.mean(half, dim=1, dtype=DType.float32), (2,), "float32", device, math.nan)


def test_an_empty_list_of_axes_is_every_axis_except_for_all_and_any(device):
    x = _nothing((2, 0, 3), "float32", device)
    for op in ("sum", "mean", "std", "var"):
        _check(OPS[op][0](x, dim=()), (), "float32", device, OPS[op][1])
    _check(nbxtensor.linalg.vector_norm(x, 2, ()), (), "float32", device, 0.0)
    for op in ("all", "any"):
        _check(OPS[op][0](x, dim=()), (2, 0, 3), "bool", device, None)
    with pytest.raises(RuntimeError, match=r"amax\(\)"):
        nbxtensor.amax(x, dim=())


@pytest.mark.parametrize("dtype", REAL)
@pytest.mark.parametrize("op", ["amax", "max", "min", "argmax", "argmin"])
def test_nothing_has_no_largest_entry(op, dtype, device):
    call = getattr(nbxtensor, op)
    for shape, dim, kept in CASES + (SEVERAL if op == "amax" else []):
        x = _nothing(shape, dtype, device)
        for keepdim in (False, True):
            if dim is None:
                with pytest.raises(IndexError if op.startswith("arg") else RuntimeError, match=rf"{op}\(\)"):
                    call(x, dim=dim, keepdim=keepdim)
            elif any(shape[d] == 0 for d in _axes(shape, dim)):
                empty = next(d % len(shape) for d in (dim if isinstance(dim, (tuple, list)) else (dim,)) if shape[d] == 0)
                with pytest.raises(IndexError, match=rf"{op}\(\): Expected reduction dim {empty} to have non-zero size"):
                    call(x, dim=dim, keepdim=keepdim)
            else:
                out, wanted = call(x, dim=dim, keepdim=keepdim), _answered(shape, dim, kept, keepdim)
                if op in ("max", "min"):
                    out, indices = out
                    _check(indices, wanted, "int64", device, None)
                _check(out, wanted, "int64" if op.startswith("arg") else dtype, device, None)


def test_a_norm_of_whole_numbers_names_the_float_it_is(device):
    x = _nothing((2, 0), "int32", device)
    _check(nbxtensor.norm(x, dim=1, dtype="float32"), (2,), "float32", device, 0.0)
    for norm in (nbxtensor.norm, nbxtensor.linalg.vector_norm):
        with pytest.raises(DTypeRefused, match="norm: the tensor holds int32"):
            norm(x, dim=1)


@pytest.mark.parametrize("dtype", FLOATS + ["complex64"])
def test_a_norm_of_nothing_is_zero_where_its_order_has_one(dtype, device):
    norm, real = nbxtensor.linalg.vector_norm, "float32" if dtype == "complex64" else dtype
    for shape, dim, kept in CASES + SEVERAL:
        x = _nothing(shape, dtype, device)
        for keepdim in (False, True):
            wanted = _answered(shape, dim, kept, keepdim)
            for order in (2.0, 1, 0, 0.5, 3):
                _check(norm(x, order, dim, keepdim), wanted, real, device, 0.0)
            _check(nbxtensor.linalg.norm(x, None, dim, keepdim), wanted, real, device, 0.0)
            _check(nbxtensor.norm(x, dim=dim, keepdim=keepdim), wanted, real, device, 0.0)
            for order in (math.inf, -math.inf, -1):
                empty = sorted(d for d in _axes(shape, dim) if shape[d] == 0)
                if empty:
                    with pytest.raises(RuntimeError, match=rf"vector_norm\(\).*order {order} .*dimension {empty[0]},"):
                        norm(x, order, dim, keepdim)
                else:
                    _check(norm(x, order, dim, keepdim), wanted, real, device, None)


def test_an_axis_the_tensor_does_not_have_is_refused(device):
    x = _nothing((2, 0, 3), "float32", device)
    for name in ("sum", "mean", "prod", "all", "any", "std", "var", "amax", "max", "min", "argmax", "argmin"):
        for dim in (3, -4):
            with pytest.raises(IndexError, match=rf"{name}\(\): Dimension out of range"):
                getattr(nbxtensor, name)(x, dim=dim)
    with pytest.raises(IndexError, match="Dimension out of range"):
        nbxtensor.linalg.vector_norm(x, 2, 3)
    with pytest.raises(RuntimeError, match="dim 1 appears multiple times"):
        nbxtensor.sum(x, dim=(1, -2))


def test_a_mean_that_its_dtype_cannot_hold_is_refused(device):
    for name in ("mean", "std", "var"):
        with pytest.raises(DTypeRefused, match=f"{name}: the tensor holds int32"):
            getattr(nbxtensor, name)(_nothing((2, 0), "int32", device), dim=1)
        with pytest.raises(TypeError, match=name):
            getattr(nbxtensor, name)(_nothing((2, 0), "bool", device), dim=1)


def test_a_running_sum_over_nothing_is_nothing(device):
    for shape, dim in (((1, 1, 0), 2), ((2, 0, 3), 2), ((0,), 0)):
        _check(nbxtensor.cumsum(_nothing(shape, "float32", device), dim), shape, "float32", device, None)


def test_a_reduction_that_reads_something_is_unchanged(needs_device):
    x = nbxtensor.ones((2, 3), device=_device_in_force())
    assert _flat(nbxtensor.sum(x, dim=1)) == [3.0, 3.0]
    assert _flat(nbxtensor.mean(x)) == [1.0]
    assert _flat(nbxtensor.amax(x, dim=(0, 1))) == [1.0]
    assert _flat(nbxtensor.argmax(x, dim=1)) == [0, 0]
    values, indices = nbxtensor.max(x, dim=0)
    assert _flat(values) == [1.0] * 3 and _flat(indices) == [0] * 3
    assert math.isclose(_flat(nbxtensor.linalg.vector_norm(x, 2, 1))[0], math.sqrt(3), rel_tol=1e-6)
