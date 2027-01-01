"""`linalg.vector_norm` reads its axes by exact norm definition, and `device.device_label` names the backend detected.

An empty sequence of axes is every axis. The wrapper read it so only for a tensor that holds no entry; over one that
does it reduced no axis and gave back the magnitude of each entry, took an axis named twice as if it were two, and
wrapped an axis out of range onto one that exists. `device_label` handed its index to a function that reads a tensor's
placement, so every index read "?"."""
import math

import numpy as np
import pytest

import nbxtensor
from nbxtensor import device as D
from nbxtensor.backend import runtime
from nbxtensor.errors import DeviceNotNamed, NoGpuRuntime
from nbxtensor.linalg import norm, vector_norm

SHAPE = (2, 3, 4)
VALUES = [((7 * i) % 11 - 5) / 4 for i in range(math.prod(SHAPE))]
ORDERS = [2.0, 1.0, 0.0, 3.0, float("inf")]


def _of_all(ord):
    """The norm of order `ord` over every entry of VALUES, by its definition."""
    m = [abs(v) for v in VALUES]
    if ord == float("inf"):
        return max(m)
    if ord == 0:
        return float(sum(v != 0 for v in m))
    return sum(v ** ord for v in m) ** (1 / ord)


def _vector_norm_fp64(arr, ord, dim):
    """Exact float64 Lp vector norm over `dim`, raising IndexError on out-of-range and RuntimeError on duplicate axes."""
    a = np.asarray(arr, dtype=np.float64)
    if dim is None or dim == () or dim == []:
        axes = tuple(range(a.ndim))
    else:
        raw = (dim,) if isinstance(dim, int) else tuple(dim)
        axes = []
        for d in raw:
            if d < -a.ndim or d >= a.ndim:
                raise IndexError(f"Dimension out of range: {d} for ndim {a.ndim}")
            axes.append(d % a.ndim)
        if len(set(axes)) != len(axes):
            raise RuntimeError(f"dim {dim} appears multiple times")
        axes = tuple(axes)
    if ord == float("inf"):
        return np.max(np.abs(a), axis=axes)
    if ord == 0.0:
        return np.sum(a != 0.0, axis=axes).astype(np.float64)
    return np.sum(np.abs(a) ** ord, axis=axes) ** (1.0 / ord)


def _x(shape=SHAPE):
    return nbxtensor.tensor(VALUES[:math.prod(shape)], dtype=nbxtensor.DType.float32, device=str(D.Device.default())
                            ).reshape(shape)


@pytest.mark.parametrize("ord", ORDERS)
@pytest.mark.parametrize("dim", [(), [], None])
@pytest.mark.parametrize("keepdim", [False, True])
def test_an_empty_sequence_of_axes_is_every_axis(needs_device, ord, dim, keepdim):
    out = vector_norm(_x(), ord, dim, keepdim)
    assert tuple(out.shape) == ((1, 1, 1) if keepdim else ())
    assert out.numpy().ravel().tolist() == pytest.approx([_of_all(ord)], rel=1e-6)


def test_norm_reads_an_empty_sequence_the_same(needs_device):
    out = norm(_x(), dim=())
    assert tuple(out.shape) == ()
    assert float(out.numpy()) == pytest.approx(_of_all(2.0), rel=1e-6)


@pytest.mark.parametrize("dim", [None, (), 0, -1, (0,)])
def test_a_tensor_of_no_axis_is_its_own_magnitude(needs_device, dim):
    out = vector_norm(_x((1,)).reshape(()), 2.0, dim)
    assert tuple(out.shape) == ()
    assert float(out.numpy()) == pytest.approx(abs(VALUES[0]))


@pytest.mark.parametrize("dim, error", [(3, IndexError), (-4, IndexError), ((0, 3), IndexError),
                                        ((0, 0), RuntimeError), ((1, -2), RuntimeError)])
def test_an_axis_out_of_range_or_named_twice_is_refused(needs_device, dim, error):
    with pytest.raises(error, match="vector_norm"):
        vector_norm(_x(), 2.0, dim)


@pytest.mark.parametrize("ord", ORDERS)
@pytest.mark.parametrize("dim", [(), None, 0, -1, (1,), (0, 2), (2, 0), (-1, 0), 3, -4, (0, 3), (0, 0), (1, -2)])
def test_every_choice_of_axes_answers_or_refuses_as_torch(needs_device, ord, dim):
    given = np.asarray(VALUES, dtype=np.float32).reshape(SHAPE)
    try:
        want = _vector_norm_fp64(given, ord, dim)
    except (IndexError, RuntimeError) as refusal:
        with pytest.raises(type(refusal)):
            vector_norm(_x(), ord, dim)
        return
    out = vector_norm(_x(), ord, dim)
    assert tuple(out.shape) == tuple(want.shape)
    assert out.numpy().ravel().tolist() == pytest.approx(want.ravel().tolist(), rel=1e-6)


@pytest.mark.cardless
@pytest.mark.parametrize("backend", ["cuda", "hip", "metal", "xpu"])
def test_an_index_reads_under_the_backend_detected(monkeypatch, backend):
    monkeypatch.setattr(runtime, "gpu_backend", lambda: backend)
    monkeypatch.setattr(D, "count", lambda: 4)
    monkeypatch.setattr(D, "current", lambda: 2)
    assert D.device_label(0) == f"{backend}:0"
    assert D.device_label(3) == f"{backend}:3"
    assert D.device_label() == f"{backend}:2"
    assert D.device_label(D.Device(backend, 1)) == f"{backend}:1"


@pytest.mark.cardless
def test_a_host_with_no_gpu_reads_as_the_host_and_an_index_there_is_refused(monkeypatch):
    def none():
        raise NoGpuRuntime("no runtime")
    monkeypatch.setattr(runtime, "gpu_backend", none)
    assert D.device_label() == "cpu:0"
    assert D.device_label(D.Device("cpu", 0)) == "cpu:0"
    with pytest.raises(NoGpuRuntime):
        D.device_label(0)


@pytest.mark.cardless
@pytest.mark.parametrize("index", [-1, True, "cuda:0", 1.0])
def test_what_names_no_device_is_refused(monkeypatch, index):
    monkeypatch.setattr(runtime, "gpu_backend", lambda: "cuda")
    with pytest.raises(DeviceNotNamed):
        D.device_label(index)


def test_the_device_in_force_and_a_tensor_on_it_read_the_same(needs_device):
    here = f"{D.gpu_backend()}:{D.current()}"
    assert D.device_label() == here
    assert D.device_label(D.current()) == here
    assert D.device_label(_x()) == here
