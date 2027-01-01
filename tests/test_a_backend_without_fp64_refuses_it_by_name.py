"""On a backend whose kernels hold no float64 (Metal), a launch over float64 elements is refused by name, never narrowed
in silence: two float64 tensors given to `pow` came back as `nan` and `4.94e-324`. What only moves the elements moves
their 64 bits."""
import importlib

import numpy as np
import pytest

from nbxtensor import Tensor
from nbxtensor._impl import fp64
from nbxtensor._impl.kernel_identity import kernel
from nbxtensor.backend import capabilities, device_facts, launcher, runtime
from nbxtensor.dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator

for _m in ("add", "arange_op", "pow"):          # the modules that declare the kernels named below
    importlib.import_module(f"nbxtensor._impl.ops.{_m}")


class _Ptr:
    """A tensor to the binder: an address and a dtype."""
    def __init__(self, dtype):
        self.dtype = type("D", (), {"name": dtype})()

    def data_ptr(self):
        return 4096


def _jit(name):
    k = kernel(name)
    while not hasattr(k, "arg_names"):
        k = k.fn
    return k


def _bind(name, dtype):
    k = _jit(name)
    return launcher._bind(k, [_Ptr(dtype) if n.endswith("_ptr") else 7 for n in k.arg_names], {})


@pytest.fixture
def backend(monkeypatch):
    """Names the backend in force, its float64 left undeclared unless the test declares it."""
    monkeypatch.setattr(capabilities, "_BACKEND_HAS_FP64", None)
    return lambda name: monkeypatch.setattr(runtime, "gpu_backend", lambda: name)


@pytest.mark.parametrize("name", ["pow.forward", "add.scalar", "arange"])
def test_a_launch_over_fp64_is_refused_where_kernels_hold_none(backend, name):
    backend("metal")
    with pytest.raises(fp64.Fp64Refused, match=f"{name}.*metal"):
        _bind(name, "float64")
    _bind(name, "float32")


def test_a_launch_over_fp64_goes_through_where_kernels_hold_it(backend):
    backend("cuda")
    _bind("pow.forward", "float64")


def test_what_was_declared_of_the_backend_is_what_is_asked(backend, monkeypatch):
    backend("cuda")
    monkeypatch.setattr(capabilities, "_BACKEND_HAS_FP64", False)
    with pytest.raises(fp64.Fp64Refused):
        _bind("pow.forward", "float64")


def _cards():
    try:
        return DeviceAllocator.device_count()
    except Exception:
        return 0


on_a_card = pytest.mark.skipif(not _cards(), reason="no device")
VALUES = np.array([[1 / 3, -np.pi, 1e300], [5e-324, -0.0, 2.0 ** 53 + 1]], np.float64)


def _card(a):
    return Tensor.from_numpy(np.ascontiguousarray(a)).to_device(0)


@on_a_card
def test_pow_of_two_double_tensors_is_computed_in_double_or_refused():
    from nbxtensor._impl.ops.elementwise_wrappers import pow_wrapper
    a, b = np.array([1.5, 2.0, 1 / 3]), np.array([2.0, 0.5, 3.0])
    if device_facts.kernels_carry_fp64():
        np.testing.assert_allclose(pow_wrapper(_card(a), _card(b)).numpy(), a ** b, rtol=1e-15)
        return
    with pytest.raises(fp64.Fp64Refused, match="pow"):
        pow_wrapper(_card(a), _card(b))


@on_a_card
@pytest.mark.parametrize("dtype", [np.float64, np.complex64, np.complex128])
def test_what_only_moves_doubles_or_pairs_keeps_their_bits(dtype):
    x = VALUES.astype(dtype) if dtype is np.float64 else (VALUES % 7 + 1j * (VALUES[::-1] % 5)).astype(dtype)
    t = _card(x)
    assert t.transpose(0, 1).contiguous().numpy().tobytes() == x.T.tobytes()
    wide = Tensor.from_numpy(np.stack([x, x, x], axis=1)).to_device(0)
    assert wide.narrow(1, 1, 2).contiguous().numpy().tobytes() == np.stack([x, x], axis=1).tobytes()
    out = _card(np.zeros((3, 4), dtype))
    out[:, 1:3] = t.transpose(0, 1)
    want = np.zeros((3, 4), dtype)
    want[:, 1:3] = x.T
    assert out.numpy().tobytes() == want.tobytes()
    assert out._dtype == {np.float64: DType.float64, np.complex64: DType.complex64, np.complex128: DType.complex128}[dtype]
