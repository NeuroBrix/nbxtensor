"""Tests proving tensor ops do not trigger Tensor.item() host syncs during graph recording."""
from __future__ import annotations

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.tensor import Tensor, _fill_constant
from nbxtensor._impl.ops import (
    dispatch,
    elementwise_wrappers as ew,
    index_wrappers as ix,
    norm_wrappers as nw,
    wrappers as core,
)


def _has_cuda() -> bool:
    try:
        from nbxtensor.memory.allocator import DeviceAllocator
        return nt.device.gpu_backend() == "cuda" and DeviceAllocator.device_count() > 0
    except Exception:
        return False


class _SpyTensor(Tensor):
    """Lightweight Tensor subclass stand-in whose `.item()` raises immediately."""

    def __init__(self, shape=(4,), dtype=DType.float32, device="cuda"):
        self._shape = tuple(shape)
        self._dtype = dtype
        self._numel = int(np.prod(self._shape)) if self._shape else 1
        self._nbytes = self._numel * 4
        self._device = device
        self._device_idx = 0
        self._strides = (1,) * len(self._shape)
        self._contiguous = True

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def shape(self):
        return self._shape

    @property
    def dtype(self):
        return self._dtype

    @property
    def nbx_dtype(self):
        return self._dtype

    @property
    def device(self):
        return self._device

    def numel(self) -> int:
        return self._numel

    def is_contiguous(self) -> bool:
        return True

    def contiguous(self):
        return self

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _SpyTensor(shape=shape, dtype=self._dtype, device=self._device)

    def expand(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _SpyTensor(shape=shape, dtype=self._dtype, device=self._device)

    def to(self, dtype):
        return _SpyTensor(shape=self._shape, dtype=dtype, device=self._device)

    def clone(self):
        return _SpyTensor(shape=self._shape, dtype=self._dtype, device=self._device)

    def item(self):
        raise AssertionError("Tensor.item() called during graph recording")


class _KernelProxy:
    """Records a launch under `name`; None: under the operation the launch names (`OP`), for the one strided kernel."""

    def __init__(self, log_list, name: str):
        self.log_list = log_list
        self.name = name

    def __getitem__(self, _grid):
        def _launch(*args, **kwargs):
            self.log_list.append((self.name or kwargs["OP"], args, kwargs))
        return _launch


def test_fill_and_meta_fill_with_0d_tensor_never_call_item(monkeypatch):
    from nbxtensor._impl.ops import fill_op
    from nbxtensor import tensor as tensor_mod

    launches = []
    monkeypatch.setattr(fill_op, "fill_scalar_dev_kernel", _KernelProxy(launches, "fill_scalar_dev"))
    monkeypatch.setattr(tensor_mod, "_ew_meta", lambda n: {"BLOCK_SIZE": 64, "num_warps": 1})
    monkeypatch.setattr(tensor_mod, "_ew_grid_of", lambda _t: (1,))
    monkeypatch.setattr(tensor_mod, "_per_tile", lambda n: n)
    monkeypatch.setattr(tensor_mod._rt, "set_device", lambda _t: None)
    monkeypatch.setattr(tensor_mod, "empty", lambda shape, dtype=DType.float32, device=None: _SpyTensor(shape=shape, dtype=dtype))

    dst = _SpyTensor(shape=(8,), dtype=DType.float32)
    val = _SpyTensor(shape=(), dtype=DType.float32)

    _fill_constant(dst, val)
    dispatch._meta_fill(dst, val)
    assert len(launches) == 2
    assert launches[0][0] == "fill_scalar_dev"
    assert launches[1][0] == "fill_scalar_dev"


def test_prepare_comparison_keeps_0d_tensor_on_device(monkeypatch):
    monkeypatch.setattr(core, "set_device", lambda _t: None)
    monkeypatch.setattr(core._nt, "empty", lambda shape, dtype=DType.float32, device=None: _SpyTensor(shape=shape, dtype=dtype))
    a = _SpyTensor(shape=(2, 4), dtype=DType.int64)
    b = _SpyTensor(shape=(), dtype=DType.int64)

    ra, rb, out, n, _ctx, is_scalar = core._prepare_comparison(a, b)
    assert is_scalar is False
    assert ra.shape == (2, 4)
    assert rb.shape == (2, 4)
    assert out.nbx_dtype == DType.bool_
    assert n == 8

    ra2, rb2, out2, n2, _ctx2, is_scalar2 = core._prepare_comparison(b, a)
    assert is_scalar2 is False
    assert ra2.shape == (2, 4)
    assert rb2.shape == (2, 4)
    assert out2.nbx_dtype == DType.bool_
    assert n2 == 8


def test_elementwise_and_index_ops_with_0d_tensor_never_call_item(monkeypatch):
    launches = []
    monkeypatch.setattr(ew, "set_device", lambda _t: None)
    monkeypatch.setattr(ew, "_1d_grid", lambda n: (1,))
    monkeypatch.setattr(ew, "_ew_meta", lambda n: {})
    monkeypatch.setattr(ew._nt, "empty_like", lambda t: _SpyTensor(shape=t.shape, dtype=t.dtype))
    monkeypatch.setattr(ew._nt, "empty", lambda shape, dtype=DType.float32, device=None: _SpyTensor(shape=shape, dtype=dtype))
    monkeypatch.setattr(core, "set_device", lambda _t: None)
    monkeypatch.setattr(core._nt, "empty_like", lambda t: _SpyTensor(shape=t.shape, dtype=t.dtype))
    monkeypatch.setattr(core._nt, "empty", lambda shape, dtype=DType.float32, device=None: _SpyTensor(shape=shape, dtype=dtype))

    monkeypatch.setattr(ew, "elements_strided_nd_kernel", _KernelProxy(launches, None))
    monkeypatch.setattr(ew, "maximum_forward_kernel", _KernelProxy(launches, "maximum"))
    monkeypatch.setattr(ew, "minimum_forward_kernel", _KernelProxy(launches, "minimum"))
    monkeypatch.setattr(ew, "bitwise_and_forward_kernel", _KernelProxy(launches, "bitwise_and"))
    monkeypatch.setattr(ew, "bitwise_or_forward_kernel", _KernelProxy(launches, "bitwise_or"))
    monkeypatch.setattr(ew, "sub", lambda x, y: ("sub", x, y))
    monkeypatch.setattr(ew, "ne", lambda x, y: _SpyTensor(shape=(), dtype=DType.bool_))
    monkeypatch.setattr(ix, "where_wrapper", lambda m, x, y: ("where", m, x, y))
    monkeypatch.setattr(
        nw, "_ew", type("_EW", (), {
            "_stream_draw": staticmethod(lambda *a, **kw: None),
            "_1d_grid": staticmethod(lambda n: (1,)),
            "mul": staticmethod(lambda a, _b: a),
            "add": staticmethod(lambda a, _b: a),
        })(),
    )
    monkeypatch.setattr(nw, "_nt", type("_NT", (), {
        "empty": staticmethod(lambda shape, dtype=DType.float32, device=None: _SpyTensor(shape=shape, dtype=dtype)),
    })())
    monkeypatch.setattr(nw, "set_device", lambda _t: None)
    monkeypatch.setattr(nw, "_ew_meta", lambda n: {})
    monkeypatch.setattr(nw._rnd, "_launch_state_rng", lambda *a, **kw: launches.append(("randn",)))

    a = _SpyTensor(shape=(2, 4), dtype=DType.float32)
    s0 = _SpyTensor(shape=(), dtype=DType.float32)
    mask = _SpyTensor(shape=(2, 4), dtype=DType.bool_)
    a_int = _SpyTensor(shape=(2, 4), dtype=DType.uint8)
    s0_int = _SpyTensor(shape=(), dtype=DType.uint8)

    ew.maximum_wrapper(a, s0)
    ew.minimum_wrapper(a, s0)
    ew.clamp_min_wrapper(a, s0)
    assert ew.rsub(a, s0)[0] == "sub"

    # bitwise_and / bitwise_or materialize 0-d Tensor via fill_ without .item()
    monkeypatch.setattr(_SpyTensor, "fill_", lambda self, v: self)
    ew.bitwise_and_wrapper(a_int, s0_int)
    ew.bitwise_or_wrapper(a_int, s0_int)

    assert ix.masked_fill(a, mask, s0)[0] == "where"
    nz = ix.is_nonzero_wrapper(s0)
    assert nz.dtype == DType.uint8

    nw.normal_wrapper(s0, s0, (2, 4), device="cuda:0")
    names = [entry[0] for entry in launches]
    assert "maximum" in names
    assert "minimum" in names
    assert "bitwise_and" in names
    assert "bitwise_or" in names
    assert "randn" in names


@pytest.mark.skipif(not _has_cuda(), reason="requires CUDA device")
def test_ops_with_0d_device_tensor_succeed_without_item_on_device(monkeypatch):
    from nbxtensor._impl.ops.elementwise_wrappers import (
        bitwise_and_wrapper,
        bitwise_or_wrapper,
        clamp_min_wrapper,
        eq,
        minimum_wrapper,
        rsub,
    )

    def _forbid_item(self):
        raise AssertionError("Tensor.item() must not be called during op execution")

    a = nt.tensor(np.array([[1.0, -2.0], [3.0, -4.0]], dtype=np.float32))
    s_float = nt.tensor(np.array(-1.5, dtype=np.float32))
    s_std = nt.tensor(np.array(0.0, dtype=np.float32))
    a_bool = nt.tensor(np.array([[1, 0], [1, 1]], dtype=np.uint8))
    s_bool = nt.tensor(np.array(1, dtype=np.uint8))
    mask = nt.tensor(np.array([[1, 0], [0, 1]], dtype=np.bool_))

    monkeypatch.setattr(Tensor, "item", _forbid_item)

    filled = a.clone().fill_(s_float)
    np.testing.assert_allclose(filled.numpy(), np.full((2, 2), -1.5, dtype=np.float32))

    clamped = clamp_min_wrapper(a, s_float)
    np.testing.assert_allclose(clamped.numpy(), np.array([[1.0, -1.5], [3.0, -1.5]], dtype=np.float32))

    mined = minimum_wrapper(a, s_float)
    np.testing.assert_allclose(mined.numpy(), np.array([[-1.5, -2.0], [-1.5, -4.0]], dtype=np.float32))

    rsubbed = rsub(a, s_float)
    np.testing.assert_allclose(rsubbed.numpy(), np.array([[-2.5, 0.5], [-4.5, 2.5]], dtype=np.float32))

    mfilled = ix.masked_fill(a, mask, s_float)
    np.testing.assert_allclose(mfilled.numpy(), np.array([[-1.5, -2.0], [3.0, -1.5]], dtype=np.float32))

    band = bitwise_and_wrapper(a_bool, s_bool)
    np.testing.assert_array_equal(band.numpy(), np.array([[1, 0], [1, 1]], dtype=np.uint8))

    bor = bitwise_or_wrapper(a_bool, s_bool)
    np.testing.assert_array_equal(bor.numpy(), np.ones((2, 2), dtype=np.uint8))

    assert eq(a, s_float).numpy().tolist() == [[False, False], [False, False]]
    assert eq(s_float, a).numpy().tolist() == [[False, False], [False, False]]

    nz = ix.is_nonzero_wrapper(s_bool)
    assert nz.numpy().tolist() == 1

    norm_out = nw.normal_wrapper(s_float, s_std, (2, 2))
    np.testing.assert_allclose(norm_out.numpy(), np.full((2, 2), -1.5, dtype=np.float32))
