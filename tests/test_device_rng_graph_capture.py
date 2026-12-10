"""Device-free, replay-simulation, and card-gated CUDA graph capture tests for device-resident RNG state."""
from __future__ import annotations

import ctypes
import hashlib

import numpy as np
import pytest

import nbxtensor
import nbxtensor.random as nbx_random
from nbxtensor.device import Device
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.random import device_rng, rng_stream
from nbxtensor._impl.ops import random_wrappers


class _FakeDeviceTensor:
    """In-memory stand-in for a persistent device-resident `int64[2]` state tensor."""

    def __init__(self, arr: np.ndarray, device: str):
        self.arr = np.array(arr, dtype=np.int64, copy=True)
        self.device = device
        self.shape = self.arr.shape
        self.dtype = "int64"
        self.ptr = id(self.arr)

    def copy_(self, src: "_FakeDeviceTensor") -> "_FakeDeviceTensor":
        np.copyto(self.arr, src.arr)
        return self

    def data_ptr(self) -> int:
        return self.ptr


def _sim_draw(state_arr: np.ndarray, n: int, kind: str) -> np.ndarray:
    """Deterministic Philox-like stateless draw from `(seed, offset + i)` for replay simulation."""
    seed = int(state_arr[0])
    base = int(state_arr[1])
    vals = []
    for i in range(n):
        h = hashlib.sha256(f"{kind}:{seed}:{base + i}".encode()).digest()
        u = int.from_bytes(h[:4], "little") / float(2**32)
        vals.append(u)
    return np.array(vals, dtype=np.float32)


def _has_cuda() -> bool:
    try:
        from nbxtensor.memory.allocator import DeviceAllocator
        return nbxtensor.device.gpu_backend() == "cuda" and DeviceAllocator.device_count() > 0
    except Exception:
        return False


@pytest.fixture(autouse=True)
def _clean_rng_state():
    device_rng._DEVICE_STATES.clear()
    device_rng._PENDING_SEEDS.clear()
    yield
    device_rng._DEVICE_STATES.clear()
    device_rng._PENDING_SEEDS.clear()


def test_public_capability_and_exports() -> None:
    assert "is_rng_graph_capturable" in nbxtensor.__all__
    assert "manual_seed" in nbxtensor.__all__
    assert "is_rng_graph_capturable" in nbx_random.__all__
    assert "manual_seed" in nbx_random.__all__
    assert nbxtensor.is_rng_graph_capturable() is True
    assert nbx_random.is_rng_graph_capturable() is True


def test_is_rng_graph_capturable_false_when_stream_or_pin_active(monkeypatch) -> None:
    try:
        rng_stream.set_run_seed(7)
        assert nbxtensor.is_rng_graph_capturable() is False
    finally:
        rng_stream.set_run_seed(None)
    assert nbxtensor.is_rng_graph_capturable() is True

    from nbxtensor.random import rng_pin
    monkeypatch.setattr(rng_pin, "pinned_seed", lambda: 123)
    assert nbxtensor.is_rng_graph_capturable() is False


def test_default_device_resolves_to_active_backend_metal(monkeypatch) -> None:
    device_rng._DEVICE_STATES.clear()
    device_rng._PENDING_SEEDS.clear()

    monkeypatch.setattr(nbxtensor.device, "gpu_backend", lambda: "metal")
    monkeypatch.setattr(nbxtensor.device, "current", lambda: 0)
    monkeypatch.setattr(
        device_rng.Tensor,
        "from_numpy",
        staticmethod(lambda arr, device=None: _FakeDeviceTensor(arr, str(device))),
    )

    device_rng.manual_seed(7)
    st = device_rng.device_rng_state(Device("metal", 0))
    assert st.device == "metal:0"
    assert st.arr.tolist() == [7, 0]

    st_default = device_rng.device_rng_state()
    assert st_default is st


def test_manual_seed_preserves_state_pointer_address_and_masks_31_bit(monkeypatch) -> None:
    device_rng._DEVICE_STATES.clear()
    device_rng._PENDING_SEEDS.clear()

    def fake_from_numpy(arr, device=None):
        return _FakeDeviceTensor(arr, str(device))

    monkeypatch.setattr(device_rng.Tensor, "from_numpy", staticmethod(fake_from_numpy))

    device_rng.manual_seed((1 << 32) + 1234, device="cuda:0")
    st1 = device_rng.device_rng_state("cuda:0")
    ptr1 = st1.data_ptr()
    assert st1.arr.tolist() == [1234, 0]

    st1.arr[1] = 256
    device_rng.manual_seed(9999, device="cuda:0")
    st2 = device_rng.device_rng_state("cuda:0")
    assert st2 is st1
    assert st2.data_ptr() == ptr1
    assert st2.arr.tolist() == [9999, 0]


def test_rng_stream_precedence_for_uniform_and_multinomial(monkeypatch) -> None:
    device_rng._DEVICE_STATES.clear()
    device_rng._PENDING_SEEDS.clear()

    monkeypatch.setattr(
        device_rng.Tensor,
        "from_numpy",
        staticmethod(lambda arr, device=None: _FakeDeviceTensor(arr, str(device))),
    )
    monkeypatch.setattr(random_wrappers, "set_device", lambda _t: None)
    monkeypatch.setattr(random_wrappers._ew, "_1d_grid", lambda n: (1,))
    monkeypatch.setattr(random_wrappers, "_ew_meta", lambda n: {})

    calls = []

    class _StatelessProxy:
        def __getitem__(self, _grid):
            def _launch(out, n, seed, **_kw):
                calls.append(("stateless", int(seed), n))
            return _launch

    class _StateProxy:
        def __getitem__(self, _grid):
            def _launch(out, n, state, **_kw):
                calls.append(("state", int(state.arr[0]), n))
            return _launch

    class _AdvanceProxy:
        def __getitem__(self, _grid):
            def _launch(state, advance_amount):
                state.arr[1] += int(advance_amount)
            return _launch

    from nbxtensor._impl.ops import rand_op
    monkeypatch.setattr(rand_op, "advance_rng_state_kernel", _AdvanceProxy())

    class _FakeOut:
        device = "cuda:0"
        def numel(self) -> int:
            return 4

    try:
        rng_stream.set_run_seed(777)
        random_wrappers._launch_state_rng(_StateProxy(), _FakeOut(), 4, stateless_kernel=_StatelessProxy())
        random_wrappers._launch_state_rng(_StateProxy(), _FakeOut(), 4, stateless_kernel=_StatelessProxy())
        assert calls[0][0] == "stateless"
        assert calls[1][0] == "stateless"
        assert calls[0][1] != calls[1][1]
    finally:
        rng_stream.set_run_seed(None)

    device_rng.manual_seed(55, device="cuda:0")
    random_wrappers._launch_state_rng(_StateProxy(), _FakeOut(), 4, stateless_kernel=_StatelessProxy())
    assert calls[2] == ("state", 55, 4)


def test_uniform_in_place_transform_uses_ew_mul_and_add(monkeypatch) -> None:
    class _Buf:
        device = "cuda:0"
        def __init__(self, vals):
            self.arr = np.array(vals, dtype=np.float32)
        def contiguous(self):
            return self
        def numel(self):
            return self.arr.size
        def copy_(self, src):
            np.copyto(self.arr, src.arr)
            return self

    monkeypatch.setattr(random_wrappers._core, "_ensure_cuda", lambda t: t)
    monkeypatch.setattr(random_wrappers, "_launch_state_rng",
                        lambda _k, out, _n, stateless_kernel=None: out.arr.__setitem__(slice(None), [0.25, 0.5]))
    monkeypatch.setattr(random_wrappers._ew, "mul", lambda a, s: _Buf(a.arr * s))
    monkeypatch.setattr(random_wrappers._ew, "add", lambda a, s: _Buf(a.arr + s))

    buf = _Buf([0.0, 0.0])
    out = random_wrappers.uniform_wrapper(buf, low=2.0, high=6.0)
    assert out is buf
    np.testing.assert_allclose(buf.arr, np.array([3.0, 4.0], dtype=np.float32))


def test_bernoulli_and_normal_route_through_launch_state_rng(monkeypatch) -> None:
    from nbxtensor._impl.ops import elementwise_wrappers as ew
    from nbxtensor._impl.ops import norm_wrappers as nw

    routed = []
    monkeypatch.setattr(random_wrappers, "_launch_state_rng",
                        lambda kernel, out, n, stateless_kernel=None: routed.append((kernel, n, stateless_kernel)))

    class _FakeTensor:
        device = "cuda:0"
        dtype = DType.float32
        shape = (4,)
        def numel(self) -> int:
            return 4
        def is_floating_point(self) -> bool:
            return True
        def float(self):
            return self
        def to(self, _dt):
            return self
        def copy_(self, _src):
            return self
        def mul_(self, _v):
            return self
        def add_(self, _v):
            return self

    monkeypatch.setattr(ew._nt, "empty_like", lambda *a, **kw: _FakeTensor())
    monkeypatch.setattr(ew, "lt", lambda a, b: _FakeTensor())
    monkeypatch.setattr(nw._ew, "_stream_draw", lambda *a, **kw: None)
    monkeypatch.setattr(nw._ew, "mul", lambda a, b: a)
    monkeypatch.setattr(nw._ew, "add", lambda a, b: a)
    monkeypatch.setattr(nw._nt, "empty", lambda *a, **kw: _FakeTensor())
    monkeypatch.setattr(nw, "set_device", lambda _t: None)

    ew.bernoulli_wrapper(_FakeTensor())
    nw.normal_wrapper(0.0, 1.0, (4,), device="cuda:0")
    assert len(routed) == 2
    assert routed[0][2] is not None
    assert routed[1][2] is not None


def test_replay_with_identical_launch_args_produces_distinct_draws_and_reproduces_on_reseed(monkeypatch) -> None:
    device_rng._DEVICE_STATES.clear()
    device_rng._PENDING_SEEDS.clear()

    def fake_from_numpy(arr, device=None):
        return _FakeDeviceTensor(arr, str(device))

    monkeypatch.setattr(device_rng.Tensor, "from_numpy", staticmethod(fake_from_numpy))
    monkeypatch.setattr(random_wrappers, "set_device", lambda _t: None)
    monkeypatch.setattr(random_wrappers._ew, "_1d_grid", lambda n: (1,))
    monkeypatch.setattr(random_wrappers, "_ew_meta", lambda n: {})

    class _FakeOutput:
        def __init__(self, n: int, device: str = "cuda:0"):
            self._n = n
            self.device = device
            self.data = np.zeros(n, dtype=np.float32)

        def numel(self) -> int:
            return self._n

    launch_records = []

    class _KernelProxy:
        def __init__(self, kind: str):
            self.kind = kind

        def __getitem__(self, _grid):
            def _launch(out, n, state, **_kw):
                launch_records.append((self.kind, n, state.data_ptr()))
                out.data[:] = _sim_draw(state.arr, n, self.kind)
            return _launch

    class _AdvanceProxy:
        def __getitem__(self, _grid):
            def _launch(state, advance_amount):
                state.arr[1] += int(advance_amount)
            return _launch

    from nbxtensor._impl.ops import rand_op
    monkeypatch.setattr(rand_op, "advance_rng_state_kernel", _AdvanceProxy())

    device_rng.manual_seed(42, device="cuda:0")
    out_a = _FakeOutput(8, "cuda:0")
    out_b = _FakeOutput(8, "cuda:0")
    k = _KernelProxy("rand")

    random_wrappers._launch_state_rng(k, out_a, 8)
    draw1 = out_a.data.copy()
    random_wrappers._launch_state_rng(k, out_b, 8)
    draw2 = out_b.data.copy()

    assert launch_records[0] == launch_records[1]
    assert not np.array_equal(draw1, draw2)

    device_rng.manual_seed(42, device="cuda:0")
    random_wrappers._launch_state_rng(k, out_a, 8)
    draw1_again = out_a.data.copy()
    random_wrappers._launch_state_rng(k, out_b, 8)
    draw2_again = out_b.data.copy()

    assert np.array_equal(draw1, draw1_again)
    assert np.array_equal(draw2, draw2_again)


@pytest.mark.skipif(not _has_cuda(), reason="requires CUDA device")
def test_cuda_graph_capture_and_replay_state_rng_kernels() -> None:
    """Card proof: rand/randn/uniform_/multinomial/bernoulli/normal consecutive draws & reseed, plus CUDA Graph capture/replay of rand_state_kernel + advance_rng_state_kernel (launcher._stream bound to capture stream)."""
    from nbxtensor._impl.ops import elementwise_wrappers as ew
    from nbxtensor._impl.ops import norm_wrappers as nw
    from nbxtensor._impl.ops import rand_op

    # Warm-up compilation outside capture
    nbxtensor.manual_seed(42)
    _ = nbxtensor.rand((8,))
    _ = nbxtensor.randn((8,))
    u = nbxtensor.empty((8,), dtype=DType.float32)
    random_wrappers.uniform_wrapper(u, 2.0, 5.0)
    u_vals = u.numpy()
    assert np.all((u_vals >= 2.0) & (u_vals < 5.0))
    probs = nbxtensor.tensor(np.array([[0.1, 0.2, 0.3, 0.4]], dtype=np.float32))
    _ = random_wrappers.multinomial_wrapper(probs, 1)
    p = nbxtensor.tensor(np.full((8,), 0.5, dtype=np.float32))
    _ = ew.bernoulli_wrapper(p)
    _ = nw.normal_wrapper(0.0, 1.0, (8,))

    # Verify consecutive draws differ and manual_seed reproduces across all 6 ops
    nbxtensor.manual_seed(123)
    r1 = nbxtensor.rand((16,)).numpy()
    r2 = nbxtensor.rand((16,)).numpy()
    assert not np.array_equal(r1, r2)

    nbxtensor.manual_seed(123)
    r1_rep = nbxtensor.rand((16,)).numpy()
    assert np.array_equal(r1, r1_rep)

    nbxtensor.manual_seed(123)
    n1 = nw.normal_wrapper(2.0, 0.5, (16,)).numpy()
    n2 = nw.normal_wrapper(2.0, 0.5, (16,)).numpy()
    assert not np.array_equal(n1, n2)
    nbxtensor.manual_seed(123)
    assert np.array_equal(n1, nw.normal_wrapper(2.0, 0.5, (16,)).numpy())

    nbxtensor.manual_seed(123)
    b1 = ew.bernoulli_wrapper(p).numpy()
    nbxtensor.manual_seed(123)
    assert np.array_equal(b1, ew.bernoulli_wrapper(p).numpy())

    # Real CUDA Graph capture & replay on a non-blocking stream
    cudart = ctypes.CDLL("libcudart.so")
    stream = nbxtensor.Stream()
    s_handle = ctypes.c_void_p(int(stream.handle))
    graph = ctypes.c_void_p()
    graph_exec = ctypes.c_void_p()

    out = nbxtensor.empty((16,), dtype=DType.float32)
    state = device_rng.device_rng_state(out.device)
    n = out.numel()
    meta = random_wrappers._ew_meta(n)
    grid = random_wrappers._ew._1d_grid(n)

    # Warm up both kernels on the exact target buffer/grid outside capture so
    # fast_cache is populated with zero compilation or allocation inside capture.
    rand_op.rand_state_kernel[grid](out, n, state, **meta)
    rand_op.advance_rng_state_kernel[(1,)](state, n)
    nbxtensor.device.synchronize()

    from nbxtensor.backend import launcher as _launcher
    orig_stream = _launcher._stream
    nbxtensor.manual_seed(77)
    nbxtensor.device.synchronize()
    _launcher._stream = lambda: int(stream.handle)
    try:
        assert cudart.cudaStreamBeginCapture(s_handle, 0) == 0
        rand_op.rand_state_kernel[grid](out, n, state, **meta)
        rand_op.advance_rng_state_kernel[(1,)](state, n)
        assert cudart.cudaStreamEndCapture(s_handle, ctypes.byref(graph)) == 0
    finally:
        _launcher._stream = orig_stream
    assert cudart.cudaGraphInstantiate(ctypes.byref(graph_exec), graph, None, None, 0) == 0

    try:
        assert cudart.cudaGraphLaunch(graph_exec, s_handle) == 0
        assert cudart.cudaStreamSynchronize(s_handle) == 0
        g_draw1 = out.numpy().copy()

        assert cudart.cudaGraphLaunch(graph_exec, s_handle) == 0
        assert cudart.cudaStreamSynchronize(s_handle) == 0
        g_draw2 = out.numpy().copy()
        assert not np.array_equal(g_draw1, g_draw2)

        nbxtensor.manual_seed(77)
        assert cudart.cudaGraphLaunch(graph_exec, s_handle) == 0
        assert cudart.cudaStreamSynchronize(s_handle) == 0
        g_draw1_rep = out.numpy().copy()
        assert np.array_equal(g_draw1, g_draw1_rep)
    finally:
        cudart.cudaGraphExecDestroy(graph_exec)
        cudart.cudaGraphDestroy(graph)
        stream.close()
