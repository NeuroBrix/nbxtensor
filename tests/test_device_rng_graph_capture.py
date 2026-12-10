"""Device-free and replay-simulation tests for graph-capturable device-resident RNG state."""
from __future__ import annotations

import hashlib

import numpy as np

import nbxtensor
import nbxtensor.random as nbx_random
from nbxtensor.random import device_rng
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


def test_public_capability_and_exports() -> None:
    assert "is_rng_graph_capturable" in nbxtensor.__all__
    assert "manual_seed" in nbxtensor.__all__
    assert "is_rng_graph_capturable" in nbx_random.__all__
    assert "manual_seed" in nbx_random.__all__
    assert nbxtensor.is_rng_graph_capturable() is True
    assert nbx_random.is_rng_graph_capturable() is True


def test_manual_seed_preserves_state_pointer_address(monkeypatch) -> None:
    device_rng._DEVICE_STATES.clear()
    device_rng._PENDING_SEEDS.clear()

    def fake_from_numpy(arr, device=None):
        return _FakeDeviceTensor(arr, str(device or "cuda:0"))

    monkeypatch.setattr(device_rng.Tensor, "from_numpy", staticmethod(fake_from_numpy))

    device_rng.manual_seed(1234, device="cuda:0")
    st1 = device_rng.device_rng_state("cuda:0")
    ptr1 = st1.data_ptr()
    assert st1.arr.tolist() == [1234, 0]

    # Simulate an in-kernel offset advance
    st1.arr[1] = 256

    # Reseeding must update in place without changing the device pointer address
    device_rng.manual_seed(9999, device="cuda:0")
    st2 = device_rng.device_rng_state("cuda:0")
    assert st2 is st1
    assert st2.data_ptr() == ptr1
    assert st2.arr.tolist() == [9999, 0]


def test_replay_with_identical_launch_args_produces_distinct_draws_and_reproduces_on_reseed(monkeypatch) -> None:
    device_rng._DEVICE_STATES.clear()
    device_rng._PENDING_SEEDS.clear()

    def fake_from_numpy(arr, device=None):
        return _FakeDeviceTensor(arr, str(device or "cuda:0"))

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

    # Replay 1 and Replay 2 pass the exact same state pointer and element count
    random_wrappers._launch_state_rng(k, out_a, 8)
    draw1 = out_a.data.copy()
    random_wrappers._launch_state_rng(k, out_b, 8)
    draw2 = out_b.data.copy()

    assert launch_records[0] == launch_records[1]
    assert not np.array_equal(draw1, draw2)

    # Re-seeding reproduces the exact same sequence
    device_rng.manual_seed(42, device="cuda:0")
    random_wrappers._launch_state_rng(k, out_a, 8)
    draw1_again = out_a.data.copy()
    random_wrappers._launch_state_rng(k, out_b, 8)
    draw2_again = out_b.data.copy()

    assert np.array_equal(draw1, draw1_again)
    assert np.array_equal(draw2, draw2_again)
