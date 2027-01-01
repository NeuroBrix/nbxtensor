"""`Tensor.host_view()`: the host reads a device tensor at its device address, with no copy, where the backend
allocates memory the host can read in place (Metal's shared storage); refused by name elsewhere.

Proven on the device: the array's address IS the tensor's, its values are the tensor's, a kernel's write after the
view shows in it once the host waits, a host write through it is the tensor's, and the tensor outlives its last
Python name while an array over it lives. Card-less: the launch fact is stated with a source for every backend, a
backend whose device addresses the host cannot read refuses by name, and a strided tensor is refused."""
import gc

import numpy as np
import pytest

from nbxtensor.backend import backend_constants as table
from nbxtensor.backend import device_facts, runtime
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.errors import HostViewRefused
from nbxtensor.tensor import Tensor


def test_every_backend_states_whether_the_host_reads_its_device_addresses():
    for backend, facts in table.LAUNCH.items():
        entry = facts["host_reads_device_address"]
        assert isinstance(entry["value"], bool) and entry["source"], backend
        assert device_facts.launch_facts(backend)["host_reads_device_address"] == entry
    assert table.LAUNCH["metal"]["host_reads_device_address"]["value"] is True
    assert table.LAUNCH["cuda"]["host_reads_device_address"]["value"] is False


def test_a_backend_whose_device_addresses_the_host_cannot_read_refuses_by_name(monkeypatch):
    t = Tensor(0x1000, (4, 4), (4, 1), DType.float32, "cuda:0", 0, device_idx=0)
    monkeypatch.setattr(runtime, "gpu_backend", lambda: "cuda")
    monkeypatch.setattr(device_facts, "launch_facts", lambda backend=None: table.LAUNCH["cuda"])
    with pytest.raises(HostViewRefused, match="cannot read a cuda:0 tensor in place"):
        t.host_view()


def test_a_host_tensor_is_viewed_without_a_copy_and_a_strided_one_is_refused():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    t = Tensor.from_numpy(a, device="cpu")
    v = t.host_view()
    assert v.ctypes.data == t.data_ptr() and np.array_equal(v, a)
    with pytest.raises(HostViewRefused, match="strided tensor"):
        t.t().host_view()


def test_a_unified_device_tensor_is_read_where_it_lies(needs_device):
    import nbxtensor as nbx
    from nbxtensor.backend.runtime import gpu_backend
    if not table.LAUNCH[gpu_backend()]["host_reads_device_address"]["value"]:
        pytest.skip("this backend's device addresses are not host addresses: host_view refuses (cell above)")
    a = np.random.default_rng(0).standard_normal((64, 33)).astype(np.float32)
    t = Tensor.from_numpy(a, device=0)
    v = t.host_view()
    assert v.ctypes.data == t.data_ptr(), "a copy: the array is not at the tensor's address"
    assert v.flags.writeable and np.array_equal(v, a)
    t.copy_(nbx.mul(t, 2.0))                       # a kernel writes after the view was taken
    from nbxtensor.backend.metal_device import host_reads
    host_reads()
    assert np.array_equal(v, a * 2)
    v[0, 0] = 123.0                                # the host writes through the view
    assert t.numpy()[0, 0] == 123.0
    w = nbx.add(t, 1.0).host_view()                # the array holds its tensor: no Python name left for it
    gc.collect()
    junk = [Tensor.from_numpy(np.zeros_like(a), device=0) for _ in range(8)]
    assert np.array_equal(w, v + 1.0) and len(junk) == 8
