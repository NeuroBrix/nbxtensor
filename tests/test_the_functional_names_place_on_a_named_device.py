"""Where a functional name places its result: `device` is a `nbxtensor.Device`, its text, or the runtime's ordinal;
a creation door also takes the host, a door that computes its values on a card refuses it by name, and a backend other
than the one in force is refused by name. Card-free: the op map is stood in for."""
import pytest

import nbxtensor as nt
from nbxtensor.functional import creation as F   # the creation doors and the `_op` they call
from nbxtensor.device import Device
from nbxtensor.errors import DeviceNotNamed


@pytest.fixture
def asked(monkeypatch):
    calls = []
    monkeypatch.setattr(F, "_op", lambda name: (lambda *a, **k: calls.append((name, a, k)) or name))
    from nbxtensor.backend import runtime as R
    monkeypatch.setattr(R, "gpu_backend", lambda: "metal")
    return calls


@pytest.mark.parametrize("device, token", [(None, None), (1, Device("metal", 1)), (Device("metal", 2), Device("metal", 2)),
                                           ("metal:3", Device("metal", 3)), ("metal", Device("metal", 0))])
def test_a_device_becomes_the_library_s_placement(asked, device, token):
    nt.zeros(2, 3, device=device)
    assert asked == [("zeros", ((2, 3),), {"dtype": None, "device": token})]


@pytest.mark.parametrize("device", ["cpu", Device("cpu", 0)])
def test_the_host_is_a_place_of_the_creation_doors(asked, device):
    like = nt.tensor([1.0], device="cpu")
    for make in (lambda: nt.zeros(2, device=device), lambda: nt.ones(2, device=device),
                 lambda: nt.empty(2, device=device), lambda: nt.full((2,), 3.0, device=device),
                 lambda: nt.zeros_like(like, device=device)):
        make()
        assert asked[-1][2]["device"] == Device("cpu", 0)
    asked.clear()
    with pytest.raises(DeviceNotNamed, match="NumPy"):
        nt.arange(4, device=device)
    assert asked == []


@pytest.mark.parametrize("device, said", [("cuda:0", "'metal'"), ("tpu", "tpu"), (True, "ordinal")])
def test_a_device_the_tensor_cannot_live_on_is_refused(asked, device, said):
    with pytest.raises(DeviceNotNamed, match=said):
        nt.ones(4, device=device)
    assert asked == []


def test_full_takes_torch_s_dtype_of_its_value(asked):
    from nbxtensor.dtype.nbx_dtype import DType
    for value, dt in [(3, DType.int64), (2.5, DType.float32), (False, DType.bool_)]:
        nt.full((2,), value)
        assert asked[-1][2]["dtype"] == dt
    nt.full((2,), 3, dtype="float16")
    assert asked[-1][2]["dtype"] == DType.float16


def test_sizes_are_written_as_torch_writes_them(asked):
    for size in [(2, 3), ((2, 3),), ([2, 3],)]:
        nt.empty(*size)
    assert [c[1][0] for c in asked] == [(2, 3)] * 3
