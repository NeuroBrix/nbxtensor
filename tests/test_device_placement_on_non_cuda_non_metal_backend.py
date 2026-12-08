"""Device placement under a non-CUDA, non-Metal backend kind (e.g. Intel 'xpu' or AMD 'hip') never assumes 'cuda'."""
import pytest

import nbxtensor as nt
from nbxtensor.backend import runtime as R
from nbxtensor.device import Device
from nbxtensor.errors import DeviceNotNamed
from nbxtensor.functional import creation as F


@pytest.mark.parametrize("backend_kind", ["xpu", "hip"])
def test_functional_placement_under_non_cuda_non_metal_backend(monkeypatch, backend_kind):
    calls = []
    monkeypatch.setattr(F, "_op", lambda name: (lambda *a, **k: calls.append((name, a, k)) or name))
    monkeypatch.setattr(R, "gpu_backend", lambda: backend_kind)

    nt.zeros(2, 3, device=1)
    nt.ones(4, device=f"{backend_kind}:2")
    nt.empty((2, 2), device=Device(backend_kind, 0))
    nt.full((3,), 1.0, device=backend_kind)

    assert [c[2]["device"] for c in calls] == [
        Device(backend_kind, 1),
        Device(backend_kind, 2),
        Device(backend_kind, 0),
        Device(backend_kind, 0),
    ]


@pytest.mark.parametrize("backend_kind", ["xpu", "hip"])
def test_cuda_or_metal_device_is_refused_under_other_backend(monkeypatch, backend_kind):
    monkeypatch.setattr(F, "_op", lambda name: (lambda *a, **k: name))
    monkeypatch.setattr(R, "gpu_backend", lambda: backend_kind)

    for foreign in ("cuda:0", "metal:0", Device("cuda", 0), Device("metal", 0)):
        with pytest.raises(DeviceNotNamed, match=backend_kind):
            nt.zeros(2, device=foreign)
