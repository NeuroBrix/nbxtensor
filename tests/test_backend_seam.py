"""Contracts for Lot 1: public error classes, top-level namespace exports, and the single backend seam."""
from __future__ import annotations

import nbxtensor
from nbxtensor._impl import backend as seam
from nbxtensor.errors import DTypeRefused, DeviceRefused, NotOnThisBackend, ShapeRefused
from nbxtensor.functional import _door


def test_top_level_public_types_and_namespaces():
    for name in ("Tensor", "DType", "Device", "Stream", "Event", "errors", "memory", "io", "random", "interop", "inspect"):
        assert name in nbxtensor.__all__
        assert hasattr(nbxtensor, name)


def test_errors_has_contract_refusals():
    for cls in (ShapeRefused, DTypeRefused, DeviceRefused, NotOnThisBackend):
        assert cls.__name__ in nbxtensor.errors.__all__
        assert cls.__doc__


def test_backend_seam_swaps_driver_and_routes_door():
    calls = []

    class _FakeDriver:
        name = "fake-rust"

        def resolve(self, op_name):
            if op_name == "zeros":
                return lambda *a, **kw: ("resolved", op_name, a, kw)
            return None

        def execute(self, op_name, *args, **kwargs):
            calls.append((op_name, args, kwargs))
            return ("executed", op_name, args, kwargs)

    prev = seam.set_backend(_FakeDriver())
    try:
        assert seam.execute("add", 1, 2) == ("executed", "add", (1, 2), {})
        assert _door._op("zeros")((2, 3)) == ("resolved", "zeros", ((2, 3),), {})
    finally:
        seam.set_backend(prev)


def test_tensor_desc_is_plain_ffi_data():
    from types import SimpleNamespace
    t = SimpleNamespace(data_ptr=lambda: 0x1234, shape=(2, 3), stride=lambda: (3, 1), dtype="f16", device="cuda:0")
    desc = seam.describe_tensor(t)
    assert desc == seam.TensorDesc(ptr=0x1234, shape=(2, 3), strides=(3, 1), dtype="f16", device="cuda:0")
