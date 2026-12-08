"""Cardless unit tests for Lot 4a public functional, nn.functional, dtype, and tuning doors."""
from __future__ import annotations

import inspect

import nbxtensor
from nbxtensor import dtype, nn, tuning
from nbxtensor._impl import backend


class _StubBackend:
    name = "stub"

    def __init__(self):
        self.calls = []

    def resolve(self, op_name: str):
        if op_name == "missing_op":
            return None

        def _fn(*args, **kwargs):
            self.calls.append((op_name, args, kwargs))
            return (op_name, args, kwargs)

        return _fn

    def execute(self, op_name: str, *args, **kwargs):
        fn = self.resolve(op_name)
        return fn(*args, **kwargs)


def test_lot4a_public_names_have_docstrings_and_all():
    top_names = ("matmul_add", "matmul_batched", "fill_where", "sub_from", "gather_rows", "from_bytes")
    for name in top_names:
        assert name in nbxtensor.__all__
        assert inspect.getdoc(getattr(nbxtensor, name))

    nn_names = ("normalize", "lstm", "fused_moe", "tiled_conv2d", "tiled_upsample_conv2d")
    for name in nn_names:
        assert name in nn.functional.__all__
        assert inspect.getdoc(getattr(nn.functional, name))

    assert "FloatLimits" in dtype.__all__
    assert dtype.FloatLimits is dtype.FInfo

    for name in ("reset_run_caches", "resolve_op"):
        assert name in tuning.__all__
        assert inspect.getdoc(getattr(tuning, name))


def test_lot4a_doors_route_through_backend_seam():
    stub = _StubBackend()
    prev = backend.set_backend(stub)
    try:
        assert nbxtensor.matmul_add("i", "a", "b", beta=2, alpha=3)[0] == "addmm"
        assert nbxtensor.matmul_batched("a", "b")[0] == "bmm"
        assert nbxtensor.fill_where("x", "m", 0.0)[0] == "masked_fill"
        assert nbxtensor.sub_from("x", 1.0)[0] == "rsub"
        assert nbxtensor.gather_rows("x", 0, "idx")[0] == "index_select"

        assert nn.functional.normalize("x", p=2.0, dim=1, eps=1e-6)[0] == "normalize"
        assert nn.functional.lstm("x", ("h", "c"), ["w"])[0] == "lstm"
        assert nn.functional.fused_moe("g", "h", "gw", "uw", "dw", 2, 8)[0] == "fused_moe"
        assert nn.functional.tiled_conv2d("x", "w", None, 1, 1, 0, 0, 1, 1, 1, 2)[0] == "tiled_conv2d"
        assert nn.functional.tiled_upsample_conv2d("x", "w", None, 1, 0, 1, False, 0, 1, 2)[0] == "tiled_upsample_conv2d"

        assert callable(tuning.resolve_op("add"))
        assert tuning.resolve_op("missing_op") is None
        assert callable(nbxtensor.from_bytes)
    finally:
        backend.set_backend(prev)


def test_tuning_reset_run_caches():
    tuning.reset_run_caches()
