"""A mixture-of-experts gate goes through the function its layer names, on the kernels' path and on the grouped one.

`gelu` is the exact function (erf) and `gelu_tanh` its tanh approximation: the two differ by less than the tolerance of
a layer's sum in low precision, so the argument itself is read here."""
from types import SimpleNamespace

import pytest

pytest.importorskip("triton")

from nbxtensor._impl.ops import moe_decode_vec, moe_multi_device  # noqa: E402

pytestmark = pytest.mark.cardless


@pytest.mark.parametrize("activation, called", [
    ("silu", ("silu", {})), ("gelu", ("gelu", {"approximate": "none"})),
    ("gelu_tanh", ("gelu", {"approximate": "tanh"}))])
def test_the_grouped_path_calls_the_function_named(monkeypatch, activation, called):
    calls = []
    monkeypatch.setattr(moe_multi_device, "_elementwise", SimpleNamespace(
        silu=lambda gate, **how: calls.append(("silu", how)) or gate,
        gelu=lambda gate, **how: calls.append(("gelu", how)) or gate))
    gate = object()
    assert moe_multi_device.activate_gate(gate, activation) is gate
    assert calls == [called]


def test_the_kernels_are_told_the_function_named():
    assert {name: moe_decode_vec.moe_activation_code(name) for name in ("silu", "gelu", "gelu_tanh")} == {
        "silu": moe_decode_vec.ACT_SILU, "gelu": moe_decode_vec.ACT_GELU, "gelu_tanh": moe_decode_vec.ACT_GELU_TANH}


@pytest.mark.parametrize("name", ["relu", "", None, 1])
def test_another_function_is_refused_by_name(name):
    with pytest.raises(ValueError, match="fused_moe: unknown activation"):
        moe_multi_device.activate_gate(object(), name)
