"""The fused kernels run their certified configuration: the key each launcher forms (`autotune_cache.key_of`, the
launcher's own) IS the key `launch_keys` computes from shapes and dtypes - the function the derived census calls for
the ops a Triton sequence fuses (residual + RMSNorm, SwiGLU, GeGLU, the adaLN modulation).

What this test would do if the code were wrong: a residual norm key missing the residual's dtype, or the sum's
dtype taken from x - red on the mixed-width cases (a first decode layer reads an fp16 x beside an fp32 residual); an
element-wise fusion keyed at another class than its element count's - red.

Shapes: rows of 1, 7 and 300 at widths 40 and 2048 (a decode row, a short and a long prefill); element counts across
several classes of the profile's ladder."""
from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("needs_device")

from nbxtensor.ops import launch_keys as LK
from nbxtensor.tensor import Tensor
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops.autotune_cache import key_of


class _Launched(Exception):
    """The launch reached: its key is read, the sweep never runs (the key is what is judged here)."""


def _capture(monkeypatch, tuner):
    seen = []

    def run(*args, **kwargs):
        seen.append(key_of(tuner, args, kwargs))
        raise _Launched
    monkeypatch.setattr(tuner, "run", run)
    return seen


_NP = {DType.float32: np.float32, DType.float16: np.float16}


def _t(shape, dt=DType.float32):
    return Tensor.from_numpy(np.random.default_rng(0).standard_normal(shape).astype(_NP[dt]), device=0)


@pytest.mark.parametrize("rows,feat", [(1, 2048), (7, 40), (300, 2048)])
@pytest.mark.parametrize("x_dt,res_dt", [(DType.float32, DType.float32), (DType.float16, DType.float32),
                                         (DType.float16, DType.float16)])
@pytest.mark.parametrize("weight", [True, False])
def test_the_residual_rms_norm_launch_is_its_key(monkeypatch, rows, feat, x_dt, res_dt, weight):
    import nbxtensor
    from nbxtensor._impl.ops.fused_ops import fused_residual_rms_norm_kernel as K
    seen = _capture(monkeypatch, K)
    w = _t((feat,), DType.float16) if weight else None
    with pytest.raises(_Launched):
        nbxtensor.fused_residual_rms_norm(_t((rows, feat), x_dt), _t((rows, feat), res_dt), w)
    want = LK.residual_rms_norm_launches(rows, feat, weight, x_dt, res_dt, DType.float16 if weight else None, x_dt)
    assert want[0][0] == LK.RESIDUAL_RMS_NORM
    assert seen == [want[0][1]], (seen, want)


@pytest.mark.parametrize("fused", ["fused_swiglu", "fused_geglu", "fused_adaln_modulate"])
@pytest.mark.parametrize("shape", [(1, 64), (31, 5632), (2, 1024, 64)])
def test_an_elementwise_fusion_launches_its_element_count_s_class(monkeypatch, fused, shape):
    import nbxtensor
    from nbxtensor._impl.ops import elementwise_launch as EL
    monkeypatch.setattr(EL, "_MEMO", {})                 # the class resolved afresh: its key is formed here
    seen = _capture(monkeypatch, EL.ew_launch_kernel)
    a, b = _t(shape), _t(shape)
    args = (a, _t((shape[0], shape[-1])), _t((shape[0], shape[-1]))) if fused == "fused_adaln_modulate" else (a, b)
    with pytest.raises(_Launched):
        getattr(nbxtensor, fused)(*args)
    n = int(np.prod(shape))
    want = LK.elementwise_launches(n)
    assert want[0][0] == LK.ELEMENTWISE
    assert seen == [want[0][1]], (seen, want)
