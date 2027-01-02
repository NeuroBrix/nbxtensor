"""Layer norm and RMS norm run their certified configuration (workstream 1): the key their wrapper forms at the launch
(`triton/autotune_cache.key_of`, the launcher's own) IS the key `launch_keys` computes from shapes and dtypes - the
function the derived census calls. On the device: every shape, flag and dtype below, wrapper against key function.

Injection (seen red, then restored green, 2026-10-22): the layer norm's key built without the bias flag -> red."""
from __future__ import annotations

import numpy as np
import pytest


pytestmark = pytest.mark.usefixtures("needs_device")

from nbxtensor.ops import launch_keys as LK
from nbxtensor._impl.ops import norm_wrappers as _nbx_norm_wrappers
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


def _t(shape, dt=np.float32):
    return Tensor.from_numpy(np.random.default_rng(0).standard_normal(shape).astype(dt), device=0)


@pytest.mark.parametrize("rows,feat", [(7, 40), (2048, 576), (1, 4096), (300, 1280)])
@pytest.mark.parametrize("weight,bias", [(True, True), (True, False), (False, True), (False, False)])
def test_the_layer_norm_launch_is_its_key(monkeypatch, rows, feat, weight, bias):
    from nbxtensor._impl.ops.layernorm import layer_norm_forward_kernel as K
    seen = _capture(monkeypatch, K)
    x = _t((rows, feat))
    w = _t((feat,)) if weight else None
    b = _t((feat,)) if bias else None
    with pytest.raises(_Launched):
        _nbx_norm_wrappers.native_layer_norm(x, [feat], w, b)
    F = DType.float32
    want = LK.layer_norm_launches(rows, feat, weight, bias, F, F if weight else None, F if bias else None, F)
    assert seen == [want[0][1]], (seen, want)


@pytest.mark.parametrize("rows,feat", [(7, 40), (2048, 576), (1, 4096), (300, 2240)])
@pytest.mark.parametrize("weight", [True, False])
def test_the_rms_norm_launch_is_its_key(monkeypatch, rows, feat, weight):
    from nbxtensor._impl.ops.rmsnorm import rms_norm_forward_kernel as K
    seen = _capture(monkeypatch, K)
    x = _t((rows, feat))
    w = _t((feat,)) if weight else None
    with pytest.raises(_Launched):
        _nbx_norm_wrappers.rms_norm(x, w)
    F = DType.float32
    want = LK.rms_norm_launches(rows, feat, weight, F, F if weight else None, F)
    assert seen == [want[0][1]], (seen, want)


@pytest.mark.parametrize("rows,feat", [(3, 32769), (1, 40000), (40, 32769)])
@pytest.mark.parametrize("x_dt", [DType.float32, DType.float16, DType.bfloat16])
@pytest.mark.parametrize("w_dt", [None, DType.float32, DType.float16, DType.bfloat16])
def test_the_rms_norm_of_a_row_no_program_holds_launches_the_classes_of_its_keys(monkeypatch, rows, feat, x_dt, w_dt):
    """Past `ROW_NORM_MAX_FEAT` the RMS norm is element-wise: the classes its launches ask a tile of are its keys'."""
    from nbxtensor._impl.ops import elementwise_launch as EL
    from nbxtensor._impl.ops.rmsnorm import rms_norm_forward_kernel
    assert feat > LK.ROW_NORM_MAX_FEAT
    x = _t((rows, feat)).to(x_dt)
    w = None if w_dt is None else _t((feat,)).to(w_dt)
    of_a_row = _capture(monkeypatch, rms_norm_forward_kernel)
    asked, bucket = set(), EL.ew_bucket

    def noted(n):
        asked.add(bucket(n))
        return bucket(n)
    monkeypatch.setattr(EL, "ew_bucket", noted)
    _nbx_norm_wrappers.rms_norm(x, w)
    want = LK.rms_norm_launches(rows, feat, w is not None, x_dt, w_dt, x_dt)
    assert {name for name, _key in want} == {LK.ELEMENTWISE} and len(want) == len(set(want))
    assert asked == {key[0] for _name, key in want} and of_a_row == []
