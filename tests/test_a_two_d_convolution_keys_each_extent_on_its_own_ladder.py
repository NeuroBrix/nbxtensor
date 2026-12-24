"""The key of a 2-D convolution holds, for each input extent, the top of its class on the ladder the profile measured for
that kernel and that axis (`conv2d_h`, `conv2d_w`, `depthwise_h`, `depthwise_w`), and the exact extent where it declares
none; the outputs are the convolution's arithmetic on those tops, and the harness draws the key at the largest size whose
own launch forms it.

What it catches: an axis on another axis's or kernel's ladder, a profile without the row falling on its `default`
ladder, an output taken from the true size, a class drawn where the matrix unit or the band cut takes the convolution.

The ladders are fixed here: no profile's figures are read."""
from __future__ import annotations

import math

import pytest

from nbxtensor._impl.ops import _configs
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import autotune_bucket as B
from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops import launch_keys as LK
from nbxtensor.ops import tiling_sizes as TS

F16, F32 = DType.float16, DType.float32
STEPS = {B.CONV2D_H: 16, B.CONV2D_W: 10, B.DEPTHWISE_H: 12, B.DEPTHWISE_W: 14}


def _bind(monkeypatch, **steps):
    buckets = {"default": [{"up_to": None, "step": 64}], "W": [{"up_to": None, "step": 50}],
               **{dim: [{"up_to": None, "step": n}] for dim, n in steps.items()}}
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: {"architecture": "t", "autotune": {"buckets": buckets}})


def _formed(ih, iw, *, ci=8, co=8, groups=1, k=3, s=1, p=1, d=1, x=F32, band=1 << 40):
    return LK.conv2d_launches(1, ci, ih, iw, co, k, k, s, s, p, p, d, d, groups, x, x, x, band)


@pytest.mark.parametrize("kernel, tops", [(LK.CONV2D, (48, 50)), (LK.DEPTHWISE, (36, 42))])
def test_each_axis_of_each_kernel_reads_its_own_ladder(monkeypatch, kernel, tops):
    _bind(monkeypatch, **STEPS)
    th, tw = tops
    assert LK.conv_key_extents(kernel, 35, 41, 5, 3, 2, 1, 1, 0, 1, 1) == (th, tw, (th + 2 - 4 - 1) // 2 + 1, tw - 2)


@pytest.mark.parametrize("kernel", [LK.CONV2D, LK.DEPTHWISE])
def test_an_axis_the_profile_did_not_measure_stays_exact(monkeypatch, kernel):
    _bind(monkeypatch)
    assert LK.conv_key_extents(kernel, 35, 41, 3, 3, 1, 1, 1, 1, 1, 1) == (35, 41, 35, 41)
    assert LK.conv_key_extents(kernel, 1, 41, 1, 3, 1, 1, 0, 1, 1, 1) == (1, 50, 1, 50)       # one row: the `W` ladder


@pytest.mark.parametrize("kernel, top_w", [(LK.CONV2D, 50), (LK.DEPTHWISE, 42)])
def test_one_input_row_padded_to_several_output_rows_reads_the_2_d_ladders(monkeypatch, kernel, top_w):
    _bind(monkeypatch, **{**STEPS, B.CONV2D_H: 1, B.DEPTHWISE_H: 1})
    assert LK.conv_key_extents(kernel, 1, 41, 1, 3, 1, 1, 1, 1, 1, 1) == (1, top_w, 3, top_w)


@pytest.mark.parametrize("groups", [1, 8])
@pytest.mark.parametrize("k, s, p, d", [(3, 1, 1, 1), (4, 2, 0, 1), (3, 3, 2, 1), (3, 1, 2, 2)])
def test_every_size_of_a_class_forms_the_key_its_top_forms(monkeypatch, groups, k, s, p, d):
    _bind(monkeypatch, **STEPS)
    for ih, iw in ((33, 41), (40, 45), (48, 50), (35, 43)):
        ((kernel, key),) = _formed(ih, iw, groups=groups, k=k, s=s, p=p, d=d)
        top_h, top_w = (key[1], key[2]) if kernel == LK.DEPTHWISE else (key[2], key[3])
        assert top_h >= ih and top_w >= iw
        assert _formed(top_h, top_w, groups=groups, k=k, s=s, p=p, d=d) == [(kernel, key)]


def _drawn(monkeypatch, kernel, key, dt):
    """The shape of the input `synthesize` draws for `key`, read before anything is allocated."""
    class _Stop(Exception):
        pass

    def first(rng, shape, dtype):
        raise _Stop(tuple(int(n) for n in shape))

    monkeypatch.setattr(H, "spec", first)
    with pytest.raises(_Stop) as stop:
        H.synthesize(kernel, None, key, None, room=H.Room(card=1 << 34), values=False, out_dt=dt)
    return stop.value.args[0]


@pytest.mark.parametrize("groups", [1, 8])
def test_a_key_is_drawn_at_the_top_of_its_class(monkeypatch, groups):
    _bind(monkeypatch, **STEPS)
    ((kernel, key),) = _formed(35, 41, groups=groups)
    assert _drawn(monkeypatch, kernel, key, "fp32") == (1, 8, *((36, 42) if groups == 8 else (48, 50)))


def test_a_class_whose_top_the_matrix_unit_takes_is_drawn_at_its_largest_size_left(monkeypatch):
    """The unit takes 64 output rows and more: of the class 1..16 x 1..10, the largest area under it is 63 (9 x 7)."""
    _bind(monkeypatch, **STEPS)
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda x, w, m, n, kh, kw, unit=None: (x, w) if m >= 64 else None)
    ((kernel, key),) = _formed(3, 9, x=F16)
    assert key[2:4] == (16, 10) and _formed(16, 10, x=F16) == []
    assert H.conv_extents(key, "fp16", "fp16", "fp16") == (9, 7, 9, 7)
    assert _drawn(monkeypatch, kernel, key, "fp16") == (1, 8, 9, 7)
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda x, w, *a: (x, w))
    with pytest.raises(ValueError, match="census defect"):
        H.conv_extents(key, "fp16", "fp16", "fp16")


def test_a_class_whose_top_is_cut_in_bands_is_drawn_at_its_largest_whole_size(monkeypatch):
    _bind(monkeypatch, **STEPS)
    band = 8 * 45 * 50 * 4                                                # 45 rows of the class's 48, at its full width
    monkeypatch.setattr(TS, "conv2d_band_bytes", lambda: band)
    ((kernel, key),) = _formed(40, 50, band=band)
    assert (kernel, key) not in _formed(48, 50, band=band) or len(_formed(48, 50, band=band)) > 1
    assert H.conv_extents(key, "fp32", "fp32", "fp32") == (45, 50, 45, 50)


class _Tensor:
    """What the convolution wrapper reads of a contiguous tensor."""
    device = "cuda:0"

    def __init__(self, shape, dtype=F32):
        self.shape, self.ndim, self.dtype, self.nbx_dtype = tuple(shape), len(shape), dtype, dtype

    def stride(self):
        return tuple(math.prod(self.shape[i + 1:]) for i in range(self.ndim))

    def is_contiguous(self):
        return True

    def contiguous(self):
        return self


@pytest.mark.parametrize("groups", [1, 8])
def test_the_wrapper_launches_with_the_extents_of_the_key_the_census_forms(monkeypatch, groups):
    """The launch carries the true extents, then the four the census keys, on the ladders of the kernel launched."""
    from nbxtensor._impl.ops import conv_wrappers as CW

    seen = []

    class _Spy:
        def __init__(self, name):
            self.name = name

        def __getitem__(self, grid):
            return lambda *args, **kwargs: seen.append((self.name, args))

    _bind(monkeypatch, **STEPS)
    monkeypatch.setattr(CW, "conv2d_forward_kernel", _Spy(LK.CONV2D))
    monkeypatch.setattr(CW, "depthwise_conv2d_kernel", _Spy(LK.DEPTHWISE))
    monkeypatch.setattr(CW._core, "_autotune_headroom_guard", lambda launch: launch)
    monkeypatch.setattr(CW, "set_device", lambda t: None)
    monkeypatch.setattr(CW, "_conv_out_dtype", lambda dtype, contract_half: dtype)
    monkeypatch.setattr(CW._nt, "empty", lambda shape, device, dtype: _Tensor(shape, dtype))
    CW.conv2d_wrapper(_Tensor((1, 8, 35, 41)), _Tensor((8, 8 // groups, 3, 3)), None, (2, 1), (1, 1), 1, False, 0, groups)
    ((name, args),) = seen
    ((kernel, key),) = LK.conv2d_launches(1, 8, 35, 41, 8, 3, 3, 2, 1, 1, 1, 1, 1, groups, F32, F32, F32, 1 << 40)
    assert name == kernel == (LK.DEPTHWISE if groups == 8 else LK.CONV2D)
    if groups == 8:
        assert args[5:9] == (35, 41, 18, 41) and args[9:13] == key[1:5] == (36, 42, 18, 42)
    else:
        assert args[3:10] == (1, 8, 35, 41, 8, 18, 41)
        assert args[10:14] == (*key[2:4], *key[5:7]) == (48, 50, 24, 50)
