"""The methods and properties of `Tensor`, the quantized and fused operations of the first level, `audio` and `vision`
(`_door_core.py` says how a record is written).

A door that takes a host array (`from_numpy`, `resize_bicubic`...) or gives no tensor to compare (an address, a flag, a
quantized weight, an asynchronous copy) is a contract: its check runs the four regimes itself, on the card it is given.
"""
from __future__ import annotations

import math
import os
import tempfile

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor import device as nbx_device, tuning, vision

from _door_core import AsDtype, DoorInfo, DoorSample, values

# ---- inputs --------------------------------------------------------------------------------------------------------

VIEWS = ("float32", "float16", "bfloat16", "int32", "bool")
FLOATS = ("float32", "float16", "bfloat16")
S3 = {"petit": [(2, 3, 5), (1, 7, 3)], "moyen": [(5, 7, 101), (3, 33, 13)], "grand": [(4, 257, 1031)],
      "vide": [(0, 3, 4), (2, 0, 4)]}
S2 = {"petit": [(3, 5), (1, 7)], "moyen": [(33, 65)], "grand": [(1025, 1031)], "vide": [(0, 4), (3, 0)]}
SIZES = {"petit": (3, 5), "moyen": (33, 65), "grand": (1025, 1031), "vide": (0, 4)}      # for the contracts


def _bf16(x: np.ndarray) -> np.ndarray:
    """float32 values rounded to the nearest bfloat16, half to even, as float32."""
    bits = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16 << 16
    return bits.astype(np.uint32).view(np.float32)


def _arr(shape, dtype, start=0, low=-3.0, high=3.0):
    """A sample's operand of `dtype`: a NumPy array, or `AsDtype` of values bfloat16 holds exactly."""
    if dtype == "bfloat16":
        return AsDtype(_bf16(values(shape, "float32", low, high, start)), "bfloat16")
    return values(shape, dtype, low, high, start)


def _np(a):
    """A sample's operand as NumPy: the values of a bfloat16 one in float64, the reference of a bfloat16 result."""
    return a.values.astype(np.float64) if isinstance(a, AsDtype) else a


def _rows(shape):
    return int(np.prod(shape, dtype=np.int64))


def _each(shapes, make_args, ref, dtypes_of_result=None):
    """A builder: one sample per shape of the regime, the door called as `door(x, *make_args(shape))`."""
    def build(regime, dtype):
        out = []
        for i, shape in enumerate(shapes[regime]):
            x = _arr(shape, dtype, 97 * i)
            out.append(DoorSample((x, *make_args(shape)), reference_fn_or_value=lambda a, *e: ref(_np(a), *e)))
        return out
    return build


def _same_values(a, *_):
    return a


def _merge(a, d0, d1):
    return a.reshape(a.shape[:d0] + (a.shape[d0] * a.shape[d1],) + a.shape[d1 + 1:])


def _flat(a, start, end):
    end = end % a.ndim
    return a.reshape(a.shape[:start] + (_rows(a.shape[start:end + 1]),) + a.shape[end + 1:])


def _unfold(a, dim, size, step):
    return np.lib.stride_tricks.sliding_window_view(a, size, axis=dim)[(slice(None),) * (dim % a.ndim) + (slice(None, None, step),)]


def _view_tensor(name, **kw):
    return DoorInfo.tensor("nbxtensor.Tensor", name, dtypes=kw.pop("dtypes", VIEWS), **kw)


# ---- as_strided, views and copies ----------------------------------------------------------------------------------

def _as_strided(regime, dtype):
    cases = {"petit": [(13, (3, 4), (4, 1), 1), (9, (4, 3), (1, 2), 0)], "moyen": [(4_099, (64, 64), (64, 1), 3)],
             "grand": [(1_048_579, (1_024, 1_024), (1_024, 1), 2), (1_048_576, (1_048_570, 7), (1, 1), 0)],
             "vide": [(0, (0, 3), (3, 1), 0), (5, (2, 0), (1, 1), 0)]}[regime]
    out = []
    for n, size, stride, offset in cases:
        x = _arr((n,), dtype, 7)

        def ref(a, size, stride, offset):
            a = _np(a)
            if 0 in size:
                return np.zeros(size, a.dtype)
            return np.lib.stride_tricks.as_strided(a[offset:], size, tuple(s * a.itemsize for s in stride)).copy()
        out.append(DoorSample((x, size, stride, offset), reference_fn_or_value=ref,
                              elements=0 if regime == "vide" else None))
    return out


def _expand(regime, dtype, as_other=False):
    cases = {"petit": [((1, 5), (3, 5)), ((7,), (2, 7)), ((), (4,))], "moyen": [((1, 1, 65), (3, 11, 65))],
             "grand": [((1, 1_031), (1_025, 1_031))], "vide": [((1, 0), (3, 0)), ((0, 1), (0, 4))]}[regime]
    out = []
    for i, (small, big) in enumerate(cases):
        x = _arr(small, dtype, 31 * i)
        args = (x, _arr(big, dtype, 5)) if as_other else (x, *big)
        out.append(DoorSample(args, elements=_rows(big) if regime != "vide" else 0,
                              reference_fn_or_value=lambda a, *rest, big=big: np.broadcast_to(_np(a), big)))
    return out


def _squeeze(regime, dtype):
    out = []
    for i, shape in enumerate(S3[regime]):
        out.append(DoorSample((_arr((1,) + shape, dtype, i), 0), reference_fn_or_value=lambda a, d: _np(a)[0]))
        out.append(DoorSample((_arr(shape + (1,), dtype, i),), reference_fn_or_value=lambda a: np.squeeze(_np(a))))
    return out


def _reshape_as(regime, dtype):
    return [DoorSample((_arr(s, dtype, i), np.zeros((s[0] * s[1], s[2]), np.float32)),
                       reference_fn_or_value=lambda a, o: _np(a).reshape(o.shape)) for i, s in enumerate(S3[regime])]


def _unflatten(regime, dtype):
    shapes = {"petit": [(2, 6), (3, 2, 10)], "moyen": [(4, 260)], "grand": [(1_024, 1_030)],
              "vide": [(0, 6), (2, 0)]}[regime]
    return [DoorSample((_arr(s, dtype, i), -1, (2, s[-1] // 2)),
                       reference_fn_or_value=lambda a, d, sizes: _np(a).reshape(_np(a).shape[:-1] + sizes))
            for i, s in enumerate(shapes)]


def _unbind(regime, dtype):
    shapes = {"petit": [(3, 5), (1, 7, 3)], "moyen": [(4, 3, 101)], "grand": [(3, 4, 87_382)],
              "vide": [(0, 4), (2, 0, 4)]}[regime]
    return [DoorSample((_arr(s, dtype, i), 1 if len(s) == 3 else 0),
                       reference_fn_or_value=lambda a, d: tuple(np.moveaxis(_np(a), d, 0)))
            for i, s in enumerate(shapes)]


# ---- conversions ---------------------------------------------------------------------------------------------------

def _convert(to_dtype, sources=("float32", "float16", "int32")):
    """A builder: operands of each source dtype, the result of the record's dtype `to_dtype`."""
    def build(regime, _label):
        out = []
        for i, shape in enumerate(S3[regime]):
            for j, source in enumerate(sources):
                x = _arr(shape, source, 13 * i + j)
                out.append(DoorSample((x,), reference_fn_or_value=lambda a: _cast(_np(a), to_dtype)))
        return out
    return build


def _cast(a, to_dtype):
    if to_dtype == "bfloat16":
        return _bf16(a.astype(np.float32)).astype(np.float64)
    if to_dtype == "bool":
        return a != 0
    wide = np.dtype(to_dtype)
    return a.astype(wide) if wide.kind in "iub" else a.astype(wide).astype(np.float64)


def _to(regime, label):
    out = []
    for i, shape in enumerate(S3[regime]):
        x = _arr(shape, "float32", i)
        out.append(DoorSample((x, label), reference_fn_or_value=lambda a, d: _cast(a, d)))
        out.append(DoorSample((x,), {"dtype": label}, reference_fn_or_value=lambda a, dtype: _cast(a, dtype)))
        out.append(DoorSample((x, _arr((2,), label, 3)), reference_fn_or_value=lambda a, o: _cast(a, label)))
    return out


def _type_as(regime, label):
    return [DoorSample((_arr(s, "float32", i), _arr((3,), label, 1)),
                       reference_fn_or_value=lambda a, o: _cast(a, label)) for i, s in enumerate(S3[regime])]


def _bits(regime, dtype):
    width = {"float32": np.int32, "float16": np.int16, "bfloat16": np.int16, "int32": np.int32, "bool": np.bool_}
    out = []
    for i, s in enumerate(S3[regime]):
        x = _arr(s, dtype, i)

        def ref(a):
            if isinstance(a, AsDtype):
                return (a.values.view(np.uint32) >> 16).astype(np.uint16).view(np.int16)
            return a.view(width[a.dtype.name]) if a.dtype != np.bool_ else a
        out.append(DoorSample((x,), reference_fn_or_value=ref))
    return out


def _copy_(regime, label):
    out = []
    for i, s in enumerate(S3[regime]):
        dst = np.zeros(s, np.float32) if label == "bfloat16" else np.zeros(s, label)
        dst = AsDtype(dst, "bfloat16") if label == "bfloat16" else dst
        for source in ("float32", "int32"):
            src = _arr(s[-1:], source, 11 * i)
            out.append(DoorSample((dst, src), reference_fn_or_value=lambda d, a: _cast(np.broadcast_to(a, _np(d).shape), label)))
    return out


def _fill_(regime, label):
    value = {"bool": True, "int32": -2}.get(label, 2.5)
    return [DoorSample((_arr(s, label, i), value), reference_fn_or_value=lambda a, v: np.full(_np(a).shape, v).astype(
        np.bool_ if label == "bool" else np.int32 if label == "int32" else np.float64)) for i, s in enumerate(S3[regime])]


def _zero_(regime, label):
    return [DoorSample((_arr(s, label, i),), reference_fn_or_value=lambda a: np.zeros(_np(a).shape).astype(
        np.bool_ if label == "bool" else np.int32 if label == "int32" else np.float64)) for i, s in enumerate(S3[regime])]


def _new_full(fill):
    def build(regime, label):
        kind = np.bool_ if label == "bool" else np.int32 if label == "int32" else np.float64
        return [DoorSample((_arr(s, label, i), s), reference_fn_or_value=lambda a, size: np.full(size, fill).astype(kind))
                for i, s in enumerate(S3[regime])]
    return build


def _saturated(regime, label):
    out = [DoorSample((_arr(s, label, i), "float16"), reference_fn_or_value=lambda a, d: _np(a).astype(np.float64))
           for i, s in enumerate(S3[regime])]
    if regime == "petit" and label in ("float32", "float64"):
        for big in (1e6, -7e4, 6e4):
            kept = float(np.clip(big, -65504.0, 65504.0))
            out.append(DoorSample((np.full((1,), big, label), "float16"), reference_fn_or_value=np.array([kept])))
    return out


def _complex(regime, label, to_real):
    shapes = {"petit": [(2,), (7, 2), (3, 5, 2)], "moyen": [(1_031, 2), (5, 7, 101, 2)], "grand": [(1_048_583, 2)],
              "vide": [(0, 2), (2, 0, 4, 2)]}[regime]
    real = "float64" if label == "complex128" else "float32"
    out = []
    for i, s in enumerate(shapes):
        pairs = values(s, real, start=i)
        if to_real:
            z = np.asarray(pairs[..., 0] + 1j * pairs[..., 1]).astype(label)
            out.append(DoorSample((z,), reference_fn_or_value=lambda z: np.stack([z.real, z.imag], -1)))
        else:
            out.append(DoorSample((pairs,), reference_fn_or_value=lambda p: (p[..., 0] + 1j * p[..., 1]).astype(label)))
    return out


def _part(regime, label, imaginary):
    out = []
    for i, s in enumerate(S3[regime]):
        real = "float64" if label == "complex128" else "float32"
        z = (values(s, real, start=i) + 1j * values(s, real, start=i + 50)).astype(label)
        out.append(DoorSample((z,), reference_fn_or_value=lambda z: z.imag.copy() if imaginary else z.real.copy()))
    return out


# ---- the contracts of Tensor ---------------------------------------------------------------------------------------

def _where(device):
    return "cpu" if device is None else device


def _four(device, dtype="float32"):
    """(regime, values, tensor) of the four regimes, the tensor on the card."""
    for regime, shape in SIZES.items():
        a = values(shape, dtype, start=3)
        yield regime, a, nt.Tensor.from_numpy(a, device=_where(device))


def _shape_numbers(device):
    for regime, a, t in _four(device):
        assert t.shape == a.shape and t.ndim == a.ndim == t.dim(), regime
        assert t.numel() == a.size and t.nbytes() == a.nbytes and t.element_size() == a.itemsize, regime
        assert t.size() == a.shape and t.size(1) == a.shape[1] and t.size(-2) == a.shape[0], regime
        assert t.stride() == (a.shape[1], 1) and t.stride(0) == a.shape[1], regime
        turned = t.transpose(0, 1)
        assert turned.shape == a.shape[::-1] and turned.stride() == (1, a.shape[1]), regime


def _dtypes(device):
    names = {"float32": "fp32", "float16": "fp16", "int32": "int32", "bool": "uint8", "int64": "int64"}
    for name, code in names.items():
        t = nt.Tensor.from_numpy(values((3, 5), name), device=_where(device))
        assert t.nbx_dtype.name.rstrip("_") == name and str(t.dtype) == code, (name, t.dtype)
        assert t.is_floating_point() == name.startswith("float") and not t.is_complex()
    z = nt.Tensor.from_numpy(np.ones(3, np.complex64), device=_where(device))
    assert z.is_complex() and not z.is_floating_point()
    assert nt.Tensor.from_numpy(values((3,), "float32"), device=_where(device)).bfloat16().is_floating_point()


def _where_it_lives(device):
    for regime, a, t in _four(device):
        host = t.to_host()
        assert host.is_cpu and host.device.kind == "cpu" and not host.is_pinned, regime
        if device is not None:
            assert not t.is_cpu and t.device.kind in ("cuda", "metal", "rocm") and t.device.index == device, regime
            assert not t.is_pinned, regime


def _layout_flags(device):
    for regime, a, t in _four(device):
        assert t.is_contiguous() and not t.is_view() and not t.is_expanded() and t.spans_densely(), regime
        turned = t.transpose(0, 1)
        assert turned.is_view() and turned.spans_densely() and not turned.is_expanded(), regime
        assert turned.is_contiguous() == (min(a.shape) <= 1 or a.size == 0), regime
        if a.shape[0] > 0:
            wide = t[:1].expand(4, a.shape[1])
            assert wide.is_expanded() == (a.shape[1] > 0) and wide.is_view(), regime
            assert not wide.spans_densely() or a.shape[1] == 0, regime
        if a.shape[1] > 1:
            assert not t[:, 1:].spans_densely() or a.shape[0] <= 1, regime


def _addresses(device):
    for regime, a, t in _four(device):
        assert isinstance(t.data_ptr(), int) and t.storage_address() == t.data_ptr(), regime
        if a.shape[0] > 1 and a.shape[1] > 0:
            row = t[1:]
            assert row.data_ptr() == t.data_ptr() + a.shape[1] * a.itemsize, regime
            assert row.storage_address() == t.storage_address(), regime
        address, kind, index, dt, shape, strides = t.memory_layout()
        assert (address, shape, strides) == (t.data_ptr(), a.shape, t.stride()) and dt == t.nbx_dtype, regime
        assert (kind, index) == (t.device.kind, t.device.index), regime
    host = nt.Tensor.from_numpy(values((3,), "float32"), device="cpu")
    assert host.memory_layout()[1:3] == ("cpu", 0)


def _sharing(device):
    for regime, a, t in _four(device):
        other = nt.Tensor.from_numpy(a, device=_where(device))
        view = t.view(a.shape)
        assert t.shares_storage(view) and t.is_same_memory(view), regime
        assert not t.is_same_memory(t.transpose(0, 1)) or min(a.shape) <= 1, regime
        assert t.shares_storage(t.transpose(0, 1)), regime
        if a.size:                  # two allocations of nothing start at one address: the doors say so of them
            assert not t.shares_storage(other) and not t.is_same_memory(other), regime


def _same_bits(device):
    for regime, a, t in _four(device):
        copy = nt.Tensor.from_numpy(a.copy(), device=_where(device))
        assert t.same_bits(copy), regime
        if a.size:
            b = a.copy()
            b.flat[-1] = -b.flat[-1] if b.flat[-1] != 0 else 1.0
            assert not t.same_bits(nt.Tensor.from_numpy(b, device=_where(device))), regime
        assert not t.same_bits(copy.half()), regime
    zeros = [nt.Tensor.from_numpy(np.array([v], np.float32), device=_where(device)) for v in (0.0, -0.0, np.nan)]
    assert not zeros[0].same_bits(zeros[1]) and zeros[2].same_bits(zeros[2].clone())


def _item(device):
    where = _where(device)
    assert nt.Tensor.from_numpy(np.array(2.5, np.float32), device=where).item() == 2.5
    assert nt.Tensor.from_numpy(np.array([-7], np.int64), device=where).item() == -7
    assert nt.Tensor.from_numpy(np.array(True), device=where).item() is True
    assert nt.Tensor.from_numpy(np.array(1 - 2j, np.complex64), device=where).item() == 1 - 2j
    assert isinstance(nt.Tensor.from_numpy(np.array([3], np.int32), device=where).item(), int)
    with pytest.raises(ValueError, match="one element"):
        nt.Tensor.from_numpy(np.ones(2, np.float32), device=where).item()


def _numpy(device):
    for name in ("float32", "float16", "int32", "int64", "bool", "uint8"):
        for regime, shape in SIZES.items():
            a = values(shape, name, start=9)
            got = nt.Tensor.from_numpy(a, device=_where(device)).numpy()
            assert isinstance(got, np.ndarray) and got.dtype == a.dtype, (name, regime)
            np.testing.assert_array_equal(got, a)
    turned = nt.Tensor.from_numpy(values((33, 65), "float32"), device=_where(device)).transpose(0, 1)
    np.testing.assert_array_equal(turned.numpy(), values((33, 65), "float32").T)


def _host_view(device):
    for regime, a, t in _four(device):
        host = t.to_host()
        seen = host.host_view()
        assert isinstance(seen, np.ndarray) and seen.shape == a.shape, regime
        np.testing.assert_array_equal(seen, a)
        if a.size:
            seen.flat[0] = 41.0
            assert host.numpy().flat[0] == 41.0, regime
        if device is not None:
            try:
                direct = t.host_view()
            except (RuntimeError, ValueError) as exc:     # a card whose memory the host does not read names it
                assert "host" in str(exc), exc
            else:
                np.testing.assert_array_equal(direct, a)


def _from_numpy(device):
    for name in ("float32", "float16", "int64", "int8", "bool", "complex64"):
        for regime, shape in SIZES.items():
            a = values(shape, "float32", start=2).astype(name)
            t = nt.Tensor.from_numpy(a, device=_where(device))
            assert t.shape == a.shape and t.nbx_dtype.name.rstrip("_") == name, (name, regime)
            np.testing.assert_array_equal(t.numpy(), a)
    bits = _bf16(values((7,), "float32")).view(np.uint32)
    wrapped = nt.Tensor.from_numpy((bits >> 16).astype(np.uint16), dtype="bfloat16", device=_where(device))
    np.testing.assert_array_equal(wrapped.float().numpy(), _bf16(values((7,), "float32")))
    with pytest.raises(ValueError, match="bytes per element"):
        nt.Tensor.from_numpy(np.ones(3, np.float32), dtype="float16", device=_where(device))
    with pytest.raises(TypeError, match="no NBX"):
        nt.Tensor.from_numpy(np.array(["ab", "cd"], "S4"), device=_where(device))


def _from_numpy_as(device):
    for regime, shape in SIZES.items():
        a = values(shape, "float64", start=4)
        for name in ("float32", "float16", "bfloat16", "int32"):
            t = nt.Tensor.from_numpy_as(a, name, device=_where(device))
            assert t.shape == a.shape and t.nbx_dtype.name.rstrip("_") == name, (name, regime)
            got = (t.float() if name == "bfloat16" else t).numpy()
            np.testing.assert_array_equal(got, _cast(a.astype(np.float32), name))


def _empty_host(device):
    for regime, shape in SIZES.items():
        for pinned in ((False, True) if device is not None else (False,)):
            t = nt.Tensor.empty_host(shape, "float32", pinned=pinned)
            assert t.is_cpu and t.shape == shape and t.nbx_dtype.name == "float32" and t.is_pinned == pinned, regime
            t.copy_(nt.Tensor.from_numpy(values(shape, "float32"), device="cpu"))
            np.testing.assert_array_equal(t.numpy(), values(shape, "float32"))


def _pin_host(device):
    for regime, a, t in _four(device):
        host = t.to_host()
        pinned = host.pin_host()
        assert pinned.is_cpu and pinned.is_pinned and pinned.pin_host() is pinned, regime
        np.testing.assert_array_equal(pinned.numpy(), a)
        with pytest.raises((RuntimeError, ValueError)):
            t.pin_host()


def _from_raw(device):
    for regime, a, t in _four(device):
        raw = nt.Tensor.from_raw(t.data_ptr(), tuple(t.shape), t.nbx_dtype, device_idx=t.device.index, base=t)
        assert raw.shape == a.shape and raw.data_ptr() == t.data_ptr() and raw.shares_storage(t), regime
        np.testing.assert_array_equal(raw.numpy(), a)
        assert not raw.is_view() and nt.Tensor.from_raw(t.data_ptr(), tuple(t.shape), t.nbx_dtype,
                                                        device_idx=t.device.index, base=t, is_view=True).is_view()


def _new_empty(device):
    for regime, a, t in _four(device):
        for like in (t, t.half()):
            made = like.new_empty(a.shape)
            assert made.shape == a.shape and made.nbx_dtype == like.nbx_dtype and made.device == like.device, regime
            assert not made.shares_storage(like) or a.size == 0, regime
        assert t.new_empty(list(a.shape), dtype="int32").nbx_dtype.name == "int32"


def _new_tensor(device):
    for regime, a, t in _four(device):
        for like in (t, t.half(), t.int()):
            made = like.new_tensor(a)
            assert made.nbx_dtype == like.nbx_dtype and made.device == like.device and made.shape == a.shape, regime
            np.testing.assert_array_equal(made.float().numpy(), _cast(a, made.nbx_dtype.name.rstrip("_")))
    assert t.new_tensor([1, 2, 3]).shape == (3,)


def _to_device_async(device):
    for regime, a, t in _four(device):
        pinned = t.to_host(pinned=True)
        back = pinned.to_device_async(device)
        nbx_device.synchronize()
        assert not back.is_cpu and back.device == t.device, regime
        np.testing.assert_array_equal(back.numpy(), a)
        assert t.to_device_async(device) is t, regime


def _to_host_async(device):
    for regime, a, t in _four(device):
        for pinned in (True, False):
            host = t.to_host_async(pinned=pinned)
            nbx_device.synchronize()
            assert host.is_cpu and host.is_pinned == pinned, regime
            np.testing.assert_array_equal(host.numpy(), a)


# ---- quantized weights ---------------------------------------------------------------------------------------------

_QUANT_SIZES = {"petit": (4, 64), "moyen": (96, 128), "grand": (1_024, 1_024), "vide": (0, 64)}


def _hadamard(w, group):
    """The normalised Walsh-Hadamard transform of each group of `group` columns, by its matrix."""
    h = np.ones((1, 1))
    while h.shape[0] < group:
        h = np.block([[h, h], [h, -h]])
    return (w.reshape(w.shape[0], w.shape[1] // group, group) @ h / math.sqrt(group)).reshape(w.shape)


def _dequant_reference(w, mode, group):
    """What the stored codes of `w` give back, by the formula `docs/API.md` writes."""
    w = w.astype(np.float32)
    if mode == "int8":
        scale = np.maximum(np.abs(w).max(axis=1, keepdims=True, initial=0.0) / np.float32(127.0), 1e-8).astype(np.float32)
        return np.clip(np.rint(w / scale), -127, 127).astype(np.float64) * scale
    hadamard = mode == "int4_hadamard"
    v = _hadamard(w.astype(np.float64), group).astype(np.float32) if hadamard else w
    g = v.reshape(v.shape[0], v.shape[1] // group, group)
    scale = np.maximum(np.abs(g).max(axis=2, keepdims=True, initial=0.0) / np.float32(7.0), 1e-8).astype(np.float32)
    rec = (np.clip(np.rint(g / scale), -8, 7).astype(np.float64) * scale).reshape(v.shape)
    return _hadamard(rec, group) if hadamard else rec


def _codes_close(got, w, mode, rtol=0.0):
    """`got` is what the codes of `w` give back: each element within its rounding, a code one step off only where
    the quotient lies on the half between two codes (computed once in float32 by the library, once in float64 here)."""
    due = _dequant_reference(w, mode, 64)
    coded = _hadamard(w.astype(np.float64), 64) if mode == "int4_hadamard" else w
    step = np.abs(coded).max(axis=1, keepdims=True, initial=0.0) / (127.0 if mode == "int8" else 7.0)
    gap = np.abs(got - due)
    assert got.shape == due.shape and np.all(gap <= rtol * np.abs(due) + 1.001 * step + 1e-7), mode
    off = gap > rtol * np.abs(due) + 1e-6 * step + 1e-7
    share = off.mean() if off.size else 0.0
    assert share <= (2e-2 if mode == "int4_hadamard" else 1e-3), (mode, share)


def _parse_weight_quant_mode(device):
    for given, due in ((None, ("none", False)), ("", ("none", False)), (" None ", ("none", False)),
                       ("INT8", ("int8", False)), ("int4", ("int4", False)), ("int4_hadamard", ("int4", True))):
        assert nt.parse_weight_quant_mode(given) == due, given
    for refused, says in (("int2", "2-bit"), ("2-bit", "2-bit"), ("fp8", "unsupported")):
        with pytest.raises(ValueError, match=says):
            nt.parse_weight_quant_mode(refused)


def _quantize_weight_2d(device):
    where = _where(device)
    for regime, shape in _QUANT_SIZES.items():
        w = values(shape, "float32", -1.0, 1.0)
        for mode in ("none", "int8", "int4", "int4_hadamard"):
            for given in (w, nt.Tensor.from_numpy(w, device=where)):
                qw = nt.quantize_weight_2d(given, mode, group_size=64)
                assert isinstance(qw, nt.QuantizedWeight) and qw.orig_shape == shape, (regime, mode)
                assert qw.mode == mode.split("_")[0] and qw.hadamard == mode.endswith("hadamard"), (regime, mode)
                assert qw.data.is_cpu == (given is w or device is None), (regime, mode)
                if mode != "none":
                    _codes_close(nt.dequantize_weight_2d(qw, out_dtype="float32").numpy(), w, mode)
    with pytest.raises(ValueError, match="2D"):
        nt.quantize_weight_2d(np.ones(8, np.float32))
    with pytest.raises(ValueError, match="int4"):
        nt.quantize_weight_2d(np.ones((2, 96), np.float32), "int4", group_size=64)
    with pytest.raises(ValueError, match="hadamard"):
        nt.quantize_weight_2d(np.ones((2, 64), np.float32), "int8", hadamard=True)


def _dequantize_weight_2d(device):
    where = _where(device)
    for regime, shape in _QUANT_SIZES.items():
        w = values(shape, "float32", -1.0, 1.0, start=5)
        for mode in ("int8", "int4", "int4_hadamard"):
            due = _dequant_reference(w, mode, 64)
            qw = nt.quantize_weight_2d(nt.Tensor.from_numpy(w, device=where), mode)
            for out_dtype, rtol in (("float32", 0.0), ("float16", 1e-3), ("bfloat16", 8e-3)):
                got = nt.dequantize_weight_2d(qw, out_dtype=out_dtype)
                assert got.shape == shape and got.nbx_dtype.name == out_dtype, (regime, mode, out_dtype)
                _codes_close(got.float().numpy(), w, mode, rtol)
            turned = nt.dequantize_weight_2d(qw.with_pretransposed())          # a pretransposed weight gives [K, N]
            _codes_close(turned.numpy().T, w, mode)
            assert due.shape == shape
    with pytest.raises(ValueError, match="out_dtype"):
        nt.dequantize_weight_2d(nt.quantize_weight_2d(np.ones((2, 64), np.float32)), out_dtype="int32")


def _save_load(device):
    where = _where(device)
    with tempfile.TemporaryDirectory() as folder:
        for regime, shape in _QUANT_SIZES.items():
            w = values(shape, "float16", -1.0, 1.0, start=8)
            for mode in ("none", "int8", "int4", "int4_hadamard"):
                qw = nt.quantize_weight_2d(nt.Tensor.from_numpy(w, device=where), mode)
                path = nt.save_quantized_weight(qw, os.path.join(folder, regime, f"{mode}.nbxq"))
                assert os.path.isfile(path) and not [n for n in os.listdir(path.parent) if n.endswith(".tmp")]
                back = nt.load_quantized_weight(path, device=where)
                assert (back.mode, back.orig_shape, back.orig_dtype, back.hadamard, back.group_size) == \
                    (qw.mode, qw.orig_shape, qw.orig_dtype, qw.hadamard, qw.group_size), (regime, mode)
                np.testing.assert_array_equal(back.data.numpy(), qw.data.numpy())
                assert (back.scale is None) == (qw.scale is None), (regime, mode)
                if qw.scale is not None:
                    np.testing.assert_array_equal(back.scale.numpy(), qw.scale.numpy())
        bad = os.path.join(folder, "bad.nbxq")
        with open(bad, "wb") as fh:
            fh.write(b"NOPE" * 4)
        with pytest.raises(ValueError, match="magic"):
            nt.load_quantized_weight(bad)


def _quantized_record(device):
    """What a weight says of itself, and its two layouts, on the host as on a card."""
    place = "cpu" if device is None else device
    data, scale = np.arange(-12, 12, dtype=np.int8).reshape(4, 6), values((4, 3), "float32", 0.1, 1.0, start=23)
    kept = nt.QuantizedWeight("int8", nt.tensor(data, device=place), nt.tensor(scale, device=place), (4, 6), nt.DType.float16)
    assert (kept.mode, kept.orig_shape, kept.orig_dtype) == ("int8", (4, 6), nt.DType.float16)
    assert (kept.group_size, kept.hadamard, kept.pretransposed) == (64, False, False)
    assert kept.nbytes_total() == data.nbytes + scale.nbytes == 24 + 48
    turned = kept.with_pretransposed()
    assert turned.pretransposed and not kept.pretransposed and turned.orig_shape == (4, 6)
    assert np.array_equal(turned.data.numpy(), data.T) and np.array_equal(turned.scale.numpy(), scale.T)
    assert turned.with_pretransposed(True) is turned
    back = turned.with_pretransposed(False)
    assert np.array_equal(back.data.numpy(), data) and np.array_equal(back.scale.numpy(), scale) and not back.pretransposed
    host = turned.to("cpu")
    assert host.data.is_cpu and host.scale.is_cpu and host.pretransposed and np.array_equal(host.data.numpy(), data.T)
    whole = nt.QuantizedWeight("none", nt.tensor(scale, device=place), None, (4, 3), nt.DType.float32, 32, True, True)
    assert whole.nbytes_total() == scale.nbytes and whole.to("cpu").scale is None
    assert (whole.group_size, whole.hadamard, whole.to("cpu").group_size, whole.to("cpu").hadamard) == (32, True, 32, True)
    weight = values((64, 128), "float32", start=24)
    for mode in ("int8", "int4", "int4_hadamard"):                                       # the same weight, as it is stored
        made = nt.quantize_weight_2d(nt.tensor(weight, device=place), mode)
        assert type(made) is nt.QuantizedWeight and made.nbytes_total() < weight.nbytes
        straight = nt.dequantize_weight_2d(made).numpy()
        assert np.array_equal(nt.dequantize_weight_2d(made.with_pretransposed()).numpy(), straight.T)


def _quantized_weight(device):
    """A weight of each mode multiplies, through the three quantized products, as its dequantized values do."""
    _quantized_record(device)
    if device is None:                                                                   # the products need a card
        return
    where = _where(device)
    for regime, (n, k) in _QUANT_SIZES.items():
        w = values((n, k), "float32", -1.0, 1.0, start=1)
        x = values((5, k), "float32", start=2)
        bias = values((n,), "float32", start=3)
        for mode in ("none", "int8", "int4", "int4_hadamard"):
            qw = nt.quantize_weight_2d(nt.Tensor.from_numpy(w, device=where), mode)
            assert qw.nbytes_total() == qw.data.nbytes() + (qw.scale.nbytes() if qw.scale is not None else 0)
            dense = w.astype(np.float64) if mode == "none" else _dequant_reference(w, mode, 64)
            xt, bt = nt.Tensor.from_numpy(x, device=where), nt.Tensor.from_numpy(bias, device=where)
            for weight in (qw, qw.with_pretransposed()):
                tol = dict(rtol=2e-3, atol=2e-3 * math.sqrt(k))
                np.testing.assert_allclose(nt.quantized_linear(xt, weight).numpy(), x @ dense.T, **tol)
                np.testing.assert_allclose(nt.quantized_linear(xt, weight, bt).numpy(), x @ dense.T + bias, **tol)
                np.testing.assert_allclose(nt.quantized_matmul(xt, weight).numpy(), x @ dense.T, **tol)
                np.testing.assert_allclose(nt.quantized_addmm(bt, xt, weight).numpy(), x @ dense.T + bias, **tol)
            with pytest.raises(ValueError, match="device mismatch"):
                nt.quantized_linear(nt.Tensor.from_numpy(x, device="cpu"), qw)


def _dense_product(kind):
    """A builder of `quantized_linear` / `quantized_matmul` / `quantized_addmm` with a dense weight."""
    shapes = {"petit": [(3, 8, 5), (1, 1, 1)], "moyen": [(64, 33, 40)], "grand": [(1_024, 1_024, 1_030)],
              "vide": [(0, 8, 5), (4, 0, 6), (4, 8, 0)]}

    def build(regime, dtype):
        rtol = {"float32": 2e-5, "float16": 2e-3, "bfloat16": 1.6e-2}[dtype]
        decode = tuning.launch_keys().declared_decode_rows()
        out = []
        for i, (m, k, n) in enumerate(shapes[regime]):
            x = _arr((m, k), dtype, i, -1.0, 1.0)
            w = _arr((k, n) if kind == "matmul" else (n, k), dtype, i + 7, -1.0, 1.0)
            b = _arr((n,), dtype, i + 11, -1.0, 1.0)
            tol = dict(rtol=rtol, atol=rtol * math.sqrt(max(k, 1)))
            # a half product of at most `declared_decode_rows()` rows keeps its float32 store (`docs/API.md`)
            wide = dtype != "float32" and m <= decode
            ref = (lambda f: (lambda *a: f(*a).astype(np.float32))) if wide else (lambda f: f)
            if kind == "matmul":
                out.append(DoorSample((x, w), reference_fn_or_value=ref(lambda x, w: _np(x).astype(float) @ _np(w)), **tol))
            elif kind == "linear":
                out.append(DoorSample((x, w), reference_fn_or_value=ref(lambda x, w: _np(x).astype(float) @ _np(w).T), **tol))
                out.append(DoorSample((x, w, b), reference_fn_or_value=ref(lambda x, w, b: _np(x).astype(float) @ _np(w).T
                                      + _np(b)), **tol))
            else:
                wt = _arr((k, n), dtype, i + 7, -1.0, 1.0)
                out.append(DoorSample((b, x, wt), reference_fn_or_value=ref(lambda b, x, w: _np(x).astype(float) @ _np(w)
                                      + _np(b)), **tol))
        return out
    return build


# ---- fused operations ----------------------------------------------------------------------------------------------

_FUSED = {"petit": [(1,), (7,), (3, 21)], "moyen": [(1_025,), (5, 7, 101)], "grand": [(1_048_579,)],
          "vide": [(0,), (2, 0, 4)]}
_TOL = {"float32": (2e-6, 1e-6), "float16": (2e-3, 1e-3), "bfloat16": (1.6e-2, 8e-3)}


def _f64(a):
    return _np(a).astype(np.float64)


def _silu(g):
    return g / (1.0 + np.exp(-g))


def _gelu(g, approximate):
    if approximate == "tanh":
        return 0.5 * g * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (g + 0.044715 * g ** 3)))
    erf = np.vectorize(math.erf, otypes=[np.float64])
    return 0.5 * g * (1.0 + erf(g / math.sqrt(2.0)))


def _glu(act):
    def build(regime, dtype):
        rtol, atol = _TOL[dtype]
        out = []
        for i, s in enumerate(_FUSED[regime]):
            gate, up = _arr(s, dtype, i), _arr(s, dtype, i + 500)
            if act == "swiglu":
                out.append(DoorSample((gate, up), reference_fn_or_value=lambda g, u: _silu(_f64(g)) * _f64(u),
                                      rtol=rtol, atol=atol))
            else:
                for approximate in ("none", "tanh"):
                    out.append(DoorSample((gate, up), {"approximate": approximate}, rtol=rtol, atol=atol,
                                          reference_fn_or_value=lambda g, u, approximate:
                                          _gelu(_f64(g), approximate) * _f64(u)))
        if regime == "petit":
            out.append(DoorSample((_arr((3,), dtype), _arr((4,), dtype)), expected_error=(ValueError, "shape")))
        return out
    return build


def _rms_norm(regime, dtype):
    shapes = {"petit": [(1, 1), (3, 21), (2, 3, 7)], "moyen": [(8, 1_025), (5, 7, 101)], "grand": [(256, 4_099)],
              "vide": [(0, 64), (2, 0, 16)]}[regime]
    rtol, atol = _TOL[dtype]
    out = []
    for i, s in enumerate(shapes):
        x, r, w = _arr(s, dtype, i), _arr(s, dtype, i + 300), _arr(s[-1:], dtype, i + 600, 0.5, 1.5)

        def ref(x, r, w=None, eps=1e-6):
            h = _f64(x) + _f64(r)
            h = _np(_arr_like(h, x))
            norm = h / np.sqrt((h * h).mean(axis=-1, keepdims=True) + eps) if h.shape[-1] else h
            return (norm * _f64(w) if w is not None else norm), h
        out.append(DoorSample((x, r, w), reference_fn_or_value=ref, rtol=rtol, atol=atol))
        out.append(DoorSample((x, r), {"eps": 1e-5}, reference_fn_or_value=ref, rtol=rtol, atol=atol))
    return out


def _arr_like(h, like):
    """`h` rounded to the dtype of the operand `like`: the residual sum the kernel stores."""
    if isinstance(like, AsDtype):
        return AsDtype(_bf16(h.astype(np.float32)).astype(np.float64), "bfloat16")
    return h.astype(like.dtype).astype(np.float64)


def _adaln(regime, dtype):
    shapes = {"petit": [((2, 5), (2, 5)), ((2, 3, 7), (7,))], "moyen": [((4, 9, 65), (4, 1, 65))],
              "grand": [((2, 512, 1_031), (2, 1_031))], "vide": [((2, 0, 8), (2, 8)), ((3, 0), (3, 0))]}[regime]
    rtol, atol = _TOL[dtype]
    out = []
    for i, (xs, ms) in enumerate(shapes):
        x, scale, shift = _arr(xs, dtype, i), _arr(ms, dtype, i + 40, -0.5, 0.5), _arr(ms, dtype, i + 80)

        def ref(x, scale, shift):
            s = _f64(scale)
            s = s.reshape(s.shape[:1] + (1,) * (_np(x).ndim - s.ndim) + s.shape[1:]) if s.ndim > 1 else s
            h = _f64(shift).reshape(s.shape)
            return _f64(x) * (1.0 + s) + h
        out.append(DoorSample((x, scale, shift), reference_fn_or_value=ref, rtol=rtol, atol=atol * 4))
    return out


# ---- audio and vision ----------------------------------------------------------------------------------------------

_HANN = {"lowpass_filter_width": 6, "rolloff": 0.99, "method": "sinc_interp_hann"}


def _sound(length, dtype, channels=()):
    """Two tones and a little noise, each channel at its own loudness."""
    n = np.arange(length, dtype=np.float64)
    wave = 0.3 * np.sin(n * 0.21) + 0.2 * np.sin(n * n * 1e-7 + 0.5) + 0.05 * values((length,), "float64", -1, 1)
    if channels:
        wave = wave * (1.0 + 0.1 * np.arange(_rows(channels))).reshape(channels + (1,))
    return np.ascontiguousarray(wave).astype(dtype)


def _resample_by_definition(x, source_rate, target_rate, zeros=6, rolloff=0.99, **_):
    x = _f64(x)
    common = math.gcd(source_rate, target_rate)
    s, t = source_rate // common, target_rate // common
    cutoff = min(s, t) * rolloff
    length = x.shape[-1]
    out = np.zeros(x.shape[:-1] + (math.ceil(np.float32(t * length / s)),))
    reach = math.ceil(zeros * s / cutoff) + 1
    j = np.arange(out.shape[-1])
    for lo in range(0, len(j), 65_536):
        jj = j[lo:lo + 65_536]
        k = (jj * s) // t
        k = k[:, None] + np.arange(-reach, reach + s + 1)[None]
        inside = (k >= 0) & (k < length)
        tt = np.clip((k / s - jj[:, None] / t) * cutoff, -zeros, zeros)
        weight = np.where(inside, np.sinc(tt) * np.cos(tt * np.pi / zeros / 2) ** 2 * cutoff / s, 0.0)
        out[..., lo:lo + 65_536] = (x[..., np.clip(k, 0, max(length - 1, 0))] * weight).sum(-1)
    return out.astype(np.float32)


def _resample(regime, dtype):
    cases = {"petit": [((7,), 48_000, 16_000), ((2, 31), 16_000, 24_000)], "moyen": [((3_001,), 44_100, 16_000),
             ((2, 2_000), 22_050, 16_000)], "grand": [((1_048_583,), 24_000, 16_000)],
             "vide": [((0,), 44_100, 16_000), ((2, 0), 8_000, 16_000)]}[regime]
    out = []
    for shape, source, target in cases:
        x = _sound(shape[-1], dtype, shape[:-1])
        out.append(DoorSample((x, source, target), dict(_HANN), rtol=1e-4, atol=1e-5,
                              reference_fn_or_value=lambda x, s, t, **kw: _resample_by_definition(x, s, t)))
    if regime == "petit":
        same = _sound(9, dtype)
        out.append(DoorSample((same, 16_000, 16_000), dict(_HANN), reference_fn_or_value=lambda x, s, t, **kw: x.copy()))
        out.append(DoorSample((_sound(9, dtype), 16_000, 8_000), dict(_HANN, rolloff=1.5),
                              expected_error=(ValueError, "rolloff")))
    return out


def _mel_by_definition(x, *, sample_rate, n_fft, win_length, hop_length, n_mels, f_min, f_max):
    x = _f64(x)
    half = n_fft // 2
    window = np.zeros(n_fft)
    left = (n_fft - win_length) // 2
    window[left:left + win_length] = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(win_length) / win_length)
    mel = lambda f: 1127.0 * np.log1p(np.asarray(f, np.float64) / 700.0)
    corners = 700.0 * np.expm1(np.linspace(mel(f_min), mel(f_max), n_mels + 2) / 1127.0)
    freqs = np.linspace(0, sample_rate // 2, half + 1)
    tri = np.stack([np.maximum(0, np.minimum((freqs - corners[m]) / (corners[m + 1] - corners[m]),
                                             (corners[m + 2] - freqs) / (corners[m + 2] - corners[m + 1])))
                    for m in range(n_mels)])
    flat = x.reshape(-1, x.shape[-1])
    frames_n = 1 + (x.shape[-1] + 2 * half - n_fft) // hop_length
    out = np.empty((flat.shape[0], n_mels, frames_n))
    for row, sound in zip(out, flat):
        padded = np.pad(sound, half, mode="reflect")
        frames = np.stack([padded[f * hop_length:f * hop_length + n_fft] for f in range(frames_n)])
        row[:] = (tri @ (np.abs(np.fft.rfft(frames * window, axis=1)) ** 2).T)
    return out.reshape(x.shape[:-1] + (n_mels, frames_n)).astype(np.float32)


def _mel_spectrogram(regime, dtype):
    opts = dict(sample_rate=16_000, n_fft=32, win_length=24, hop_length=8, n_mels=10, f_min=0.0, f_max=8_000.0)
    cases = {"petit": [(33,), (2, 20)], "moyen": [(16_000,), (3, 1_500)], "grand": [(1_048_576,)],
             "vide": [(0,), (2, 0)]}[regime]
    out = []
    for shape in cases:
        x = _sound(shape[-1], dtype, shape[:-1])
        if regime == "vide":
            out.append(DoorSample((x,), dict(opts), expected_error=(ValueError, "too short")))
            continue
        out.append(DoorSample((x,), dict(opts), rtol=2e-4, atol=1e-4, reference_fn_or_value=_mel_by_definition))
    return out


def _fbank_by_definition(x, *, sample_rate, mel_bins, frame_length_ms, frame_shift_ms, low_freq, high_freq,
                         preemphasis, window, snip_edges, remove_dc_offset):
    x = _f64(x)
    size, shift = int(sample_rate * frame_length_ms * 0.001), int(sample_rate * frame_shift_ms * 0.001)
    count = 1 + (len(x) - size) // shift
    frames = np.stack([x[f * shift:f * shift + size] for f in range(count)])
    if remove_dc_offset:
        frames = frames - frames.mean(axis=1, keepdims=True)
    frames = np.concatenate([frames[:, :1] * (1 - preemphasis), frames[:, 1:] - preemphasis * frames[:, :-1]], axis=1)
    n = np.arange(size)
    frames = frames * (0.5 - 0.5 * np.cos(2 * np.pi * n / (size - 1))) ** 0.85
    n_fft = 1 << (size - 1).bit_length()
    power = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    mel = lambda f: 1127.0 * np.log(1.0 + np.asarray(f, np.float64) / 700.0)
    high = high_freq if high_freq > 0 else sample_rate / 2 + high_freq
    low_mel, step = mel(low_freq), (mel(high) - mel(low_freq)) / (mel_bins + 1)
    bins = mel(np.arange(n_fft // 2) * sample_rate / n_fft)
    tri = np.zeros((mel_bins, n_fft // 2 + 1))
    for m in range(mel_bins):
        left, centre, right = low_mel + m * step, low_mel + (m + 1) * step, low_mel + (m + 2) * step
        tri[m, :-1] = np.maximum(0, np.minimum((bins - left) / (centre - left), (right - bins) / (right - centre)))
    return np.log(np.maximum(power @ tri.T, np.finfo(np.float32).eps)).astype(np.float32)


def _kaldi_fbank(regime, dtype):
    opts = dict(sample_rate=16_000, mel_bins=23, frame_length_ms=25.0, frame_shift_ms=10.0, low_freq=20.0,
                high_freq=0.0, preemphasis=0.97, window="povey", snip_edges=True, remove_dc_offset=True)
    if regime == "petit":
        opts.update(mel_bins=8, frame_length_ms=3.0, frame_shift_ms=1.0)        # 48 samples every 16
    size = int(opts["sample_rate"] * opts["frame_length_ms"] * 0.001)
    lengths = {"petit": [48, 64, 20], "moyen": [16_000, 4_321], "grand": [1_048_576], "vide": [0]}[regime]
    out = []
    for length in lengths:
        x = _sound(length, dtype)
        if length < size:
            out.append(DoorSample((x,), dict(opts), expected_error=(ValueError, "shorter than one frame")))
            if regime == "petit":
                out.append(DoorSample((_sound(50, dtype),), dict(opts, sample_rate=40.0, low_freq=0.0),
                                      expected_error=(ValueError, "holds")))
            continue
        out.append(DoorSample((x,), dict(opts), rtol=1e-4, atol=2e-3, reference_fn_or_value=_fbank_by_definition))
    return out


def _bicubic_by_definition(pixels, height, width, whole=False):
    """PIL's antialiased separable cubic (a = -1/2) in float64, width first; `whole`: each axis rounded to 8 bits, as
    the whole-number path stores it between the two."""
    def axis(img, target, ax):
        source = img.shape[ax]
        scale = source / target
        stretch = max(scale, 1.0)
        support = 2.0 * stretch
        rows = np.zeros((target, source))
        for i in range(target):
            centre = (i + 0.5) * scale
            lo, hi = max(int(centre - support + 0.5), 0), min(int(centre + support + 0.5), source)
            x = np.abs((np.arange(lo, hi) - centre + 0.5) / stretch)
            w = np.where(x < 1, (1.5 * x - 2.5) * x * x + 1, np.where(x < 2, ((-0.5 * x + 2.5) * x - 4) * x + 2, 0))
            rows[i, lo:hi] = w / w.sum()
        return np.moveaxis(np.tensordot(rows, np.moveaxis(img, ax, 0), axes=(1, 0)), 0, ax)
    out = pixels.astype(np.float64)
    for target, ax in ((width, -1 % out.ndim), (height, -2 % out.ndim)):
        if out.shape[ax] != target:
            out = axis(out, target, ax)
            out = np.clip(np.rint(out), 0, 255) if whole else out
    return out


def _resize_bicubic(device):
    cases = {"petit": ((3, 5, 7), (4, 3)), "moyen": ((3, 64, 96), (40, 50)), "grand": ((3, 600, 700), (448, 448)),
             "vide": ((0, 9, 9), (4, 4))}
    for regime, (shape, (height, width)) in cases.items():
        for kind in ("float32", "uint8"):
            pixels = values(shape, "float32", 0.0, 255.0).astype(kind)
            due = _bicubic_by_definition(pixels, height, width)
            if kind == "float32":
                got = vision.resize_bicubic(pixels, height, width, in_float32=False)
                assert got.dtype == np.float32 and got.shape == shape[:-2] + (height, width), regime
                np.testing.assert_allclose(got, due, rtol=1e-5, atol=1e-2)      # fp32 sums of 255-sized taps
                continue
            for in_float32 in (True, False):
                due = _bicubic_by_definition(pixels, height, width, whole=not in_float32)
                got = vision.resize_bicubic(pixels, height, width, in_float32=in_float32)
                assert got.dtype == np.uint8 and got.shape == shape[:-2] + (height, width), regime
                if got.size:
                    near = np.clip(np.rint(due), 0, 255)
                    assert np.abs(got.astype(int) - near).max() <= 1, (regime, in_float32)
    same = values((3, 4, 4), "float32", 0, 255)
    assert vision.resize_bicubic(same, 4, 4, in_float32=True) is same
    with pytest.raises(TypeError, match="uint8 or float32"):
        vision.resize_bicubic(same.astype(np.float64), 2, 2, in_float32=True)
    with pytest.raises(ValueError, match="picture"):
        vision.resize_bicubic(np.zeros((3, 0, 4), np.float32), 2, 2, in_float32=True)
    with pytest.raises(ValueError, match="height"):
        vision.resize_bicubic(same, 0, 2, in_float32=True)


# ---- the table -----------------------------------------------------------------------------------------------------

_SOUNDS = ("float32", "float16")
_T = "nbxtensor.Tensor"

TABLE = (
    # views and copies of Tensor
    _view_tensor("as_strided", sample_builder=_as_strided),
    _view_tensor("clone", sample_builder=_each(S3, lambda s: (), _same_values)),
    _view_tensor("contiguous", sample_builder=_each(S3, lambda s: (), _same_values)),
    _view_tensor("detach", sample_builder=_each(S3, lambda s: (), _same_values)),
    _view_tensor("storage_root", sample_builder=_each(S3, lambda s: (), _same_values)),
    _view_tensor("to_device", sample_builder=_each(S3, lambda s: (0,), _same_values)),
    _view_tensor("to_host", sample_builder=_each(S3, lambda s: (), _same_values)),
    _view_tensor("expand", sample_builder=_expand),
    _view_tensor("expand_as", sample_builder=lambda r, d: _expand(r, d, as_other=True)),
    _view_tensor("flatten", sample_builder=_each(S3, lambda s: (1, -1), _flat)),
    _view_tensor("merge_dims", sample_builder=_each(S3, lambda s: (0, 1), _merge)),
    _view_tensor("movedim", sample_builder=_each(S3, lambda s: (0, -1), np.moveaxis)),
    _view_tensor("narrow", sample_builder=_each(S3, lambda s: (1, min(1, s[1]), max(s[1] - 1, 0)),
                                                lambda a, d, st, n: a[:, st:st + n])),
    _view_tensor("permute", sample_builder=_each(S3, lambda s: (2, 0, 1), lambda a, *p: np.transpose(a, p))),
    _view_tensor("repeat", sample_builder=_each(S3, lambda s: (2, 1, 3), lambda a, *r: np.tile(a, r))),
    _view_tensor("reshape", sample_builder=_each(S3, lambda s: (s[0] * s[1], s[2]), lambda a, *sh: a.reshape(sh))),
    _view_tensor("view", sample_builder=_each(S3, lambda s: ((s[0], s[1] * s[2]),), lambda a, sh: a.reshape(sh))),
    _view_tensor("reshape_as", sample_builder=_reshape_as),
    _view_tensor("view_as", sample_builder=_reshape_as),
    _view_tensor("select", sample_builder=_each(S3, lambda s: (2, s[2] - 1), lambda a, d, i: a[:, :, i])),
    _view_tensor("squeeze", sample_builder=_squeeze),
    _view_tensor("t", sample_builder=_each(S2, lambda s: (), lambda a: a.T)),
    _view_tensor("T", sample_builder=_each(S3, lambda s: (), lambda a: np.swapaxes(a, -2, -1))),
    _view_tensor("transpose", sample_builder=_each(S3, lambda s: (0, 2), np.swapaxes)),
    _view_tensor("unflatten", sample_builder=_unflatten),
    _view_tensor("unfold", sample_builder=_each(S3, lambda s: (2, 3, 2), _unfold)),
    _view_tensor("unsqueeze", sample_builder=_each(S3, lambda s: (1,), np.expand_dims)),
    _view_tensor("unbind", sample_builder=_unbind),
    _view_tensor("bits", sample_builder=_bits),
    # conversions
    _view_tensor("bfloat16", dtypes=("bfloat16",), sample_builder=_convert("bfloat16")),
    _view_tensor("float", dtypes=("float32",), sample_builder=_convert("float32", ("float16", "int32", "bool"))),
    _view_tensor("half", dtypes=("float16",), sample_builder=_convert("float16")),
    _view_tensor("int", dtypes=("int32",), sample_builder=_convert("int32", ("float32", "float16", "int64"))),
    _view_tensor("long", dtypes=("int64",), sample_builder=_convert("int64", ("float32", "int32", "bool"))),
    _view_tensor("to", dtypes=("float16", "bfloat16", "int32", "float32"), sample_builder=_to),
    _view_tensor("type_as", dtypes=("float16", "int64", "bool"), sample_builder=_type_as),
    _view_tensor("copy_", dtypes=("float32", "float16", "bfloat16", "int32"), sample_builder=_copy_),
    _view_tensor("fill_", sample_builder=_fill_),
    _view_tensor("zero_", sample_builder=_zero_),
    _view_tensor("new_ones", sample_builder=_new_full(1)),
    _view_tensor("new_zeros", sample_builder=_new_full(0)),
    _view_tensor("saturated", dtypes=("float32", "float16", "float64"), sample_builder=_saturated),
    _view_tensor("view_as_complex", dtypes=("complex64", "complex128"),
                 sample_builder=lambda r, d: _complex(r, d, to_real=False)),
    _view_tensor("view_as_real", dtypes=("complex64", "complex128"),
                 sample_builder=lambda r, d: _complex(r, d, to_real=True)),
    _view_tensor("real", dtypes=("complex64", "complex128"), sample_builder=lambda r, d: _part(r, d, False)),
    _view_tensor("imag", dtypes=("complex64", "complex128"), sample_builder=lambda r, d: _part(r, d, True)),
    # what a Tensor says of itself
    *(DoorInfo.contract(_T, name, _shape_numbers) for name in ("shape", "ndim", "dim", "numel", "nbytes",
                                                             "element_size", "size", "stride")),
    *(DoorInfo.contract(_T, name, _dtypes) for name in ("dtype", "nbx_dtype", "is_floating_point", "is_complex")),
    *(DoorInfo.contract(_T, name, _where_it_lives) for name in ("device", "is_cpu", "is_pinned")),
    *(DoorInfo.contract(_T, name, _layout_flags) for name in ("is_contiguous", "is_view", "is_expanded",
                                                            "spans_densely")),
    *(DoorInfo.contract(_T, name, _addresses) for name in ("data_ptr", "storage_address", "memory_layout")),
    *(DoorInfo.contract(_T, name, _sharing, requires_device=True) for name in ("shares_storage", "is_same_memory")),
    DoorInfo.contract(_T, "same_bits", _same_bits, requires_device=True),
    DoorInfo.contract(_T, "item", _item),
    DoorInfo.contract(_T, "numpy", _numpy),
    DoorInfo.contract(_T, "host_view", _host_view),
    DoorInfo.contract(_T, "from_numpy", _from_numpy),
    DoorInfo.contract(_T, "from_numpy_as", _from_numpy_as),
    DoorInfo.contract(_T, "empty_host", _empty_host),
    DoorInfo.contract(_T, "pin_host", _pin_host, requires_device=True),
    DoorInfo.contract(_T, "from_raw", _from_raw, requires_device=True),
    DoorInfo.contract(_T, "new_empty", _new_empty),
    DoorInfo.contract(_T, "new_tensor", _new_tensor),
    DoorInfo.contract(_T, "to_device_async", _to_device_async, requires_device=True),
    DoorInfo.contract(_T, "to_host_async", _to_host_async, requires_device=True),
    # quantized weights
    DoorInfo.contract("nbxtensor", "QuantizedWeight", _quantized_weight),
    DoorInfo.contract("nbxtensor", "parse_weight_quant_mode", _parse_weight_quant_mode),
    DoorInfo.contract("nbxtensor", "quantize_weight_2d", _quantize_weight_2d),
    DoorInfo.contract("nbxtensor", "dequantize_weight_2d", _dequantize_weight_2d, requires_device=True),
    DoorInfo.contract("nbxtensor", "save_quantized_weight", _save_load),
    DoorInfo.contract("nbxtensor", "load_quantized_weight", _save_load),
    DoorInfo.tensor("nbxtensor", "quantized_linear", dtypes=FLOATS, sample_builder=_dense_product("linear")),
    DoorInfo.tensor("nbxtensor", "quantized_matmul", dtypes=FLOATS, sample_builder=_dense_product("matmul")),
    DoorInfo.tensor("nbxtensor", "quantized_addmm", dtypes=FLOATS, sample_builder=_dense_product("addmm")),
    # fused operations
    DoorInfo.tensor("nbxtensor", "fused_swiglu", dtypes=FLOATS, sample_builder=_glu("swiglu")),
    DoorInfo.tensor("nbxtensor", "fused_geglu", dtypes=FLOATS, sample_builder=_glu("geglu")),
    DoorInfo.tensor("nbxtensor", "fused_residual_rms_norm", dtypes=FLOATS, sample_builder=_rms_norm),
    DoorInfo.tensor("nbxtensor", "fused_adaln_modulate", dtypes=FLOATS, sample_builder=_adaln),
    # audio and vision
    DoorInfo.tensor("nbxtensor.audio", "resample", dtypes=_SOUNDS, sample_builder=_resample),
    DoorInfo.tensor("nbxtensor.audio", "mel_spectrogram", dtypes=_SOUNDS, sample_builder=_mel_spectrogram),
    DoorInfo.tensor("nbxtensor.audio", "kaldi_fbank", dtypes=_SOUNDS, sample_builder=_kaldi_fbank),
    DoorInfo.contract("nbxtensor.vision", "resize_bicubic", _resize_bicubic),
)
