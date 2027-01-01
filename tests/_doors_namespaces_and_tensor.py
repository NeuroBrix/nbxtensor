"""The doors of the other namespaces and the methods of `Tensor` and `Device` (`_door_core.py` says how a record is
written)."""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import os
import pickle
import platform
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor import (device as devices, dtype, errors, host_ops, inspect, interop, io, memory, profile, quant, random,
                       shape, tuning)
from nbxtensor.errors import OutOfDeviceMemory

from _door_core import DoorInfo

_MIB = 1 << 20


def _on(device, array, **placed):
    """`array` as a tensor of the card."""
    return nt.Tensor.from_numpy(np.ascontiguousarray(array), device=device, **placed)


def _uniform(extents, seed=0, low=-1.0, high=1.0):
    return np.random.default_rng(seed).uniform(low, high, extents).astype(np.float32)


# ---- nbxtensor.errors -----------------------------------------------------------------------------------------------
def _error(name, cls, parents, raised_by):
    """The check of one exception: its direct parents, its message kept whole, caught by each parent, carried from a
    worker process to its parent, and raised by the door `raised_by` calls."""
    def check(_device):
        assert cls.__bases__ == parents and cls.__name__ == name
        for parent in parents:
            with pytest.raises(parent, match="what was asked and why it is refused") as caught:
                raise cls("what was asked and why it is refused")
            assert type(caught.value) is cls
        carried = pickle.loads(pickle.dumps(cls("a message")))
        assert type(carried) is cls and str(carried) == "a message"
        if raised_by is not None:
            with pytest.raises(cls) as caught:
                raised_by()
            assert type(caught.value) is cls and str(caught.value)
    return check


def _out_of_device_memory(_device):
    cls = errors.OutOfDeviceMemory
    assert cls.__bases__ == (RuntimeError,)
    fields = dict(requested=100, device_idx=0, live=40, pool_cached=8, pool_blocks=2, driver_free=30, driver_total=90)
    for given in (cls("no room", **fields), pickle.loads(pickle.dumps(cls("no room", **fields)))):
        assert str(given) == "no room" and {k: getattr(given, k) for k in fields} == fields
        assert given.shortfall == 70
    assert cls("m", requested=10, driver_free=30).shortfall == 0
    bare = cls("m")
    assert bare.shortfall is None and all(getattr(bare, k) is None for k in fields)


def _backend_unavailable(_device):
    cls = errors.BackendUnavailable
    assert cls.__bases__ == (RuntimeError,)
    assert cls("m").kind is None and cls("m", kind="hip").kind == "hip" and str(cls("m", kind="hip")) == "m"
    assert pickle.loads(pickle.dumps(cls("m", kind="hip"))).kind == "hip"


def _key_too_large(_device):
    cls = errors.KeyTooLargeForClass
    assert cls.__bases__ == (RuntimeError,)
    whole, part = cls(50, 40, "mm"), cls(50, 40, "mm", usable=30)
    assert (whole.asked, whole.card, whole.usable, part.usable) == (50, 40, 40, 30)
    assert str(part) == "the key's operands and output ask 50 bytes of the 30 bytes a 40-byte card plans against (mm)"
    carried = pickle.loads(pickle.dumps(part))
    assert type(carried) is cls and str(carried) == str(part)
    assert (carried.asked, carried.card, carried.usable) == (50, 40, 30)


_ERRORS = (
    DoorInfo.contract("nbxtensor.errors", "OutOfDeviceMemory", _out_of_device_memory),
    DoorInfo.contract("nbxtensor.errors", "BackendUnavailable", _backend_unavailable),
    DoorInfo.contract("nbxtensor.errors", "KeyTooLargeForClass", _key_too_large),
) + tuple(DoorInfo.contract("nbxtensor.errors", name, _error(name, cls, (parent,), raised_by))
          for name, cls, parent, raised_by in (
    ("DeviceQueryFailed", errors.DeviceQueryFailed, RuntimeError, None),
    ("DeviceUnreadable", errors.DeviceUnreadable, errors.DeviceQueryFailed, None),
    ("TiedWeightsRefused", errors.TiedWeightsRefused, ValueError, None),
    ("ExtentImpossible", errors.ExtentImpossible, RuntimeError, None),
    ("DeviceNotNamed", errors.DeviceNotNamed, ValueError, lambda: nt.Device("toaster", 0)),
    ("TargetNotDeclarable", errors.TargetNotDeclarable, ValueError, lambda: devices.declare_target("no such maker", "x")),
    ("NoGpuRuntime", errors.NoGpuRuntime, RuntimeError, None),
    ("ShardsRefused", errors.ShardsRefused, ValueError, None),
    ("UnusableDistribution", errors.UnusableDistribution, ValueError, None),
    ("UnreadableKey", errors.UnreadableKey, RuntimeError, None),
    ("KeyNotCertified", errors.KeyNotCertified, RuntimeError, None),
    ("TileUnproven", errors.TileUnproven, RuntimeError, None),
    ("NotSynthesisable", errors.NotSynthesisable, RuntimeError, None),
    ("WideNotProvable", errors.WideNotProvable, errors.NotSynthesisable, None),
    ("ProofCouldNotRun", errors.ProofCouldNotRun, RuntimeError, None),
    ("DeviceFault", errors.DeviceFault, RuntimeError, None),
    ("ShapeRefused", errors.ShapeRefused, ValueError, lambda: shape.view_shape(6, (4, -1))),
    ("DTypeRefused", errors.DTypeRefused, TypeError, None),
    ("DeviceRefused", errors.DeviceRefused, ValueError, None),
    ("NotOnThisBackend", errors.NotOnThisBackend, NotImplementedError, None),
    ("LaunchTooWide", errors.LaunchTooWide, RuntimeError, None),
    ("ReadRefused", errors.ReadRefused, ValueError, None),
    ("ClosedEventRefused", errors.ClosedEventRefused, ValueError, None),
    ("HostViewRefused", errors.HostViewRefused, ValueError, None),
))


# ---- nbxtensor.shape and nbxtensor.Device ---------------------------------------------------------------------------
def _layout(array):
    """(shape, strides in elements) of a NumPy array: the reference every layout rule is compared with."""
    return array.shape, tuple(s // array.itemsize for s in array.strides)


_SHAPES = ((), (1,), (7,), (2, 3, 4), (1, 5, 1, 3), (3, 1, 2, 1, 4), (0,), (2, 0, 4), (0, 3))


def _numel(_device):
    for s in _SHAPES:
        assert shape.numel(s) == np.empty(s).size
    assert shape.numel((1 << 20, 1 << 20, 1 << 10)) == 1 << 50                  # past 2^31: a Python integer


def _contiguous_strides(_device):
    for s in _SHAPES:
        found = shape.contiguous_strides(s)
        assert type(found) is tuple and len(found) == len(s)
        if 0 not in s:
            assert found == _layout(np.empty(s))[1]
    assert shape.contiguous_strides((2, 3, 4)) == (12, 4, 1)


def _is_contiguous(_device):
    for s in _SHAPES:
        assert shape.is_contiguous(s, shape.contiguous_strides(s))
    assert shape.is_contiguous((1, 32, 64, 1), (2048, 64, 1, 64))               # an extent of 1 carries any stride
    assert shape.is_contiguous((0, 3), (9, 2))                                  # empty, whatever its strides
    assert not shape.is_contiguous((2, 3), (1, 2)) and not shape.is_contiguous((2, 3), (4, 1))
    assert not shape.is_contiguous((2, 3), (0, 1))


def _is_one_run(_device):
    whole = np.empty((2, 3, 4, 5))
    for axes in ((0, 1, 2, 3), (3, 1, 0, 2), (2, 3, 1, 0)):
        assert shape.is_one_run(*_layout(whole.transpose(axes)))
    assert not shape.is_one_run(*_layout(whole[:, :2])) and not shape.is_one_run(*_layout(whole[..., ::2]))
    assert not shape.is_one_run((2, 3), (0, 1))                                 # a stretched axis
    assert shape.is_one_run((1, 3), (77, 1)) and shape.is_one_run((2, 0), (0, 1)) and shape.is_one_run((), ())


def _view_strides(_device):
    assert shape.view_strides((2, 3, 4), (12, 4, 1), (6, 4)) == [4, 1]
    whole = np.empty((4, 6, 8))
    for base, to in ((whole, (24, 8)), (whole, (2, 2, 6, 8)), (whole[:, :3], (4, 3, 2, 4)), (whole[..., :4], (24, 4)),
                     (whole.transpose(1, 0, 2), (6, 4, 4, 2)), (whole[1:2], (6, 1, 8))):
        found = shape.view_strides(*_layout(base), to)
        index = sum(np.arange(n).reshape((-1,) + (1,) * (len(to) - 1 - i)) * s
                    for i, (n, s) in enumerate(zip(to, found)))
        offsets = sum(np.arange(n).reshape((-1,) + (1,) * (base.ndim - 1 - i)) * s
                      for i, (n, s) in enumerate(zip(*_layout(base))))
        assert np.array_equal(np.broadcast_to(index, to).ravel(), np.broadcast_to(offsets, base.shape).ravel())
    for base, to in ((whole.transpose(1, 0, 2), (24, 8)), (whole[:, :3], (12, 8)), (whole, (7, 7))):
        assert shape.view_strides(*_layout(base), to) is None


def _broadcast_shapes(_device):
    for given in (((2, 1), (1, 3)), ((4,), (3, 1), (2, 1, 1)), ((), (2, 2)), ((0, 1), (1, 5)), ((3, 4),)):
        found = shape.broadcast_shapes(*given)
        assert type(found) is tuple and found == np.broadcast_shapes(*given)
    with pytest.raises(errors.ShapeRefused, match="Cannot broadcast"):
        shape.broadcast_shapes((2, 3), (4, 3))


def _broadcast_strides(_device):
    assert shape.broadcast_strides((3,), (1,), (2, 3)) == ((2, 3), (0, 1))
    base = np.empty((3, 1, 5))
    extents, strides = shape.broadcast_strides(*_layout(base), (2, 3, 4, 5))
    stretched = _layout(np.broadcast_to(base, (2, 3, 4, 5)))
    assert (extents, strides) == stretched
    assert shape.broadcast_strides((3, 1), (1, 1), (-1, 4)) == ((3, 4), (1, 0))
    for target in ((5,), (-1, 3, 5), (4, 5), (3, 2)):
        with pytest.raises(errors.ShapeRefused, match="expand of a layout"):
            shape.broadcast_strides((3, 5), (5, 1), target)


def _view_shape(_device):
    assert shape.view_shape(24, (2, -1, 3)) == (2, 4, 3) and shape.view_shape(6, (3, 2)) == (3, 2)
    assert shape.view_shape(1, ()) == () and shape.view_shape(0, (0, 4)) == (0, 4)
    for count, asked in ((24, (-1, -1)), (24, (5, -1)), (24, (5, 5)), (0, (0, -1)), (6, (-2, -3)), (6, (-2, -1))):
        with pytest.raises(errors.ShapeRefused, match=f"view of {count} elements"):
            shape.view_shape(count, asked)


def _slice_bounds(_device):
    for size in (0, 1, 10):
        for start in (None, 0, 2, -3, -20, 50):
            for stop in (None, 0, 2, 5, -1, -20, 50):
                begin, end = shape.slice_bounds(start, stop, size)
                assert 0 <= begin <= end <= size
                assert list(range(size))[start:stop] == list(range(size))[begin:end]
    assert shape.slice_bounds(2, None, 10, 1) == (2, 10)
    with pytest.raises(RuntimeError, match="step 2"):
        shape.slice_bounds(0, 4, 10, 2)


def _max_linear_offset(_device):
    assert shape.max_linear_offset((2, 3), (3, 1)) == 5
    whole = np.empty((4, 6, 8))
    for view in (whole, whole[:, :3], whole.transpose(2, 0, 1), whole[::2, ::3]):
        extents, strides = _layout(view)
        assert shape.max_linear_offset(extents, strides) == sum((n - 1) * s for n, s in zip(extents, strides))
    assert shape.max_linear_offset((), ()) == 0 and shape.max_linear_offset((1 << 17, 1 << 17), (1 << 17, 1)) == (1 << 34) - 1


def _max_ndim(_device):
    assert shape.MAX_NDIM == 25 and type(shape.MAX_NDIM) is int


def _device_record(_device):
    metal = nt.Device("metal", 0)
    assert metal == nt.Device.parse("metal:0") and hash(metal) == hash(nt.Device.parse("mps"))
    assert str(nt.Device("cuda", 3)) == "cuda:3" and nt.Device.parse(str(nt.Device("cuda", 3))) == nt.Device("cuda", 3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        metal.index = 1
    for kind, index in (("toaster", 0), ("cuda", -1), ("cuda", True), ("cuda", "0")):
        with pytest.raises(errors.DeviceNotNamed, match="Device"):
            nt.Device(kind, index)


def _device_kind(_device):
    assert [nt.Device(kind, 0).kind for kind in ("cuda", "metal", "hip", "cpu")] == ["cuda", "metal", "hip", "cpu"]


def _device_index(_device):
    assert [nt.Device("cuda", i).index for i in (0, 1, 7)] == [0, 1, 7]


def _device_parse(_device):
    for text, kind, index in (("cuda", "cuda", 0), ("cuda:2", "cuda", 2), ("mps", "metal", 0), ("rocm:1", "hip", 1),
                              ("cpu", "cpu", 0)):
        assert nt.Device.parse(text) == nt.Device(kind, index)
    for text in ("fgp:cuda:0,cuda:1", "cuda:", "cuda:-1", "cuda:x", "", ":0", "toaster:0"):
        with pytest.raises(errors.DeviceNotNamed):
            nt.Device.parse(text)


def _device_default(device):
    found = nt.Device.default()
    if device is None:
        assert found == nt.Device("cpu", 0)
    else:
        assert found == nt.Device(devices.gpu_backend(), devices.current())


_SHAPE = tuple(DoorInfo.contract("nbxtensor.shape", name, check) for name, check in (
    ("numel", _numel), ("contiguous_strides", _contiguous_strides), ("is_contiguous", _is_contiguous),
    ("is_one_run", _is_one_run), ("view_strides", _view_strides), ("broadcast_shapes", _broadcast_shapes),
    ("broadcast_strides", _broadcast_strides), ("view_shape", _view_shape), ("slice_bounds", _slice_bounds),
    ("max_linear_offset", _max_linear_offset), ("MAX_NDIM", _max_ndim))) + (
    DoorInfo.contract("nbxtensor", "Device", _device_record, aliases=[("nbxtensor.device", "Device")]),
    DoorInfo.contract("nbxtensor.Device", "kind", _device_kind),
    DoorInfo.contract("nbxtensor.Device", "index", _device_index),
    DoorInfo.contract("nbxtensor.Device", "parse", _device_parse),
    DoorInfo.contract("nbxtensor.Device", "default", _device_default),
)


# ---- nbxtensor.profile ----------------------------------------------------------------------------------------------
def _kernel_times_table(_device):
    table = profile.KernelTimes()
    for name, ms in (("light", 1.0), ("heavy", 2.0), ("heavy", 5.0), ("light", 0.5)):
        table.add(name, ms)
    table.wall_s = 0.25
    assert table.rows == {"light": [2, 1.5, 1.0], "heavy": [2, 7.0, 5.0]} and table.gpu_ms == 8.5
    assert table.ranked() == [("heavy", 2, 7.0, 5.0), ("light", 2, 1.5, 1.0)] and table.unsampled == 0
    said = table.as_dict()
    assert (said["wall_s"], said["gpu_ms"], said["unsampled"]) == (0.25, 8.5, 0)
    assert said["kernels"] == [{"name": "heavy", "launches": 2, "total_ms": 7.0, "max_ms": 5.0},
                               {"name": "light", "launches": 2, "total_ms": 1.5, "max_ms": 1.0}]
    printed = table.format()
    assert printed.index("heavy") < printed.index("light") and "light" not in table.format(top=1).split("share")[1]
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "table.json"
        assert str(path) in table.report(path, top=1) and json.loads(path.read_text()) == said
    assert table.report() == printed


def _profiled_product(device):
    a = _uniform((96, 96))
    return nt.matmul(_on(device, a), _on(device, a)).numpy(), a @ a


def _kernel_times(device):
    with profile.kernel_times() as table:
        found, expected = _profiled_product(device)
    assert isinstance(table, profile.KernelTimes)
    np.testing.assert_allclose(found, expected, atol=1e-4)
    assert table.wall_s > 0 and table.gpu_ms > 0 and sum(launches for _, launches, _, _ in table.ranked()) >= 1
    with pytest.raises(ZeroDivisionError):
        with profile.kernel_times():
            1 / 0
    with profile.kernel_times() as again:                                       # the failed session was closed
        _profiled_product(device)
    assert again.ranked()


def _ranked_call(device):
    said = []
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "table.json"
        found, expected = profile.ranked_call(lambda: _profiled_product(device), path, out=said.append)
        kernels = json.loads(path.read_text())["kernels"]
    np.testing.assert_allclose(found, expected, atol=1e-4)
    assert len(said) == 1 and kernels and kernels[0]["name"][:40] in said[0]


_PROFILE = (
    DoorInfo.contract("nbxtensor.profile", "KernelTimes", _kernel_times_table),
    DoorInfo.contract("nbxtensor.profile", "kernel_times", _kernel_times, requires_device=True),
    DoorInfo.contract("nbxtensor.profile", "ranked_call", _ranked_call, requires_device=True),
)


# ---- nbxtensor.quant ------------------------------------------------------------------------------------------------
def _triplet(k=256, n=5):
    """The stored parts of an encoded weight of `n` rows by `k` columns, and the dense values they stand for:
    `minimum + scale * nibble`, a scale and a minimum per group of 128 (`docs/API.md`, `nbxtensor.quant`)."""
    draw = np.random.default_rng(3)
    nibbles = draw.integers(0, 16, (k, n), dtype=np.int64)
    words = sum(nibbles[i::8] << (4 * i) for i in range(8)).astype(np.uint32).view(np.int32)
    scales = draw.uniform(0.01, 0.1, (k // 128, n)).astype(np.float16)
    minimums = draw.uniform(-1, 0, (k // 128, n)).astype(np.float16)
    dense = np.repeat(minimums, 128, 0).astype(np.float64) + np.repeat(scales, 128, 0).astype(np.float64) * nibbles
    return words, scales, minimums, dense.T


def _quantized_tensor(device):
    words, scales, minimums, dense = _triplet()
    handle = quant.QuantizedTensor(*(_on(device, part) for part in (words, scales, minimums)), logical_shape=(5, 256))
    assert (handle.shape, handle.ndim, handle.numel(), handle.transposed) == ((5, 256), 2, 1280, False)
    assert handle.dtype is handle.nbx_dtype is nt.DType.float16 and handle.device == handle.qweight.device
    assert handle.nbytes() == words.nbytes + scales.nbytes + minimums.nbytes
    assert handle.data_ptr() == handle.qweight.data_ptr()
    flipped = handle.t()
    assert flipped.shape == (256, 5) and flipped.qweight is handle.qweight and flipped.t().shape == handle.shape
    host = flipped.to_host()
    back = host.pin_host().to_device(device)
    for moved in (host, back):
        assert isinstance(moved, quant.QuantizedTensor) and moved.shape == (256, 5)
        for part, expected in ((moved.qweight, words), (moved.scales, scales), (moved.qmins, minimums)):
            assert np.array_equal(part.numpy(), expected)
    for rows in (1, 3):                                                         # the two product paths of the encoding
        x = _uniform((rows, 256), rows)
        found = nt.mm(_on(device, x), flipped).numpy()
        np.testing.assert_allclose(found, x.astype(np.float64) @ dense.T, rtol=2e-3, atol=2e-2)


def _assemble_quantized(_device):
    parts = [nt.Tensor.from_numpy(part, device="cpu") for part in _triplet()[:3]]
    other = object()
    weights = {"bias": other, **{f"a.b.{leaf}": part for leaf, part in zip(quant.STORAGE_LEAVES, parts)}}
    assert quant.assemble_quantized(weights) == 1 and set(weights) == {"bias", "a.b.weight"}
    made = weights["a.b.weight"]
    assert isinstance(made, quant.QuantizedTensor) and made.shape == (5, 256) and weights["bias"] is other
    assert made.qweight is parts[0] and made.scales is parts[1] and made.qmins is parts[2] and quant.assemble_quantized(weights) == 0
    with pytest.raises(RuntimeError, match="incomplete quantized triplet for 'x'"):
        quant.assemble_quantized({"x.qweight": parts[0], "x.scales": parts[1]})


def _storage_leaves(_device):
    assert quant.STORAGE_LEAVES == ("qweight", "scales", "qmins")


_QUANT = (
    DoorInfo.contract("nbxtensor.quant", "QuantizedTensor", _quantized_tensor, requires_device=True),
    DoorInfo.contract("nbxtensor.quant", "assemble_quantized", _assemble_quantized),
    DoorInfo.contract("nbxtensor.quant", "STORAGE_LEAVES", _storage_leaves),
)


# ---- nbxtensor.interop ----------------------------------------------------------------------------------------------
def _from_dlpack(device):
    grid = np.arange(24, dtype=np.float32).reshape(4, 6)
    for given in (grid, grid.T, grid[::2, 1:5], grid.astype(np.int64), grid.astype(np.float16), grid[:0]):
        for placed in ({}, {"device": device}):
            made = interop.from_dlpack(given, **placed)
            assert not made.is_cpu and str(made.numpy().dtype) == str(given.dtype)
            assert np.array_equal(made.numpy(), given)
    own = _on(device, grid)
    lent = own.__dlpack__() if hasattr(own, "__dlpack__") else None
    if lent is not None:
        wrapped = interop.from_dlpack(own)
        assert wrapped.data_ptr() == own.data_ptr() and np.array_equal(wrapped.numpy(), grid)
    with pytest.raises(Exception, match="dlpack"):
        interop.from_dlpack([1.0, 2.0])


def _copy_to_address(device):
    grid = _uniform((6, 10))
    target = nt.zeros((10, 6), dtype="float32", device=device)
    assert interop.copy_to_address(_on(device, grid).t(), target.data_ptr()) is None       # a strided view
    assert np.array_equal(target.numpy(), grid.T)
    interop.copy_to_address(_on(device, grid[:0]), target.data_ptr())                      # nothing to copy
    assert np.array_equal(target.numpy(), grid.T)


def _host_bytes(device):
    for grid in (_uniform((6, 10)), np.arange(7, dtype=np.int64), np.zeros((2, 0), np.float32)):
        for tensor in (_on(device, grid), nt.Tensor.from_numpy(grid, device="cpu")):
            found = interop.host_bytes(tensor)
            assert type(found) is bytearray and bytes(found) == grid.tobytes()
    assert bytes(interop.host_bytes(_on(device, _uniform((6, 10))).t())) == _uniform((6, 10)).T.tobytes()


_INTEROP = tuple(DoorInfo.contract("nbxtensor.interop", name, check, requires_device=True) for name, check in (
    ("from_dlpack", _from_dlpack), ("copy_to_address", _copy_to_address), ("host_bytes", _host_bytes)))


# ---- nbxtensor.host_ops ---------------------------------------------------------------------------------------------
def _host_evaluate(_device):
    run = host_ops.evaluate
    steps = run("aten::arange", (0, 56, 2), {"dtype": "float64"})
    assert steps.dtype == np.float64 and np.array_equal(steps, np.arange(0, 56, 2))
    ratio = run("aten::div", (steps, 56))
    assert ratio.dtype == np.float64 and np.array_equal(ratio, np.arange(0, 56, 2) / 56)
    x, whole = _uniform((3, 4)), np.arange(12).reshape(3, 4)
    for op, args, expected in (
            ("aten::sin", (x,), np.sin(x)), ("cos", (x,), np.cos(x)), ("exp", (x,), np.exp(x)),
            ("aten::add.Tensor", (x, 2), x + np.float32(2)), ("sub", (x, x), x - x), ("rsub", (x, 1), 1 - x),
            ("mul", (x, np.float64(3)), x * np.float32(3)), ("neg", (whole,), -whole),
            ("pow", (2.0, x), np.float32(2) ** x), ("log", (np.abs(x) + 1,), np.log(np.abs(x) + 1)),
            ("sqrt", (np.abs(x),), np.sqrt(np.abs(x))), ("reciprocal", (x,), 1 / x),
            ("sum", (whole, [0], True), whole.sum(0, keepdims=True)), ("cumsum", (whole, 1), whole.cumsum(1)),
            ("cat", ([x, x], 1), np.concatenate([x, x], 1)), ("stack", ([x, x], 0), np.stack([x, x])),
            ("slice", (x, 1, 1, 4, 2), x[:, 1:4:2]), ("select", (x, 0, 1), x[1]), ("unsqueeze", (x, -1), x[..., None]),
            ("squeeze", (x[None],), x), ("transpose", (x, 0, 1), x.T), ("permute", (x, (1, 0)), x.T),
            ("expand", (x[:, :1], (2, -1, 4)), np.broadcast_to(x[:, :1], (2, 3, 4))),
            ("repeat", (x, (2, 1)), np.tile(x, (2, 1))), ("view", (x, (2, 6)), x.reshape(2, 6)),
            ("flatten", (x[None], 1), x.reshape(1, 12)), ("to", (x, "float64"), x.astype(np.float64)),
            ("ones", ((2, 3),), np.ones((2, 3), np.float32)), ("ones_like", (whole,), np.ones_like(whole)),
            ("clone", (x,), x)):
        found = run(op, args)
        assert found.dtype == expected.dtype and found.shape == expected.shape, (op, found.dtype, expected.dtype)
        np.testing.assert_allclose(found, expected, rtol=1e-6, err_msg=op)
    signal, kernel = _uniform((1, 2, 9)), _uniform((3, 2, 3), 1)
    found = run("convolution", (signal, kernel, None, 2, 1))
    padded = np.pad(signal, ((0, 0), (0, 0), (1, 1)))
    expected = [[(padded[0, :, at:at + 3] * one).sum() for at in range(0, 9, 2)] for one in kernel]
    np.testing.assert_allclose(found[0], expected, rtol=1e-5)
    assert run("mul", (x, np.ones((3, 4), np.float64))).dtype == np.float64              # two arrays: the wider
    with pytest.raises(NotImplementedError, match="aten::no_such_operation"):
        run("aten::no_such_operation", (x,))
    with pytest.raises(TypeError, match="sin"):
        run("sin", (whole,))


def _host_supports(_device):
    assert all(host_ops.supports(op) for op in ("aten::sin", "sin", "aten::add.Tensor"))
    assert host_ops.supports("aten::no_such_operation") is False


def _host_operations(_device):
    names = host_ops.operations()
    assert type(names) is frozenset and {"arange", "sin", "cos", "pow", "cat", "div"} <= names
    assert all(host_ops.supports(name) and host_ops.supports(f"aten::{name}") for name in names)


def _host_decode_partial(_device):
    heads, groups, extent, used = 6, 2, 16, 11
    q, k, v = _uniform((heads, extent)), _uniform((3, 20, extent), 1), _uniform((3, 20, 7), 2)
    of = np.repeat(np.arange(3), groups)
    scores = np.einsum("hd,hnd->hn", q.astype(np.float64), k[of, :used]) * 0.25
    highest = scores.max(1)
    weights = np.exp(scores - highest[:, None])
    for room in (None, 4096):                                                     # every position at once, or a few
        acc, m, total = host_ops.host_decode_partial(q, k, v, used, groups, 0.25, room)
        assert (acc.shape, m.shape, total.shape) == ((heads, 7), (heads,), (heads,))
        assert acc.dtype == m.dtype == total.dtype == np.float32
        np.testing.assert_allclose(m, highest, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(total, weights.sum(1), rtol=1e-5)
        np.testing.assert_allclose(acc, np.einsum("hn,hnd->hd", weights, v[of, :used]), rtol=1e-4, atol=1e-5)


_HOST_OPS = tuple(DoorInfo.contract("nbxtensor.host_ops", name, check) for name, check in (
    ("evaluate", _host_evaluate), ("supports", _host_supports), ("operations", _host_operations),
    ("host_decode_partial", _host_decode_partial)))


# ---- nbxtensor.memory -----------------------------------------------------------------------------------------------

def _allocator_stats(device):
    before = memory.stats(device)
    assert isinstance(before, memory.AllocatorStats)
    assert [f.name for f in dataclasses.fields(before)] == ["device", "live", "peak", "pool_cached", "host_pinned",
                                                            "host_pinned_peak"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        before.live = 0
    held = nt.Tensor.from_numpy(np.ones(_MIB, np.float32), device=device)
    after = memory.stats(device)
    assert all(type(v) is int for v in dataclasses.astuple(after)), after
    assert after.device == device
    assert after.live >= held.nbytes() and after.peak >= after.live >= after.pool_cached >= 0
    assert after.host_pinned_peak >= after.host_pinned >= 0
    assert (after.live, after.pool_cached) == (memory.bytes_in_use(device), memory.pool_cached_bytes(device))


def _set_allocator_limit(device):
    with pytest.raises(ValueError, match="set_allocator_limit"):
        memory.set_allocator_limit(-1, device)
    memory.release_cached(device)
    memory.set_allocator_limit(memory.bytes_in_use(device) + 8 * _MIB, device)
    try:
        nt.empty((_MIB,), dtype="float32", device=device)                       # 4 MiB, inside the bound
        with pytest.raises(OutOfDeviceMemory, match="set_allocator_limit"):
            nt.empty((64 * _MIB,), dtype="float32", device=device)              # 256 MiB, past it
    finally:
        memory.set_allocator_limit(None, device)
    assert nt.empty((64 * _MIB,), dtype="float32", device=device).numel() == 64 * _MIB
    memory.release_cached(device)


def _compute(device):
    kept = dtype.Compute()
    assert dataclasses.asdict(kept) == {"dtype": None, "native_bf16": True, "hardware_profile": None,
                                        "decode_rows_full_precision": None, "graph_dtype": None}
    with pytest.raises(dataclasses.FrozenInstanceError):
        kept.native_bf16 = False
    before = dtype.set_compute(native_bf16=False)
    try:
        assert isinstance(before, dtype.Compute)
        during = dtype.set_compute(native_bf16=True)
        assert during == dataclasses.replace(before, native_bf16=False)
    finally:
        dtype.set_compute(**dataclasses.asdict(before))


# ---- nbxtensor.dtype ------------------------------------------------------------------------------------------------
_INTS = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")
_FLOATS = ("float16", "float32", "float64")
_SAFETENSORS = {"BF16": "bfloat16", "F16": "float16", "F32": "float32", "F64": "float64", "I8": "int8", "I16": "int16",
                "I32": "int32", "I64": "int64", "U8": "uint8", "BOOL": "bool_"}


def _bf16_values():
    """Every bfloat16 pattern and the float32 values they write: the sixteen high bits of a float32."""
    bits = np.arange(1 << 16, dtype=np.uint16)
    return bits, (bits.astype(np.uint32) << 16).view(np.float32)


@contextlib.contextmanager
def _compute_kept():
    """The process's compute settings, as they were at the end."""
    before = dtype.compute()
    try:
        yield before
    finally:
        dtype.set_compute(**dataclasses.asdict(before))


def _dtype_members(_device):
    assert {m.name: int(m) for m in dtype.DType} == {
        "float16": 0, "bfloat16": 1, "float32": 2, "float64": 3, "int8": 4, "int16": 5, "int32": 6, "int64": 7,
        "uint8": 8, "bool_": 9, "complex64": 10, "complex128": 11}
    for member in dtype.DType:
        assert dtype.DType(int(member)) is member and pickle.loads(pickle.dumps(member)) is member


def _parse_dtype(_device):
    for member in dtype.DType:
        assert dtype.parse_dtype(member) is member and dtype.parse_dtype(member.name) is member
        if member is not dtype.DType.bfloat16:
            kind = getattr(np, member.name)
            assert dtype.parse_dtype(kind) is member and dtype.parse_dtype(np.dtype(kind)) is member
    for code, name in _SAFETENSORS.items():
        assert dtype.parse_dtype(code) is dtype.DType[name]
    assert dtype.parse_dtype("half") is dtype.DType.float16 and dtype.parse_dtype("bf16") is dtype.DType.bfloat16
    for family in (TypeError, KeyError):
        with pytest.raises(family):
            dtype.parse_dtype(None)
    for family in (ValueError, KeyError):
        with pytest.raises(family, match="float17"):
            dtype.parse_dtype("float17")


def _dtype_size(_device):
    for member in dtype.DType:
        expected = 2 if member.name == "bfloat16" else np.dtype(member.name.rstrip("_")).itemsize
        assert dtype.dtype_size(member) == expected


def _same_limits(found, name, reference):
    assert (found.dtype, found.bits) == (name, reference.bits)
    for field in ("eps", "max", "min", "tiny", "smallest_normal"):
        assert getattr(found, field) == pytest.approx(float(getattr(reference, field)), rel=1e-6), field
    assert found.resolution == pytest.approx(10.0 ** -reference.precision)


def _finfo(_device):
    for name in _FLOATS:
        _same_limits(dtype.finfo(name), name, np.finfo(name))
    brain = dtype.finfo("bfloat16")
    largest = float(np.array([0x7F7F0000], np.uint32).view(np.float32)[0])
    assert (brain.bits, brain.eps, brain.max, brain.min, brain.tiny) == (16, 2.0 ** -7, largest, -largest, 2.0 ** -126)
    for name in ("int32", "bool", "complex64"):
        with pytest.raises((TypeError, ValueError), match=name):
            dtype.finfo(name)


def _finfo_record(_device):
    given = dtype.FInfo(dtype="float16", bits=16, eps=0.5, max=8.0, min=-8.0, tiny=0.25, resolution=0.1)
    assert given.smallest_normal == given.tiny == 0.25
    assert [f.name for f in dataclasses.fields(given)] == ["dtype", "bits", "eps", "max", "min", "tiny", "resolution"]
    with pytest.raises(dataclasses.FrozenInstanceError):
        given.bits = 32
    assert type(dtype.finfo("float16")) is dtype.FInfo


def _itemsize_module(_device):
    widths = dtype.itemsize
    for name in _INTS + _FLOATS + ("bool", "complex64", "complex128"):
        assert widths.itemsize(name) == np.dtype(name).itemsize == widths.itemsize_table()[name]
    assert widths.itemsize("bfloat16") == 2 and tuple(sorted(widths.itemsize_table())) == dtype.known_dtypes()
    widths.itemsize_table()["float16"] = 99                                     # a copy: the table is not edited
    assert widths.itemsize("float16") == 2
    with pytest.raises((KeyError, ValueError), match="float17"):
        widths.itemsize("float17")
    for name in _FLOATS:
        assert widths.finite_max(name) == float(np.finfo(name).max)
    assert widths.FP16_MAX == 65504.0
    for code, name in _SAFETENSORS.items():
        assert widths.from_safetensors(code) == name.rstrip("_")
    assert widths.from_autotune_key("fp16") == "float16" and widths.from_autotune_key("int1") == "bool"
    assert [widths.storage_dtype(n, False) for n in ("float64", "complex128", "float16")] == [
        "float32", "complex64", "float16"]
    assert widths.storage_dtype("float64", True) == "float64"
    assert widths.representation_bytes("float32", 10) == 40 and widths.representation_bytes("float16", 10, split=True) == 40


def _kind(_device):
    letters = {"f": "float", "i": "int", "u": "uint", "b": "bool", "c": "complex"}
    for name in _INTS + _FLOATS + ("bool", "complex64", "complex128"):
        assert dtype.kind(name) == letters[np.dtype(name).kind]
    assert dtype.kind("bfloat16") == "float" and dtype.kind(dtype.DType.int32) == "int"


def _canonical_name(_device):
    for name in _INTS + _FLOATS + ("bool", "complex64"):
        assert dtype.canonical_name(name) == name
    assert dtype.canonical_name("half") == "half" and dtype.canonical_name(dtype.DType.bool_) == "bool"


def _known_dtypes(_device):
    known = dtype.known_dtypes()
    assert type(known) is tuple and list(known) == sorted(set(known))
    assert {m.name.rstrip("_") for m in dtype.DType} | set(_INTS) <= set(known)


def _promoted(_device):
    assert dtype.promoted(["float16", "float32", "float16"]) == "float32"
    assert dtype.promoted(["float32", "float64"]) == "float64" and dtype.promoted(["bfloat16", "float32"]) == "float32"
    for alone in (["float16", "bfloat16"], ["float16"], ["int64", "float16"], ["int64"], []):
        assert dtype.promoted(alone) is None, alone


def _binary_result(_device):
    for a in _INTS:
        for b in _INTS:
            expected = np.promote_types(a, b).name
            if expected == "float64":                                           # uint64 with a signed integer
                with pytest.raises(ValueError, match="uint64"):
                    dtype.binary_result(a, b)
            else:
                assert dtype.binary_result(a, b) == expected
    for a in _FLOATS + ("complex64", "complex128"):
        for b in _FLOATS + ("complex64", "complex128"):
            assert dtype.binary_result(a, b) == np.promote_types(a, b).name
    assert dtype.binary_result("bool", "bool") == "bool"
    assert dtype.binary_result("float16", "bfloat16") == dtype.binary_result("bfloat16", "float16") == "float32"
    assert dtype.binary_result("bfloat16", "float32") == "float32"
    assert dtype.binary_result("int32", "float16") == dtype.binary_result("float16", "int32") == "float16"


def _scalar_result(_device):
    for array, scalar, expected in (
            ("bool", True, "bool"), ("bool", 3, "int64"), ("int32", 1.5, "float32"), ("bool", 1.5, "float32"),
            ("int8", 127, "int8"), ("uint8", 255, "uint8"), ("int32", True, "int32"), ("float16", 7, "float16"),
            ("bfloat16", 2.5, "bfloat16"), ("float64", 2.5, "float64"), ("complex64", 2.5, "complex64"),
            ("complex128", 1j, "complex128"), ("float16", 1j, "complex64"), ("float32", 1j, "complex64"),
            ("float64", 1j, "complex128")):
        assert dtype.scalar_result(array, scalar) == expected, (array, scalar)
    for array, scalar in (("int8", 128), ("uint8", -1), ("int64", 1 << 63)):
        with pytest.raises(OverflowError, match=array):
            dtype.scalar_result(array, scalar)
    with pytest.raises(TypeError):
        dtype.scalar_result("float32", "1")


def _float_math_input(_device):
    for name in _INTS + ("bool",):
        assert dtype.float_math_input(name) == "float32"
    for name in _FLOATS + ("bfloat16", "complex64"):
        assert dtype.float_math_input(name) == name


def _policy(_device):
    whole = dtype.Policy()
    assert (whole.param, whole.compute, whole.output, whole.float32_ops_half_io) == ("float32",) * 3 + (False,)
    classes = {"float32": ("softmax", "norm"), "lower": ("matmul",), "promote": ("cat",), "float32_half_io": ("norm",),
               "scalar_fill": ("masked_fill",), "creation_fill": ("full",)}
    half = dtype.get_policy("float16", classes=classes)
    assert half.ops("float32") == {"softmax", "norm"} and half.ops("lower") == {"matmul"}
    with pytest.raises(KeyError, match="no such class"):
        half.ops("no such class")
    assert [half.op_class(op) for op in ("softmax", "matmul", "cat", "relu")] == ["float32", "lower", "promote", None]
    for op, given, expected in (
            ("softmax", ["float16"], "float32"), ("matmul", ["float32"], "float16"), ("relu", ["float16"], "float16"),
            ("cat", ["float16", "float32"], "float32"), ("matmul", ["int32", "int64"], "int64"), ("full", [], None)):
        assert half.compute_dtype(op, given) == expected, op
    half_io = half.replace(float32_ops_half_io=True)
    assert half_io.compute_dtype("norm", ["float16"]) == "float16"
    assert half_io.compute_dtype("softmax", ["float16"]) == "float32" and half.float32_ops_half_io is False
    assert half.fill_value("masked_fill", -1e9, "float16") == -65504.0
    assert half.fill_value("full", float("inf"), "float16") == 65504.0
    assert half.fill_value("full", -1e9, "float32") == -1e9 and half.fill_value("relu", 1e9, "float16") == 1e9
    assert half.fill_value("full", 1 << 20, "int32") == 1 << 20
    stated = half.as_dict()
    assert (stated["param"], stated["compute"], stated["output"]) == ("float16",) * 3
    with pytest.raises(dataclasses.FrozenInstanceError):
        half.compute = "float32"
    with pytest.raises(ValueError, match="int32"):
        dtype.Policy(compute="int32")


def _get_policy(_device):
    for spec, expected in (("params=float32,compute=float16,output=float32", ("float32", "float16", "float32")),
                           ("p=float16,c=bfloat16,o=float32", ("float16", "bfloat16", "float32")),
                           ("bfloat16", ("bfloat16",) * 3)):
        found = dtype.get_policy(spec)
        assert type(found) is dtype.Policy and (found.param, found.compute, found.output) == expected
    with pytest.raises(ValueError, match="weights"):
        dtype.get_policy("weights=float16")


def _policy_module(_device):
    module = dtype.policy
    assert module.Policy is dtype.Policy and module.get_policy is dtype.get_policy
    assert module.CLASSES == ("float32", "lower", "promote", "float32_half_io", "scalar_fill", "creation_fill")
    shipped = module.default_classes()
    assert set(shipped) == set(module.CLASSES) and all(shipped.values())
    assert "softmax" in shipped["float32"] and "matmul" in shipped["lower"] and not shipped["float32"] & shipped["lower"]
    rows = module.shipped_decode_rows_full_precision()
    assert type(rows) is int and rows >= 1


def _compute_now(_device):
    with _compute_kept() as before:
        assert type(before) is dtype.Compute and dtype.compute() is before
        dtype.set_compute(graph_dtype="float16")
        assert dtype.compute() == dataclasses.replace(before, graph_dtype="float16") and dtype.compute() is not before
    assert dtype.compute() == before


def _set_compute(_device):
    with _compute_kept() as before:
        assert dtype.set_compute(dtype="bfloat16", native_bf16=True) is before
        during = dtype.set_compute(native_bf16=False)
        assert (during.dtype, during.native_bf16, dtype.compute().dtype) == ("bfloat16", True, "bfloat16")
        assert dtype.set_compute(decode_rows_full_precision=3).native_bf16 is False
        assert dtype.compute().decode_rows_full_precision == 3
        held = dtype.compute()
        with pytest.raises(TypeError, match="no_such_field"):
            dtype.set_compute(no_such_field=1)
        for refused in (0, -1, 2.5):
            with pytest.raises(ValueError, match="decode_rows_full_precision"):
                dtype.set_compute(decode_rows_full_precision=refused)
        assert dtype.compute() is held                                          # a refusal leaves the record


def _has_native_bf16(_device):
    with _compute_kept():
        for state in (True, False):
            dtype.set_compute(native_bf16=state)
            assert dtype.has_native_bf16() is state


def _compute_dtype_set(_device):
    with _compute_kept() as before:
        for name in ("float16", "bfloat16", None):
            assert dtype.set_compute_dtype(name) is None
            assert dtype.compute() == dataclasses.replace(before, dtype=name)


def _compute_dtype_got(_device):
    with _compute_kept():
        for name in ("float32", "float16", None):
            dtype.set_compute(dtype=name)
            assert dtype.get_compute_dtype() == name


def _profile_entry(read, field, allowed):
    def check(_device):
        for value in allowed:
            assert read({"architecture": "card", "precision": {field: value}}) == value
        for absent in ({"architecture": "card"}, {"architecture": "card", "precision": {field: "sideways"}}):
            with pytest.raises(ValueError, match=field):
                read(absent)
    return check


def _attention_weights(_device):
    _profile_entry(dtype.attention_weights_precision, "attention_weights", ("single", "operand"))(_device)
    assert dtype.attention_weights_precision({}) in ("single", "operand")       # the library's generic entry


def _accumulator_dtype(_device):
    assert [dtype.contraction_accumulator_dtype(n) for n in ("float16", "bfloat16", "float32", "float64")] == [
        "float32", "float32", "float32", "float64"]
    with pytest.raises(ValueError, match="int32"):
        dtype.contraction_accumulator_dtype("int32")


def _accumulator_bytes(_device):
    for name in _FLOATS + ("bfloat16",):
        assert dtype.contraction_accumulator_bytes(dtype.itemsize.itemsize(name)) == dtype.itemsize.itemsize(
            dtype.contraction_accumulator_dtype(name))
    with pytest.raises(ValueError, match="1-byte"):
        dtype.contraction_accumulator_bytes(1)


def _constant_load(_device):
    for built, compute, wide, expected in (
            ("bfloat16", "float16", True, "float16"), ("bfloat16", "bfloat16", True, "bfloat16"),
            ("bfloat16", "float32", True, "float32"), ("float64", "float16", False, "float32"),
            ("float64", "float16", True, "float64"), ("complex128", "float32", False, "complex64"),
            ("int64", "float16", False, "int64"), ("float32", "float16", False, "float32")):
        assert dtype.constant_load_dtype(built, compute, wide) == expected


def _saturate(_device):
    for name in ("float16", "bfloat16"):
        top = dtype.finfo(name).max
        assert dtype.saturate_scalar(1e39, name) == top and dtype.saturate_scalar(-1e39, name) == -top
        assert dtype.saturate_scalar(1.25, name) == 1.25 and dtype.saturate_scalar(float("-inf"), name) == -math.inf
        assert math.isnan(dtype.saturate_scalar(math.nan, name)) and dtype.saturate_scalar(True, name) is True
    assert dtype.saturate_scalar(1e39, "float32") == 1e39


def _bits_to_f32(_device):
    bits, expected = _bf16_values()
    found = dtype.bf16_bits_to_f32(bits)
    assert found.dtype == np.float32 and np.array_equal(found.view(np.uint32), expected.view(np.uint32))
    assert dtype.bf16_bits_to_f32(bits.reshape(256, 256)).shape == (256, 256)


def _bits_to_f16(_device):
    bits, wide = _bf16_values()
    nan = np.isnan(wide)
    with np.errstate(over="ignore", invalid="ignore"):
        expected = wide.astype(np.float16)
    found = dtype.bf16_bits_to_f16(bits)
    assert found.dtype == np.float16 and np.array_equal(found[~nan].view(np.uint16), expected[~nan].view(np.uint16))
    assert np.isnan(found[nan]).all() and np.array_equal(np.signbit(found), np.signbit(wide))
    held = dtype.bf16_bits_to_f16(bits, saturate=True)
    past = ~nan & np.isinf(expected)                                    # an infinity included, as documented
    assert past.any() and np.array_equal(held[past], np.copysign(np.float16(65504), wide[past]).astype(np.float16))
    assert np.array_equal(held[~nan & ~past], expected[~nan & ~past])
    out = np.empty(bits.size, np.float16)
    assert np.shares_memory(dtype.bf16_bits_to_f16(bits, out=out), out)
    assert np.array_equal(out.view(np.uint16), found.view(np.uint16))
    fixed = np.empty(bits.size, np.float16)
    fixed.flags.writeable = False
    for refused in (np.empty(3, np.float16), np.empty(bits.size, np.float32), fixed):
        with pytest.raises(ValueError):
            dtype.bf16_bits_to_f16(bits, out=refused)


def _amp_output(_device):
    for compute, graph, safe, narrowed, built, expected in (
            ("bfloat16", "bfloat16", False, False, None, "bfloat16"), ("bfloat16", "float32", True, True, None, "float32"),
            ("bfloat16", "bfloat16", True, False, "float32", "float32"),
            ("bfloat16", "bfloat16", False, True, "float32", "bfloat16"),
            ("float16", "float16", False, False, None, "float32"), ("float16", "float16", True, False, None, "float16"),
            ("float16", "float16", False, True, None, "float16"),
            ("float16", "float16", True, False, "float32", "float32"),
            ("float16", "float16", True, True, "float32", "float16")):
        assert dtype.amp_fp32_output_dtype(compute, graph, safe, narrowed, built) == expected, (compute, graph, safe)
    with pytest.raises(ValueError):
        dtype.amp_fp32_output_dtype("float32", "float32", True, True)


def _built_name(_device):
    assert dtype.built_output_dtype_name({"output_dtypes": ["lib.bfloat16", "lib.int64"]}) == "bfloat16"
    assert dtype.built_output_dtype_name({"output_dtypes": ["float32"]}) == "float32"
    for silent in (None, {}, {"output_dtypes": []}, {"nested": {"output_dtypes": ["float32"]}}):
        assert dtype.built_output_dtype_name(silent) is None


def _built_complex(_device):
    assert dtype.built_output_is_complex({"output_dtypes": ["float32", "lib.complex64"]}) is True
    for real in (None, {}, {"output_dtypes": ["float32"]}, {"op": "view_as_complex", "input_dtypes": ["complex64"]}):
        assert dtype.built_output_is_complex(real) is False


_DTYPE = tuple(DoorInfo.contract("nbxtensor.dtype", name, check) for name, check in (
    ("parse_dtype", _parse_dtype), ("dtype_size", _dtype_size), ("itemsize", _itemsize_module), ("kind", _kind),
    ("canonical_name", _canonical_name), ("known_dtypes", _known_dtypes), ("promoted", _promoted),
    ("binary_result", _binary_result), ("scalar_result", _scalar_result), ("float_math_input", _float_math_input),
    ("Policy", _policy), ("get_policy", _get_policy), ("policy", _policy_module), ("compute", _compute_now),
    ("set_compute", _set_compute), ("has_native_bf16", _has_native_bf16), ("set_compute_dtype", _compute_dtype_set),
    ("get_compute_dtype", _compute_dtype_got), ("Compute", _compute),
    ("attention_operand_alignment", _profile_entry(dtype.attention_operand_alignment, "attention_operands",
                                                   ("narrowest", "widest"))),
    ("attention_weights_precision", _attention_weights), ("contraction_accumulator_dtype", _accumulator_dtype),
    ("contraction_accumulator_bytes", _accumulator_bytes), ("constant_load_dtype", _constant_load),
    ("saturate_scalar", _saturate), ("bf16_bits_to_f32", _bits_to_f32), ("bf16_bits_to_f16", _bits_to_f16),
    ("amp_fp32_output_dtype", _amp_output), ("built_output_dtype_name", _built_name),
    ("built_output_is_complex", _built_complex),
)) + (
    DoorInfo.contract("nbxtensor", "DType", _dtype_members, aliases=[("nbxtensor.dtype", "DType")]),
    DoorInfo.contract("nbxtensor", "finfo", _finfo, aliases=[("nbxtensor.dtype", "finfo")]),
    DoorInfo.contract("nbxtensor.dtype", "FInfo", _finfo_record, aliases=[("nbxtensor.dtype", "FloatLimits")]),
)


# ---- nbxtensor.random -----------------------------------------------------------------------------------------------
class _Words:
    """The reference of every seeded host draw, written from the published algorithm: MT19937's 32-bit words as NumPy's
    own generator gives them, and the three laws of the CPU generator the contract names."""

    def __init__(self, seed):
        self.source = np.random.RandomState(seed & 0xFFFFFFFF)

    def words(self, count):
        return self.source.randint(0, 1 << 32, size=count, dtype=np.uint32)

    def uniform(self, count):
        return (self.words(count) & 0xFFFFFF).astype(np.float32) / np.float32(1 << 24)

    def normal(self, count):
        """Box-Muller over blocks of sixteen uniforms, the last block redrawn whole when the count is no multiple."""
        assert count >= 16
        drawn = self.uniform(count).astype(np.float64)

        def block(u):
            radius, angle = np.sqrt(-2.0 * np.log(1.0 - u[:8])), 2.0 * np.pi * u[8:]
            return np.concatenate([radius * np.cos(angle), radius * np.sin(angle)])
        for start in range(0, count - 15, 16):
            drawn[start:start + 16] = block(drawn[start:start + 16])
        if count % 16:
            drawn[-16:] = block(self.uniform(16).astype(np.float64))
        return drawn


@contextlib.contextmanager
def _run_seed(seed):
    """The run stream armed on `seed`, disarmed at the end."""
    random.set_run_seed(seed)
    try:
        yield
    finally:
        random.set_run_seed(None)


def _generator(_device):
    source, reference = random.Generator(42), _Words(42)
    assert source.initial_seed == 42 and source.algorithm == "mt19937"
    for count in (16, 4096, 100):                                               # one stream, continued call after call
        found = source.normal((count,))
        assert found.dtype == np.float32 and np.abs(found - reference.normal(count)).max() < 2e-6
    found = source.uniform((3, 7))
    assert found.dtype == np.float32 and np.array_equal(found.ravel(), reference.uniform(21))
    found = source.integers(-5, 12, (1000,))
    assert found.dtype == np.int64 and np.array_equal(found, -5 + (reference.words(1000) % 17).astype(np.int64))
    for low, high in ((3, 3), (4, 3), (0, 1 << 32)):
        with pytest.raises(ValueError):
            source.integers(low, high, (1,))
    for refused in ("42", 4.2, None, True):
        with pytest.raises(TypeError):
            random.Generator(refused)


def _mt_randn(_device):
    for seed, extents in ((0, (16,)), (42, (4, 5, 3)), (2 ** 32 - 1, (1, 4, 64, 64))):
        found = random.mt_randn(seed, extents)
        assert found.shape == extents and found.dtype == np.float32
        assert np.abs(found.ravel() - _Words(seed).normal(found.size)).max() < 2e-6
        assert np.array_equal(found, random.mt_randn(seed, extents))
    assert random.mt_randn(1, (3,)).shape == (3,) and random.mt_randn(1, (16,), "float16").dtype == np.float16
    assert random.mt_randn(1, (16,), "bfloat16").dtype == np.uint16             # as its patterns


def _set_run_seed(_device):
    with _run_seed(7):
        first = (random.next_seed(), random.next_normal((20,)), random.next_seed())
        random.set_run_seed(7)                                                  # the counter and the generator restart
        again = (random.next_seed(), random.next_normal((20,)), random.next_seed())
        assert (first[0], first[2]) == (again[0], again[2]) and np.array_equal(first[1], again[1])
        random.set_run_seed(8)
        assert random.next_seed() != first[0]
    assert random.active() is False


def _active(_device):
    assert random.active() is False
    with _run_seed(0):                                                          # zero is a seed
        assert random.active() is True
    assert random.active() is False


def _splitmix64(seed, counter):
    mask = (1 << 64) - 1
    x = (seed * 0x9E3779B97F4A7C15 + counter * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & mask
    return (x ^ (x >> 31)) & 0x7FFFFFFF


def _next_seed(_device):
    with _run_seed(42):
        found = [random.next_seed() for _ in range(64)]
    first = 0 if found[0] == _splitmix64(42, 0) else 1
    assert found == [_splitmix64(42, first + i) for i in range(64)] and len(set(found)) == 64
    with pytest.raises(RuntimeError):
        random.next_seed()


def _stream_draw(draw, expected, tolerance):
    """`draw` continues one generator, the run seed's own, and is refused when no run seed is armed."""
    def check(_device):
        reference = _Words(42)
        with _run_seed(42):
            for extents in ((4, 8), (100,)):
                found = draw(extents)
                assert found.shape == extents and found.dtype == np.float32
                assert np.abs(found.ravel() - expected(reference, found.size)).max() <= tolerance
        with pytest.raises(RuntimeError):
            draw((1,))
    return check


def _init_draw(device):
    _stream_draw(random.init_draw, _Words.normal, 2e-6)(device)
    with _run_seed(5):
        assert random.init_draw((32,), "float16").dtype == np.float16
        random.set_run_seed(5)
        noise = random.init_draw((32,))
        random.set_run_seed(5)
        assert np.array_equal(random.next_normal((32,)), noise)                 # one generator serves both


def _softmax(logits):
    shifted = np.exp(logits - logits.max())
    return shifted / shifted.sum()


def _seeded_stream(_device):
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
    stream, twin = random.SeededDrawStream(3), random.SeededDrawStream(3)
    drawn = [int(stream.draw(logits.copy(), 1.0, 0, 1.0, [], 1.0)) for _ in range(4000)]
    assert drawn == [int(twin.draw(logits.copy(), 1.0, 0, 1.0, [], 1.0)) for _ in range(4000)]
    assert stream.draws == 4000 and np.abs(np.bincount(drawn, minlength=4) / 4000 - np.exp(logits)).max() < 0.03
    assert int(stream.draw(logits.copy(), 0.0, 0, 1.0, [], 1.0)) == 0 and stream.draws == 4000   # greedy draws nothing
    assert {int(stream.draw(logits.copy(), 1.0, 2, 1.0, [], 1.0)) for _ in range(200)} == {0, 1}
    assert {int(stream.draw(logits.copy(), 1.0, 0, 0.4, [], 1.0)) for _ in range(50)} == {0}
    assert int(stream.draw(np.array([2.0, 1.9]), 0.0, 0, 1.0, [0], 2.0)) == 1   # the seen id is penalised
    for unusable in ([0.0, math.nan], [0.0, math.inf], [-math.inf, -math.inf]):
        with pytest.raises(errors.UnusableDistribution):
            stream.draw(np.array(unusable), 1.0, 0, 1.0, [], 1.0)


def _seeded_gaussian(_device):
    found = random.seeded_gaussian(11, (3, 50))
    assert found.dtype == np.float32
    assert np.array_equal(found, np.random.default_rng(11).standard_normal((3, 50), dtype=np.float32))


def _id_draw(draw):
    """One id from a host row: greedy at temperature 0, the penalty first, else the nucleus' softmax law."""
    def check(_device):
        logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
        assert draw(logits.copy(), 0.0) == 0
        assert draw(np.array([2.0, 1.9, -1.0]), 0.0, seen_ids=[0], repetition_penalty=2.0) == 1
        rng = np.random.default_rng(1)
        drawn = [draw(logits.copy(), 2.0, rng=rng) for _ in range(4000)]
        assert np.abs(np.bincount(drawn, minlength=4) / 4000 - _softmax(logits / 2.0)).max() < 0.03
        assert {draw(logits.copy(), 1.0, top_p=0.7, rng=rng) for _ in range(200)} == {0, 1}
        again = np.random.default_rng(1)
        assert drawn[:50] == [draw(logits.copy(), 2.0, rng=again) for _ in range(50)]
    return check


def _masked_draw(device):
    _id_draw(random.draw_from_masked_logits)(device)
    rng, logits = np.random.default_rng(2), np.log(np.array([0.5, 0.3, 0.15, 0.05]))
    kept = {random.draw_from_masked_logits(logits.copy(), 1.0, min_p=0.4, rng=rng) for _ in range(300)}
    assert kept == {0, 1}                                                       # under 0.4 of the largest: cut


def _repetition_penalty(_device):
    logits = np.array([2.0, -2.0, 1.0, 0.0])
    found = random.apply_repetition_penalty(logits, [0, 1, 1, 3, 99, -7], 2.0)
    assert np.array_equal(found, [1.0, -4.0, 1.0, 0.0]) and np.shares_memory(found, logits)


@contextlib.contextmanager
def _pin(value):
    """`NBX_FORCE_RAND_SEED` at `value` (None: absent), as it was at the end."""
    before = os.environ.pop("NBX_FORCE_RAND_SEED", None)
    if value is not None:
        os.environ["NBX_FORCE_RAND_SEED"] = value
    try:
        yield
    finally:
        os.environ.pop("NBX_FORCE_RAND_SEED", None)
        if before is not None:
            os.environ["NBX_FORCE_RAND_SEED"] = before


def _pinned_seed(_device):
    for value, expected in ((None, None), ("", None), ("17", 17), ("yes", 1234)):
        with _pin(value):
            assert random.pinned_seed() == expected


def _pinned_normal(_device):
    with _pin("17"):
        found = random.pinned_normal((4, 9))
    assert found.dtype == np.float32
    assert np.array_equal(found, np.random.RandomState(17).standard_normal((4, 9)).astype(np.float32))


def _rng_state(device):
    random.manual_seed(5, device)
    state = random.device_rng_state(device)
    assert type(state) is nt.Tensor and tuple(state.shape) == (2,) and dtype.canonical_name(state.dtype) == "int64"
    assert state.numpy().tolist() == [5, 0]
    assert random.device_rng_state(device).data_ptr() == state.data_ptr()       # persistent: one address


def _manual_seed(device):
    address = random.device_rng_state(device).data_ptr()
    draws = []
    for seed in (5, 6, 5, (1 << 31) + 5):
        assert random.manual_seed(seed, device) is None
        state = random.device_rng_state(device)
        assert state.data_ptr() == address and state.numpy().tolist() == [seed % (1 << 31), 0]
        draws.append((nt.rand((64,), device=device).numpy(), nt.rand((64,), device=device).numpy()))
        assert random.device_rng_state(device).numpy()[1] > 0                   # the draws advance the offset
    for one, other in ((0, 2), (0, 3)):
        assert all(np.array_equal(a, b) for a, b in zip(draws[one], draws[other]))
    assert not np.array_equal(draws[0][0], draws[1][0]) and not np.array_equal(draws[0][0], draws[0][1])


def _graph_capturable(_device):
    with _pin(None):
        assert random.is_rng_graph_capturable() is True
        with _run_seed(1):
            assert random.is_rng_graph_capturable() is False
    with _pin("3"):
        assert random.is_rng_graph_capturable() is False


_RANDOM = tuple(DoorInfo.contract("nbxtensor.random", name, check) for name, check in (
    ("Generator", _generator), ("mt_randn", _mt_randn), ("set_run_seed", _set_run_seed), ("active", _active),
    ("next_seed", _next_seed), ("next_normal", _stream_draw(random.next_normal, _Words.normal, 2e-6)),
    ("next_uniform", _stream_draw(random.next_uniform, _Words.uniform, 0.0)), ("init_draw", _init_draw),
    ("SeededDrawStream", _seeded_stream), ("seeded_gaussian", _seeded_gaussian),
    ("draw_from_probabilities", _id_draw(random.draw_from_probabilities)), ("draw_from_masked_logits", _masked_draw),
    ("apply_repetition_penalty", _repetition_penalty), ("pinned_seed", _pinned_seed), ("pinned_normal", _pinned_normal),
)) + (
    DoorInfo.contract("nbxtensor.random", "device_rng_state", _rng_state, requires_device=True),
    DoorInfo.contract("nbxtensor", "manual_seed", _manual_seed, aliases=[("nbxtensor.random", "manual_seed")],
                      requires_device=True),
    DoorInfo.contract("nbxtensor", "is_rng_graph_capturable", _graph_capturable,
                      aliases=[("nbxtensor.random", "is_rng_graph_capturable")]),
)


# ---- nbxtensor.device -----------------------------------------------------------------------------------------------
def _child(source, **environ):
    """What `source` prints last, as JSON, from an interpreter of its own: for a door that changes the whole process."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if p), **environ}
    done = subprocess.run([sys.executable, "-c", source], env=env, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


def _device_count(device):
    seen = devices.count()
    assert type(seen) is int and seen > device
    for index in range(seen):
        devices.select(index)
        assert devices.current() == index
    devices.select(device)
    with pytest.raises(RuntimeError, match=str(seen)):
        devices.select(seen)
    assert devices.current() == device


def _device_current(device):
    for index in [*range(devices.count()), device]:
        devices.select(index)
        assert devices.current() == index


def _selects(door):
    """`select` and `select_for_launch`: every spelling of one device, and what is no device of the backend."""
    def check(device):
        kind = devices.gpu_backend()
        other = {"cuda": "metal", "metal": "cuda"}.get(kind, "cuda")
        for spelled in (device, nt.Device(kind, device), f"{kind}:{device}"):
            assert door(spelled) is None and devices.current() == device
        for refused in ("cpu", nt.Device("cpu", 0), nt.Device(other, 0), f"{other}:0", "gpu", True, -1, 1.0):
            with pytest.raises(errors.DeviceNotNamed):
                door(refused)
        assert devices.current() == device
        found = _on(device, np.full((3, 5), 2.0, np.float32)) * 3.0
        assert np.array_equal(found.numpy(), np.full((3, 5), 6.0, np.float32))
    return check


def _waits(door):
    """`synchronize` and `drain`: what a stream was given before the call is done after it."""
    def check(device):
        devices.select(device)
        for extents in ((1,), (1 << 10, 1 << 10), (48, 1 << 20)):
            values = _uniform(extents, seed=extents[0])
            source = _on(device, values)
            landed = nt.Tensor.empty_host(extents, nt.DType.float32, pinned=True)
            stream = memory.Stream(device)
            try:
                memory.copy_async(source, landed, stream=stream)
                door(device)
                assert np.array_equal(landed.numpy(), values)
            finally:
                stream.close()
        assert devices.current() == device
    return check


def _mem_info(device):
    free, total = devices.mem_info(device)
    assert type(free) is int and type(total) is int and 0 < free <= total
    devices.select(device)
    assert devices.mem_info()[1] == devices.mem_info(nt.Device.default().index)[1] == total
    with pytest.raises(errors.DeviceQueryFailed):
        devices.mem_info(devices.count())
    assert devices.current() == device


def _most_free(device):
    devices.select(device)
    found = devices.most_free()
    frees = [devices.mem_info(index)[0] for index in range(devices.count())]
    assert found in range(len(frees)) and frees[found] >= max(frees) - 512 * _MIB
    assert devices.current() == device


def _target_name(device):
    devices.select(device)
    kind, _, arch = devices.target_name().partition("-")
    assert kind == {"metal": "mps"}.get(devices.gpu_backend(), devices.gpu_backend()) and arch and arch == arch.lower() and " " not in arch
    assert devices.target_name() == devices.properties(device).target


def _declare_target(_device):
    for maker, capability in (("apple", "4"), ("intel", "12.0"), ("nvidia", "7.0.1"), ("nvidia", "seven"), ("amd", "")):
        with pytest.raises(errors.TargetNotDeclarable, match=maker):
            devices.declare_target(maker, capability)
    found = _child("import json\nfrom nbxtensor import device\nsaid = []\n"
                   "for maker, capability in (('nvidia', '7.0'), ('NVIDIA', '8'), ('nvidia', '12.1')):\n"
                   "    device.declare_target(maker, capability)\n"
                   "    said.append(device.target_name())\n"
                   "print(json.dumps(said))")
    assert found == ["cuda-70", "cuda-80", "cuda-121"]


def _unified_limit(device):
    if devices.gpu_backend() != "metal":
        for key in ("working_set_bytes", "max_buffer_bytes"):
            with pytest.raises(errors.BackendUnavailable):
                devices.unified_memory_limit(key)
        return
    working, largest = (devices.unified_memory_limit(key) for key in ("working_set_bytes", "max_buffer_bytes"))
    assert working == devices.mem_info(device)[1] and 0 < largest


def _gpu_backend(device):
    kind = devices.gpu_backend()
    assert kind in ("cuda", "hip", "metal", "xpu")
    assert devices.available(kind) and str(nt.Device.default()) == f"{kind}:{devices.current()}"


def _set_cpu_threads(_device):
    for refused in (0, -2, 2.7, "3"):
        with pytest.raises(ValueError, match="one thread or more"):
            devices.set_cpu_threads(refused)
    blas = devices.cpu_blas()
    kind = blas.blas()[0]
    try:
        for threads in (1, 3, 2):
            assert devices.set_cpu_threads(threads) is None
            if kind == "openblas":
                assert blas.blas_threads_of_this_thread() == threads
    finally:
        devices.set_cpu_threads(None)
    assert kind != "openblas" or blas.blas_threads_of_this_thread() >= 1


def _set_fp64_support(_device):
    for refused in (1, None, "yes"):
        with pytest.raises(TypeError, match="takes a bool"):
            devices.set_fp64_support(refused)
    values = _uniform((7, 9), seed=3)
    found = _child("import json, numpy as np, nbxtensor as nt\nfrom nbxtensor import device\n"
                   "carried = device.device_facts().kernels_carry_fp64()\n"
                   "x = nt.Tensor.from_numpy(np.random.default_rng(3).uniform(-1, 1, (7, 9)).astype(np.float32), device=0)\n"
                   "device.set_fp64_support(False)\n"
                   "try:\n    x.to(nt.DType.float64)\n    refused = ''\n"
                   "except RuntimeError as e:\n    refused = str(e)\n"
                   "device.set_fp64_support(carried)\n"
                   "print(json.dumps([carried, refused, x.to(nt.DType.float64).numpy().tolist() if carried else None]))")
    assert found[0] is (devices.gpu_backend() != "metal") and "have no float64" in found[1]
    if found[0]:
        assert np.array_equal(np.array(found[2]), values.astype(np.float64))


def _kernels_read_address(_device):
    assert devices.backend_kernels_read_data_ptr() is {"cuda": True, "hip": True, "xpu": False, "metal": False}[
        devices.gpu_backend()]


def _device_label(device):
    kind = devices.gpu_backend()
    devices.select(device)
    for named in (device, nt.Device(kind, device), _on(device, np.ones(3, np.float32)), None):
        assert devices.device_label(named) == f"{kind}:{device}"
    assert devices.device_label(7) == f"{kind}:7"
    assert devices.device_label(nt.Tensor.from_numpy(np.ones(3, np.float32), device="cpu")) == "cpu:0"
    assert devices.device_label(nt.Device("cpu", 0)) == "cpu:0"
    for refused in (-1, True, "metal"):
        with pytest.raises(errors.DeviceNotNamed):
            devices.device_label(refused)


def _invalidate_cache(device):
    devices.select(device)
    assert devices.invalidate_device_cache() is None and devices.current() == device
    found = _on(device, np.arange(6, dtype=np.float32)) + 1.0
    assert found.numpy().tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]


def _apple_silicon(_device):
    expected = platform.system() == "Darwin" and platform.machine() == "arm64"
    assert devices.is_apple_silicon() is expected


def _cpu_backend_installed(_device):
    assert devices.cpu_backend_installed() is bool(devices.cpu_backend().triton_cpu_installed())


def _prewarm_compiler(_device):
    found = _child("import json, threading, numpy as np, nbxtensor as nt\nfrom nbxtensor import device\n"
                   "before = set(threading.enumerate())\n"
                   "answer = device.prewarm_compiler()\n"
                   "started = [t for t in threading.enumerate() if t not in before]\n"
                   "x = nt.Tensor.from_numpy(np.arange(5, dtype=np.float32), device=0) * 2.0\n"
                   "[t.join() for t in started]\n"
                   "print(json.dumps([answer, [t.daemon for t in started], x.numpy().tolist()]))")
    assert found == [None, [True], [0.0, 2.0, 4.0, 6.0, 8.0]]


def _device_facts(device):
    facts = devices.device_facts()
    assert [facts.memory_gb(mb) for mb in (16384, 16160, "24576", 0, -5, None, "much")] == [16, 16, 24, None, None, None,
                                                                                           None]
    read = facts.read(device)
    held = devices.properties(device)
    assert {name: entry["value"] for name, entry in read["facts"].items()} == dict(held.facts) != {}
    before = facts.declared_device_memory()
    facts.declare_device_memory(91, 40 << 30)
    try:
        assert facts.device_memory_gb(91) == 40 and facts.declared_device_memory() == {**before, 91: 40 << 30}
    finally:
        facts.declare_device_memory(91, None)
    assert facts.declared_device_memory() == before


def _device_files(_device):
    files = devices.device_files()
    described = [(vendor, name) for vendor, name, _path in files.names()]
    assert len(described) == len(set(described)) and ("apple", "apple_m4_pro") in described
    for vendor, name in described:
        assert files.read(vendor, name) != {}
    assert files.read("apple", "no_such_chip") == {}
    assert files.merge({"a": {"x": 1}}, {"a": {"y": 2}, "b": 3}) == {"a": {"x": 1, "y": 2}, "b": 3}
    with pytest.raises(ValueError, match="a.x"):
        files.merge({"a": {"x": 1}}, {"a": {"x": 2}})
    name, description = files.for_pci_id("intel", 0x7D51)
    assert name == "arl_h" and 0x7D51 in description["pci_device_ids"]
    assert files.for_pci_id("intel", 0x1) is None


def _install_help(_device):
    door = devices.install_help()
    with tempfile.TemporaryDirectory() as root:
        for address, (kind, vendor, model) in {"0000:01:00.0": ("0x030000", "0x10de", "0x1db6"),
                                               "0000:02:00.0": ("0x038000", "0x8086", "0x7d51"),
                                               "0000:03:00.0": ("0x010802", "0x144d", "0xa808")}.items():
            place = Path(root) / address
            place.mkdir()
            for name, text in (("class", kind), ("vendor", vendor), ("device", model)):
                (place / name).write_text(text + "\n")
        assert door.pci_display_devices(root) == [(0x10DE, 0x1DB6, "0000:01:00.0"), (0x8086, 0x7D51, "0000:02:00.0")]
    if devices.gpu_backend() == "cuda":
        assert door.one_device_env(1, {"CUDA_VISIBLE_DEVICES": "4,5"}) == {"CUDA_VISIBLE_DEVICES": "5"}
        assert door.one_device_env(2, {})["CUDA_VISIBLE_DEVICES"] == "2"
        with pytest.raises(RuntimeError, match="not among the 2"):
            door.one_device_env(2, {"CUDA_VISIBLE_DEVICES": "4,5"})
    else:
        with pytest.raises(RuntimeError, match="hides devices"):
            door.one_device_env(0, {})


def _cpu_backend(_device):
    door = devices.cpu_backend()
    assert door.triton_cpu_installed() in (True, False) and "triton-cpu" in door.get_install_instructions()


def _metal_backend(_device):
    door = devices.metal_backend()
    assert door.is_apple_silicon() is devices.is_apple_silicon()
    assert door.triton_metal_available() is (devices.gpu_backend() == "metal")
    assert door.is_backend_refusal(ValueError("no backend said this")) is False


def _backend_floor(_device):
    door = devices.backend_floor()
    assert door.parse_version("3.8.0+gitabc") == ((3, 8, 0), False)
    assert door.parse_version("3.5.0rc1") == ((3, 5, 0), True)
    floor = door.declared_floor_str()
    assert door.ensure(floor) is None and floor in door.install_hint()
    with pytest.raises(door.TritonBelowFloor, match="2.1.0"):
        door.ensure("2.1.0")


def _level_zero(_device):
    door = devices.level_zero()
    assert door.result_name(0x70000001) == "ZE_RESULT_ERROR_DEVICE_LOST"
    assert door.result_name(0x123) == "ze_result_t 0x123"
    assert door.level_zero_device_available() in (True, False)


def _device_names(device):
    door = devices.device_names()
    assert door.arch_string("Apple M4 Pro") == "apple-m4-pro"
    assert [door.accelerator_index(name) for name in ("cuda:1", "mps", "cpu")] == [1, 0, None]
    values = _uniform((5, 3), seed=8)
    placed = door.to_named_device(nt.Tensor.from_numpy(values), f"{devices.gpu_backend()}:{device}")
    assert devices.device_label(placed) == f"{devices.gpu_backend()}:{device}"
    assert np.array_equal(placed.numpy(), values)


def _process_memory(device):
    door = devices.process_memory()
    if devices.gpu_backend() == "metal":
        assert door.driver_release() is None and door.device_memory_info(device) is None
        assert door.process_device_bytes(device) is None
        return
    assert door.driver_release().split(".")[0].isdigit()
    total, free, used = door.device_memory_info(device)
    assert 0 <= free <= total and 0 < used <= total and total >= devices.mem_info(device)[1]
    held = _on(device, np.ones((64, 1 << 18), np.float32))
    assert door.process_device_bytes(device) >= held.nbytes()


def _device_measure(_device):
    door = devices.device_measure()
    found = door.matmul_tflops("float16", sizes=(128, 256), warmup=1, rep=3)
    assert set(found["per_size"]) == {128, 256} and found["best"] == max(found["per_size"].values()) > 0
    assert door.gemv_gbps("float16", 256, 512, 3) >= 0
    rates = door.copies(4 * _MIB, 2)
    assert set(rates) == {"memory_gbps", "h2d_gbps", "d2h_gbps", "h2d_pageable_gbps"} and min(rates.values()) > 0


def _install_metal(_device):
    door = devices.install_metal()
    wheels = [("https://example.org/a-1.0-py3-none-any.whl", "0" * 64), ("https://example.org/b-2.0-py3-none-any.whl",
                                                                       "f" * 64)]
    assert door.requirements_text(wheels).splitlines() == [f"{url} --hash=sha256:{digest}" for url, digest in wheels]
    command = door.pip_command("wheels.txt")
    assert command[:4] == [sys.executable, "-m", "pip", "install"] and command[-2:] == ["-r", "wheels.txt"]
    assert {"--no-deps", "--require-hashes", "--no-index"} <= set(command)


def _runtime(device):
    door = devices.runtime()
    placed = _on(device, np.ones(4, np.float32))
    assert door.gpu_backend() == devices.gpu_backend()
    assert door.device_label(placed) == devices.device_label(placed)
    assert door.set_device(placed) is None and devices.current() == device
    assert door.backend_table() and door.gpu_runtime() is not None


def _cpu_blas(_device):
    door = devices.cpu_blas()
    kind, library = door.blas()
    assert library is not None and (kind == "openblas" or platform.system() == "Darwin")
    for refused in (0, 1.5):
        with pytest.raises(ValueError, match="one thread or more"):
            door.set_blas_threads(refused)
    try:
        door.set_blas_threads(1)
        assert door.blas_threads_of_this_thread() in ((1,) if kind in ("openblas", "accelerate") else (None,))
    finally:
        devices.set_cpu_threads(None)


def _host_measure(_device):
    door = devices.host_measure()
    assert door.host_matmul_gflops(256) > 0 and door.host_memory_gbps(4 * _MIB) > 0


def _frozen_plan(device):
    door = devices.frozen_plan()
    values = _uniform((6, 4, 5), seed=12)
    turned = _on(device, values).permute(2, 0, 1)
    expected = values.transpose(2, 0, 1)
    copied = door.heap_copy(turned)
    assert copied.is_contiguous() and not copied.is_same_memory(turned) and np.array_equal(copied.numpy(), expected)
    digest = door.values_sha256(turned)
    assert digest == door.values_sha256(copied) == door.values_sha256(_on(device, expected))
    assert digest != door.values_sha256(_on(device, expected + 1)) != door.values_sha256(_on(device, values))
    recorded = _on(device, np.zeros((5, 6, 4), np.float32))
    door.copy_into(recorded, turned)
    assert np.array_equal(recorded.numpy(), expected)
    halves = np.arange(40, dtype=np.float16)
    assert np.array_equal(np.asarray(door.head_values(_on(device, halves), 16)).ravel(), halves[:8])


def _install_launcher(_device):
    source = ("import json, numpy as np, nbxtensor as nt\nfrom nbxtensor import device\n"
              "said = [device.install_launcher(), device.install_launcher(True), device.install_launcher()]\n"
              "x = nt.Tensor.from_numpy(np.arange(4, dtype=np.float32), device=0) * 2.0\n"
              "print(json.dumps([said, x.numpy().tolist()]))")
    assert _child(source, NBX_LAUNCHER="nbx") == [[True, True, True], [0.0, 2.0, 4.0, 6.0]]
    assert _child(source, NBX_LAUNCHER="triton") == [[False, True, True], [0.0, 2.0, 4.0, 6.0]]


def _release_context(_device):
    found = _child("import json, numpy as np, nbxtensor as nt\nfrom nbxtensor import device\n"
                   "def doubled():\n"
                   "    return (nt.Tensor.from_numpy(np.arange(4, dtype=np.float32), device=0) * 2.0).numpy().tolist()\n"
                   "first = doubled()\nanswer = device.release_device_context(0)\n"
                   "print(json.dumps([first, answer.status, answer.released, answer.backend, answer.device, doubled()]))")
    kind = devices.gpu_backend()
    status = "nothing_held" if kind == "metal" else "released"
    assert found == [[0.0, 2.0, 4.0, 6.0], status, status == "released", kind, 0, [0.0, 2.0, 4.0, 6.0]]


def _available(_device):
    kind = devices.gpu_backend()
    assert devices.available() is True and devices.available(kind) is True and devices.available("cpu") is True
    for other in {"cuda", "hip", "metal", "xpu"} - {kind}:
        assert devices.available(other) is False
    with pytest.raises(errors.DeviceNotNamed):
        devices.available("tpu")


def _properties(device):
    held = devices.properties(device)
    assert type(held) is devices.DeviceProperties and held.device == nt.Device(devices.gpu_backend(), device)
    assert held.target == devices.target_name() and held.facts
    devices.select(device)
    assert devices.properties().device == held.device and devices.properties().facts == held.facts
    assert all(type(value) in (int, bool) for value in held.facts.values())
    assert all(type(why) is str and why for why in held.refused.values())


def _device_properties(device):
    held = devices.DeviceProperties(device=nt.Device("cuda", 1), target="cuda-70", facts={"unified_memory": False},
                                    documented={}, refused={"a": "not answered"})
    assert held.unified_memory_limit() is None and held.refused == {"a": "not answered"}
    with pytest.raises(dataclasses.FrozenInstanceError):
        held.target = "cuda-80"
    read = devices.properties(device)
    for mapping in (read.facts, read.documented, read.refused):
        with pytest.raises(TypeError):
            mapping["new"] = 1
    unified = devices.gpu_backend() == "metal"
    for key in ("working_set_bytes", "max_buffer_bytes"):
        assert read.unified_memory_limit(key) == (devices.unified_memory_limit(key) if unified else None)


_DEVICE = tuple(DoorInfo.contract("nbxtensor.device", name, check, requires_device=True) for name, check in (
    ("count", _device_count), ("current", _device_current), ("select", _selects(devices.select)),
    ("select_for_launch", _selects(devices.select_for_launch)),
    ("synchronize", _waits(lambda device: devices.synchronize())), ("drain", _waits(devices.drain)),
    ("mem_info", _mem_info), ("most_free", _most_free), ("target_name", _target_name),
    ("declare_target", _declare_target), ("unified_memory_limit", _unified_limit), ("gpu_backend", _gpu_backend),
    ("set_cpu_threads", _set_cpu_threads), ("set_fp64_support", _set_fp64_support),
    ("backend_kernels_read_data_ptr", _kernels_read_address), ("device_label", _device_label),
    ("invalidate_device_cache", _invalidate_cache), ("is_apple_silicon", _apple_silicon),
    ("cpu_backend_installed", _cpu_backend_installed), ("prewarm_compiler", _prewarm_compiler),
    ("device_facts", _device_facts), ("device_files", _device_files), ("install_help", _install_help),
    ("cpu_backend", _cpu_backend), ("metal_backend", _metal_backend), ("backend_floor", _backend_floor),
    ("level_zero", _level_zero), ("device_names", _device_names), ("process_memory", _process_memory),
    ("device_measure", _device_measure), ("install_metal", _install_metal), ("runtime", _runtime),
    ("cpu_blas", _cpu_blas), ("host_measure", _host_measure), ("frozen_plan", _frozen_plan),
    ("install_launcher", _install_launcher), ("release_device_context", _release_context),
    ("available", _available), ("properties", _properties), ("DeviceProperties", _device_properties)))


# ---- nbxtensor.inspect ----------------------------------------------------------------------------------------------
def _shadow_devices(_device):
    for refused in (0, -1):
        with pytest.raises(ValueError):
            inspect.enable_shadow_devices(refused)
    with pytest.raises(inspect.DevicesVisible, match="visible"):
        inspect.enable_shadow_devices(1)
    if devices.gpu_backend() != "cuda":
        return                                            # no variable hides an Apple GPU from a process
    found = _child("import json, numpy as np, nbxtensor as nt\nfrom nbxtensor import device, inspect\n"
                   "inspect.enable_shadow_devices(3)\ninspect.enable_shadow_devices(3)\n"
                   "x = nt.Tensor.from_numpy(np.ones((4, 8), np.float32), device=0)\n"
                   "y = nt.matmul(x, x.transpose(0, 1))\ndevice.select(2)\n"
                   "print(json.dumps([device.count(), device.current(), list(y.shape)]))", CUDA_VISIBLE_DEVICES="")
    assert found == [3, 2, [4, 4]]


def _devices_visible(_device):
    assert inspect.DevicesVisible.__bases__ == (RuntimeError,)
    with pytest.raises(inspect.DevicesVisible, match=rf"^{devices.count()} device"):
        inspect.enable_shadow_devices(2)


def _allocation_bytes(device):
    with inspect.shadowed_card(device=device, vmm_chunk_bytes=2 * _MIB):
        held = nt.empty((3, 1 << 18), dtype=nt.DType.float32, device=device)
        assert inspect.allocation_bytes(held) >= held.nbytes() == 3 * _MIB
    pin = memory.pin_host_buffer(np.ones(5000, np.uint8))
    try:
        assert inspect.allocation_bytes(pin) == pin.nbytes >= 5000
    finally:
        memory.unpin_host_buffer(pin)
    for refused in (0x1000, True, "a tensor", None):
        with pytest.raises(TypeError, match="Tensor or HostPin"):
            inspect.allocation_bytes(refused)


def _host_values(device):
    for name in ("float16", "bfloat16", "float32"):
        values = np.arange(-6, 6, dtype=np.float32).reshape(3, 4)
        found = inspect.host_values(_on(device, values).to(name).transpose(0, 1))
        assert found.dtype == np.float32 and np.array_equal(found, values.T.ravel())
    pairs = np.array([1 + 2j, -3 + 0.5j], np.complex64)
    assert inspect.host_values(_on(device, pairs)).tolist() == [1.0, 2.0, -3.0, 0.5]


def _miss_copy(_device):
    found = inspect.measure_miss_copy(1 << 20, 2, (1, 4), (4,), 8)
    assert set(found) == {"block", "warps", "gbps", "grid"} and set(found["grid"]) == {"1x4", "4x4"}
    assert min(found["grid"].values()) > 0 and found["gbps"] == max(found["grid"].values())
    assert found["gbps"] == found["grid"][f"{found['block']}x{found['warps']}"]


def _vmm_granularity(device):
    found = inspect.vmm_granularity(device)
    if devices.gpu_backend() == "cuda":
        assert type(found) is int and found >= 64 << 10 and found & (found - 1) == 0
    else:
        assert found is None


def _first_replay(device):
    if devices.gpu_backend() == "metal":
        with pytest.raises(RuntimeError, match="hides devices"):
            inspect.first_vmm_replay(device)
        return
    replay, whole = inspect.first_vmm_replay(device)
    assert 0 < replay < whole


def _vmm_chunk(device):
    if devices.gpu_backend() == "metal":
        with pytest.raises(RuntimeError, match="hides devices"):
            inspect.measure_vmm_chunk(device, 2 * _MIB, (), 1)
        return
    granularity = inspect.vmm_granularity(device)
    chunk, times = inspect.measure_vmm_chunk(device, granularity, (), 1, off_first=1.5)
    assert chunk is None and times == {0: [1.5]}
    chunk, times = inspect.measure_vmm_chunk(device, granularity, (), 1)
    assert chunk is None and list(times) == [0] and len(times[0]) == 1 and times[0][0] > 0


def _shadowed_card(device):
    before = memory.bytes_in_use(device), memory.pool_cached_bytes(device)
    with inspect.shadowed_card(live_bytes={device: 3 << 30}, cached_bytes={device: 1 << 30}) as shown:
        assert shown == 0 and (memory.bytes_in_use(device), memory.pool_cached_bytes(device)) == (3 << 30, 1 << 30)
    assert (memory.bytes_in_use(device), memory.pool_cached_bytes(device)) == before
    with pytest.raises(KeyError, match="left early"):
        with inspect.shadowed_card(device=device, vmm_chunk_bytes=2 * _MIB) as shown:
            assert shown == device
            start = memory.bytes_in_use(device)
            held = nt.empty((64, 1 << 18), dtype=nt.DType.float32, device=device)
            assert memory.bytes_in_use(device) >= start + held.nbytes()
            raise KeyError("left early")
    assert (memory.bytes_in_use(device), memory.pool_cached_bytes(device)) == before


def _without_pool(device):
    before = memory.pool_enabled()
    with inspect.without_pool():
        assert memory.pool_enabled() is False
        cached = memory.pool_cached_bytes(device)
        held = nt.empty((16, 1 << 18), dtype=nt.DType.float32, device=device)
        del held
        assert memory.pool_cached_bytes(device) == cached
    with pytest.raises(KeyError, match="left early"):
        with inspect.without_pool():
            raise KeyError("left early")
    assert memory.pool_enabled() is before


_INSPECT = tuple(DoorInfo.contract("nbxtensor.inspect", name, check, requires_device=True) for name, check in (
    ("DevicesVisible", _devices_visible), ("allocation_bytes", _allocation_bytes),
    ("enable_shadow_devices", _shadow_devices), ("first_vmm_replay", _first_replay), ("host_values", _host_values),
    ("measure_miss_copy", _miss_copy), ("measure_vmm_chunk", _vmm_chunk), ("shadowed_card", _shadowed_card),
    ("vmm_granularity", _vmm_granularity), ("without_pool", _without_pool)))


def _parse_device_idx(_device):
    for spelled, index in (("cuda:2", 2), ("fgp:cuda:1,cuda:2", 1), ("cuda:2,cuda:3", 2), ("3", 3), ("cuda", 0),
                           ("cpu", 0), ("nothing", 0)):
        assert memory.parse_device_idx(spelled) == index, spelled


def _parse_device_idxs(_device):
    for spelled, indices in (("cuda:2", [2]), ("zero3:hip:1", [1]), ("fgp:cuda:0,cuda:1", [0, 1]),
                             ("tp:cuda:2,cuda:3", [2, 3]), ("cuda", []), ("cpu", []), (None, [])):
        assert memory.parse_device_idxs(spelled) == indices, spelled


def _arena_layout(_device):
    plan = memory.arena_layout([10, 0, 256, 1, 300], 256)
    assert (plan.offsets, plan.total_bytes) == ((0, 256, 256, 512, 768), 1280)   # no byte for an empty tensor
    rng = np.random.default_rng(1)
    for alignment in (64, 256, 4096):
        sizes = [int(n) for n in rng.integers(1, 1 << 20, 200)]
        plan, end = memory.arena_layout(sizes, alignment), 0
        for size, offset in zip(sizes, plan.offsets, strict=True):
            assert offset % alignment == 0 and end <= offset < end + alignment
            end = offset + size
        assert end <= plan.total_bytes < end + alignment and plan.total_bytes % alignment == 0


def _tensor_nbytes(_device):
    for spelled, width in (("float32", 4), ("float16", 2), ("bfloat16", 2), ("int8", 1), ("int64", 8), ("bool", 1)):
        assert memory.tensor_nbytes((3, 5, 7), spelled) == 105 * width
        assert memory.tensor_nbytes((), spelled) == width and memory.tensor_nbytes((4, 0), spelled) == 0
    assert memory.tensor_nbytes((1 << 20, 1 << 20), nt.DType.float32) == 1 << 42


def _held_ids(_device):
    assert memory.held_ids([1, 2, 3], [4, 5], 4) == [1, 2, 3, 4]
    assert memory.held_ids([1, 2, 3], [4, 5], 5) == [1, 2, 3, 4, 5]
    with pytest.raises(RuntimeError):
        memory.held_ids([1, 2, 3], [4, 5], 6)


def _chunk_rows(_device):
    ids = [10, 11, 12, 13, 14]
    assert memory.chunk_rows(ids, 0, 2, True) == [(0, 2, [10, 11], [0, 1]), (2, 2, [12, 13], [2, 3]),
                                                  (4, 1, [14, 14], [4, 4])]
    assert memory.chunk_rows(ids, 1, 3, False) == [(1, 3, [11, 12, 13], [0, 1, 2]), (4, 1, [14, 14, 14], [0, 1, 2])]
    for start, rows in ((0, 0), (0, -1), (5, 2), (-1, 2)):
        with pytest.raises(ValueError):
            memory.chunk_rows(ids, start, rows, True)


def _kv_stage(_device):
    assert memory.KV_STAGE_BYTES == 128 * _MIB


def _kv_stage_bytes(_device):
    page = 4 * (1000 + 500)
    assert memory.kv_stage_bytes(4, 1000, 500, 10) == 10 * page
    assert memory.kv_stage_bytes(4, 1000, 500, 1 << 20) == memory.KV_STAGE_BYTES // page * page
    assert memory.kv_stage_bytes(4, 1000, 500, 10, 3 * page + 1) == 3 * page
    assert memory.kv_stage_bytes(4, 1000, 500, 10, 1) == page                   # never less than a page
    assert memory.kv_stage_bytes(4, 1000, 500, 0) == 0
    for refused in ((4, 1000, 500, 10, 0), (0, 1000, 500, 10), (4, 0, 500, 10), (4, 1000, 0, 10), (4, 1000, 500, -1)):
        with pytest.raises(ValueError):
            memory.kv_stage_bytes(*refused)


def _valid_kv_quant_modes(_device):
    assert tuple(memory.VALID_KV_QUANT_MODES) == ("none", "int8", "int4_asymmetric", "fp8")
    for mode in memory.VALID_KV_QUANT_MODES:
        assert memory.spill_bytes_per_position(1, 1, 64, 64, kv_quant=mode) > 0


def _spill_bytes_per_position(_device):
    cost = memory.spill_bytes_per_position
    assert cost(2, 8, 512, 512) == 65536 and cost(2, 8, (256, 512), (256, 512)) == 49152
    assert cost(2, 8, 512, 512, dtype="float16") == 32768 == cost(2, 8, 512, 512, dtype="bfloat16")
    assert cost(2, 8, 512, 512, kv_quant="int4_asymmetric") == 8448
    assert cost(2, 8, 512, 512, kv_quant="int8") == 2 * 8 * 2 * 516 == cost(2, 8, 512, 512, kv_quant="fp8")
    for error, args, named in ((ValueError, (2, 8, (512,), 512), {}), (TypeError, (2, 8, 1.5, 512), {}),
                               (ValueError, (2, 8, 511, 512), {"kv_quant": "int4_asymmetric"}),
                               (ValueError, (2, 8, 512, 512), {"kv_quant": "int3"})):
        with pytest.raises(error):
            cost(*args, **named)


class _HostBlocks:
    """An allocator of host blocks by address: what was given, what came back, and a refusal on demand."""

    def __init__(self):
        self.next, self.live, self.refuse = 1 << 20, {}, 0

    def alloc(self, nbytes):
        if self.refuse:
            self.refuse -= 1
            raise MemoryError("refused")
        self.next += 1 << 32
        self.live[self.next] = nbytes
        return self.next

    def free(self, ptr):
        del self.live[ptr]


def _host_pinned_pool_class(_device):
    blocks = _HostBlocks()
    pool = memory.HostPinnedPool(alloc_fn=blocks.alloc, free_fn=blocks.free, max_pool_bytes=3 * _MIB)
    for nbytes, bucket in ((0, 0), (1, 4096), (4096, 4096), (4097, 8192), (64 * _MIB, 64 * _MIB),
                           (64 * _MIB + 1, 68 * _MIB)):
        assert pool.bucket_size(nbytes) == bucket, nbytes
    with pytest.raises(ValueError):
        pool.bucket_size(-1)
    assert pool.alloc(0) == 0
    first = pool.alloc(5000)
    assert blocks.live == {first: 8192}
    pool.free(first)
    pool.free(first)                                                            # a second free is ignored
    assert pool.alloc(8000) == first, "a parked block of the bucket is given again"
    assert (pool.stats()["cache_hits"], pool.stats()["cache_misses"]) == (1, 1)
    pool.free(first)
    large = [pool.alloc(2 * _MIB) for _ in range(2)]
    for ptr in large:
        pool.free(ptr)
    counted = pool.stats()
    assert counted["cached_bytes"] <= 3 * _MIB and counted["allocated_bytes"] == 0 and counted["evictions"] == 2
    assert list(blocks.live) == [large[1]], "the oldest parked blocks leave first"
    blocks.refuse = 1
    assert pool.alloc(_MIB) in blocks.live and large[1] not in blocks.live, "a refusal empties the cache, then retries"
    blocks.refuse = 2
    with pytest.raises(MemoryError):
        pool.alloc(_MIB)
    assert pool.release_cached() == 0


class _Reading:
    """A reading that climbs to a peak and comes back."""

    def __init__(self, *values):
        self.values, self.last = list(values), values[-1]

    def __call__(self):
        return self.values.pop(0) if self.values else self.last


def _peak_sampler(_device):
    with pytest.raises(ValueError):
        memory.PeakSampler(lambda: 0, period_s=0)
    sampler = memory.PeakSampler(_Reading(5, 70, 900, 30), period_s=0.001, cache_read=_Reading(3, 11, 4))
    assert sampler.start() is sampler
    reached = time.monotonic() + 30
    while sampler.peak < 900 and time.monotonic() < reached:
        time.sleep(0.001)
    assert sampler.stop() == 900 == sampler.peak
    assert sampler.cache_start == 3 and sampler.cache_peak == 11
    still = memory.PeakSampler(_Reading(8, 12), period_s=3600).start()          # never sampled: the two ends are read
    assert still.stop() == 12 and still.cache_peak is None


class _Cache:
    holder = None


def _kv_session(_device):
    with pytest.raises(ValueError):
        memory.KVSession(0, "nothing")
    session, owner, handle, cache = memory.KVSession(100, "the plan"), object(), object(), _Cache()
    assert (session.ceiling, session.source, session.last_turn) == (100, "the plan", None)
    assert session.held(owner) is None
    session.bind(owner, handle, cache)
    assert session.held(owner) is handle and session.held(object()) is None and session.cache is cache
    session.record([1, 2, 3, 4], matched=0, prompt=3, prefilled=4, padded=1)
    assert session.match([1, 2, 3, 4, 5]) == 4 and session.match([1, 2, 9]) == 2
    assert session.match([1, 2, 3, 4]) == 3, "the last position is always prefilled"
    turn = session.last_turn
    assert (turn["matched"], turn["prompt"], turn["prefilled"], turn["padded"]) == (0, 3, 4, 1)
    cache.holder = None                                                         # another request cleared it
    assert session.held(owner) is None
    session.bind(owner, handle, cache)
    assert session.match([1, 2, 3, 4, 5]) == 0
    session.record([7, 8], matched=0, prompt=2, prefilled=2, padded=0)
    session.forget()
    assert session.match([7, 8, 9]) == 0 and len(session.turns) == 2


def _host_pages(_device):
    pages = memory.HostPages(2, 5, 3, 64, 32, False)
    try:
        assert (pages.capacity, pages.nbytes(), pages.page_bytes) == (0, 0, 288)
        assert [pages.grow() for _ in range(4)] == [2, 2, 1, 0] and pages.nbytes() == 5 * 288
        assert pages.contiguous(0, 1) and not pages.contiguous(1, 2)
        for page in range(5):
            pages.page_view(page)[:] = page + 1
        for page in range(5):
            view = pages.page_view(page)
            assert view.dtype == np.uint8 and view.shape == (288,) and (view == page + 1).all()
            base = view.ctypes.data
            assert [pages.address(page, layer, which) - base for layer in range(3) for which in "kv"] == [
                0, 64, 96, 160, 192, 256]
        for page in (-1, 5):
            with pytest.raises(IndexError):
                pages.page_view(page)
        assert [pages.shrink() for _ in range(4)] == [1, 2, 2, 0] and pages.capacity == 0
    finally:
        pages.close()
    whole = memory.HostPages.fixed(4, 1, 8, 8, False)
    assert whole.capacity == 4 and whole.contiguous(0, 3)
    whole.close()
    for position in range(5):
        with pytest.raises(ValueError):
            memory.HostPages(*[0 if position == i else 4 for i in range(5)], False)


def _key_rotation(_device):
    inv_freq = np.array([1.0, 0.1, 0.01, 0.001], np.float64)
    keys = np.random.default_rng(4).standard_normal((2, 3, 8)).astype(np.float32)
    cos, sin = np.cos(-5 * inv_freq), np.sin(-5 * inv_freq)
    halves, pairs = memory.KeyRotation(inv_freq, "halves"), memory.KeyRotation(inv_freq, "interleaved")
    for turned, x, y in ((halves, np.s_[..., :4], np.s_[..., 4:]), (pairs, np.s_[..., 0::2], np.s_[..., 1::2])):
        got = turned.turn(keys, -5)
        assert got.dtype == np.float32 and got is not keys
        np.testing.assert_allclose(got[x], keys[x] * cos - keys[y] * sin, atol=2e-6)
        np.testing.assert_allclose(got[y], keys[y] * cos + keys[x] * sin, atol=2e-6)
        np.testing.assert_allclose(turned.turn(got, 5), keys, atol=2e-6)
        for got, want in zip(turned.angles(-5), (cos, sin), strict=True):
            np.testing.assert_allclose(got, want, atol=1e-6)
    halves.check(8, "here")
    for head_dim in (6, 10):                                                    # narrower, and wider without `leading`
        with pytest.raises(ValueError):
            halves.check(head_dim, "here")
    leading = memory.KeyRotation(inv_freq[:2], "interleaved", leading=True)
    leading.check(8, "here")
    assert np.array_equal(leading.turn(keys, 3)[..., 4:], keys[..., 4:]), "past the turned dimensions nothing moves"
    for refused in ((np.zeros((2, 2)), "halves"), (np.zeros(0), "halves"), (np.array([np.inf]), "halves"),
                    (inv_freq, "thirds")):
        with pytest.raises(ValueError):
            memory.KeyRotation(*refused)


def _pool_simulate(_device):
    simulate = memory.pool_simulate
    plain = simulate([("alloc", "a", 1000), ("alloc", "b", 3000), ("free", "a", 0), ("alloc", "c", 500)], pooled=False)
    assert (plain.peak_bytes, plain.peak_live_bytes, plain.parked_bytes) == (4000, 4000, 0)
    big = 8 * _MIB
    kept = simulate([("alloc", "a", big), ("free", "a", 0), ("alloc", "b", big)])
    assert (kept.peak_bytes, kept.peak_live_bytes, kept.parked_bytes) == (big, big, big), "a parked block serves again"
    both = simulate([("alloc", "a", big), ("free", "a", 0), ("alloc", "b", 2 * big)])
    assert both.peak_bytes == 3 * big and both.peak_live_bytes == 2 * big
    small = simulate([("alloc", i, 100) for i in range(8)])
    assert small.peak_bytes == 2 * _MIB and small.peak_live_bytes <= 8 * 512, "small blocks share one segment"
    capped = simulate([("alloc", "a", big), ("free", "a", 0), ("alloc", "b", 2 * big)], parked_cap=_MIB)
    assert capped.peak_bytes == 2 * big and capped.parked_bytes == big
    arena = simulate([("arena", "w", big), ("free", "w", 0), ("free", "unknown", 0), ("alloc", "nothing", 0)])
    assert (arena.peak_bytes, arena.parked_bytes) == (big, 0), "an arena goes back whole"
    with pytest.raises(ValueError, match="arena"):
        simulate([("lend", "a", 1)])


def _host_memory_state(_device):
    state = memory.host_memory_state()
    assert state.measured and 0 < state.available_mb <= state.total_mb and 0 <= state.swap_used_mb
    physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / _MIB
    assert abs(state.total_mb - physical) <= 0.01 * physical
    sizes = [mb for _command, mb in state.largest_residents]
    assert sizes == sorted(sizes, reverse=True)
    assert f"{state.available_mb} MB free, of {state.total_mb} MB" in state.describe() and state.source


def _shadow_launch(_device):
    assert memory.shadow_launch() is None and memory.shadow_launch(1, grid=(2,), wait=True) is None


def _oom(requested, free, total=None):
    return OutOfDeviceMemory("refused", requested=requested, driver_free=free, driver_total=total)


def _oom_advice(device):
    advice, annotate = memory.oom_advice.what_would_have_fit, memory.oom_advice.annotate
    assert advice(OutOfDeviceMemory("refused")) == ""
    said = advice(_oom(1000 * _MIB, 300 * _MIB), (8, 64, 64))
    assert "4 bands of about 250 MB" in said and "from 8 to 2 per band" in said, said
    assert "per band" not in advice(_oom(1000 * _MIB, 300 * _MIB), (2, 64)), "the leading axis is too short to cut"
    assert "nothing free" in advice(_oom(1000 * _MIB, 0))
    assert "entire 500 MB" in advice(_oom(1000 * _MIB, 300 * _MIB, 500 * _MIB))
    assert annotate("conv failed", ValueError("x")) == "conv failed"
    assert annotate("conv failed", _oom(1000 * _MIB, 300 * _MIB)).startswith("conv failed | what would have fit: ")
    held = nt.Tensor.from_numpy(np.ones(_MIB, np.float32), device=device)
    report = memory.oom_advice.held_memory_report(named=[("the held one", held)], big=_MIB, bucket=_MIB)
    assert any(line.startswith("[GC_COLLECT_TEST]") for line in report)
    assert any(line.startswith("[BIG_TENSORS]") for line in report), report


def _host_page_pool(tier):
    pool = tier.HostPagePool(2)
    assert [pool.take(), pool.take(), pool.free_pages] == [0, 1, 0]
    with pytest.raises(RuntimeError):
        pool.take()
    pool.grow(2)
    pool.give(0)
    assert [pool.take() for _ in range(3)] == [0, 2, 3] and not pool.shrink(2)
    pool.give(3)
    pool.give(2)
    assert pool.shrink(2) and pool.free_pages == 0 and not pool.shrink(0)
    with pytest.raises(RuntimeError):
        pool.give(3)
    with pytest.raises(ValueError):
        tier.HostPagePool(-1)


def _kv_host_tier(_device):
    tier = memory.kv_host_tier
    _host_page_pool(tier)
    assert tier.host_tier_pages(1000, 2, 100, 50) == 3
    with pytest.raises(ValueError):
        tier.host_tier_pages(1000, 2, 0, 0)
    index = tier.PrefixIndex(2)
    index.insert([1, 2, 3, 4, 5], [10, 11])
    index.insert([1, 2, 7, 8], [10, 12])
    path = index.match([1, 2, 3, 4, 9])
    assert [(list(n.ids), n.where, n.page) for n in path] == [([1, 2], tier.DEVICE, 10), ([3, 4], tier.DEVICE, 11)]
    assert index.match([9, 9]) == [] and index.counts() == {tier.DEVICE: 3, tier.HOST: 0}
    index.hold(path)
    assert [n.page for n in index.device_victims(5)] == [12], "a held chain is no victim"
    index.let_go(path)
    with pytest.raises(RuntimeError):
        index.let_go(path)
    leaf = path[-1]
    assert index.offloaded(leaf, 0) == 11 and (leaf.where, leaf.page) == (tier.HOST, 0)
    assert index.counts() == {tier.DEVICE: 2, tier.HOST: 1}
    assert index.restored(leaf, 21) == 0 and (leaf.where, leaf.page) == (tier.DEVICE, 21)
    with pytest.raises(ValueError):
        index.insert([5, 6, 7, 8], [1])
    with pytest.raises(ValueError):
        tier.PrefixIndex(0)


def _chunk_rule(_device):
    rule = memory.chunk_rule
    assert issubclass(rule.ThisRunOnly, int) and issubclass(rule.RoomTooSmall, RuntimeError)
    gib = 1 << 30
    assert rule.rule_chunk_bytes(32 * gib, 2 * _MIB, 31 * gib, "volta") == 64 * _MIB
    assert rule.rule_chunk_bytes(16160 * _MIB, 2 * _MIB, (16160 - 306) * _MIB, "volta") == 32 * _MIB
    for card, granularity, architecture in ((32 * gib, 2 * _MIB, "another"), (100 * gib, 2 * _MIB, "volta"),
                                            (32 * gib, 0, "volta")):
        assert rule.rule_chunk_bytes(card, granularity, 31 * gib, architecture) is None
    with contextlib.redirect_stderr(StringIO()) as said:
        small = rule.rule_chunk_bytes(16160 * _MIB, 2 * _MIB, 8 * gib, "volta")
    assert isinstance(small, rule.ThisRunOnly) and small == 0 and said.getvalue().count("\n") == 1


def _host_spill(_device):
    layers, heads, groups, k_dim, v_dim, page = 2, 2, 3, 16, 12, 8
    rng, spill = np.random.default_rng(6), memory.HostSpill(2, 2, 16, 12, 1 << 20)
    k, v = (rng.standard_normal((layers, 3, heads, page, d)).astype(np.float32) for d in (k_dim, v_dim))
    for layer in range(layers):
        spill.append(layer, k[layer], v[layer])
    assert spill.length == 24 and spill.position_bytes() == memory.spill_bytes_per_position(2, 2, 16, 12)
    assert spill.reach() == (1 << 20) // spill.position_bytes()
    flat = [np.concatenate(list(part[1]), axis=1) for part in (k, v)]           # [heads, positions, width]
    read = [np.concatenate(part, axis=1) for part in zip(*spill.blocks(1, 5), strict=True)]
    for got, want in zip(read, flat, strict=True):
        assert np.array_equal(got, want)
    query = rng.standard_normal((heads * groups, k_dim)).astype(np.float32)
    for got, want in zip(spill.partial(1, query, groups, 0.25),
                         host_ops.host_decode_partial(query, *flat, 24, groups, 0.25), strict=True):
        np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
    spill.evict(4, 10)
    spill.truncate(9)
    left = np.concatenate([flat[0][:, :4], flat[0][:, 14:19]], axis=1)
    assert spill.length == 9 and np.array_equal(next(iter(spill.blocks(1, 9)))[0], left)
    for refused in (lambda: spill.truncate(10), lambda: spill.evict(5, 5)):
        with pytest.raises(RuntimeError):
            refused()
    spill.clear()
    assert spill.length == 0
    narrow = memory.HostSpill(1, 2, 16, 12, 16 * 2 * 4 * 28, kv_quant="none")    # sixteen positions of float32
    narrow.append(0, k[0][:2], v[0][:2])
    with pytest.raises(RuntimeError):
        narrow.append(0, k[0][:1], v[0][:1])


_MEMORY_HOST = tuple(DoorInfo.contract("nbxtensor.memory", name, check) for name, check in (
    ("parse_device_idx", _parse_device_idx), ("parse_device_idxs", _parse_device_idxs),
    ("arena_layout", _arena_layout), ("tensor_nbytes", _tensor_nbytes), ("held_ids", _held_ids),
    ("chunk_rows", _chunk_rows), ("KV_STAGE_BYTES", _kv_stage), ("kv_stage_bytes", _kv_stage_bytes),
    ("VALID_KV_QUANT_MODES", _valid_kv_quant_modes), ("spill_bytes_per_position", _spill_bytes_per_position),
    ("HostPinnedPool", _host_pinned_pool_class), ("PeakSampler", _peak_sampler), ("KVSession", _kv_session),
    ("HostPages", _host_pages), ("KeyRotation", _key_rotation), ("pool_simulate", _pool_simulate),
    ("host_memory_state", _host_memory_state), ("shadow_launch", _shadow_launch), ("kv_host_tier", _kv_host_tier),
    ("chunk_rule", _chunk_rule), ("HostSpill", _host_spill),
)) + (DoorInfo.contract("nbxtensor.memory", "oom_advice", _oom_advice, requires_device=True),)




def _limit(_device):
    memory.release_cached(0)
    card = memory.bytes_in_use(0) + 1024 * _MIB                 # the limit is a card's: it holds the runtime's context too
    try:
        memory.set_limit(card, 0)
        with pytest.raises(OutOfDeviceMemory):
            nt.empty((1536 * _MIB,), dtype=nt.DType.uint8, device=0)
        nt.empty((4 * _MIB,), dtype=nt.DType.uint8, device=0)
    finally:
        memory.set_limit(None, 0)
    assert nt.empty((1536 * _MIB,), dtype=nt.DType.uint8, device=0).nbytes() == 1536 * _MIB
    memory.release_cached(0)


def _table(**arrays):
    """A weight table as a loader fills it: every array placed in one arena of card 0."""
    held = memory.weight_arenas()
    for array in arrays.values():
        held.reserve(0, array.nbytes)
    held.allocate()
    table = {}
    for name, array in arrays.items():
        code = {"float32": "F32", "float16": "F16"}[array.dtype.name]
        read, kept, _ = io.SF_DTYPE_INFO[code]
        table[name] = io.place_in_arena(memoryview(array.tobytes()), array.shape, kept, read, kept, False,
                                        held.devices[0], 0, None)
    table["_arenas"] = held.devices
    return table


def _weight_arenas(_device):
    a, b = _uniform((3, 5), 1), _uniform((7,), 2)
    held = memory.weight_arenas()
    for array in (a, b):
        held.reserve(0, array.nbytes)
    held.reserve_host(100)
    assert held.device_bytes()[0] >= a.nbytes + b.nbytes
    held.allocate()
    assert set(held.devices) == {0} and held.host is not None
    with pytest.raises(RuntimeError, match="already allocated"):
        held.allocate()
    table = _table(a=a, b=b)
    for name, want in (("a", a), ("b", b)):
        assert np.array_equal(table[name].numpy(), want)
    assert memory.release_weights(table) is True and table == {}


def _release_weights(_device):
    foreign, plain = {"a": np.zeros(4)}, {"a": _on(0, _uniform((4,), 1))}
    assert memory.release_weights(foreign) is False and list(foreign) == ["a"]
    assert memory.release_weights(plain) is True and plain == {}
    before = memory.bytes_in_use(0)
    table = _table(a=_uniform((256, 1024), 2))
    assert memory.bytes_in_use(0) >= before + _MIB
    assert memory.release_weights(table) is True and table == {}
    assert memory.bytes_in_use(0) <= before


def _join_weights(_device):
    first, second = _uniform((8, 8), 1), _uniform((6, 4), 2)
    held, loaded = _table(a=first), _table(b=second)
    joined = memory.join_weights(held, loaded)
    held.update(joined)
    del joined, loaded
    assert np.array_equal(held["a"].numpy(), first) and np.array_equal(held["b"].numpy(), second)
    assert memory.release_weights(held) is True and held == {}


def _bind_tied(_device):
    values = _uniform((8, 4), 3)
    source, tied = _table(embed=values), _table(own=_uniform((2, 2), 4))
    before = memory.bytes_in_use(0)
    memory.bind_tied(tied, "head", source, "embed", shape=(8, 4), dtype=nt.DType.float32)
    assert tied["head"].data_ptr() == source["embed"].data_ptr() and memory.bytes_in_use(0) == before
    assert memory.tied_params(tied) == frozenset({"head"}) and memory.tied_params(source) == frozenset()
    for key, kept in (("absent", {}), ("embed", {"shape": (4, 8)}), ("embed", {"dtype": nt.DType.float16})):
        with pytest.raises(errors.TiedWeightsRefused):
            memory.bind_tied(tied, "other", source, key, **kept)
    assert memory.weight_bytes(source, tied) == memory.weight_bytes(source) + memory.weight_bytes(tied)
    assert np.array_equal(tied["head"].numpy(), values)
    memory.release_weights(tied)
    assert np.array_equal(source["embed"].numpy(), values)
    memory.release_weights(source)


def _weight_bytes(_device):
    a = _on(0, np.zeros((64, 8), np.float32))
    assert memory.weight_bytes({}) == 0
    once = memory.weight_bytes({"a": a})
    assert once >= a.nbytes() and memory.weight_bytes({"a": a, "view": a.transpose(0, 1)}, {"again": a}) == once


def _pin_host_buffer(_device):
    buffer = np.arange(1 << 16, dtype=np.uint8)
    pin = memory.pin_host_buffer(buffer)
    assert pin.address == buffer.ctypes.data and pin.nbytes == buffer.nbytes
    assert pin.backend and isinstance(pin.status, str) and (pin.pinned or pin.reason)
    first, second = memory.unpin_host_buffer(pin), memory.unpin_host_buffer(pin)
    if pin.pinned:
        assert (first.status, second.status) == ("unpinned", "not_pinned")
    assert not second.pinned and np.array_equal(buffer, np.arange(1 << 16, dtype=np.uint8))


def _gather_and_pin(_device):
    arrays = {"a": _uniform((3, 5), 1), "b": _uniform((1000,), 2)}
    held = {name: (memoryview(array.tobytes()), array.shape, nt.DType.float32) for name, array in arrays.items()}
    pin = memory.gather_and_pin(held)
    assert pin.address % 4096 == 0 and pin.nbytes >= sum(array.nbytes for array in arrays.values())
    for name, array in arrays.items():
        raw, extents, kept = held[name]
        assert (tuple(extents), kept) == (array.shape, nt.DType.float32)
        slice_ = np.frombuffer(raw, np.float32)
        assert pin.address <= slice_.ctypes.data < pin.address + pin.nbytes
        assert np.array_equal(slice_.reshape(extents), array)
    memory.unpin_host_buffer(pin)


def _host_table():
    return {"a": _on("cpu", _uniform((16, 4), 1)), "b": _on("cpu", _uniform((8,), 2)), "c": _on(0, _uniform((4,), 3))}


def _host_tensor_bytes(_device):
    table = _host_table()
    assert memory.host_tensor_bytes(table) == 16 * 4 * 4 + 8 * 4
    assert memory.host_tensor_bytes(table, skip=("a",)) == 8 * 4 and memory.host_tensor_bytes({}) == 0


def _pin_host_tensors(_device):
    table = _host_table()
    want, card = {name: tensor.numpy().copy() for name, tensor in table.items()}, table["c"]
    kept = table["b"]
    assert memory.pin_host_tensors(table, skip=("b",)) == 1
    assert table["a"].is_pinned and table["b"] is kept and table["c"] is card
    for name, values in want.items():
        assert np.array_equal(table[name].numpy(), values)


def _pool_enabled(_device):
    assert memory.pool_enabled() is True
    with inspect.without_pool():
        assert memory.pool_enabled() is False
    assert memory.pool_enabled() is True


def _pool_parked_cap_bytes(_device):
    assert memory.pool_parked_cap_bytes("nvidia", "volta", 32 << 30) == 16 << 30
    assert memory.pool_parked_cap_bytes("nvidia", "volta", 0) == 0


def _pool_fit_slack(_device):
    slack = memory.pool_fit_slack("nvidia", "volta")
    assert isinstance(slack, float) and 0.0 <= slack < 1.0


#: more than any free remainder of a segment another tensor still holds: such a block takes a segment of its own
_WHOLE = 512 * _MIB


def _bytes_in_use(_device):
    memory.release_cached(0)
    memory.reset_bytes_peak(0)
    before, whole = memory.bytes_in_use(0), memory.bytes_in_use()
    block = nt.empty((_WHOLE,), dtype=nt.DType.uint8, device=0)
    assert memory.bytes_in_use(0) == before + _WHOLE and memory.bytes_in_use() == whole + _WHOLE
    assert memory.bytes_peak(0) >= before + _WHOLE
    del block
    assert memory.bytes_in_use(0) == before + _WHOLE            # parked by the pool, still the allocator's
    memory.release_cached(0)
    assert memory.bytes_in_use(0) == before and memory.bytes_peak(0) >= before + _WHOLE
    memory.reset_bytes_peak(0)
    assert memory.bytes_peak(0) == before


def _pool_cached_bytes(_device):
    memory.release_cached(0)
    block = nt.empty((_WHOLE,), dtype=nt.DType.uint8, device=0)
    parked = memory.pool_cached_bytes(0)
    del block
    assert memory.pool_cached_bytes(0) == parked + _WHOLE <= memory.pool_cached_bytes()
    assert memory.release_cached(0) >= _WHOLE and memory.pool_cached_bytes(0) <= parked


def _pool_stats(_device):
    before = memory.pool_stats()
    assert {"exact", "fit", "miss", "flushes", "evictions"} <= set(before)
    for _ in range(2):
        block = nt.empty((3 * _MIB,), dtype=nt.DType.uint8, device=0)
        del block
    after = memory.pool_stats()
    assert sum(after[k] for k in ("exact", "fit", "miss")) >= sum(before[k] for k in ("exact", "fit", "miss")) + 2
    after["miss"] = -1
    assert memory.pool_stats()["miss"] >= 0


def _blocks_in_use(_device):
    block = nt.empty((_MIB,), dtype=nt.DType.uint8, device=0)
    address = block.data_ptr()
    assert memory.blocks_in_use(0)[address] >= _MIB and address in memory.blocks_in_use()
    del block
    assert address not in memory.blocks_in_use(0)


def _driver_memory(_device):
    free, total = memory.device_free_bytes(0), memory.device_total_bytes(0)
    assert 0 < free <= total and total >= 1 << 30
    assert memory.device_total_bytes() == total
    assert 0 < memory.free_memory_mb(0) <= total / 1e6 * 1.001
    with pytest.raises((errors.DeviceQueryFailed, ValueError, RuntimeError)):
        memory.free_memory_mb(4096)


def _driver_bytes_peak(_device):
    block = nt.empty((4 * _MIB,), dtype=nt.DType.uint8, device=0)
    peak = memory.driver_bytes_peak()
    assert peak is None or peak >= block.nbytes()


def _host_pinned(_device):
    before = memory.host_pinned_allocated()
    block = nt.Tensor.empty_host((_MIB,), nt.DType.uint8, pinned=True)
    assert memory.host_pinned_allocated() >= before + _MIB and block.is_pinned
    del block
    assert memory.host_pinned_allocated() <= before + _MIB


def _host_pinned_pool_doors(_device):
    pool = memory.host_pinned_pool()
    assert isinstance(pool, memory.HostPinnedPool) and memory.host_pinned_pool() is pool
    address = pool.alloc(_MIB)
    assert memory.host_pinned_pool_stats()["allocated_bytes"] >= _MIB
    pool.free(address)
    held = memory.host_pinned_pool_stats()
    assert held["cached_bytes"] >= _MIB and held["cached_bytes"] + held["allocated_bytes"] == held["reserved_bytes"]
    assert memory.release_host_pinned() >= _MIB
    assert memory.host_pinned_pool_stats()["cached_bytes"] == 0


def _release_operation_caches(_device):
    memory.release_cached(0)
    before = memory.bytes_in_use(0)
    block = nt.empty((_WHOLE,), dtype=nt.DType.uint8, device=0)
    del block
    assert memory.release_operation_caches(0) >= _WHOLE
    assert memory.bytes_in_use(0) <= before
    assert isinstance(memory.release_operation_caches(), int)


def _reset_for_test(_device):
    block = nt.empty((_MIB,), dtype=nt.DType.uint8, device=0)
    del block
    memory.reset_for_test()
    assert memory.pool_cached_bytes(0) == 0
    assert np.array_equal(_on(0, np.arange(8, dtype=np.float32)).numpy(), np.arange(8))


def _stats(_device):
    block = nt.empty((_MIB,), dtype=nt.DType.uint8, device=0)
    one = memory.stats(0)
    assert isinstance(one, memory.AllocatorStats)
    read = set(dataclasses.asdict(one).values())
    assert {memory.bytes_in_use(0), memory.bytes_peak(0), memory.pool_cached_bytes(0)} <= read
    assert dataclasses.asdict(memory.stats(nt.Device("cuda", 0))) == dataclasses.asdict(one)
    assert memory.stats() and block.nbytes() == _MIB
    with pytest.raises(ValueError, match="host_pinned_allocated"):
        memory.stats(nt.Device("cpu", 0))


def _return_to_driver(_device):
    memory.return_to_driver(0)
    parked, held = memory.pool_cached_bytes(0), memory.bytes_in_use(0)
    block = nt.empty((8 * _MIB,), dtype=nt.DType.uint8, device=0)
    del block
    assert (memory.pool_cached_bytes(0), memory.bytes_in_use(0)) == (parked + 8 * _MIB, held + 8 * _MIB)
    memory.return_to_driver(0)
    assert (memory.pool_cached_bytes(0), memory.bytes_in_use(0)) == (parked, held)


def _window(_device):
    memory.return_to_driver(0)
    token = memory.open_window(0)
    start = memory.window_start(token)
    block = nt.empty((32 * _MIB,), dtype=nt.DType.uint8, device=0)
    del block
    memory.return_to_driver(0)
    assert start is not None and memory.close_window(0, token) >= start + 32 * _MIB
    assert memory.close_window(0, token) is None and memory.window_start(-1) is None


def _idle_reclaimer(_device):
    idle, asked = [nt.empty((64 * _MIB,), dtype=nt.DType.uint8, device=0)], []

    def reclaim(index):
        asked.append(index)
        freed = sum(block.nbytes() for block in idle)
        idle.clear()
        return freed
    memory.register_idle_reclaimer(reclaim)
    memory.register_idle_reclaimer(reclaim)
    try:
        memory.release_cached(0)
        memory.set_limit(memory.bytes_in_use(0) + 24 * _MIB, 0)
        block = nt.empty((48 * _MIB,), dtype=nt.DType.uint8, device=0)
        assert block.nbytes() == 48 * _MIB and asked == [0] and idle == []
    finally:
        memory.set_limit(None, 0)


def _copy_async(_device):
    values = _uniform((32, 16), 5)
    source, there = _on("cpu", values), nt.empty((32, 16), dtype=nt.DType.float32, device=0)
    stream = nt.Stream(0)
    assert memory.copy_async(source, there, stream=stream) is there
    stream.synchronize()
    back = nt.Tensor.empty_host((32, 16), nt.DType.float32, pinned=True)
    memory.copy_async(there, back, non_blocking=False)
    assert np.array_equal(there.numpy(), values) and np.array_equal(back.numpy(), values)
    with pytest.raises(ValueError):
        memory.copy_async(source, nt.empty((32, 15), dtype=nt.DType.float32, device=0))
    for stream in (None, nt.Stream(0)):
        for turned in (_on("cpu", values.T).transpose(0, 1), _on(0, values.T).transpose(0, 1),
                       _on(0, np.concatenate([values, values], 1))[:, :16]):
            landed = nt.zeros((32, 16), dtype=nt.DType.float32, device=0)
            memory.copy_async(turned, landed, stream=stream)
            if stream is not None:
                stream.synchronize()
            assert np.array_equal(landed.numpy(), values)
    same = nt.zeros((16, 32), dtype=nt.DType.float32, device=0).transpose(0, 1)
    memory.copy_async(_on(0, values.T).transpose(0, 1), same, non_blocking=False)
    assert np.array_equal(same.numpy(), values)
    for refused in (nt.empty((16, 32), dtype=nt.DType.float32, device=0).transpose(0, 1),
                    nt.empty((32, 32), dtype=nt.DType.float32, device=0)[:, :16]):
        with pytest.raises(ValueError):
            memory.copy_async(source, refused)


def _filled_store():
    weight, entry = _on(0, _uniform((4, 8), 1)), _on(0, _uniform((2, 8), 2).astype(np.float16))
    store = memory.slot_store(6, 2, 1)
    for index, held in ((0, weight), (1, weight.transpose(0, 1)), (2, entry), (4, entry)):
        store[index] = held
    return store, weight, entry


def _slot_store(_device):
    store, weight, entry = _filled_store()
    assert type(store) is memory.SlotStore and len(store.slots) == 6
    assert store[0] is weight and store[4] is entry and store[3] is None
    store.restore_from([None] * 6)
    assert store[0] is None and store.slots == [None] * 6


def _slot_store_class(_device):
    store, weight, entry = _filled_store()
    assert type(store) is memory.SlotStore
    store.clear_intermediates()
    assert store[4] is None and store[2] is entry
    store.clear_inputs()
    assert store[2] is None and store[0] is weight
    store.clear_all()
    assert store.slots == [None] * 6


def _end_store_request(_device):
    store, weight, _ = _filled_store()
    memory.end_store_request(store)
    assert store[0] is weight and store[1] is not None and store[4] is None


def _release_store(_device):
    store, _, _ = _filled_store()
    memory.release_store(store)
    assert memory.store_held_bytes(store, 0) == (0, 0)


def _store_held_bytes(_device):
    store, _, _ = _filled_store()
    assert memory.store_held_bytes(store, 0) == (128, 32) and memory.store_held_bytes(store, 1) == (0, 0)


def _store_contents(_device):
    store, _, _ = _filled_store()
    found = memory.store_contents(store, 16)
    assert found["weights"][0] == 2 and found["inputs"][0] == 1 and found["intermediates"][0] == 1
    assert [row[0] for row in found["large"]] == [4] and found["empty"] == 2
    assert memory.store_contents(store, 1 << 20)["large"] == []


def _stacked_slab_promotion(_device):
    values, there = _uniform((3, 4, 5), 1), _on(0, _uniform((2, 2), 2))
    slabs, fetched = {"in": _on("cpu", values), "on": there, "none": None}, []

    def fetch(name):
        fetched.append(name)
        return slabs[name]
    promoted = memory.StackedSlabPromotion(fetch, 0)
    assert promoted("on") is there and promoted("none") is None and not promoted.per_call
    moved = promoted("in")
    assert promoted.per_call is True and not moved.is_cpu and np.array_equal(moved.numpy(), values)
    assert fetched == ["on", "none", "in"]


def _release_flow_memory(_device):
    memory.release_cached(0)
    parked = memory.pool_cached_bytes(0)
    block = nt.empty((8 * _MIB,), dtype=nt.DType.uint8, device=0)
    kept = _on(0, np.arange(6, dtype=np.float32))
    del block
    assert memory.release_flow_memory(0) is None
    assert memory.pool_cached_bytes(0) <= parked and np.array_equal(kept.numpy(), np.arange(6))


def _break_aliases(_device):
    values = _uniform((6, 4), 1)
    whole, other = _on(0, values), _on(0, _uniform((3,), 2))
    table = {"whole": whole, "rows": whole[2:4], "turned": whole.transpose(0, 1), "other": other}
    assert memory.break_aliases(table, ["whole"]) == 2
    span = range(whole.data_ptr(), whole.data_ptr() + whole.nbytes())
    assert table["rows"].data_ptr() not in span and table["turned"].data_ptr() not in span
    assert np.array_equal(table["rows"].numpy(), values[2:4]) and np.array_equal(table["turned"].numpy(), values.T)
    assert table["other"] is other and memory.break_aliases([whole, other], [0]) == 0


def _needs_move(_device):
    there = _on(0, np.zeros(2, np.float32))
    assert memory.needs_move(_on("cpu", np.zeros(2, np.float32)), 0) is True
    assert memory.needs_move(there, 0) is False and memory.needs_move(there, 1) is True


def _transfer_tensor(_device):
    for values in (_uniform((5, 3), 1), _uniform((5, 3), 2).astype(np.float16), np.arange(15).reshape(5, 3)):
        for held, want in ((_on("cpu", values), values), (_on("cpu", values).transpose(0, 1), values.T)):
            moved = memory.transfer_tensor(held, 0)
            assert not moved.is_cpu and moved.dtype == held.dtype and tuple(moved.stride()) == tuple(held.stride())
            assert np.array_equal(moved.numpy(), want)


def _step_stabilizer(_device):
    state = SimpleNamespace(stab_slab=None, measuring=False, live=5, high_water=5, measured={0: 5}, total_measured=5,
                            measure_owner=None)
    steps = memory.StepStabilizer(state, "door")
    for run in (1, 2, 3):
        steps.tick(0)
        assert (steps.runs, state.stab_slab, state.measuring) == (run, None, run == 3)
    assert (state.live, state.high_water, state.measured, state.total_measured) == (0, 0, {}, 0)
    state.total_measured = 3 * _MIB
    memory.StepStabilizer(state, "another sequence").tick(0)
    assert steps.total == 3 * _MIB and not state.measuring and state.measure_owner is None
    for _ in range(3):
        steps.tick(0)
        assert state.stab_slab is steps.slab and steps.slab.size >= 3 * _MIB


def _deferred_frees(_device):
    frees = memory.DeferredFrees(1000, 3)
    blocks = [nt.empty((400,), dtype=nt.DType.uint8, device=0) for _ in range(3)]
    frees.add(None)
    assert len(frees) == 0 and frees.step(0) is None
    frees.add(blocks.pop())
    assert (len(frees), frees.nbytes) == (1, 400) and frees.step(1) is None
    while blocks:
        frees.add(blocks.pop())
    drained = frees.step(2)
    assert (drained.reason, drained.tensors, drained.nbytes) == ("cliff", 3, 1200) and len(frees) == 0
    frees.add(nt.empty((400,), dtype=nt.DType.uint8, device=0))
    assert frees.release(sync=True) == 400 and len(frees) == 0
    frees.finish()


def _keys_seq_major(_device):
    heads, positions, width = 2, 5, 3
    query, keys = _on(0, _uniform((1, heads, 4, width), 1)), _uniform((1, heads, positions, width), 2)
    plain = _on(0, keys)
    turned = _on(0, keys.swapaxes(2, 3).copy())
    assert memory.keys_seq_major(query, plain, False) is plain
    assert np.array_equal(memory.keys_seq_major(query, turned, True).numpy(), keys)


def _one_head_per_group(_device):
    values = np.repeat(_uniform((2, 3, 5, 4), 1), 2, axis=1)                    # three kv heads, two heads a group
    assert np.array_equal(memory.one_head_per_group(_on(0, values), 3, 2).numpy(), values[:, ::2])


def _paged_cache(**options):
    given = dict(max_cache_len=256, dtype=nt.DType.float32, page_tokens=64, async_release=False)
    return memory.PagedKVCache(2, 2, 16, 16, **{**given, **options})


def _paged_kv_cache(_device):
    rng, cache = np.random.default_rng(3), _paged_cache()
    k, v = (rng.standard_normal((1, 2, 21, 16)).astype(np.float32) for _ in range(2))
    for layer in range(2):
        cache.prefill(layer, _on(0, k[:, :, :20]), _on(0, v[:, :, :20]))
    assert cache.get_cache_len() == 20 and cache.held_bytes() > 0
    query = rng.standard_normal((1, 2, 1, 16)).astype(np.float32)
    for layer in range(2):
        out = cache.decode(layer, _on(0, query), _on(0, k[:, :, 20:]), _on(0, v[:, :, 20:]), 0.25)
        kept = np.exp(query @ k.swapaxes(2, 3) * 0.25)
        want = (kept / kept.sum(-1, keepdims=True)) @ v
        np.testing.assert_allclose(out.numpy(), want, rtol=1e-3, atol=1e-3)
    assert cache.get_cache_len() == 21
    cache.truncate(16)
    assert cache.get_cache_len() == 16
    cache.clear()
    assert cache.get_cache_len() == 0 and cache.release() >= 0
    for wrong in ({"page_tokens": 0}, {"max_cache_len": 0}):
        with pytest.raises(ValueError):
            _paged_cache(**wrong)


def _paged_kv_module(_device):
    assert memory.paged_kv.PagedKVCache is memory.PagedKVCache
    assert memory.paged_kv.keys_seq_major is memory.keys_seq_major
    assert memory.paged_kv.one_head_per_group is memory.one_head_per_group
    assert memory.paged_kv.KeyRotation is memory.KeyRotation


def _block_upload(_device):
    upload, resident = memory.block_upload, _on(0, _uniform((2,), 9))
    values = {"a": _uniform((64, 32), 1), "b": _uniform((7,), 2)}
    block = {**{name: _on("cpu", array) for name, array in values.items()}, "there": resident}
    for stream in (0, upload.open_copy_stream(0)):
        moved, event = upload.upload_block(block, 0, stream=stream)
        if event is not None:
            upload.wait_for_upload(event)
        assert set(moved) == {"a", "b"}
        for name, array in values.items():
            assert not moved[name].is_cpu and np.array_equal(moved[name].numpy(), array)
        if stream:
            _, unread = upload.upload_block(block, 0, stream=stream)
            upload.close_copy_stream(stream, events=() if unread is None else (unread,))
    upload.wait_device()


class _Residency:
    """The expert slots' owner: the least recently routed expert gives its slot to one that is missing."""

    def __init__(self, n_slots):
        self.n_slots, self.hits, self.misses, self.resets = n_slots, 0, 0, 0
        self.clear()

    def clear(self):
        self.held, self.free = OrderedDict(), list(range(self.n_slots - 1, -1, -1))

    def reset(self):
        self.resets += 1
        self.clear()

    def resident(self):
        return len(self.held)

    def summary(self):
        return f"{self.hits} hits, {self.misses} misses"

    def place(self, layer, experts, keep):
        slots, missed = {}, []
        for expert in experts:
            key = (layer, expert)
            if key in self.held:
                self.held.move_to_end(key)
                self.hits += 1
            else:
                slot = self.free.pop() if self.free else self.held.pop(next(k for k in self.held if k not in keep))
                self.held[key] = slot
                self.misses += 1
                missed.append(expert)
            slots[expert] = self.held[key]
        return slots, missed

    def assign(self, layer, routed):
        experts = sorted(set(routed))
        return self.place(layer, experts, {(layer, e) for e in experts})

    def reserve(self, layer, experts, protect):
        keep = {(layer, e) for e in (*experts, *protect)}
        slots, missed = self.place(layer, experts, keep)
        return {expert: slots[expert] for expert in missed}


def _host_experts(count, hidden=48, inner=24):
    values = [tuple(_uniform(extents, 10 * e + p).astype(np.float16)
                    for p, extents in enumerate(((inner, hidden), (inner, hidden), (hidden, inner))))
              for e in range(count)]
    return values, [tuple(_on("cpu", array) for array in expert) for expert in values]


def _expert_slot_store(_device):
    values, host = _host_experts(6)
    store = memory.ExpertSlotStore(_Residency(3), 0, host[0])
    for routed in ((1, 4), (1, 2), (5, 0, 2)):
        projections = store.acquire("L0", routed, 6, lambda e: host[e])
        for p, experts in enumerate(projections):
            assert len(experts) == 6
            for e in range(6):
                if e in routed:
                    assert np.array_equal(experts[e].numpy(), values[e][p])
                else:
                    assert experts[e] is experts[min(routed)]
        del projections, experts
    assert store.device_bytes >= 3 * store.slot_bytes
    brought = store.bytes_in
    store.acquire("L0", (2,), 6, lambda e: host[e])
    assert store.bytes_in == brought > 0
    odd = host[:3] + [tuple(_on("cpu", np.zeros((3, 3), np.float16)) for _ in range(3))]
    with pytest.raises(RuntimeError, match="one geometry per component"):
        store.acquire("L0", (3,), 4, lambda e: odd[e])
    store.release()


def _held_experts(_device):
    values, host = _host_experts(5)
    held = memory.HeldExperts(0, {"A": host[:2], "B": host[2:5]})
    starts = []
    for name, want in (("A", values[:2]), ("B", values[2:5])):
        for p, experts in enumerate(held.layers[name]):
            for tensor, expert in zip(experts, want, strict=True):
                starts.append(tensor.data_ptr())
                assert np.array_equal(tensor.numpy(), expert[p])
    assert all(start % 256 == 0 for start in starts) and max(starts) - min(starts) < held.bytes
    assert held.bytes == sum((array.nbytes + 255) // 256 * 256 for expert in values for array in expert)
    del tensor, experts
    held.release()
    with pytest.raises(RuntimeError, match="contiguous"):
        memory.HeldExperts(0, {"A": [(host[0][0].transpose(0, 1), *host[0][1:])]})


_MEMORY_CARD = tuple(DoorInfo.contract("nbxtensor.memory", name, check, requires_device=True) for name, check in (
    ("set_limit", _limit), ("weight_arenas", _weight_arenas), ("release_weights", _release_weights),
    ("join_weights", _join_weights), ("bind_tied", _bind_tied), ("tied_params", _bind_tied),
    ("weight_bytes", _weight_bytes), ("pin_host_buffer", _pin_host_buffer), ("unpin_host_buffer", _pin_host_buffer),
    ("gather_and_pin", _gather_and_pin), ("host_tensor_bytes", _host_tensor_bytes),
    ("pin_host_tensors", _pin_host_tensors), ("pool_enabled", _pool_enabled),
    ("pool_parked_cap_bytes", _pool_parked_cap_bytes), ("pool_fit_slack", _pool_fit_slack),
    ("bytes_in_use", _bytes_in_use), ("bytes_peak", _bytes_in_use), ("reset_bytes_peak", _bytes_in_use),
    ("pool_cached_bytes", _pool_cached_bytes), ("release_cached", _pool_cached_bytes), ("pool_stats", _pool_stats),
    ("blocks_in_use", _blocks_in_use), ("device_free_bytes", _driver_memory), ("device_total_bytes", _driver_memory),
    ("free_memory_mb", _driver_memory), ("driver_bytes_peak", _driver_bytes_peak),
    ("host_pinned_allocated", _host_pinned), ("host_pinned_pool", _host_pinned_pool_doors),
    ("host_pinned_pool_stats", _host_pinned_pool_doors), ("release_host_pinned", _host_pinned_pool_doors),
    ("release_operation_caches", _release_operation_caches), ("reset_for_test", _reset_for_test), ("stats", _stats),
    ("return_to_driver", _return_to_driver), ("open_window", _window), ("window_start", _window),
    ("close_window", _window), ("register_idle_reclaimer", _idle_reclaimer), ("copy_async", _copy_async),
    ("slot_store", _slot_store), ("SlotStore", _slot_store_class), ("end_store_request", _end_store_request),
    ("release_store", _release_store), ("store_held_bytes", _store_held_bytes), ("store_contents", _store_contents),
    ("StackedSlabPromotion", _stacked_slab_promotion), ("release_flow_memory", _release_flow_memory),
    ("break_aliases", _break_aliases), ("needs_move", _needs_move), ("transfer_tensor", _transfer_tensor),
    ("StepStabilizer", _step_stabilizer), ("DeferredFrees", _deferred_frees), ("keys_seq_major", _keys_seq_major),
    ("one_head_per_group", _one_head_per_group), ("PagedKVCache", _paged_kv_cache), ("paged_kv", _paged_kv_module),
    ("block_upload", _block_upload), ("ExpertSlotStore", _expert_slot_store), ("HeldExperts", _held_experts),
))


def _host_page_pool(_device):
    pool = memory.HostPagePool(3)
    assert (pool.capacity, pool.free_pages) == (3, 3)
    assert [pool.take(), pool.take()] == [0, 1] and pool.free_pages == 1
    assert pool.shrink(3) is False and pool.capacity == 3                # two of the last three are held
    assert pool.shrink(1) is True and (pool.capacity, pool.free_pages) == (2, 0)
    with pytest.raises(RuntimeError, match="all held"):
        pool.take()
    pool.grow(2)
    assert (pool.capacity, pool.free_pages) == (4, 2) and sorted((pool.take(), pool.take())) == [2, 3]
    pool.give(1)
    assert pool.free_pages == 1 and pool.take() == 1
    pool.give(1)
    for page in (1, 9):
        with pytest.raises(RuntimeError, match=f"host page {page} is not held"):
            pool.give(page)
    with pytest.raises(ValueError):
        memory.HostPagePool(-1)
    assert memory.HostPagePool(0).free_pages == 0


def _prefix_index(_device):
    from nbxtensor.memory.kv_host_tier import DEVICE, HOST
    with pytest.raises(ValueError):
        memory.PrefixIndex(0)
    index = memory.PrefixIndex(2)
    first = index.insert([1, 2, 3, 4, 5], [10, 11])                      # the fifth position fills no page
    assert [node.page for node in first] == [10, 11] and index.counts() == {DEVICE: 2, HOST: 0}
    other = index.insert([1, 2, 7, 8], [20, 21])                         # the page already indexed is kept
    assert other[0] is first[0] and [node.page for node in other] == [10, 21]
    with pytest.raises(ValueError):
        index.insert([1, 2, 3, 4], [10])
    assert index.match([1, 2, 3, 4, 9, 9]) == first and index.match([1, 2, 3]) == first[:1]
    assert index.match([9, 9]) == []
    index.hold(other)
    assert index.device_victims(3) == [first[1]]                         # the chain a request holds stays
    index.let_go(other)
    with pytest.raises(RuntimeError):
        index.let_go(other)
    index.match([1, 2, 7, 8])
    assert index.device_victims(3) == [first[1], other[1], first[0]]     # the oldest leaf first, a parent last
    assert index.offloaded(first[1], 5) == 11 and (first[1].where, first[1].page) == (HOST, 5)
    assert index.counts() == {DEVICE: 2, HOST: 1}
    with pytest.raises(RuntimeError):
        index.offloaded(first[1], 6)
    assert index.restored(first[1], 30) == 5 and (first[1].where, first[1].page) == (DEVICE, 30)
    with pytest.raises(RuntimeError):
        index.restored(first[1], 31)
    with pytest.raises(RuntimeError):
        index.drop(first[1])                                             # on the device: not a host leaf
    with pytest.raises(RuntimeError):
        index.forget_device(first[0])                                    # its children are still indexed
    index.offloaded(first[1], 5)
    assert index.host_victims(4) == [first[1]] and index.drop(first[1]) == 5
    assert index.match([1, 2, 3, 4]) == first[:1]
    assert index.forget_device(other[1]) == 21 and index.counts() == {DEVICE: 1, HOST: 0}


def _host_tier_pages(_device):
    assert memory.host_tier_pages(1000, 2, 30, 20) == 10 and memory.host_tier_pages(1099, 2, 30, 20) == 10
    assert memory.host_tier_pages(99, 2, 30, 20) == 0
    for layers, k, v in ((0, 30, 20), (2, 0, 0)):
        with pytest.raises(ValueError):
            memory.host_tier_pages(1000, layers, k, v)


def _sequence_pages(_device):
    tables = [SimpleNamespace(pages=[4, 2, 7]), SimpleNamespace(pages=[0])]
    pages = memory.sequence_pages(tables, 1)
    assert pages == [4, 2, 7] and pages is not tables[0].pages
    with pytest.raises(RuntimeError, match="one sequence"):
        memory.sequence_pages(tables, 2)


_MEMORY_TIER = tuple(DoorInfo.contract("nbxtensor.memory", name, check) for name, check in (
    ("HostPagePool", _host_page_pool), ("PrefixIndex", _prefix_index), ("host_tier_pages", _host_tier_pages),
    ("sequence_pages", _sequence_pages)))


def _default_classes(_device):
    classes = dtype.default_classes()
    assert {"float32", "lower"} <= set(classes) and all(isinstance(ops, frozenset) for ops in classes.values())
    assert "softmax" in classes["float32"] and {"matmul", "conv2d"} <= classes["lower"]
    assert not classes["float32"] & classes["lower"] and not classes["promote"] & (classes["float32"] | classes["lower"])
    kept = dict(classes)
    classes.clear()
    assert dtype.default_classes() == kept


def _launcher(_device):
    module = devices.launcher()
    assert module.__name__.startswith("nbxtensor.") and devices.launcher() is module
    assert callable(module.install)


def _launch_facts(_device):
    for backend in (None, "cuda", "hip", "metal"):
        facts = devices.launch_facts(backend)
        assert set(facts) == {"async_release", "host_reads_device_address"}
        assert all(set(fact) == {"value", "source"} and fact["source"] for fact in facts.values())
    assert devices.launch_facts() == devices.launch_facts(devices.gpu_backend())
    assert devices.launch_facts("metal")["host_reads_device_address"]["value"] is True
    assert devices.launch_facts("cuda")["host_reads_device_address"]["value"] is False
    devices.launch_facts("cuda")["async_release"]["value"] = "changed"
    assert devices.launch_facts("cuda")["async_release"]["value"] != "changed"
    with pytest.raises(RuntimeError, match="no launch fact") as refused:
        devices.launch_facts("no_such_backend")
    assert type(refused.value).__name__ == "DeviceFactUnreadable"


def _memory_gb(_device):
    assert [devices.memory_gb(mb) for mb in (16384, 16160, "32768", 1024.0)] == [16, 16, 32, 1]
    assert [devices.memory_gb(mb) for mb in (None, "unknown", 0, -5)] == [None] * 4


def _metal_backend(_device):
    if devices.gpu_backend() != "metal":
        for door in (devices.selected_metal_backend, devices.backend_compiler_class):
            with pytest.raises(RuntimeError) as refused:
                door()
            assert type(refused.value).__name__ == "BackendSelectionRefused"
        return
    assert devices.selected_metal_backend() == "triton_ext"
    compiler = devices.backend_compiler_class()
    assert isinstance(compiler, type) and callable(compiler.make_launcher_stub)


def _metal_target(_device):
    if devices.gpu_backend() != "metal":
        with pytest.raises(RuntimeError) as refused:
            devices.metal_target()
        assert type(refused.value).__name__ == "BackendSelectionRefused"
        return
    target = devices.metal_target()
    assert (target.backend, target.warp_size) == ("mps", 32) and target.arch


def _is_backend_refusal(_device):
    assert devices.is_backend_refusal(ValueError("a shape")) is False
    assert devices.is_backend_refusal(MemoryError()) is False


def _extension_facts(_device):
    facts = devices.EXTENSION_FACTS
    assert len(facts) == 5 and len(set(facts.values())) == 5
    assert all(name.startswith("has_") and ext.startswith("cl_") for name, ext in facts.items())
    assert facts["has_fp64"] == "cl_khr_fp64"
    assert facts["has_2d_block_io"] == "cl_intel_subgroup_2d_block_io"


_DEVICE_TARGETS = tuple(DoorInfo.contract("nbxtensor.device", name, check, requires_device=True) for name, check in (
    ("launcher", _launcher), ("launch_facts", _launch_facts), ("backend_compiler_class", _metal_backend),
    ("selected_metal_backend", _metal_backend), ("metal_target", _metal_target),
    ("is_backend_refusal", _is_backend_refusal))) + (
    DoorInfo.contract("nbxtensor.device", "memory_gb", _memory_gb),
    DoorInfo.contract("nbxtensor.device", "EXTENSION_FACTS", _extension_facts),
    DoorInfo.contract("nbxtensor.dtype", "default_classes", _default_classes))


TABLE = _ERRORS + _SHAPE + _PROFILE + _QUANT + _INTEROP + _HOST_OPS + _DTYPE + _RANDOM + _DEVICE + _INSPECT + _MEMORY_HOST + _MEMORY_CARD + _MEMORY_TIER + _DEVICE_TARGETS + (
    DoorInfo.contract("nbxtensor.memory", "AllocatorStats", _allocator_stats, requires_device=True),
    DoorInfo.contract("nbxtensor.memory", "set_allocator_limit", _set_allocator_limit, requires_device=True),
)
