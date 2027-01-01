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
import sys
import tempfile
from pathlib import Path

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


TABLE = _ERRORS + _SHAPE + _PROFILE + _QUANT + _INTEROP + _HOST_OPS + (
    DoorInfo.contract("nbxtensor.memory", "AllocatorStats", _allocator_stats, requires_device=True),
    DoorInfo.contract("nbxtensor.memory", "set_allocator_limit", _set_allocator_limit, requires_device=True),
    DoorInfo.contract("nbxtensor.dtype", "Compute", _compute),
)
