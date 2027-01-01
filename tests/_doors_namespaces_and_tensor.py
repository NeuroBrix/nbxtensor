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


TABLE = _ERRORS + _SHAPE + _PROFILE + _QUANT + _INTEROP + _HOST_OPS + _DTYPE + _RANDOM + (
    DoorInfo.contract("nbxtensor.memory", "AllocatorStats", _allocator_stats, requires_device=True),
    DoorInfo.contract("nbxtensor.memory", "set_allocator_limit", _set_allocator_limit, requires_device=True),
)
