"""The library's functional names (`nbxtensor.zeros`, `nbxtensor.cat`, `nbxtensor.topk`, ...): each turns its arguments
into one call of the op map (`ops.dispatch`), the table the graphs run through, so a name computes what the op of
the same name computes, bit for bit. No kernel lives here.

Arguments are torch's where torch has the function (same names, same order, same defaults); a `device` is a
`nbxtensor.Device`, its text ("metal:0") or the runtime's ordinal, None for the current device. A tensor of this library
lives on the device: a "cpu" device, or a device of a backend other than the one in force, is refused by name
(`DeviceNotNamed`); host arrays are NumPy's. `nbxtensor` re-exports every name in `__all__`, resolved at first use, so
importing the package opens no runtime.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

__all__ = ["tensor", "zeros", "ones", "full", "empty", "arange", "cat", "stack", "where", "topk", "pad", "frombuffer",
           "quantile", "conv3d"]


def _op(name: str):
    """The op map's entry `name` (refused by name when the table has none: never a second path)."""
    from nbxtensor.ops.dispatch import dispatch
    fn = dispatch(name)
    if fn is None:
        raise NotImplementedError(f"nbxtensor: the op map has no {name!r}")
    return fn


def _placement(device, door: str) -> Optional[str]:
    """The library's placement token for `device` ("cuda:<index>": the token names device memory on every backend,
    `backend.runtime.device_label`), None for the current device."""
    if device is None:
        return None
    from nbxtensor.device import Device, DeviceNotNamed
    if isinstance(device, bool):
        raise DeviceNotNamed(f"{door}(device={device!r}): a device is a Device, its text or an ordinal")
    d = Device("cuda", device) if isinstance(device, int) else device if isinstance(device, Device) \
        else Device.parse(device)
    if d.kind == "cpu":
        raise DeviceNotNamed(f"{door}(device={d}): an nbxtensor tensor lives on a device; a host array is NumPy's")
    if not isinstance(device, int):
        from nbxtensor.backend.runtime import gpu_backend
        backend = gpu_backend()
        if d.kind != backend:
            raise DeviceNotNamed(f"{door}(device={d}): the backend in force is {backend!r}")
    return f"cuda:{d.index}"


def _dtype(dtype):
    """An `NBXDtype` from an `NBXDtype` or its name; None stays None."""
    if dtype is None:
        return None
    from nbxtensor.dtype.nbx_dtype import NBXDtype, parse_dtype
    return dtype if isinstance(dtype, NBXDtype) else parse_dtype(str(dtype))


def _scalar_dtype(value):
    """torch's dtype for a Python scalar: bool -> bool, int -> int64, float -> float32 (the default float dtype)."""
    from nbxtensor.dtype.nbx_dtype import NBXDtype
    if isinstance(value, bool):
        return NBXDtype.bool_
    if isinstance(value, int):
        return NBXDtype.int64
    return NBXDtype.float32


def tensor(data, dtype=None, device=None):
    """A new tensor holding a copy of `data` (a Python scalar, a nested list, or a NumPy array) on `device`. Without
    `dtype`, a NumPy array keeps its dtype and Python data takes torch's (bool -> bool, int -> int64, float ->
    float32, complex -> complex64). A dtype NumPy cannot hold (bfloat16, the float8 formats) is reached from the
    float32 values by the library's cast, as torch converts a Python float through float32 to them. An NBXTensor is
    refused (`.clone()` copies one)."""
    import numpy as np
    from nbxtensor.dtype.itemsize import _dense_entry
    from nbxtensor.tensor import NBXTensor
    if isinstance(data, NBXTensor):
        raise TypeError("nbxtensor.tensor: data is already an NBXTensor; .clone() copies it, .to(dtype) casts it")
    where = _placement(device, "nbxtensor.tensor")
    want = _dtype(dtype)
    if isinstance(data, np.ndarray):
        arr = data
    else:
        arr = np.asarray(data)
        kinds = {"b": "bool", "i": "int64", "u": "int64", "f": "float32", "c": "complex64"}
        if arr.dtype.kind not in kinds:
            raise TypeError(f"nbxtensor.tensor: {type(data).__name__} data of NumPy kind {arr.dtype.kind!r} holds no "
                            f"number")
        arr = arr.astype(kinds[arr.dtype.kind])
    if want is not None:
        numpy_name = _dense_entry(want.name)[1].get("numpy")
        if numpy_name is None:                                   # bfloat16, float8: through float32, then the cast
            out = NBXTensor.from_numpy(np.ascontiguousarray(arr, dtype=np.float32), device=where)
            return out.to(dtype=want)
        arr = arr.astype(numpy_name)
    return NBXTensor.from_numpy(np.ascontiguousarray(arr), device=where)


def zeros(*size, dtype=None, device=None):
    """A tensor of `size` (ints, or one sequence of them) filled with 0, float32 unless `dtype` is given (op `zeros`)."""
    return _op("zeros")(_size(size), dtype=_dtype(dtype), device=_placement(device, "nbxtensor.zeros"))


def ones(*size, dtype=None, device=None):
    """A tensor of `size` filled with 1, float32 unless `dtype` is given (op `ones`)."""
    return _op("ones")(_size(size), dtype=_dtype(dtype), device=_placement(device, "nbxtensor.ones"))


def empty(*size, dtype=None, device=None):
    """A tensor of `size` whose values are whatever the memory held, float32 unless `dtype` is given (op `empty`)."""
    return _op("empty")(_size(size), dtype=_dtype(dtype), device=_placement(device, "nbxtensor.empty"))


def full(size, fill_value, dtype=None, device=None):
    """A tensor of `size` filled with `fill_value` (op `full`); without `dtype`, torch's dtype of the value (bool ->
    bool, int -> int64, float -> float32)."""
    want = _scalar_dtype(fill_value) if dtype is None else _dtype(dtype)   # float16 is NBXDtype 0: never `or`
    return _op("full")(_size((size,)), fill_value, dtype=want, device=_placement(device, "nbxtensor.full"))


def arange(start, end=None, step=1, dtype=None, device=None):
    """The values from `start` (0 when only one bound is given) up to `end`, excluded, every `step` (op `arange`);
    int64 when the bounds and step are ints and `dtype` is not given, else float32 (torch's choice, passed to the op
    whole)."""
    if dtype is None:
        whole = all(isinstance(v, int) and not isinstance(v, bool) for v in (start, step, 0 if end is None else end))
        want = _scalar_dtype(1 if whole else 1.0)
    else:
        want = _dtype(dtype)
    return _op("arange")(start, end, step, dtype=want, device=_placement(device, "nbxtensor.arange"))


def cat(tensors: Sequence, dim: int = 0):
    """The tensors joined along their existing dimension `dim` (op `cat`)."""
    return _op("cat")(list(tensors), dim)


def stack(tensors: Sequence, dim: int = 0):
    """The tensors, all of one shape, joined along a new dimension `dim` (op `stack`)."""
    return _op("stack")(list(tensors), dim)


def where(condition, input, other):
    """`input` where `condition` is true, `other` elsewhere, the three broadcast together (op `where`)."""
    return _op("where")(condition, input, other)


def topk(input, k: int, dim: int = -1, largest: bool = True, sorted: bool = True):
    """(values, indices) of the `k` largest (or smallest) entries of `input` along `dim` (op `topk`)."""
    return _op("topk")(input, k, dim, largest, sorted)


def pad(input, pad: Sequence[int], mode: str = "constant", value: float = 0.0):
    """`input` padded by `pad` (before, after pairs from the last dimension backwards), `mode` "constant", "reflect"
    or "replicate" (op `pad`)."""
    return _op("pad")(input, list(pad), mode, value)


def frombuffer(buffer, dtype, count: int = -1, offset: int = 0, device=None):
    """A one-dimensional tensor of `dtype` holding a copy of the bytes of `buffer` (any object exposing the buffer
    protocol), `count` elements (-1: all) from byte `offset`, as torch's `frombuffer` reads them; bfloat16 and the
    float8 formats are read as their bits. A byte count that is not a whole number of elements is refused."""
    import numpy as np
    from nbxtensor.dtype.itemsize import itemsize
    from nbxtensor.tensor import NBXTensor
    want = _dtype(dtype)
    width = itemsize(want.name)
    container = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[width]
    raw = np.frombuffer(buffer, dtype=np.uint8, offset=offset)
    n = raw.size // width if count < 0 else count
    if (count < 0 and raw.size % width) or n * width > raw.size:
        raise ValueError(f"nbxtensor.frombuffer: {raw.size} bytes from offset {offset} are not {n} {want.name} "
                         f"elements of {width} bytes")
    bits = raw[: n * width].view(container)
    return NBXTensor.from_numpy(np.array(bits), dtype=want, device=_placement(device, "nbxtensor.frombuffer"))


def quantile(input, q: float, dim: Optional[int] = None, keepdim: bool = False):
    """The `q`-quantile (0 <= q <= 1, a Python number) of `input` along `dim` (None: of every value), by linear
    interpolation between the two nearest ranks, torch's default and torch's algorithm: the values sorted (op `sort`),
    the rank `q * (n - 1)` computed in the input's dtype, the two neighbours interpolated by op `lerp` (the result's
    last rounding is that op's: torch's own backends differ there); a slice holding a NaN answers NaN. float32 and
    float64 inputs, as torch's."""
    from nbxtensor.dtype.nbx_dtype import NBXDtype
    if input.nbx_dtype not in (NBXDtype.float32, NBXDtype.float64):
        raise TypeError(f"nbxtensor.quantile: input dtype {input.nbx_dtype.name} is not float32 or float64")
    if not 0.0 <= float(q) <= 1.0:
        raise ValueError(f"nbxtensor.quantile: q={q} is not in [0, 1]")
    # along the last dimension, as torch's quantile works (op `sort` sorts the last dimension)
    d = None if dim is None else dim % input.ndim
    x = input.reshape((input.numel(),)) if d is None else _op("movedim")(input, d, -1).contiguous()
    n = x.shape[-1]
    if n == 0:
        raise ValueError("nbxtensor.quantile: an empty slice has no quantile")
    ordered = _op("sort")(x, -1, False)[0]
    rank = _rank(float(q), n, input.nbx_dtype)
    below, above = math.floor(rank), math.ceil(rank)           # torch's: equal when the rank is whole
    last = x.ndim - 1
    lo = _op("narrow")(ordered, last, below, 1)
    hi = _op("narrow")(ordered, last, above, 1)
    out = _op("lerp")(lo, hi, rank - below)
    nan = _op("narrow")(ordered, last, n - 1, 1)
    out = _op("where")(_op("isnan")(nan), nan, out)            # sort puts NaN last: a slice with one answers NaN
    if d is None:
        return out.reshape((1,) * input.ndim) if keepdim else out.reshape(())
    return _op("movedim")(out, -1, d).contiguous() if keepdim else out.squeeze(-1)


def _rank(q: float, n: int, dtype) -> float:
    """`q * (n - 1)` as torch computes it: in the input's dtype (q is made a tensor of it)."""
    import numpy as np
    from nbxtensor.dtype.nbx_dtype import NBXDtype
    np_dt = np.float64 if dtype == NBXDtype.float64 else np.float32
    return float(np_dt(q) * np_dt(n - 1))


def conv3d(input, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
    """A three-dimensional convolution of `input` (N, C, D, H, W) by `weight` (O, C/groups, kD, kH, kW) (op
    `convolution`, its five-dimensional route)."""
    if input.ndim != 5 or weight.ndim != 5:
        raise ValueError(f"nbxtensor.conv3d: input and weight are five-dimensional, got {input.ndim} and "
                         f"{weight.ndim}")
    return _op("convolution")(input, weight, bias, stride, padding, dilation, False, 0, groups)


def _size(size) -> tuple:
    """`(2, 3)`, `((2, 3),)` or `([2, 3],)` as the tuple (2, 3)."""
    if len(size) == 1 and isinstance(size[0], (tuple, list)):
        size = size[0]
    return tuple(int(s) for s in size)
