"""What every functional door shares: the op map's entry by name, a device argument read as the library's placement,
a dtype read by name, and the refusal of a torch argument the library does not take.

A door is one call of the op map (`ops.dispatch`), so a name computes what the op of the same name computes, bit for
bit. Arguments are torch's (same names, order and defaults). An argument torch has and the library does not serve
(`out=`, `inplace=True`, `generator=`, `requires_grad=True`, a `layout`, a `memory_format`) is refused by name when the
caller gives it, never ignored (`_refuse`)."""
from __future__ import annotations

from typing import Optional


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
    from nbxtensor.device import Device
    from nbxtensor.errors import DeviceNotNamed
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
    """An `DType` from an `DType` or its name; None stays None."""
    if dtype is None:
        return None
    from nbxtensor.dtype.nbx_dtype import DType, parse_dtype
    return dtype if isinstance(dtype, DType) else parse_dtype(str(dtype))


def _refuse(door: str, **given) -> None:
    """Refuse by name every torch argument of `door` the caller set (each `name=value` here is set when it is not the
    value meaning "not asked": None, False, or the strings torch documents as its defaults)."""
    asked = {k: v for k, v in given.items() if v is not None and v is not False}
    if asked:
        names = ", ".join(f"{k}={v!r}" for k, v in asked.items())
        raise NotImplementedError(f"nbxtensor.{door}: {names} is not taken by the library (the result is a new "
                                  f"tensor; draws use the library's run stream)")
