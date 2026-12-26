"""What every functional door shares: the op map's entry by name, a device argument read as the library's placement,
a dtype read by name, and the refusal of a torch argument the library does not take.

A door is one call of the op map (`ops.dispatch`), so a name computes what the op of the same name computes, bit for
bit. Arguments are torch's (same names, order and defaults). An argument torch has and the library does not serve
(`out=`, `inplace=True`, `generator=`, `requires_grad=True`, a `layout`, a `memory_format`) is refused by name when the
caller gives it, never ignored (`_refuse`)."""
from __future__ import annotations

from nbxtensor._impl import backend as _backend
from nbxtensor.device import Device as _Device
from nbxtensor.dtype.nbx_dtype import DType as _DType, parse_dtype as _parse_dtype
from nbxtensor.errors import DeviceNotNamed as _DeviceNotNamed


def _op(name: str):
    """The active backend seam's entry `name` (refused by name when unsupported: never a second path)."""
    try:
        return _backend.get_op(name)
    except NotImplementedError as exc:
        raise NotImplementedError(f"nbxtensor: the op map has no {name!r}") from exc


def _is_cpu_device(device) -> bool:
    """True when `device` names the CPU host (`"cpu"`, `"cpu:0"`, or `Device("cpu", ...)`)."""
    return (isinstance(device, str) and device.strip().lower().split(":")[0] == "cpu") or (
        isinstance(device, _Device) and device.kind == "cpu"
    )


def _host_or_placement(device, door: str):
    """The host for a `device` that names it, else the library's placement (`_placement`)."""
    return _Device("cpu", 0) if _is_cpu_device(device) else _placement(device, door)


def _placement(device, door: str):
    """The library's placement for `device` (`nbxtensor.Device` on the backend in force), None for the current device."""
    if device is None:
        return None
    if isinstance(device, bool):
        raise _DeviceNotNamed(f"{door}(device={device!r}): a device is a Device, its text or an ordinal")
    from nbxtensor.backend import runtime as _rt
    backend = _rt.gpu_backend()
    d = _Device(backend, device) if isinstance(device, int) else device if isinstance(device, _Device) \
        else _Device.parse(device)
    if d.kind == "cpu":
        raise _DeviceNotNamed(f"{door}(device={d}): an nbxtensor tensor lives on a device; a host array is NumPy's")
    if d.kind != backend:
        raise _DeviceNotNamed(f"{door}(device={d}): the backend in force is {backend!r}")
    return d


def _dtype(dtype):
    """An `DType` from an `DType` or its name; None stays None."""
    if dtype is None:
        return None
    return dtype if isinstance(dtype, _DType) else _parse_dtype(str(dtype))


def _refuse(door: str, **given) -> None:
    """Refuse by name every torch argument of `door` the caller set (each `name=value` here is set when it is not the
    value meaning "not asked": None, False, or the strings torch documents as its defaults)."""
    asked = {k: v for k, v in given.items() if v is not None and v is not False}
    if asked:
        names = ", ".join(f"{k}={v!r}" for k, v in asked.items())
        raise NotImplementedError(f"nbxtensor.{door}: {names} is not taken by the library (the result is a new "
                                  f"tensor; draws use the library's run stream)")
