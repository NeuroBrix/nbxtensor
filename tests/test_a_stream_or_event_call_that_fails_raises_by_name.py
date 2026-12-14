"""Every stream and event primitive of `DeviceAllocator` (record an event, make a stream wait on it, wait on it from
the host, drain a stream, copy on a stream, release an event or a stream) either does what it was asked or raises by
name: a driver status other than 0 is a `DeviceStatusError` carrying the primitive, the driver entry, the status and
the backend; a backend whose table has no entry for the primitive is `NotOnThisBackend` naming it; an event handle 0
(an event closed or never created) handed to record, wait or synchronize is `ClosedEventRefused`. A backend whose
asynchronous copy is its synchronous one says so in its table (`memcpy_async_by`), and the primitive obeys it.

Before: `record_event`, `stream_wait_event`, `memcpy_async`, `stream_synchronize` and the two destroys dropped the
driver status; a missing table entry made record, wait and drain silent no-ops, `memcpy_async` silently fell back to a
synchronous copy and `event_synchronize` silently fell back to a whole-device sync; `event_synchronize(0)` waited on
nothing. Each let the host read bytes the device had not written yet, with no error anywhere.

What this test does if the code is wrong: any of those silences comes back - RED.

Card-less: the driver is a stand-in runtime and table.

Run: python -m pytest tests/test_a_stream_or_event_call_that_fails_raises_by_name.py
"""
import pytest

from nbxtensor.backend import runtime as _rt
from nbxtensor.backend.faults import DeviceStatusError
from nbxtensor.errors import ClosedEventRefused, NotOnThisBackend
from nbxtensor.memory.allocator import DeviceAllocator as DA

#: primitive -> (table key, a call of it on handles the stand-in driver knows)
_CALLS = {
    "record_event": ("event_record", lambda: DA.record_event(7, 3)),
    "stream_wait_event": ("stream_wait_event", lambda: DA.stream_wait_event(3, 7)),
    "event_synchronize": ("event_sync", lambda: DA.event_synchronize(7)),
    "stream_synchronize": ("stream_sync", lambda: DA.stream_synchronize(3)),
    "memcpy_async": ("memcpy_async", lambda: DA.memcpy_async(0x2000, 0x1000, 64, kind=1, stream=3)),
    "destroy_event": ("event_destroy", lambda: DA.destroy_event(7)),
    "destroy_stream": ("stream_destroy", lambda: DA.destroy_stream(3)),
}


class _Driver:
    """A runtime answering `rc` to every stream and event entry, each call logged with its raw arguments."""

    def __init__(self, rc):
        self.rc, self.log = rc, []

    def __getattr__(self, name):
        if not name.startswith("drv_"):
            raise AttributeError(name)

        def call(*args):
            self.log.append((name, tuple(getattr(a, "value", a) for a in args)))
            return self.rc
        return call


def _table(**overrides):
    table = {key: f"drv_{key}" for key, _call in _CALLS.values()}
    table.update(overrides)
    return {k: v for k, v in table.items() if v is not None}


@pytest.fixture
def backend(monkeypatch):
    """Install a stand-in backend: `install(rc, **table overrides)` -> its driver."""
    def install(rc=0, **overrides):
        drv = _Driver(rc)
        table = _table(**overrides)
        monkeypatch.setattr(_rt, "gpu_runtime", lambda: drv)
        monkeypatch.setattr(_rt, "backend_table", lambda: table)
        monkeypatch.setattr(_rt, "gpu_backend", lambda: "standin")
        return drv
    return install


@pytest.mark.parametrize("primitive", sorted(_CALLS))
def test_a_driver_status_other_than_zero_raises_by_name(backend, primitive, monkeypatch):
    key, call = _CALLS[primitive]
    drv = backend(rc=719)
    cleared = []
    monkeypatch.setattr(DA, "clear_last_error", staticmethod(lambda: cleared.append(True)))
    with pytest.raises(DeviceStatusError) as err:
        call()
    assert (err.value.primitive, err.value.call, err.value.status, err.value.backend) == (
        primitive, f"drv_{key}", 719, "standin")
    assert primitive in str(err.value) and "standin" in str(err.value)
    assert [name for name, _a in drv.log] == [f"drv_{key}"]
    assert cleared == [True], "a refused status clears the sticky last error before raising"


@pytest.mark.parametrize("primitive", sorted(_CALLS))
def test_a_driver_entry_that_answers_no_status_is_refused_by_name(backend, primitive):
    key, call = _CALLS[primitive]
    backend(rc=None)
    with pytest.raises(TypeError, match=f"{primitive}: drv_{key} answered None, not a status"):
        call()


@pytest.mark.parametrize("primitive", sorted(_CALLS))
def test_a_status_of_zero_is_the_call_done(backend, primitive):
    key, call = _CALLS[primitive]
    drv = backend(rc=0)
    assert call() is None
    assert [name for name, _a in drv.log] == [f"drv_{key}"]


@pytest.mark.parametrize("primitive", sorted(_CALLS))
def test_a_table_without_the_entry_is_refused_by_name(backend, primitive, monkeypatch):
    key, call = _CALLS[primitive]
    drv = backend(rc=0, **{key: None})
    monkeypatch.setattr(DA, "memcpy", staticmethod(lambda *a, **k: drv.log.append(("memcpy", a))))
    monkeypatch.setattr(DA, "sync_device", staticmethod(lambda: drv.log.append(("sync_device", ()))))
    with pytest.raises(NotOnThisBackend) as err:
        call()
    assert key in str(err.value) and "standin" in str(err.value)
    assert drv.log == []


def test_the_driver_gets_the_arguments_in_its_own_order(backend):
    drv = backend(rc=0)
    DA.record_event(7, 3)
    DA.stream_wait_event(3, 7, flags=0)
    DA.memcpy_async(0x2000, 0x1000, 64, kind=2, stream=3)
    assert drv.log == [("drv_event_record", (7, 3)), ("drv_stream_wait_event", (3, 7, 0)),
                       ("drv_memcpy_async", (0x2000, 0x1000, 64, 2, 3))]


@pytest.mark.parametrize("call", [lambda: DA.event_synchronize(0), lambda: DA.record_event(0, 3),
                                  lambda: DA.stream_wait_event(3, 0)],
                         ids=["event_synchronize", "record_event", "stream_wait_event"])
def test_a_closed_event_is_refused_before_the_driver(backend, call):
    drv = backend(rc=0)
    with pytest.raises(ClosedEventRefused):
        call()
    assert drv.log == []


def test_a_backend_that_declares_its_async_copy_synchronous_copies_through_the_synchronous_copy(backend, monkeypatch):
    drv = backend(rc=0, memcpy_async=None, memcpy_async_by="memcpy")
    copies = []
    monkeypatch.setattr(DA, "memcpy", staticmethod(lambda dst, src, n, kind: copies.append((dst, src, n, kind))))
    DA.memcpy_async(0x2000, 0x1000, 64, kind=1, stream=3)
    assert copies == [(0x2000, 0x1000, 64, 1)] and drv.log == []


def test_an_empty_copy_and_the_default_handles_touch_no_driver(backend):
    drv = backend(rc=719)
    DA.memcpy_async(0x2000, 0x1000, 0)
    DA.destroy_event(0)
    DA.destroy_stream(0)
    assert drv.log == []


def test_every_backend_table_declares_each_stream_and_event_primitive():
    from nbxtensor.backend.level_zero import XPU_BACKEND
    from nbxtensor.backend.metal_device import METAL_BACKEND
    tables = dict(_rt._GPU_BACKENDS, metal=METAL_BACKEND, xpu=XPU_BACKEND)
    for name, table in tables.items():
        for key, _call in _CALLS.values():
            if key == "memcpy_async" and table.get(key) is None:
                assert table.get("memcpy_async_by") == "memcpy", name
                continue
            assert table.get(key), (name, key)
