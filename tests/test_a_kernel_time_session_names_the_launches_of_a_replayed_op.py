"""Inside `nbxtensor.profile.kernel_times` every launch of an op stands in the table under its kernel's name, also when
the op was run before: the native core replays such an op without Python, so without a name (on Metal its row read
"compute", on CUDA it was missing).

What this test does if the code were wrong:
- the rule cells fail when the native replay stays allowed while a launch trace, a step recorder or a session of either
  driver reads the launches;
- the table cells fail when an op already run three times launches fewer kernels in a session than a first call names,
  or leaves a row without a kernel's name;
- the pipeline cell fails when a Metal kernel's row carries the compiler's `triton_` prefix;
- the wait cell fails when a session out of sample buffers waits on a command buffer behind the runtime's back (behind
  the hold of a timed launch that wait never ends, and the GPU then refuses every later buffer), or hides its error;
- the sweep cells fail when a launch the tuner times is sampled by the session that is open.
"""
from __future__ import annotations

import numpy as np
import pytest

import nbxtensor
import nbxtensor.nn.functional as NF
from nbxtensor import Tensor
from nbxtensor.backend import cuda_profile, launcher, metal_profile
from nbxtensor.profile import kernel_times


@pytest.mark.cardless
@pytest.mark.parametrize("module, reader", [
    pytest.param(launcher, "_BUILD", id="launch-trace"),
    pytest.param(launcher, "_RECORDER", id="step-recorder"),
    pytest.param(cuda_profile, "SESSION", id="cuda-session"),
    pytest.param(metal_profile, "SESSION", id="metal-session"),
])
def test_the_native_replay_stops_while_something_reads_each_launch(module, reader, monkeypatch):
    for m, name in ((launcher, "_BUILD"), (launcher, "_RECORDER"), (cuda_profile, "SESSION"),
                    (metal_profile, "SESSION")):
        monkeypatch.setattr(m, name, None)
    assert launcher.native_replay_allowed()
    monkeypatch.setattr(module, reader, object())
    assert not launcher.native_replay_allowed()


def _tensor(*shape) -> Tensor:
    data = np.random.default_rng(7).standard_normal(shape, dtype=np.float32) * 0.5
    return Tensor.from_numpy(data).to_device(0)


def _softmax():
    x = _tensor(32, 64)
    return lambda: NF.softmax(x, dim=-1)


def _rms_norm():
    x, w = _tensor(32, 64), _tensor(64)
    return lambda: NF.rms_norm(x, (64,), w)


def _attention():
    q = _tensor(1, 4, 32, 64)
    return lambda: NF.scaled_dot_product_attention(q, q, q)


def _matmul():
    a, b = _tensor(128, 64), _tensor(64, 128)
    return lambda: nbxtensor.matmul(a, b)


def _cat():
    a, b = _tensor(32, 64), _tensor(32, 64)
    return lambda: nbxtensor.cat([a, b], dim=1)


def _contiguous():
    x = _tensor(32, 64).transpose(0, 1)
    return lambda: x.contiguous()


@pytest.mark.usefixtures("needs_device")
@pytest.mark.parametrize("make", [_softmax, _rms_norm, _attention, _matmul, _cat, _contiguous],
                         ids=lambda f: f.__name__.strip("_"))
def test_an_op_run_before_the_session_has_its_kernels_in_the_table(make):
    op = make()
    for _ in range(3):                                    # planned, then replayed by the native core
        outside = op()
    outside = outside.numpy()
    with kernel_times() as table:
        inside = op()
    launches = {name: int(row[0]) for name, row in table.rows.items()}
    assert launches and not {"compute", "blit"} & set(launches), launches
    assert inside.numpy().tobytes() == outside.tobytes()


@pytest.mark.cardless
def test_a_metal_pipeline_gives_its_kernels_name_without_the_librarys_prefix():
    from nbxtensor.backend.metal_dispatch import Pipeline
    fields = dict.fromkeys(Pipeline._fields)
    assert Pipeline(**{**fields, "name": "triton_softmax_kernel"}).kernel == "softmax_kernel"
    assert Pipeline(**{**fields, "name": "softmax_kernel"}).kernel == "softmax_kernel"


class _Buffer:
    def waitUntilCompleted(self):
        raise AssertionError("a session waits through the runtime, never on the buffer itself")


def _session(waited, fails=()):
    """A session whose device granted one sample buffer, over a runtime that says what it waited for."""
    session = metal_profile.Session.__new__(metal_profile.Session)
    session.free, session.inflight = [object()], {}

    def wait(buffer):
        waited.append(buffer)
        if buffer in fails:
            raise RuntimeError("Metal command buffer failed: lost")
    session.wait = wait
    return session


@pytest.mark.cardless
def test_a_session_out_of_samples_waits_through_the_runtime_and_raises_a_failed_buffer():
    first, second, waited = _Buffer(), _Buffer(), []
    session = _session(waited)
    session._samples_for(first)
    session._samples_for(second)
    assert waited == [first] and list(session.inflight) == [id(second)]
    broken = _session([], fails=(first,))
    broken._samples_for(first)
    with pytest.raises(RuntimeError, match="command buffer failed"):
        broken._samples_for(second)


@pytest.mark.cardless
def test_a_sweeps_timed_launches_are_outside_the_session(monkeypatch):
    import contextlib
    from types import SimpleNamespace
    from nbxtensor.memory.allocator import DeviceAllocator as DA
    session, seen = object(), []
    monkeypatch.setattr(metal_profile, "SESSION", session)
    monkeypatch.setattr(DA, "create_event", staticmethod(lambda timing=False: object()))
    for name in ("record_event", "event_synchronize", "destroy_event"):
        monkeypatch.setattr(DA, name, staticmethod(lambda *a: None))
    monkeypatch.setattr(DA, "event_elapsed_ms", staticmethod(lambda a, b: 6.0))
    monkeypatch.setattr(DA, "hold_stream", staticmethod(
        lambda stream, bound: contextlib.nullcontext(SimpleNamespace(expired=False))))
    assert launcher._time_ms(lambda: seen.append(metal_profile.SESSION), 3) == 2.0
    assert seen == [None] * 3 and metal_profile.SESSION is session

    def fails():
        raise ValueError("a candidate's error")
    with pytest.raises(ValueError):
        launcher._time_ms(fails, 1)
    assert metal_profile.SESSION is session


@pytest.mark.usefixtures("needs_device")
def test_an_op_tuned_inside_a_session_is_right_and_leaves_the_device_usable(monkeypatch):
    """A first launch may sweep its candidates while the session holds the device's sample buffers."""
    monkeypatch.setattr(launcher, "_time_ms", _outside_the_session(launcher._time_ms))
    a, b = _tensor(131, 67), _tensor(67, 129)
    want = a.numpy().astype(np.float64) @ b.numpy().astype(np.float64)
    with kernel_times():
        got = nbxtensor.matmul(a, b).numpy()
    np.testing.assert_allclose(got, want, atol=1e-4)
    np.testing.assert_allclose(nbxtensor.matmul(a, b).numpy(), want, atol=1e-4)


def _outside_the_session(time_ms):
    def timed(fn, *args, **kw):
        def launch():
            assert metal_profile.SESSION is None
            return fn()
        return time_ms(launch, *args, **kw)
    return timed
