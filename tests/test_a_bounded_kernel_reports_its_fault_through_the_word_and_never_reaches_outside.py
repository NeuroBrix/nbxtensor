"""An index out of range on embedding, index_select and index_put is refused by name, and until the refusal lands the
kernel touches nothing outside its tensors.

These kernels compile WITHOUT `debug=True` and without `tl.device_assert`: Triton's debug mode would also arm its
integer-overflow sanitizer over the index arithmetic (2026-12-03). A lane out of range STORES its contract's code into
the library's one-word fault buffer (`backend/faults.fault_channel`, armed on every backend) and is masked off; the
word is read at the next sync or device-to-host read. The compile-time half of that contract (no debug mode, no
assert, `FAULT_CODE` in every bounded kernel) and the refusal itself on a device (`size`, `-1`, `-size-1` per op) are
`test_a_scatter_gather_or_index_add_index_out_of_range_is_refused_by_name.py`. This file holds the rest:

- the kernel carries the word and stores into it, behind its compile-time gate;
- the guarded access is legal before the refusal lands (the refusal is asynchronous: `index_put` wrote 8 floats past
  a 24-float tensor and `embedding` read past the end of the weight while nothing yet said so);
- the channel is armed on every backend, and only the brick allocates the word;
- an in-range call gives the oracle's values (the control the refusal test has no room for).

Moved from the engine's suite (its `tests/unit/kernels/test_gather_scatter_oob.py`), written against 0.1.17: a test
of the library's internals belongs to the library.
"""
from __future__ import annotations

import importlib
import inspect
import os
import subprocess
import sys
import textwrap

import pytest

import nbxtensor.backend.capabilities as _nbx_capabilities
import nbxtensor.backend.faults as _nbx_faults
import nbxtensor.backend.runtime as _nbx_runtime
from nbxtensor._impl.ops.embedding import embedding_kernel
from nbxtensor._impl.ops.index_put_op import index_put_kernel
from nbxtensor._impl.ops.index_select import index_select_kernel, index_select_mid_kernel

_KERNELS = {
    "index_select": (index_select_kernel, "N"),
    "index_select_mid": (index_select_mid_kernel, "N"),
    "index_put": (index_put_kernel, "R"),
    "embedding": (embedding_kernel, "V"),
}


# ---------------------------------------------------------------------------
# Structure: true on every machine, device or not
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("name", sorted(_KERNELS))
def test_the_kernel_carries_its_bound_and_the_fault_word_and_stores_into_it(name):
    fn, bound = _KERNELS[name]
    assert bound in fn.arg_names, f"{name}: bound parameter {bound!r} missing from the signature"
    assert "FAULT_CODE" in fn.arg_names, f"{name}: no FAULT_CODE constexpr"
    assert "fault_ptr" in fn.arg_names, f"{name}: no fault word argument"
    src = inspect.getsource(fn.fn)
    assert "if FAULT_CODE != 0:" in src, f"{name}: the fault store is not behind its compile-time gate"
    assert "tl.store(fault_ptr" in src, f"{name}: nothing reports the fault"


def test_the_guarded_access_is_legal_even_before_the_refusal_lands():
    """The refusal is asynchronous. Between the bad index and the raise, the kernel must not touch memory outside the
    tensor, which is what `index_put` did (8 floats past a 24-float tensor) and what `embedding` did (past the end of
    the weight)."""
    put = inspect.getsource(index_put_kernel.fn)
    assert "dst = tl.where(row_valid, row, 0) * T + t" in put, "index_put: the destination address is not made legal"
    assert "mask=mask & row_valid" in put, "index_put: the store is not masked by validity"
    emb = inspect.getsource(embedding_kernel.fn)
    assert "tl.where(in_range, row_idx, 0)" in emb, "embedding: the weight row address is not made legal"
    assert "mask & in_range" in emb, "embedding: the load is not masked by validity"


def test_a_registered_fault_keeps_its_code():
    first = _nbx_faults.register_device_fault("test: a message of its own")
    assert first != 0, "0 is the clean word: no contract may be registered under it"
    assert _nbx_faults.register_device_fault("test: a message of its own") == first
    assert _nbx_faults.register_device_fault("test: a different message") != first


def test_an_unknown_backend_is_refused_not_guessed(monkeypatch):
    # The refusal under test is "no row for THIS backend", so the live backend is made one no table can have.
    monkeypatch.setattr(_nbx_runtime, "gpu_backend", lambda: "no-such-backend")
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        _nbx_capabilities._backend_capability({"cuda": True}, "_T", "whether it does the thing")


# ---------------------------------------------------------------------------
# The host side of the channel
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("backend", ["cuda", "hip", "metal", "xpu"])
def test_the_channel_is_armed_on_every_backend_and_hands_the_devices_word(monkeypatch, backend):
    """A bounded kernel always gets a non-zero code and its device's word, whatever the backend says about
    `tl.device_assert`: no bounded kernel asserts, so no backend may run one with the channel off."""
    monkeypatch.setattr(_nbx_runtime, "gpu_backend", lambda: backend)
    asked = []
    word = object()
    monkeypatch.setattr(_nbx_faults, "device_fault_buffer", lambda device_idx: asked.append(device_idx) or word)

    class _Spare:
        _device_idx = 3

    ptr, code = _nbx_faults.fault_channel("some: contract", _Spare())
    assert code == _nbx_faults.register_device_fault("some: contract") != 0, f"{backend}: the channel is disarmed"
    assert ptr is word and asked == [3], f"{backend}: the word is not the one of the device the call runs on"


def test_no_wrapper_reaches_past_the_brick():
    """The wrappers ask the brick for the channel; none allocates the word for itself."""
    from nbxtensor._impl.ops import wrappers as W
    # the wrappers are the core and its families (M2 split): every one of them is read
    src = inspect.getsource(W) + "".join(inspect.getsource(importlib.import_module(f"nbxtensor._impl.ops.{m}"))
                                         for m in W._FAMILY_MODULES)
    assert src.count("fault_channel(") >= 4
    calls = [line for line in src.splitlines() if "device_fault_buffer(" in line and not line.lstrip().startswith("from ")]
    assert not calls, "a wrapper allocates the fault word directly instead of asking the brick:\n" + "\n".join(calls)


# ---------------------------------------------------------------------------
# Behaviour: the real wrappers, on a device, in range
# ---------------------------------------------------------------------------

def _accelerator():
    from nbxtensor.memory.allocator import DeviceAllocator
    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator on this machine")


_CHILD = textwrap.dedent('''
    import sys
    import numpy as np
    from nbxtensor.tensor import Tensor
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor._impl.ops.index_wrappers import embedding, index_put_wrapper, index_select_wrapper
    kind = sys.argv[1]
    rows = np.arange(24, dtype=np.float32).reshape(6, 4)
    if kind == "index_select":
        idx = np.array([1, 3, 5], dtype=np.int64)
        out = index_select_wrapper(Tensor.from_numpy(rows), 0, Tensor.from_numpy(idx))
        exp = rows[idx]
    elif kind == "index_put":
        idx = np.array([0, 2], dtype=np.int64)
        vals = np.full((2, 4), -1.0, dtype=np.float32)
        out = index_put_wrapper(Tensor.from_numpy(rows), [Tensor.from_numpy(idx)], Tensor.from_numpy(vals))
        exp = rows.copy()
        exp[idx] = vals
    else:
        ids = np.array([[4, 1]], dtype=np.int64)
        out = embedding(Tensor.from_numpy(rows), Tensor.from_numpy(ids))
        exp = rows[ids]
    DeviceAllocator.sync_device()
    got = out.numpy()
    assert np.array_equal(got, exp), (got, exp)
    print("IN RANGE OK", kind)
''')


@pytest.mark.parametrize("kind", ["embedding", "index_put", "index_select"])
def test_an_index_in_range_gives_the_oracles_values_and_no_fault(kind):
    _accelerator()
    r = subprocess.run([sys.executable, "-c", _CHILD, kind], capture_output=True, text=True, timeout=600,
                       env=dict(os.environ))
    assert r.returncode == 0, (r.stdout + r.stderr)[-2000:]
    assert f"IN RANGE OK {kind}" in r.stdout
