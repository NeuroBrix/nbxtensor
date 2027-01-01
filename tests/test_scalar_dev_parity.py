"""Unit test - device-scalar binary path parity (device-scalar increment).

`_prepare_binary` routes a 0-d device Tensor scalar operand to the
`*_scalar_dev` kernels ("dev" marker) instead of a host `.item()`
extraction; the dev kernels reproduce the host binding arithmetic
in-register (load -> f64 [-> *alpha] -> f32). This removed 1,196 host
syncs per Ming t2i request and made the denoiser bucket replay-eligible
(2026-08-15).

Contract validated here:
  - ACTIVATION PROOF first: `_prepare_binary` must return the "dev"
    marker for a true 0-d CUDA scalar. A byte-equal result without this
    proof is vacuous - both historical false-greens (numpy
    ascontiguousarray flattening 0-d to (1,); Tensor.device
    returning self) made the equivalence tests pass while the dev path
    never ran (feedback_byte_gate_needs_activation_proof).
  - BYTE parity: add/mul/div/sub/add(alpha=2) with the scalar passed as
    a host Python value vs as a 0-d device tensor must produce
    byte-identical outputs (same dtype, same shape, same bytes) across
    x in {fp32, fp16} and scalar dtypes {fp32, int64, fp16, fp64}.
  - A float64 device scalar where the backend's kernels have no float64
    (Metal) is refused by name: those kernels would read it as garbage
    (they left the output unwritten on Metal, 2026-12-13).
  - Cold-path guard: consumers that host-extract on "dev"
    (maximum/minimum/remainder/bitwise_and) stay byte-identical too.

Runnable two ways:
  - pytest:  PYTHONPATH=src python3 -m pytest tests/test_scalar_dev_parity.py -v
  - script:  PYTHONPATH=src python3 tests/test_scalar_dev_parity.py
"""
from __future__ import annotations

try:
    import pytest
except ModuleNotFoundError:  # script-mode under a pytest-less GPU venv
    pytest = None

import numpy as np


def _device_count() -> int:
    """The GPU devices this process sees, for script mode (pytest reads the same through `needs_device`)."""
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor.errors import NoGpuRuntime
    try:
        return DeviceAllocator.device_count()
    except NoGpuRuntime:
        return 0


if pytest is not None:
    pytestmark = pytest.mark.usefixtures("needs_device")


def _dev0d(value, np_dtype):
    """True 0-d device Tensor. numpy ascontiguousarray promotes 0-d to
    (1,), so build a shape-() view over a 1-element upload."""
    from nbxtensor import Tensor
    holder = Tensor.from_numpy(np.array([value], dtype=np_dtype))
    return Tensor.from_raw(holder._data_ptr, (), holder._dtype, holder._device,
                           base=holder, device_idx=holder._device_idx)


def _kernels_carry_fp64() -> bool:
    """The backend's own float64 fact, declared to the capabilities the binary path asks (restored by the caller)."""
    from nbxtensor.backend.capabilities import set_backend_has_fp64
    from nbxtensor.backend.device_facts import kernels_carry_fp64
    has = kernels_carry_fp64()
    set_backend_has_fp64(has)
    return has


def _download(t) -> np.ndarray:
    from nbxtensor.memory.allocator import DeviceAllocator
    buf = np.empty(t._nbytes, dtype=np.uint8)
    DeviceAllocator.memcpy(buf.ctypes.data, t.data_ptr(), t._nbytes, 2)
    return buf


def test_activation_dev_marker():
    """The routing predicate itself: 0-d CUDA scalar -> "dev" marker."""
    from nbxtensor import Tensor
    from nbxtensor._impl.ops import wrappers as w
    x = Tensor.from_numpy(np.ones(8, dtype=np.float32))
    s = _dev0d(1.0, np.float32)
    assert s.ndim == 0
    marker = w._prepare_binary(x, s)[5]
    assert marker == "dev", f"dev branch not taken (marker={marker!r})"
    # host scalar still routes to the plain scalar path
    assert w._prepare_binary(x, 1.0)[5] is True


def test_byte_parity_hot_ops():
    """add/mul/div/sub/add(alpha=2): host-scalar vs dev-scalar outputs
    byte-identical across dtype combinations; a float64 device scalar is
    refused by name where the kernels have no float64."""
    from nbxtensor import Tensor
    from nbxtensor.backend import capabilities as caps
    saved = caps._BACKEND_HAS_FP64
    try:
        _hot_ops(Tensor, _kernels_carry_fp64())
    finally:
        caps._BACKEND_HAS_FP64 = saved


def _hot_ops(Tensor, fp64):
    from nbxtensor._impl.ops import elementwise_wrappers as _nbx_elementwise_wrappers  # the family the moved names live in (M2 split)
    rng = np.random.default_rng(7)
    cases = [("add", lambda a, b: _nbx_elementwise_wrappers.add(a, b)),
             ("mul", _nbx_elementwise_wrappers.mul),
             ("div", _nbx_elementwise_wrappers.div),
             ("sub", lambda a, b: _nbx_elementwise_wrappers.sub(a, b)),
             ("add_a2", lambda a, b: _nbx_elementwise_wrappers.add(a, b, alpha=2.0))]
    for x_dt in (np.float32, np.float16):
        x_np = (rng.standard_normal(4096) * 3).astype(x_dt)
        x = Tensor.from_numpy(x_np)
        for s_dt, s_val in ((np.float32, 0.4571), (np.int64, 7),
                            (np.float16, 999.25), (np.float64, 1.0 / 3.0)):
            s_dev = _dev0d(s_val, s_dt)
            s_host = np.array(s_val, dtype=s_dt).item()
            for name, fn in cases:
                label = f"{name} x={x_dt.__name__} s={s_dt.__name__}"
                if s_dt is np.float64 and not fp64:
                    try:
                        fn(x, s_dev)
                    except RuntimeError as refusal:
                        assert "float64 0-d device scalar" in str(refusal), f"{label}: {refusal}"
                    else:
                        raise AssertionError(f"{label}: a float64 device scalar ran where the kernels have no float64")
                    continue
                rh, rd = fn(x, s_host), fn(x, s_dev)
                assert (rh.nbx_dtype, rh.shape) == (rd.nbx_dtype, rd.shape), \
                    (f"{label}: host={rh.nbx_dtype}{rh.shape} "
                     f"dev={rd.nbx_dtype}{rd.shape}")
                assert np.array_equal(_download(rh), _download(rd)), \
                    f"{label}: bytes differ"


def test_byte_parity_cold_ops():
    """maximum/minimum/remainder host-extract on "dev" - exact old
    behavior preserved."""
    from nbxtensor import Tensor
    from nbxtensor._impl.ops import elementwise_wrappers as _nbx_elementwise_wrappers  # the family the moved names live in (M2 split)
    x = Tensor.from_numpy(np.arange(-8, 8, dtype=np.float32))
    s = _dev0d(2.5, np.float32)
    for name, fn in (("maximum", _nbx_elementwise_wrappers.maximum_wrapper),
                     ("minimum", _nbx_elementwise_wrappers.minimum_wrapper),
                     ("remainder", _nbx_elementwise_wrappers.remainder_wrapper)):
        rh, rd = fn(x, 2.5), fn(x, s)
        assert rh.nbx_dtype == rd.nbx_dtype, name
        assert np.array_equal(_download(rh), _download(rd)), name
    xb = Tensor.from_numpy(np.array([0, 1, 1, 0], dtype=np.bool_))
    sb = _dev0d(True, np.bool_)
    rh = _nbx_elementwise_wrappers.bitwise_and_wrapper(xb, True)
    rd = _nbx_elementwise_wrappers.bitwise_and_wrapper(xb, sb)
    assert np.array_equal(_download(rh), _download(rd)), "bitwise_and"


if __name__ == "__main__":
    if _device_count() < 1:
        raise SystemExit("needs a GPU device: none visible on this host")
    test_activation_dev_marker()
    test_byte_parity_hot_ops()
    test_byte_parity_cold_ops()
    print("ALL PASS (activation + 40-case byte parity + cold ops)")
