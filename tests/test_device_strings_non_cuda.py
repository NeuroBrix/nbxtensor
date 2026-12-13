"""Card-less unit tests ensuring memory and op allocations follow the active GPU backend."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import re

import nbxtensor.backend.runtime as _rt
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory import paged_kv as _paged_kv
from nbxtensor.memory.prefetch import _target as _prefetch_target
from nbxtensor._impl.ops import paged_kv_quant as _paged_kv_quant


def _fake_tensor(shape, dtype=DType.float16, device_idx=0):
    """Build a minimal tensor stub for card-less device-string verification."""
    return SimpleNamespace(
        shape=shape,
        _shape=shape,
        _dtype=dtype,
        nbx_dtype=dtype,
        _device="cuda",
        _device_idx=device_idx,
        stride=lambda _dim: 1,
        reshape=lambda *s: _fake_tensor(s, dtype=dtype, device_idx=device_idx),
        narrow=lambda *_a: SimpleNamespace(copy_=lambda _x: None),
    )


def test_paged_kv_new_pools_uses_active_backend(monkeypatch):
    """PagedKVPool._new_pools must allocate on the active backend (e.g. metal:0), never hardcoded cuda:0."""
    seen_devices = []
    monkeypatch.setattr(_rt, "gpu_backend", lambda: "metal")
    monkeypatch.setattr(_paged_kv, "_gpu_backend", lambda: "metal")
    monkeypatch.setattr(
        _paged_kv._nt,
        "zeros",
        lambda shape, dtype=None, device=None: (seen_devices.append(device) or _fake_tensor(shape, dtype=dtype)),
    )

    for kv_quant in ("none", "int8", "int4_asymmetric"):
        seen_devices.clear()
        pool = SimpleNamespace(
            dtype=DType.float16,
            num_kv_heads=2,
            page_tokens=16,
            k_head_dim=64,
            v_head_dim=64,
            kv_quant=kv_quant,
        )
        _paged_kv.PagedKVCache._new_pools(pool, num_pages=2, device=0)
        assert seen_devices and all(d == "metal:0" for d in seen_devices), f"{kv_quant}: {seen_devices}"


def test_paged_kv_quant_uses_active_backend(monkeypatch):
    """paged_decode_attn_split_quant and paged_kv_gather_quant must allocate on the active backend."""
    seen_devices = []
    monkeypatch.setattr(_rt, "gpu_backend", lambda: "metal")
    monkeypatch.setattr(_paged_kv_quant, "_gpu_backend", lambda: "metal")
    monkeypatch.setattr(
        _paged_kv_quant._nt,
        "empty",
        lambda shape, dtype=None, device=None: (seen_devices.append(device) or _fake_tensor(shape, dtype=dtype)),
    )
    monkeypatch.setattr(_paged_kv_quant, "set_device", lambda *_a, **_kw: None)
    class _KernelStub:
        def __getitem__(self, _grid):
            def _noop(*_ka, **_kkw):
                return None
            return _noop
    monkeypatch.setattr(_paged_kv_quant, "paged_decode_attn_split_quant_kernel", _KernelStub())
    monkeypatch.setattr(_paged_kv_quant, "paged_kv_gather_quant_kernel", _KernelStub())
    monkeypatch.setattr(_paged_kv_quant, "paged_decode_attn_split_quant_int8_kernel", _KernelStub())
    monkeypatch.setattr(_paged_kv_quant, "paged_kv_gather_quant_int8_kernel", _KernelStub())
    from nbxtensor._impl.ops import attention_wrappers as _aw
    monkeypatch.setattr(_aw, "decode_reduce", lambda *_a, **_kw: None)

    q = _fake_tensor((1, 4, 1, 64), dtype=DType.float16, device_idx=0)
    k_pool = _fake_tensor((2, 2, 64, 64), dtype=DType.int8, device_idx=0)
    v_pool = _fake_tensor((2, 2, 64, 64), dtype=DType.int8, device_idx=0)
    k_scale = _fake_tensor((2, 2, 64), dtype=DType.float32, device_idx=0)
    v_scale = _fake_tensor((2, 2, 64), dtype=DType.float32, device_idx=0)
    block_table = _fake_tensor((1, 2), dtype=DType.int32, device_idx=0)
    seq_lens = _fake_tensor((1,), dtype=DType.int32, device_idx=0)

    _paged_kv_quant.paged_decode_attention_quant(
        q, k_pool, k_scale, None, v_pool, v_scale, None, block_table, seq_lens,
        softmax_scale=0.125, max_seq_len=16, kv_quant="int8", k_head_dim=64, v_head_dim=64,
    )
    assert seen_devices and all(d == "metal:0" for d in seen_devices), seen_devices

    seen_devices.clear()
    _paged_kv_quant.paged_kv_gather_quant(
        k_pool, k_scale, None, block_table, positions=8, heads=4,
        out_dtype=DType.float16, kv_quant="int8", head_dim=64,
    )
    assert seen_devices == ["metal:0"], seen_devices


def test_prefetch_target_uses_active_backend(monkeypatch):
    """LayerPrefetcher._target(ordinal) must derive the active backend prefix dynamically."""
    monkeypatch.setattr(_rt, "gpu_backend", lambda: "hip")
    from nbxtensor.memory import prefetch as _prefetch
    monkeypatch.setattr(_prefetch, "_gpu_backend", lambda: "hip")
    assert _prefetch_target(1) == ("hip:1", 1)
    assert _prefetch_target("cpu") == ("cpu", 0)


def test_no_hardcoded_cuda_alloc_strings_in_memory_or_ops():
    """Static gate: zero hardcoded f\"cuda:...\" or \"cuda:0\" allocation strings in memory/ or _impl/ops/."""
    root = Path(__file__).resolve().parents[1] / "src" / "nbxtensor"
    pattern = re.compile(r"f[\"']cuda:|[\"']cuda:0[\"']")
    hits = []
    for sub in ("memory", "_impl/ops"):
        for py in (root / sub).rglob("*.py"):
            for lineno, line in enumerate(py.read_text().splitlines(), 1):
                if pattern.search(line):
                    hits.append(f"{py.relative_to(root)}:{lineno}: {line.strip()}")
    assert not hits, "Hardcoded cuda: device strings found:\n" + "\n".join(hits)


def test_record_op_plan_rejects_extra_temporary_pointers(monkeypatch):
    """record_op_plan must not freeze temporary scratch/LSE pointers in Metal or CUDA/HIP op plans."""
    from types import SimpleNamespace
    import nbxtensor.backend.launcher as _launcher

    class _FakeTensor(_launcher._NATIVE.NativeTensorBase):
        def __init__(self, ptr):
            self._data_ptr = ptr
            self._offset = 0
            self._elem_size = 4
            self._owns_data = True
            self._base = None
            self._shape = (1, 4)
            self._strides = (4, 1)
            self._numel = 4
            self._nbytes = 16
            self._dtype = 0
            self._device = "metal:0"

    t_in = _FakeTensor(0x1000)
    t_out = _FakeTensor(0x2000)
    t_tmp = _FakeTensor(0x3000)

    metal_calls = []
    op_calls = []
    monkeypatch.setattr(_launcher._NATIVE, "register_metal_op_plan", lambda *a: metal_calls.append(a))
    monkeypatch.setattr(_launcher._NATIVE, "register_op_plan", lambda *a: op_calls.append(a))

    # Metal branch: extra non-null temporary pointer (e.g. LSE) must NOT register
    def _metal_with_tmp():
        _launcher._OP_PLAN_RECORDER.append(("metal", object(), 1, 0, [0x1000, 0x2000, 0x3000], b"", (1, 1, 1), (32, 1, 1)))
        return t_out

    _launcher.record_op_plan(1, 0, 0, (), [t_in], _metal_with_tmp)
    assert metal_calls == []

    # Metal branch: only in + out pointers -> MUST register
    def _metal_clean():
        _launcher._OP_PLAN_RECORDER.append(("metal", object(), 1, 0, [0x1000, 0x2000], b"", (1, 1, 1), (32, 1, 1)))
        return t_out

    _launcher._OP_NO_PLAN.clear()
    _launcher._OP_NO_PLAN_TRIES.clear()
    _launcher.record_op_plan(1, 0, 0, (), [t_in], _metal_clean)
    assert len(metal_calls) == 1

    # CUDA/HIP branch: extra non-null temporary pointer must NOT register
    def _cuda_with_tmp():
        spec = (1, 42, 32, 1, 1, 0, [0, 0, 0], [0, 1, 2], [None, None, None])
        _launcher._OP_PLAN_RECORDER.append((SimpleNamespace(), (1, 1, 1), [t_in, t_out, t_tmp], (), spec))
        return t_out

    _launcher._OP_NO_PLAN.clear()
    _launcher._OP_NO_PLAN_TRIES.clear()
    _launcher.record_op_plan(1, 0, 0, (), [t_in], _cuda_with_tmp)
    assert op_calls == []

    # CUDA/HIP branch: only in + out pointers -> MUST register
    def _cuda_clean():
        spec = (1, 42, 32, 1, 1, 0, [0, 0], [0, 1], [None, None])
        _launcher._OP_PLAN_RECORDER.append((SimpleNamespace(), (1, 1, 1), [t_in, t_out], (), spec))
        return t_out

    _launcher._OP_NO_PLAN.clear()
    _launcher._OP_NO_PLAN_TRIES.clear()
    _launcher.record_op_plan(1, 0, 0, (), [t_in], _cuda_clean)
    assert len(op_calls) == 1

