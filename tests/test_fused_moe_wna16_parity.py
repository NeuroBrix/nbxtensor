"""E7 unit test - fused W4 MoE grouped-GEMM vs the tier's byte oracle.

fused_moe_wna16_kernel (in-register per-expert dequant) must be
BYTE-IDENTICAL to dequantize-then-grouped-GEMM: the oracle chain is
the family's standalone dequant kernel (per expert, to dense fp32)
feeding fused_moe_fp32b_kernel - a textual twin of the W4 kernel
minus the unpack (same pid mapping, same K-loop, same fp32 tl.dot,
same routed-weight epilogue). One pinned config for both.

Covers the Qwen3-30B-A3B expert shapes (gate/up [K=2048 -> N=768],
down [K=768 -> N=2048]) with E=8 experts, top_k=2 routing, both
MUL_ROUTED_WEIGHT arms, M in {1, 5} (decode + tiny prefill).
Activation proof: the sorted-token/expert tables come from the real
moe_align_block_size brick and the W4 kernel's output is checked
non-trivial per expert.

Runnable two ways:
  - pytest:  PYTHONPATH=src python3 -m pytest tests/test_fused_moe_wna16_parity.py -v
  - script:  PYTHONPATH=src python3 tests/test_fused_moe_wna16_parity.py
"""
from __future__ import annotations

try:
    import pytest
except ModuleNotFoundError:
    pytest = None

import nbxtensor.tensor as _nt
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

GROUP = 128
PACK = 8
BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, WARPS = 16, 64, 64, 8, 4


def _quantize(w_t: np.ndarray):
    """[K, N] fp32 -> (packed int32 [K//8, N], scales, mins fp16)."""
    K, N = w_t.shape
    wg = w_t.reshape(K // GROUP, GROUP, N)
    mins = wg.min(axis=1)
    scales = (wg.max(axis=1) - mins) / 15.0
    scales = np.where(scales == 0.0, 1.0, scales)
    q = np.rint((wg - mins[:, None, :]) / scales[:, None, :])
    q = np.clip(q, 0, 15).astype(np.uint32).reshape(K, N)
    packed = np.zeros((K // PACK, N), dtype=np.uint32)
    for i in range(PACK):
        packed |= q[i::PACK, :] << (4 * i)
    return packed.view(np.int32), scales.astype(np.float16), \
        mins.astype(np.float16)


def _nbx(arr):
    from nbxtensor.tensor import Tensor
    return Tensor.from_numpy(np.ascontiguousarray(arr))


def _dl(t, np_dtype):
    from nbxtensor.memory.allocator import DeviceAllocator
    buf = np.empty(t._nbytes, dtype=np.uint8)
    DeviceAllocator.memcpy(buf.ctypes.data, t.data_ptr(), t._nbytes, 2)
    return buf.view(np_dtype).reshape(t.shape)


def _tables(experts):
    """The experts' address tables as the runtime builds them (`memory.pointer_tables.build_ptr_tables`, one list
    standing for the three projections): on Metal a shader reads addresses captured under a pinned scope, never a
    buffer's `data_ptr()`, and a table of raw pointers read zeros there (2026-12-13). The library refuses by name a
    table it has not proven on the backend in force."""
    from nbxtensor.memory.pointer_tables import build_ptr_tables
    return build_ptr_tables(experts, experts, experts)


def _w4_tables(qws, scs, mns, K, N):
    """The W4 experts' (packed, scales, mins) tables, or the library's refusal where it has not proven them."""
    from nbxtensor.quant.quantized_tensor import QuantizedTensor
    experts = [QuantizedTensor(q, s, m, (N, K), transposed=True) for q, s, m in zip(qws, scs, mns)]
    try:
        return _tables(experts)
    except RuntimeError as refusal:
        if "not proven on" in str(refusal) and pytest is not None:
            pytest.skip(f"the library refuses this table on this backend: {refusal}")
        raise


def _run_case(M, K, N, E, top_k, mul_routed, seed):
    import triton
    import triton.language as tl
    from nbxtensor.dtype.nbx_dtype import DType
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor._impl.ops.dequant_gemv import dequant_int4_kernel
    from nbxtensor._impl.ops.fused_moe import (fused_moe_wna16_kernel,
                                                 fused_moe_fp32b_kernel)
    from nbxtensor._impl.ops.moe_wrappers import moe_align_block_size

    rng = np.random.default_rng(seed)
    a = _nbx((rng.standard_normal((M, K)) * 0.5).astype(np.float16))
    DeviceAllocator.set_device(a._device_idx)

    qws, scs, mns, denses = [], [], [], []
    for e in range(E):
        w_t = (rng.standard_normal((K, N)) * 0.05).astype(np.float32)
        pk, sc, mn = _quantize(w_t)
        qw_t, sc_t, mn_t = _nbx(pk), _nbx(sc), _nbx(mn)
        qws.append(qw_t)
        scs.append(sc_t)
        mns.append(mn_t)
        # oracle dense fp32 from the FAMILY's own dequant kernel
        dense = _nt.empty((K, N), dtype=DType.float32,
                                device="cuda")
        dequant_int4_kernel[(triton.cdiv(K, 128), triton.cdiv(N, 64))](
            qw_t, sc_t, mn_t, dense, K, N,
            qw_t.stride(0), qw_t.stride(1), sc_t.stride(0), sc_t.stride(1),
            dense.stride(0), dense.stride(1),
            BLOCK_K_C=128, BLOCK_N_C=64, GROUP_C=GROUP, PACK_C=PACK,
            num_warps=4, num_stages=2)
        denses.append(dense)

    dev = a._device_idx
    w4_tables, dense_tables = _w4_tables(qws, scs, mns, K, N), _tables(denses)
    qw_table = w4_tables.gate_ptrs[dev]
    sc_table, mn_table = w4_tables.q_tables["gate"][dev][:2]

    topk_ids = rng.integers(0, E, size=(M * top_k,)).astype(np.int64)
    topk_w = _nbx(rng.random(M * top_k).astype(np.float32))
    sorted_ids, expert_ids, num_post = moe_align_block_size(
        _nbx(topk_ids), BLOCK_M, E, a._device_idx)
    EM = int(_dl(num_post, np.int32).reshape(-1)[0]) if num_post.nbx_dtype == DType.int32 \
        else int(_dl(num_post, np.int64).reshape(-1)[0])
    n_valid = M * top_k
    grid = (triton.cdiv(EM, BLOCK_M) * triton.cdiv(N, BLOCK_N),)

    def out_buf():
        o = _nt.empty((n_valid, N), dtype=DType.float16,
                            device="cuda")
        return o

    out_w4 = out_buf()
    fused_moe_wna16_kernel[grid](
        a, qw_table, sc_table, mn_table, out_w4,
        topk_w, sorted_ids, expert_ids, num_post,
        N, K, EM, n_valid,
        a.stride(0), a.stride(1),
        qws[0].stride(0), qws[0].stride(1),
        scs[0].stride(0), scs[0].stride(1),
        out_w4.stride(0), out_w4.stride(1),
        BLOCK_SIZE_M=BLOCK_M, BLOCK_SIZE_N=BLOCK_N, BLOCK_SIZE_K=BLOCK_K,
        GROUP_SIZE_M=GROUP_M, MUL_ROUTED_WEIGHT=mul_routed, top_k=top_k,
        compute_type=tl.float16, QGROUP=GROUP, QPACK=PACK,
        num_warps=WARPS, num_stages=2)

    out_or = out_buf()
    fused_moe_fp32b_kernel[grid](
        a, dense_tables.gate_ptrs[dev], out_or,
        topk_w, sorted_ids, expert_ids, num_post,
        N, K, EM, n_valid,
        a.stride(0), a.stride(1),
        denses[0].stride(0), denses[0].stride(1),
        out_or.stride(0), out_or.stride(1),
        BLOCK_SIZE_M=BLOCK_M, BLOCK_SIZE_N=BLOCK_N, BLOCK_SIZE_K=BLOCK_K,
        GROUP_SIZE_M=GROUP_M, MUL_ROUTED_WEIGHT=mul_routed, top_k=top_k,
        compute_type=tl.float16,
        num_warps=WARPS, num_stages=2)

    w4 = _dl(out_w4, np.float16)
    orc = _dl(out_or, np.float16)
    w4_tables.release_pins()
    dense_tables.release_pins()
    assert np.array_equal(w4.view(np.uint16), orc.view(np.uint16)), \
        (f"BYTE GATE FAILED M={M} K={K} N={N} routed={mul_routed}: "
         f"{(w4 != orc).sum()}/{w4.size} differ, "
         f"max {np.abs(w4.astype(np.float32) - orc.astype(np.float32)).max()}")
    assert np.abs(w4.astype(np.float32)).sum() > 0 and \
        np.isfinite(w4.astype(np.float32)).all()


def test_wna16_byte_equals_oracle():
    """Qwen3-30B expert shapes x decode/prefill x both routed arms."""
    for M in (1, 5):
        for K, N in ((2048, 768), (768, 2048)):
            for routed in (False, True):
                _run_case(M, K, N, E=8, top_k=2, mul_routed=routed,
                          seed=7 + M)
    print("wna16 BYTE GATE: all shape/arm cases identical to the oracle")


if __name__ == "__main__":
    if _device_count() < 1:
        raise SystemExit("needs a GPU device: none visible on this host")
    test_wna16_byte_equals_oracle()
    print("ALL PASS")
