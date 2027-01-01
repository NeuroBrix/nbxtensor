"""Unit test - top-k iterative-selection merge (P-TOPK-STAGE2-MERGE).

Permanent differential microtest for `wrappers.topk_wrapper` and the stage-1 /
stage-2 kernels against pure NumPy / IEEE-754 exact references, never against a
recorded NeuroBrix baseline.

Covers both:
  1. CPU tests (always run without a GPU): structural guards (no bitonic sort
     or dead helpers, no merge-tile cap constants) and Triton-interpreter
     differential tests of `topk_stage1_kernel` + hierarchical
     `topk_stage2_kernel` against exact IEEE-754 NumPy ordering (fp32/fp16/bf16,
     largest True and False, ties, fewer than k finite values with -inf/+inf,
     short last chunk < k, NaN, multi-row, multi-level merge).
  2. GPU tests (run on CUDA/V100 and Metal): full `nbxtensor.topk` differential
     matrix against exact NumPy ordering across fp32/fp16/bf16, k in
     {1, 6, 20, 50, 100, 1024, 5000}, N in {64, 6562, 151748, 262144},
     multi-row, ties, <k finite values (-inf/+inf), and NaN.

Runnable two ways:
  - pytest:  PYTHONPATH=src python3 -m pytest tests/test_topk_stage2_merge.py -v
  - script:  PYTHONPATH=src python3 tests/test_topk_stage2_merge.py
"""
from __future__ import annotations

import ctypes
import inspect
import subprocess
import sys

import numpy as np

from _library_path import child_env

try:
    import pytest
except ModuleNotFoundError:  # script-mode under a pytest-less GPU venv
    class _NoPytest:  # pragma: no cover - shim
        class mark:
            @staticmethod
            def parametrize(*a, **k):
                return lambda fn: fn

        @staticmethod
        def skip(*a, **k):
            raise SystemExit(0)

        @staticmethod
        def importorskip(name: str):
            return __import__(name)

    pytest = _NoPytest()  # type: ignore[assignment]

import triton

from nbxtensor._impl.ops import elementwise_wrappers as _nbx_elementwise_wrappers
from nbxtensor._impl.ops import topk as _nbx_topk
import nbxtensor as _nbx
from nbxtensor.dtype.convert import bf16_bits_to_f32, f32_to_bf16_bits
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.tensor import Tensor

_NP = {
    DType.float32: (np.float32, 4),
    DType.float16: (np.float16, 2),
    DType.int64: (np.int64, 8),
    DType.int32: (np.int32, 4),
}

_VOCABS = [
    (4096, 5),        # 4 chunks x 5   = 20   -> BLOCK 32   padded
    (4096, 16),       # 4 chunks x 16  = 64   -> BLOCK 64   exact
    (16384, 5),       # 16 chunks x 5  = 80   -> BLOCK 128  padded
    (16384, 8),       # 16 chunks x 8  = 128  -> BLOCK 128  exact
    (16384, 32),      # 16 chunks x 32 = 512  -> BLOCK 512  exact
    (32000, 40),      # Llama-2 / TinyLlama
    (32768, 50),
    (128256, 20),     # Llama-3
    (151936, 1),      # Qwen3 - greedy width
    (151936, 5),
    (151936, 50),     # Qwen3 - canonical decode sampler width
    (152064, 64),     # Qwen2
    (151936, 100),    # large-k sampling
]

_MOE = [(64, 6), (64, 8), (128, 8), (160, 8), (256, 4),
        (512, 2), (512, 6), (768, 6)]


def _has_gpu() -> bool:
    try:
        DeviceAllocator.set_device(0)
        return True
    except Exception:
        return False


def _d2h(t):
    if t._dtype == DType.bfloat16:
        t = t.to(DType.float32)
    dt, sz = _NP[t._dtype]
    n = t.numel()
    buf = (ctypes.c_char * (n * sz))()
    DeviceAllocator.memcpy(ctypes.addressof(buf), t.data_ptr(), n * sz, kind=2)
    return np.frombuffer(bytes(buf), dtype=dt).copy().reshape(t.shape)


def _chunking(V: int, k: int):
    """Mirror of the wrapper's stage-1 chunk heuristic."""
    chunk = 256 if V < 1024 else 1024
    if chunk < k:
        chunk = triton.next_power_of_2(k)
    if V > chunk and chunk < 2 * k:
        chunk = min(_nbx_elementwise_wrappers._TOPK_CHUNK_MAX, triton.next_power_of_2(2 * k))
    n_chunks = triton.cdiv(V, chunk)
    stage2_n = n_chunks * k
    return n_chunks, stage2_n, triton.next_power_of_2(stage2_n)


def _run(x16: np.ndarray, k: int):
    """Return (values, indices, fp32 view of the fp16 input row)."""
    v, i = _nbx.topk(Tensor.from_numpy(x16), k, dim=-1)
    return _d2h(v).reshape(-1).astype(np.float32), _d2h(i).reshape(-1), x16[0].astype(np.float32)


def _numpy_topk_values(x_f32: np.ndarray, k: int, largest: bool) -> np.ndarray:
    """Exact IEEE-754 top-k values along the last axis.

    NumPy ascending sort orders: -inf < finite ascending < +inf < NaN.
    Reversing for largest=True places NaN first, then +inf, finite descending, -inf.
    """
    sorted_x = np.sort(x_f32, axis=-1, kind="stable")
    if largest:
        return sorted_x[..., ::-1][..., :k].copy()
    return sorted_x[..., :k].copy()


def _assert_topk_vs_ref(got_v: np.ndarray, got_i: np.ndarray, x_f32: np.ndarray,
                        want_v: np.ndarray, k: int, largest: bool, label: str) -> None:
    """Compare (got_v, got_i) against exact reference top-k values row-by-row."""
    assert got_v.shape == want_v.shape == got_i.shape, (
        f"{label}: shape mismatch got={got_v.shape} want={want_v.shape}")
    N = x_f32.shape[-1]
    rows_gv = got_v.reshape(-1, k)
    rows_gi = got_i.reshape(-1, k)
    rows_wv = want_v.reshape(-1, k)
    rows_x = x_f32.reshape(-1, N)

    for r in range(rows_gv.shape[0]):
        gv, gi, wv, xr = rows_gv[r], rows_gi[r], rows_wv[r], rows_x[r]
        nan_g = np.isnan(gv)
        nan_w = np.isnan(wv)
        assert np.array_equal(nan_g, nan_w), (
            f"{label} row {r}: NaN mask mismatch\n  got  {gv[:10]}\n  want {wv[:10]}")
        assert np.array_equal(gv[~nan_g], wv[~nan_w]), (
            f"{label} row {r}: values mismatch\n  got  {gv[:10]}\n  want {wv[:10]}")
        if k > 0:
            assert int(gi.min()) >= 0 and int(gi.max()) < N, (
                f"{label} row {r}: index out of range [0, {N}): {gi[:10]}")
            assert len(np.unique(gi)) == k, (
                f"{label} row {r}: duplicate indices ({len(np.unique(gi))} unique of {k}): {gi[:16]}")
            picked = xr[gi]
            assert np.array_equal(np.isnan(picked), nan_g), (
                f"{label} row {r}: NaN coherence mismatch")
            assert np.array_equal(picked[~nan_g], gv[~nan_g]), (
                f"{label} row {r}: index/value incoherent\n  x[idx] {picked[:10]}\n  vals   {gv[:10]}")


def _assert_topk(x16: np.ndarray, k: int, label: str) -> None:
    got_v, got_i, ref = _run(x16, k)
    want_v = np.sort(ref)[::-1][:k]

    assert np.array_equal(np.sort(got_v)[::-1], want_v), (
        f"{label}: wrong VALUES\n  got  {got_v[:8]}\n  want {want_v[:8]}")
    assert got_i.min() >= 0 and got_i.max() < x16.shape[-1], (
        f"{label}: index out of range {got_i[:8]}")
    assert len(np.unique(got_i)) == k, (
        f"{label}: duplicate indices {got_i[:8]}")
    assert np.array_equal(ref[got_i], got_v), (
        f"{label}: index/value incoherent\n"
        f"  x[idx] {ref[got_i][:8]}\n  vals   {got_v[:8]}")
    assert np.all(np.diff(got_v) <= 0), f"{label}: not descending {got_v[:8]}"
    assert np.isfinite(got_v).all(), f"{label}: non-finite output {got_v[:8]}"


# ---------------------------------------------------------------------------
# CPU tests (no GPU required) - structural guards + Triton interpreter vs NumPy
# ---------------------------------------------------------------------------


def test_no_bitonic_sort_or_dead_merge_constants() -> None:
    """Bitonic sort helpers and the old bitonic merge-tile bounds are gone."""
    for dead in ("argsort", "_bitonic_merge", "_compare_and_swap", "_get_finfo_val"):
        assert not hasattr(_nbx_topk, dead), f"dead bitonic helper still present: {dead}"
    for dead_const in ("_TOPK_MERGE_TILE_TARGET", "_TOPK_MERGE_TILE_MAX"):
        assert not hasattr(_nbx_elementwise_wrappers, dead_const), (
            f"dead merge-tile constant still present: {dead_const}")
    src = inspect.getsource(_nbx_topk)
    assert "bitonic" not in src.lower().replace("no bitonic sort", ""), (
        "unexpected bitonic reference in topk.py")


def test_topk_kernels_do_not_specialize_k_or_N() -> None:
    """k and N are runtime ints (not tl.constexpr, and in do_not_specialize), keeping first-compile flat."""
    for fn in (_nbx_topk.topk_stage1_kernel, _nbx_topk.topk_stage2_kernel):
        constexpr_names = {fn.arg_names[i] for i in fn.constexprs}
        assert "k" not in constexpr_names, f"{fn.__name__}: k must not be tl.constexpr"
        assert "N" not in constexpr_names, f"{fn.__name__}: N must not be tl.constexpr"
        assert "k" in fn.do_not_specialize and "N" in fn.do_not_specialize, (
            f"{fn.__name__}: k and N must be in do_not_specialize, got {fn.do_not_specialize}")


def test_topk_kernels_match_torch_on_interpreter() -> None:
    """Run topk_stage1_kernel + hierarchical topk_stage2_kernel on CPU via TRITON_INTERPRET=1
    and compare every case directly against exact IEEE-754 NumPy top-k ordering.

    Exercises: fp32/fp16/bf16, largest True/False, multi-row, non-power-of-two candidate count,
    short last chunk (< k elements), multi-level stage-2 reduction, all-equal ties,
    fewer than k finite values (-inf/+inf), and NaN.
    """
    script = r"""
import os
os.environ["TRITON_INTERPRET"] = "1"
import numpy as np
import triton
from nbxtensor._impl.ops.topk import topk_stage1_kernel, topk_stage2_kernel
from nbxtensor.dtype.convert import bf16_bits_to_f32, f32_to_bf16_bits

class _InterpStorage:
    def __init__(self, arr):
        self._arr = arr
    def data_ptr(self):
        return self._arr.ctypes.data
    def cpu(self):
        return self
    def copy_(self, other):
        if other._arr is not self._arr:
            np.copyto(self._arr, other._arr)

class _InterpBuffer:
    def __init__(self, arr, dtype_name=None, offset=0, shape=None, strides=None, storage=None):
        self._arr = arr
        self._dtype_name = dtype_name or str(arr.dtype)
        self._offset = offset
        self._shape = tuple(arr.shape) if shape is None else tuple(shape)
        self._strides = tuple(s // arr.itemsize for s in arr.strides) if strides is None else tuple(strides)
        self._storage = _InterpStorage(arr) if storage is None else storage
    @property
    def dtype(self):
        return self._dtype_name
    @property
    def shape(self):
        return self._shape
    def dim(self):
        return len(self._shape)
    def size(self, dim=None):
        return self._shape if dim is None else self._shape[dim]
    def stride(self, dim=None):
        return self._strides if dim is None else self._strides[dim]
    def storage_offset(self):
        return self._offset
    def data_ptr(self):
        return self._storage.data_ptr() + self._offset * self._arr.itemsize
    def untyped_storage(self):
        return self._storage
    def new_empty(self, *_a, **_k):
        return _InterpBuffer(self._arr, self._dtype_name, storage=self._storage)
    def set_(self, storage, offset, size, stride):
        self._arr = storage._arr
        self._storage = storage
        self._offset = offset
        self._shape = tuple(size)
        self._strides = tuple(stride)
        return self
    def to_f32(self):
        if self._dtype_name == "bfloat16":
            return bf16_bits_to_f32(self._arr).reshape(self._shape)
        return self._arr.astype(np.float32).reshape(self._shape)

def _empty_buf(shape, dtype_name):
    if dtype_name == "bfloat16":
        return _InterpBuffer(np.empty(shape, dtype=np.uint16), "bfloat16")
    return _InterpBuffer(np.empty(shape, dtype=np.dtype(dtype_name)), dtype_name)

def _from_f32(arr_f32, dtype_name):
    a = np.ascontiguousarray(arr_f32, dtype=np.float32)
    if dtype_name == "bfloat16":
        bits = f32_to_bf16_bits(a)
        return _InterpBuffer(np.ascontiguousarray(bits), "bfloat16"), bf16_bits_to_f32(bits)
    b = np.ascontiguousarray(a, dtype=np.dtype(dtype_name))
    return _InterpBuffer(b, dtype_name), b.astype(np.float32)

def _numpy_topk_values(xf, k, largest):
    s = np.sort(xf, axis=-1, kind="stable")
    return s[..., ::-1][..., :k].copy() if largest else s[..., :k].copy()

def run_hierarchical(x_buf, k, chunk_size, merge_chunk, largest):
    B, N = x_buf.shape
    dt = x_buf.dtype
    chunk_num = triton.cdiv(N, chunk_size)
    s1_v = _empty_buf((B * chunk_num * k,), dt)
    s1_i = _empty_buf((B * chunk_num * k,), "int64")
    topk_stage1_kernel[(B, chunk_num)](s1_v, s1_i, x_buf, k, N, chunk_size, largest)
    if chunk_num == 1:
        return s1_v.to_f32().reshape(B, k), s1_i._arr.reshape(B, k)
    cur_v, cur_i, cur_n = s1_v, s1_i, chunk_num * k
    while True:
        if cur_n <= merge_chunk:
            blk = triton.next_power_of_2(cur_n)
            out_v = _empty_buf((B, k), dt)
            out_i = _empty_buf((B, k), "int64")
            topk_stage2_kernel[(B, 1)](out_v, out_i, cur_v, cur_i, k, cur_n, blk, largest)
            return out_v.to_f32().reshape(B, k), out_i._arr.reshape(B, k)
        mc = triton.cdiv(cur_n, merge_chunk)
        nxt_n = mc * k
        nxt_v = _empty_buf((B * nxt_n,), dt)
        nxt_i = _empty_buf((B * nxt_n,), "int64")
        topk_stage2_kernel[(B, mc)](nxt_v, nxt_i, cur_v, cur_i, k, cur_n, merge_chunk, largest)
        cur_v, cur_i, cur_n = nxt_v, nxt_i, nxt_n

def check(arr_f32, dtype_name, k, chunk_size, merge_chunk, largest, label):
    x_buf, xf = _from_f32(arr_f32, dtype_name)
    gvf, gin = run_hierarchical(x_buf, k, chunk_size, merge_chunk, largest)
    wvf = _numpy_topk_values(xf, k, largest)
    B, N = xf.shape
    for r in range(B):
        ng, nw = np.isnan(gvf[r]), np.isnan(wvf[r])
        assert np.array_equal(ng, nw), f"{label} r={r}: nan mask {gvf[r]} vs {wvf[r]}"
        assert np.array_equal(gvf[r][~ng], wvf[r][~nw]), f"{label} r={r}: vals {gvf[r]} vs {wvf[r]}"
        assert int(gin[r].min()) >= 0 and int(gin[r].max()) < N, f"{label} r={r}: oob {gin[r]}"
        assert len(np.unique(gin[r])) == k, f"{label} r={r}: dup idx {gin[r]}"
        picked = xf[r][gin[r]]
        assert np.array_equal(np.isnan(picked), ng), f"{label} r={r}: nan coherence"
        assert np.array_equal(picked[~ng], gvf[r][~ng]), f"{label} r={r}: coherence"

rng = np.random.default_rng(42)

# 1. fp32, fp16, bf16 x largest True/False, non-pow2 candidates, multi-row, multi-level merge
for dt in ("float32", "float16", "bfloat16"):
    for largest in (True, False):
        x = rng.standard_normal((3, 133)).astype(np.float32)
        check(x, dt, k=6, chunk_size=16, merge_chunk=16, largest=largest, label=f"hier-{dt}-{largest}")
        x_s = rng.standard_normal((2, 13)).astype(np.float32)
        check(x_s, dt, k=5, chunk_size=16, merge_chunk=16, largest=largest, label=f"single-{dt}-{largest}")

# 2. Fewer than k finite values (-inf for largest=True, +inf for largest=False), single & multi-chunk with short tail
for largest in (True, False):
    fill = float("-inf") if largest else float("inf")
    x = np.full((2, 35), fill, dtype=np.float32)
    x[0, [1, 17, 34]] = np.array([2.5, 9.0, 4.0], dtype=np.float32)
    x[1, [0, 33]] = np.array([-1.0, 3.0], dtype=np.float32)
    check(x, "float32", k=8, chunk_size=16, merge_chunk=16, largest=largest, label=f"few-finite-multi-{largest}")
    xs = np.full((2, 12), fill, dtype=np.float32)
    xs[0, [2, 9]] = np.array([1.0, 5.0], dtype=np.float32)
    check(xs, "float32", k=6, chunk_size=16, merge_chunk=16, largest=largest, label=f"few-finite-single-{largest}")

# 3. All-equal values
for largest in (True, False):
    x = np.full((2, 45), 1.5, dtype=np.float32)
    check(x, "float16", k=7, chunk_size=16, merge_chunk=16, largest=largest, label=f"equal-{largest}")

# 4. NaN mixed with finite, -inf, +inf (single-chunk and multi-chunk)
for dt in ("float32", "float16", "bfloat16"):
    for largest in (True, False):
        x = rng.standard_normal((2, 37)).astype(np.float32)
        x[0, 3] = float("nan")
        x[0, 19] = float("nan")
        x[0, 36] = float("inf")
        x[0, 12] = float("-inf")
        x[1, 0] = float("nan")
        x[1, 35] = float("-inf")
        check(x, dt, k=6, chunk_size=16, merge_chunk=16, largest=largest, label=f"nan-{dt}-{largest}")
        check(np.ascontiguousarray(x[:, :14]), dt, k=6, chunk_size=16, merge_chunk=16, largest=largest, label=f"nan-s1-{dt}-{largest}")

print("INTERPRETER_OK")
"""
    env = child_env(CUDA_VISIBLE_DEVICES="", TRITON_INTERPRET="1")
    res = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, f"interpreter failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
    assert "INTERPRETER_OK" in res.stdout



def test_topk_wrapper_hierarchical_and_sort_routing_cpu(monkeypatch) -> None:
    """Verify topk_wrapper dispatch on CPU without a GPU:
      - N=151748, k=1024 and N=262144, k=1024 no longer raise ValueError and run multi-level stage2
      - k > _TOPK_CHUNK_MAX // 2 routes to sort_wrapper
      - k == 0 returns empty tensors without launching a kernel; k > N raises RuntimeError
    """
    ew = _nbx_elementwise_wrappers
    calls = []

    class _FakeTensor:
        def __init__(self, shape, dtype=DType.float16):
            self.shape = tuple(shape) if isinstance(shape, (tuple, list)) else (int(shape),)
            self.ndim = len(self.shape)
            self.nbx_dtype = dtype
            self._dtype = dtype
            self.device = "cuda:0"
        def numel(self):
            n = 1
            for d in self.shape:
                n *= d
            return n
        def contiguous(self):
            return self
        def reshape(self, *s):
            shape = s[0] if len(s) == 1 and isinstance(s[0], tuple) else s
            return _FakeTensor(shape, self.nbx_dtype)
        def narrow(self, dim, start, length):
            sh = list(self.shape)
            sh[dim] = length
            return _FakeTensor(tuple(sh), self.nbx_dtype)

    class _FakeKernel:
        def __init__(self, name):
            self.name = name
        def __getitem__(self, grid):
            def _launch(*args, **kwargs):
                calls.append((self.name, grid, args))
            return _launch

    monkeypatch.setattr(ew._nt, "empty", lambda shape, device=None, dtype=DType.float16: _FakeTensor(shape, dtype))
    monkeypatch.setattr(ew, "set_device", lambda *a, **k: None)
    monkeypatch.setattr(ew._core, "_is_whole", lambda x: False)
    monkeypatch.setattr(_nbx_topk, "topk_stage1_kernel", _FakeKernel("stage1"))
    monkeypatch.setattr(_nbx_topk, "topk_stage2_kernel", _FakeKernel("stage2"))
    sort_calls = []
    def _fake_sort(x, dim=-1, descending=False, stable=False):
        sort_calls.append((x.shape, dim, descending))
        return _FakeTensor(x.shape, x.nbx_dtype), _FakeTensor(x.shape, DType.int64)
    monkeypatch.setattr(ew, "sort_wrapper", _fake_sort)

    # 1. N=151748, k=1024 -> multi-level stage2 (no ValueError)
    calls.clear()
    v, i = ew.topk_wrapper(_FakeTensor((2, 151748)), 1024, dim=-1, largest=True)
    assert v.shape == (2, 1024) and i.shape == (2, 1024)
    s2_calls = [c for c in calls if c[0] == "stage2"]
    assert len(s2_calls) >= 2, f"expected multi-level stage2, got {calls}"
    assert s2_calls[-1][1] == (2, 1), f"final stage2 must reduce to 1 chunk, got {s2_calls[-1][1]}"

    # 2. N=262144, k=1024 -> multi-level stage2
    calls.clear()
    v, i = ew.topk_wrapper(_FakeTensor((1, 262144)), 1024, dim=-1, largest=False)
    assert v.shape == (1, 1024) and i.shape == (1, 1024)
    s2_calls = [c for c in calls if c[0] == "stage2"]
    assert len(s2_calls) >= 2 and s2_calls[-1][1] == (1, 1)

    # 3. k > _TOPK_CHUNK_MAX // 2 -> routes to sort_wrapper
    calls.clear()
    sort_calls.clear()
    v, i = ew.topk_wrapper(_FakeTensor((2, 10000)), 5000, dim=-1, largest=True)
    assert v.shape == (2, 5000) and i.shape == (2, 5000)
    assert len(sort_calls) == 1 and len(calls) == 0

    # 4. k == 0 -> empty without launching kernels; k > N -> RuntimeError
    calls.clear()
    v, i = ew.topk_wrapper(_FakeTensor((2, 64)), 0, dim=-1)
    assert v.shape == (2, 0) and i.shape == (2, 0) and len(calls) == 0
    with pytest.raises(RuntimeError, match="out of range"):
        ew.topk_wrapper(_FakeTensor((2, 64)), 65, dim=-1)

# ---------------------------------------------------------------------------
# GPU tests (V100 / CUDA)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("V,k", _VOCABS)
@pytest.mark.parametrize("seed", [0, 1, 7])
def test_topk_matches_numpy(V: int, k: int, seed: int) -> None:
    """Multi-chunk top-k against numpy, padded and unpadded alike."""
    if not _has_gpu():
        pytest.skip("no GPU")
    n_chunks, stage2_n, block = _chunking(V, k)
    label = (f"V={V} k={k} seed={seed} chunks={n_chunks} "
             f"stage2_n={stage2_n} BLOCK={block} "
             f"{'PADDED' if stage2_n != block else 'exact'}")
    x = np.random.default_rng(seed).standard_normal((1, V)).astype(np.float16)
    _assert_topk(x, k, label)


@pytest.mark.parametrize("V,k", _VOCABS[:6])
def test_topk_fp32_input(V: int, k: int) -> None:
    """fp32 in / fp32 out. `topk_wrapper` preserves float32 values without
    narrowing through float16, so the oracle compares against exact fp32."""
    if not _has_gpu():
        pytest.skip("no GPU")
    a32 = np.random.default_rng(3).standard_normal((1, V)).astype(np.float32)
    v, i = _nbx.topk(Tensor.from_numpy(a32), k, dim=-1)
    got_v, got_i = _d2h(v).reshape(-1).astype(np.float32), _d2h(i).reshape(-1)
    ref = a32[0]
    want = np.sort(ref)[::-1][:k]
    assert np.array_equal(np.sort(got_v)[::-1], want), f"V={V} k={k} values"
    assert got_i.min() >= 0 and got_i.max() < V, f"V={V} k={k} index range"
    assert np.array_equal(ref[got_i], got_v), f"V={V} k={k} coherence"


@pytest.mark.parametrize("n_experts,k", _MOE)
def test_topk_moe_routing(n_experts: int, k: int) -> None:
    """MoE router widths across both sides of the single-chunk window."""
    if not _has_gpu():
        pytest.skip("no GPU")
    n_chunks, _, _ = _chunking(n_experts, k)
    for seed in (0, 5):
        x = np.random.default_rng(seed).standard_normal(
            (1, n_experts)).astype(np.float16)
        _assert_topk(
            x, k,
            f"MoE experts={n_experts} k={k} seed={seed} chunks={n_chunks}")


def test_moe_single_chunk_window_is_documented() -> None:
    """Lock the boundary the routing single-chunk fast path rests on."""
    assert _chunking(256, 8)[0] == 1, "<=256 experts must bypass the merge"
    assert _chunking(257, 8)[0] == 2, "257 experts must enter the merge"
    assert _chunking(1023, 8)[0] == 4, "1023 experts must enter the merge"
    assert _chunking(1024, 8)[0] == 1, "1024 experts bypasses again"


@pytest.mark.parametrize("V,k", [(16384, 8), (16384, 5), (151936, 50)])
def test_topk_after_neg_inf_mask(V: int, k: int) -> None:
    """The live sampler shape: top-k over a vector already masked to -inf."""
    if not _has_gpu():
        pytest.skip("no GPU")
    base = np.random.default_rng(0).standard_normal((1, V)).astype(np.float16)
    keep = np.argsort(-base[0].astype(np.float32))[:max(k * 2, 50)]
    masked = np.full(V, -np.inf, dtype=np.float16)
    masked[keep] = base[0][keep]
    got_v, got_i, ref = _run(masked[None, :], k)
    want = np.sort(ref)[::-1][:k]
    assert np.array_equal(got_v, want), (
        f"V={V} k={k} masked: values\n  got  {got_v[:8]}\n  want {want[:8]}")
    assert got_i.min() >= 0 and got_i.max() < V, f"V={V} k={k} masked: range"
    assert len(np.unique(got_i)) == k, f"V={V} k={k} masked: distinct"
    assert np.array_equal(ref[got_i], got_v), f"V={V} k={k} masked: coherence"


def test_topk_all_equal() -> None:
    """Every entry identical: distinct in-range indices carrying the exact value."""
    if not _has_gpu():
        pytest.skip("no GPU")
    V, k = 16384, 5
    x = np.full((1, V), 1.5, dtype=np.float16)
    got_v, got_i, ref = _run(x, k)
    assert np.array_equal(got_v, np.full(k, 1.5, dtype=np.float32))
    assert len(np.unique(got_i)) == k and got_i.min() >= 0 and got_i.max() < V


def _to_nbx_and_ref(arr_f32: np.ndarray, dtype_name: str):
    if dtype_name == "fp32":
        a32 = np.ascontiguousarray(arr_f32, dtype=np.float32)
        return Tensor.from_numpy(a32), a32
    if dtype_name == "fp16":
        a16 = np.ascontiguousarray(arr_f32, dtype=np.float16)
        return Tensor.from_numpy(a16), a16.astype(np.float32)
    if dtype_name == "bf16":
        a32 = np.ascontiguousarray(arr_f32, dtype=np.float32)
        return Tensor.from_numpy(a32).to(DType.bfloat16), bf16_bits_to_f32(f32_to_bf16_bits(a32))
    raise ValueError(dtype_name)


@pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("N,k", [
    (64, 1),
    (64, 6),
    (64, 20),
    (6562, 20),
    (6562, 50),
    (151748, 20),
    (151748, 50),
    (151748, 100),
    (151748, 1024),
    (262144, 100),
    (262144, 1024),
])
def test_topk_gpu_matrix_vs_torch(dtype_name: str, largest: bool, N: int, k: int) -> None:
    """Full matrix against exact NumPy top-k ordering: fp32/fp16/bf16, largest True/False, k up to 1024, N up to 262144."""
    if not _has_gpu():
        pytest.skip("no GPU")
    rows = 3 if N <= 6562 else 2
    arr = np.random.default_rng(17 + k).standard_normal((rows, N)).astype(np.float32)
    nx, xf = _to_nbx_and_ref(arr, dtype_name)
    gv, gi = _nbx.topk(nx, k, dim=-1, largest=largest, sorted=True)
    wv = _numpy_topk_values(xf, k, largest=largest)
    _assert_topk_vs_ref(_d2h(gv).astype(np.float32), _d2h(gi), xf,
                        wv, k, largest,
                        f"{dtype_name} largest={largest} N={N} k={k}")


@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("N,k,n_finite", [
    (64, 20, 3),        # single chunk, fewer than k finite values
    (1025, 50, 5),      # 2 chunks, tail chunk has 1 < k elements
    (151748, 100, 7),   # full vocab, fewer than k finite values (banned tokens)
])
def test_topk_gpu_fewer_than_k_finite(largest: bool, N: int, k: int, n_finite: int) -> None:
    """Fewer than k finite values (rest -inf / +inf): indices stay in range and strictly distinct."""
    if not _has_gpu():
        pytest.skip("no GPU")
    fill = -np.inf if largest else np.inf
    arr = np.full((2, N), fill, dtype=np.float32)
    rng = np.random.default_rng(99)
    for r in range(2):
        pos = rng.choice(N, size=n_finite, replace=False)
        arr[r, pos] = rng.standard_normal(n_finite).astype(np.float32)
    nx, xf = _to_nbx_and_ref(arr, "fp16")
    gv, gi = _nbx.topk(nx, k, dim=-1, largest=largest, sorted=True)
    wv = _numpy_topk_values(xf, k, largest=largest)
    _assert_topk_vs_ref(_d2h(gv).astype(np.float32), _d2h(gi), xf,
                        wv, k, largest,
                        f"few-finite largest={largest} N={N} k={k}")


@pytest.mark.parametrize("dtype_name", ["fp32", "fp16", "bf16"])
@pytest.mark.parametrize("largest", [True, False])
def test_topk_gpu_nan_matches_torch(dtype_name: str, largest: bool) -> None:
    """NaN ordering: first for largest=True, last for largest=False."""
    if not _has_gpu():
        pytest.skip("no GPU")
    for N, k in ((64, 10), (6562, 20)):
        arr = np.random.default_rng(7).standard_normal((2, N)).astype(np.float32)
        arr[0, [0, 5, N - 1]] = np.nan
        arr[0, 2] = np.inf
        arr[0, 3] = -np.inf
        arr[1, [1, N // 2]] = np.nan
        arr[1, N - 2] = -np.inf
        nx, xf = _to_nbx_and_ref(arr, dtype_name)
        gv, gi = _nbx.topk(nx, k, dim=-1, largest=largest, sorted=True)
        wv = _numpy_topk_values(xf, k, largest=largest)
        _assert_topk_vs_ref(_d2h(gv).astype(np.float32), _d2h(gi), xf,
                            wv, k, largest,
                            f"nan {dtype_name} largest={largest} N={N} k={k}")


def test_topk_gpu_large_k_routes_to_sort_wrapper() -> None:
    """k > _TOPK_CHUNK_MAX // 2 (cannot be shrunk by hierarchical chunks) falls through to sort_wrapper."""
    if not _has_gpu():
        pytest.skip("no GPU")
    N, k = 10000, 5000
    arr = np.random.default_rng(123).standard_normal((2, N)).astype(np.float32)
    for largest in (True, False):
        nx, xf = _to_nbx_and_ref(arr, "fp32")
        gv, gi = _nbx.topk(nx, k, dim=-1, largest=largest, sorted=True)
        wv = _numpy_topk_values(xf, k, largest=largest)
        _assert_topk_vs_ref(_d2h(gv).astype(np.float32), _d2h(gi), xf,
                            wv, k, largest,
                            f"sort-route largest={largest} N={N} k={k}")


if __name__ == "__main__":  # script mode
    if not _has_gpu():
        raise SystemExit("no GPU")
    fails = 0
    for V, k in _VOCABS:
        for seed in (0, 1, 7):
            n_chunks, s2n, blk = _chunking(V, k)
            tag = "PADDED" if s2n != blk else "exact "
            try:
                test_topk_matches_numpy(V, k, seed)
                print(f"  PASS  V={V:7d} k={k:3d} seed={seed} "
                      f"chunks={n_chunks:4d} {tag}")
            except AssertionError as exc:
                fails += 1
                print(f"  FAIL  V={V:7d} k={k:3d} seed={seed} "
                      f"chunks={n_chunks:4d} {tag}\n        {exc}")
    try:
        test_moe_single_chunk_window_is_documented()
        print("  PASS  MoE single-chunk window (<=256 and 1024 bypass)")
    except AssertionError as exc:
        fails += 1
        print(f"  FAIL  MoE single-chunk window\n        {exc}")
    for n_experts, k in _MOE:
        try:
            test_topk_moe_routing(n_experts, k)
            print(f"  PASS  MoE experts={n_experts:4d} k={k}")
        except AssertionError as exc:
            fails += 1
            print(f"  FAIL  MoE experts={n_experts:4d} k={k}\n        {exc}")
    for V, k in [(16384, 8), (16384, 5), (151936, 50)]:
        try:
            test_topk_after_neg_inf_mask(V, k)
            print(f"  PASS  -inf-masked V={V} k={k}")
        except AssertionError as exc:
            fails += 1
            print(f"  FAIL  -inf-masked V={V} k={k}\n        {exc}")
    for name, fn in (("fp32 input", lambda: [test_topk_fp32_input(v, k)
                                             for v, k in _VOCABS[:6]]),
                     ("all-equal", test_topk_all_equal)):
        try:
            fn()
            print(f"  PASS  {name}")
        except AssertionError as exc:
            fails += 1
            print(f"  FAIL  {name}\n        {exc}")
    print(f"\n{'ALL GREEN' if not fails else f'{fails} FAILURE(S)'}")
    raise SystemExit(1 if fails else 0)
