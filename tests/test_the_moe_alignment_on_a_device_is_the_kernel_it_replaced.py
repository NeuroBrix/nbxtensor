"""On a device, the routing alignment (`moe_wrappers.moe_align_block_size`, a stable counting sort) gives the outputs
of the kernels it replaced (`_moe_align_before`, frozen: stage 3 ranked each pair among ALL earlier pairs) and of the
plain stable sort (`_moe_align_before.reference`) BYTE FOR BYTE, and its cost grows linearly with the pairs.

The cases: random routings (experts 32/64/128/256 x top_k 1/4/6/8, uniform / hot / sparse / out of range, n from 1 to
229 376, n not a multiple of the chunk); every census key the certified directories hold for the replaced kernels
(Apple M4 Pro and Volta: blocks 16/64/128 x experts 32/64/128) at the floors of the classes 1 048 576 and 16 777 216
(65 537 and 1 048 577 pairs, the replaced kernels beside); and the class 16 777 216's floor's successor class drawn
at 16 777 217 pairs against the stable sort only (the replaced rank needs minutes there).

The timing: one alignment at n = 262 144 (32 768 tokens x top_k 8, experts 128: a 32k-token prefill of the
Qwen3-30B-A3B family) and at n = 2 097 152 (its 262k context); the larger must cost less than 16 times the smaller
(linear: 8; the replaced n^2: 64; both above the host's 2 ms noise floor, where n = 65 536 is not: 3.0 ms of launches
against 2.4 ms at 262 144 in the first run), and the 32k prefill's alignment stays under BOUND_32K_MS. THE BOUND's source: measured on the reference Apple Silicon
host (M4 Pro, the Windows VM running), 2026-12-05, campaign 2026-12-05_align1752 (`timing.txt`): see BOUND_32K_MS.
The replaced kernels took about 330 ms there at that n.

A card test: on a host with no device it skips by name. It runs on a V100 card job and on the reference Apple Silicon
host (Metal), the same file."""
import nbxtensor.tensor as _nt
import time

import numpy as np
import pytest

import _moe_align_before as B

#: the 32k-token prefill's alignment bound (ms): measured BOUND_SOURCE_MS (best of 5, 262 144 pairs, experts 128,
#: block 16) on the M4 Pro with the Windows VM running, 2026-12-05 13:3x (`timing.txt`; the replaced kernels: 407 ms
#: in the same run), times 4 for a loaded host and a slower card's launch overhead
BOUND_SOURCE_MS = 2.526
BOUND_32K_MS = 4 * BOUND_SOURCE_MS

CASES = {}
_i = 0
for _e in (32, 64, 128, 256):
    for _k in (1, 4, 6, 8):
        for _tokens in (1, 333, 4097, 229376 // 8):
            CASES[f"E{_e}-k{_k}-T{_tokens}-{('uniform', 'hot', 'sparse', 'oob')[_i % 4]}"] = (
                _tokens, _k, _e, (16, 64, 128)[_i % 3], ("uniform", "hot", "sparse", "oob")[_i % 4], 300 + _i, True)
            _i += 1
for _floor in (65537, 1048577):
    for _e in (32, 64, 128):
        for _bs in (16, 64, 128):
            CASES[f"census-BS{_bs}-E{_e}-n{_floor}"] = (_floor, 1, _e, _bs, "uniform", 400 + _i, True)
            _i += 1
for _e in (32, 64, 128):
    CASES[f"census-BS16-E{_e}-n16777217-sort-only"] = (16777217, 1, _e, 16, "uniform", 500 + _e, False)


@pytest.fixture(autouse=True)
def _accelerator():
    from nbxtensor.memory.allocator import DeviceAllocator
    if DeviceAllocator.device_count() == 0:          # only a machine without an accelerator skips; any other error fails
        pytest.skip("no accelerator on this machine")
    DeviceAllocator.set_device(0)
    DeviceAllocator.ensure_triton_device(0)


def _new(ids, bs, E):
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor._impl.ops.moe_wrappers import moe_align_block_size
    from nbxtensor.tensor import Tensor
    out = moe_align_block_size(Tensor.from_numpy(ids).to(device="cuda:0"), bs, E, 0)
    DeviceAllocator.sync_device()
    return [np.asarray(t.numpy()).ravel() for t in out]


def _old(ids, bs, E):
    from nbxtensor.dtype.nbx_dtype import DType
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor.ops.launch_keys import moe_align_classes
    from nbxtensor.tensor import Tensor
    n = ids.size
    BE, nb = moe_align_classes(E, n)
    max_total, max_blocks = B.sizes(n, bs, E)
    e = lambda size: _nt.empty((size,), dtype=DType.int64, device="cuda:0")  # noqa: E731
    sids, eids, npad = e(max_total), e(max_blocks), e(1)
    B.launch_before(Tensor.from_numpy(ids).to(device="cuda:0"), e(E), e(E), npad, sids, eids, n, max_total, bs,
                    BE, E, nb)
    DeviceAllocator.sync_device()
    return [np.asarray(t.numpy()).ravel() for t in (sids, eids, npad)]


@pytest.mark.parametrize("name", list(CASES))
def test_the_alignment_is_the_replaced_kernels_and_the_stable_sort_byte_for_byte(name):
    tokens, k, E, bs, mode, seed, with_old = CASES[name]
    ids = B.draw(tokens, k, E, mode, seed) if k > 1 or mode != "uniform" else \
        np.random.default_rng(seed).integers(0, E, size=tokens).astype(np.int64)
    new, ref = _new(ids, bs, E), B.reference(ids, bs, E)
    outs = ("sorted ids", "block experts", "padded total")
    for o, a, r in zip(outs, new, ref):
        assert a.dtype == r.dtype and a.tobytes() == r.tobytes(), f"{name} (n={ids.size}): {o} differ from the stable sort"
    if with_old:
        for o, a, b in zip(outs, new, _old(ids, bs, E)):
            assert a.tobytes() == b.tobytes(), f"{name} (n={ids.size}): {o} differ from the replaced kernels"


def _ms(n, E=128, bs=16, reps=5):
    """The best of `reps` alignments of n uniform pairs, after one that may tune (milliseconds, host clock around the
    launches and the device's drain)."""
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor._impl.ops.moe_wrappers import moe_align_block_size
    from nbxtensor.tensor import Tensor
    ids = Tensor.from_numpy(np.random.default_rng(n).integers(0, E, size=n).astype(np.int64)).to(device="cuda:0")
    moe_align_block_size(ids, bs, E, 0)
    DeviceAllocator.sync_device()
    best = float("inf")
    for _ in range(reps):
        t = time.perf_counter()
        moe_align_block_size(ids, bs, E, 0)
        DeviceAllocator.sync_device()
        best = min(best, (time.perf_counter() - t) * 1e3)
    return best


def test_the_alignment_cost_grows_linearly_with_the_pairs():
    small, large = _ms(262144), _ms(2097152)
    print(f"alignment: n=262144 {small:.3f} ms, n=2097152 {large:.3f} ms, ratio {large / small:.2f}")
    assert large < 16 * small, f"n x8 costs x{large / small:.1f}: not linear (the replaced n^2 rank: x64)"


def test_a_32k_token_prefill_aligns_under_its_bound():
    ms = _ms(32768 * 8)
    print(f"32k-token prefill alignment (E 128, top_k 8): {ms:.3f} ms, bound {BOUND_32K_MS} ms")
    assert BOUND_32K_MS is not None and ms < BOUND_32K_MS
