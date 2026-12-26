"""A share of a fused mixture-of-experts layer runs the kernel the whole layer runs, so its bytes are the whole's.

A layer is computed whole, in runs of experts (a store with fewer slots than the call routes to) or in one share per
device. The rule gives a float16 launch the card's matrix unit (`moe_wrappers.fused_moe_unit_tile`); the runs and the
shares launched the FMA kernel past it, whose fp32 accumulator rounds differently: the same weights, other bytes.

  * `launch_fused_moe` is the one launch: the unit's kernel at the unit tile's own alignment, else the FMA kernel;
  * no module but the certifier's harness calls one of the two kernels' launchers itself;
  * `_StoreAlignments`: at every row block, a run's view holds the pairs of its experts, each once, and nothing else;
  * on a card: a store of 2, 3 and 5 slots, and the split op with every expert on one device, give the whole call's
    bytes, with the unit and without.

What these cells would do if the code were wrong: a caller past the rule records the other kernel, and its bytes
differ - RED; a run's view one block off holds another run's pairs - RED."""
from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("triton")

from _moe_activation import act64  # noqa: E402
from nbxtensor._impl.ops import moe_fused, moe_wrappers  # noqa: E402
from nbxtensor.memory.allocator import DeviceAllocator  # noqa: E402
from nbxtensor.tensor import Tensor  # noqa: E402

E, TOP_K, H, F, T = 8, 2, 64, 32, 24
#: a matrix-unit tile of the V100's file: a row block that is not the FMA kernel's
UNIT = {"block_m": 64, "block_n": 64, "block_k": 32, "warps_m": 2, "warps_n": 2, "group_m": 8}


@pytest.mark.parametrize("tile", [None, UNIT])
@pytest.mark.parametrize("down", [False, True])
def test_the_one_launch_takes_the_kernel_the_rule_gives_at_its_own_alignment(monkeypatch, tile, down):
    seen = []
    monkeypatch.setattr(moe_wrappers, "fused_moe_unit_tile", lambda *a, **k: seen.append(("rule", a, k)) or tile)
    monkeypatch.setattr(moe_wrappers, "invoke_fused_moe", lambda *a, **k: seen.append(("fma", a, k)))
    monkeypatch.setattr(moe_wrappers, "invoke_fused_moe_m8n8k4", lambda *a, **k: seen.append(("unit", a, k)))
    flags = dict(mul_routed_weight=down, topk_divide=not down)
    moe_wrappers.launch_fused_moe("x", "p", "o", "s", lambda bm: (f"i{bm}", f"e{bm}", f"n{bm}"), 1, 2, 3, 4, 5, **flags)
    fma = (moe_wrappers.MOE_BLOCK_M,)
    aligned = lambda bm: (f"i{bm}", f"e{bm}", f"n{bm}")                                            # noqa: E731
    call = ("x", "p", "o", "s", *aligned(*fma), 1, 2, 3, 4, 5)
    assert seen[0] == ("rule", call, flags)
    assert seen[1:] == ([("fma", call, flags)] if tile is None
                        else [("unit", ("x", "p", "o", "s", *aligned(64), 1, 2, 3, 4, 5, tile), flags)])


@pytest.mark.parametrize("name", ["gate", "up", "down"])
def test_each_pass_is_launched_at_the_sizes_of_its_own_experts(monkeypatch, name):
    """An expert's weight is [N, K]: the gate's and the up's [inter, hidden], the down's [hidden, inter]. The two sizes
    pick the certified tile, so a pass launched at another's runs, and runs a tile nobody proved for it."""
    seen = []
    monkeypatch.setattr(moe_wrappers, "launch_fused_moe", lambda *a, **k: seen.append((a, k)))
    call = moe_fused._Call(TOP_K, E, None, None, None, "")
    call.n_gate, call.K = F, H
    fields = {f"{p}_{f}": {0: f"{p} {f}"} for p in ("gate", "up", "down") for f in ("ptrs", "stride_bk", "stride_bn")}
    tables = type("Tables", (), {**fields, "quantized": False})()
    moe_fused._projection(call, tables, 0, name, "x", "out", "scores", "aligned_at")
    down = name == "down"
    assert seen == [(("x", f"{name} ptrs", "out", "scores", "aligned_at", *((H, F) if down else (F, H)),
                      f"{name} stride_bk", f"{name} stride_bn", TOP_K),
                     dict(mul_routed_weight=down, topk_divide=not down))]


def test_no_module_launches_a_grouped_gemm_past_the_rule():
    import ast
    from pathlib import Path
    root = Path(moe_wrappers.__file__).parents[2]
    names = {"invoke_fused_moe", "invoke_fused_moe_m8n8k4"}
    found = sorted(p.relative_to(root).as_posix() for p in root.rglob("*.py")
                   if any(isinstance(n, ast.Call) and getattr(n.func, "attr", getattr(n.func, "id", None)) in names
                          for n in ast.walk(ast.parse(p.read_text(encoding="utf-8")))))
    assert found == ["_impl/ops/moe_wrappers.py", "ops/autotune_harness.py"], "the certifier measures one kernel by name"


class _Array:
    """A device tensor's few questions, over numpy."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def narrow(self, dim, start, length):
        assert dim == 0 and 0 <= start and start + length <= len(self.a)
        return _Array(self.a[start:start + length])

    def numpy(self):
        return self.a


def _aligned_on_host(flat, bm, num_experts, _dev):
    ids, experts = [], []
    for e in range(num_experts):
        held = np.where(flat.a == e)[0].tolist()
        blocks = -(-len(held) // bm)
        ids += held + [len(flat.a)] * (blocks * bm - len(held))
        experts += [e] * blocks
    return _Array(ids + [len(flat.a)] * bm), _Array(experts + [-1]), _Array([len(ids)])


@pytest.mark.parametrize("n_slots", [1, 2, 3])
def test_a_run_reads_the_pairs_of_its_experts_at_every_row_block(monkeypatch, n_slots):
    monkeypatch.setattr(moe_wrappers, "moe_align_block_size", _aligned_on_host)
    monkeypatch.setattr(moe_fused.Tensor, "from_numpy", staticmethod(_Array))
    flat = np.random.default_rng(4).choice([0, 2, 3, 6, 7], size=60)          # experts 1, 4 and 5 are routed to by none
    call = moe_fused._Call(TOP_K, E, None, None, None, "")
    call.flat_indices, call.act_dev = _Array(flat), 0
    alignments = moe_fused._StoreAlignments(call)
    runs = moe_fused._runs_of_experts(alignments.whole(4)[2], n_slots)
    for bm in (4, 16):
        seen = []
        for experts in runs:
            ids, block_experts, padded = alignments.of_run(experts)(bm)
            assert int(padded.a[0]) == len(ids.a) == len(block_experts.a) * bm
            pairs = ids.a[ids.a < len(flat)]
            assert set(flat[pairs]) == set(experts) == set(block_experts.a.tolist())
            seen += pairs.tolist()
        assert sorted(seen) == list(range(len(flat))), f"row block {bm}: a pair is computed once"


# ------------------------------------------------------------------------------------------------ on a card

@pytest.fixture(params=["unit", "fma"])
def kernels(request, monkeypatch):
    """The kernels the calls launched, on a profile with the matrix unit and on one without."""
    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator on this machine")
    from nbxtensor.backend.runtime import gpu_backend
    if request.param == "unit" and gpu_backend() != "cuda":
        pytest.skip("the m8n8k4 unit is NVIDIA's")
    DeviceAllocator.set_device(0)
    DeviceAllocator.ensure_launch_device(0)
    monkeypatch.setattr("nbxtensor._impl.ops.matrix_units.matrix_unit",
                        lambda vendor_profile=None: {"mm": [UNIT]} if request.param == "unit" else {})
    launched = []
    for name, kernel in (("invoke_fused_moe", "fma"), ("invoke_fused_moe_m8n8k4", "unit")):
        def record(*a, _run=getattr(moe_wrappers, name), _kernel=kernel, **k):
            launched.append(_kernel)
            return _run(*a, **k)
        monkeypatch.setattr(moe_wrappers, name, record)
    yield request.param, launched


def _layer():
    rng = np.random.default_rng(11)
    hidden = (rng.standard_normal((T, H)) * 0.5).astype(np.float16)
    scores = rng.standard_normal((T, E)).astype(np.float32)
    experts = [[(rng.standard_normal(shape) * 0.1).astype(np.float16) for _ in range(E)]
               for shape in ((F, H), (F, H), (H, F))]
    return hidden, scores, experts


def _whole(hidden, scores, experts, **kw):
    out = moe_fused.fused_moe(Tensor.from_numpy(scores), Tensor.from_numpy(hidden), *experts, TOP_K, E,
                              norm_topk_prob=False, **kw)
    DeviceAllocator.sync_device()
    return np.array(out.numpy()).view(np.uint16)


@pytest.mark.parametrize("n_slots", [2, 3, 5])
def test_a_store_below_the_calls_experts_gives_the_whole_calls_bytes(kernels, n_slots):
    from nbxtensor.memory.expert_slots import ExpertSlotStore
    from test_the_expert_slots_hold_what_the_host_copied import _host, _Residency
    kernel, launched = kernels
    hidden, scores, experts = _layer()
    ref = _whole(hidden, scores, [[Tensor.from_numpy(w) for w in ws] for ws in experts])
    host = [[_host(w) for w in ws] for ws in experts]
    store = ExpertSlotStore(_Residency(n_slots), 0, tuple(ws[0] for ws in host))
    try:
        got = _whole(hidden, scores, host, store=store, layer="L")
    finally:
        store.release()
    assert set(launched) == {kernel} and len(launched) == 3 * (1 + -(-E // n_slots)), launched
    assert np.array_equal(got, ref), f"{int((got != ref).sum())} of {ref.size} elements differ"


def test_the_split_op_on_one_device_gives_the_whole_calls_bytes(kernels):
    from nbxtensor.memory.pointer_tables import build_ptr_tables
    from nbxtensor._impl.ops.moe_multi_device import fused_moe_across_devices
    kernel, launched = kernels
    hidden, scores, experts = _layer()
    held = [[Tensor.from_numpy(w) for w in ws] for ws in experts]
    call = moe_fused._Call(TOP_K, E, None, None, None, "")
    call.act_dev, call.experts = 0, tuple(held)
    moe_fused._shape_and_route(call, Tensor.from_numpy(hidden), Tensor.from_numpy(scores), None, None, False, False)
    ref = _whole(hidden, scores, held)
    tables = build_ptr_tables(*held)
    out = fused_moe_across_devices(call.hidden, call.flat_indices, call.flat_scores, tables, TOP_K, E, F, 0)
    DeviceAllocator.sync_device()
    got = np.array(out.numpy()).view(np.uint16)
    tables.release_pins()
    assert launched == [kernel] * 6
    assert np.array_equal(got, ref), f"{int((got != ref).sum())} of {ref.size} elements differ"


def _oracle_layer(hidden, scores, experts, activation: str) -> np.ndarray:
    h = hidden.astype(np.float64)
    sc = scores.astype(np.float64)
    idx = np.argsort(-sc, axis=-1, kind="stable")[:, :TOP_K]
    w = np.take_along_axis(sc, idx, -1)
    gate, up, down = experts
    out = np.zeros_like(h)
    for t in range(h.shape[0]):
        for e, s in zip(idx[t], w[t]):
            g = h[t] @ gate[e].astype(np.float64).T
            u = h[t] @ up[e].astype(np.float64).T
            out[t] += s * ((act64(g, activation) * u) @ down[e].astype(np.float64).T)
    return out


@pytest.mark.parametrize("activation", ["silu", "gelu", "gelu_tanh"])
def test_every_route_matches_oracle_for_all_activations(kernels, activation):
    import nbxtensor.nn.functional as F_nn
    from nbxtensor.memory.expert_slots import ExpertSlotStore
    from nbxtensor.memory.pointer_tables import build_ptr_tables
    from nbxtensor._impl.ops.moe_multi_device import fused_moe_across_devices
    from test_the_expert_slots_hold_what_the_host_copied import _host, _Residency

    _kernel, _launched = kernels
    hidden, scores, experts = _layer()
    held = [[Tensor.from_numpy(w) for w in ws] for ws in experts]
    out = F_nn.fused_moe(Tensor.from_numpy(scores), Tensor.from_numpy(hidden), *held, TOP_K, E,
                         activation=activation, norm_topk_prob=False)
    DeviceAllocator.sync_device()
    got_f = np.asarray(out.numpy(), dtype=np.float64)
    got_b = np.array(out.numpy()).view(np.uint16)
    ref = _oracle_layer(hidden, scores, experts, activation)
    rel = float(np.abs(got_f - ref).max() / np.abs(ref).max())
    assert rel < 2e-2, f"multi-token {activation}: rel {rel:.3e}"

    # store_grouped route matches whole bytes
    host = [[_host(w) for w in ws] for ws in experts]
    store = ExpertSlotStore(_Residency(3), 0, tuple(ws[0] for ws in host))
    try:
        got_store = _whole(hidden, scores, host, store=store, layer="L", activation=activation)
    finally:
        store.release()
    assert np.array_equal(got_store, got_b), f"store_grouped {activation} differed from whole"

    # multi-device route on one device matches whole bytes
    call = moe_fused._Call(TOP_K, E, None, None, None, "", activation=activation)
    call.act_dev, call.experts = 0, tuple(held)
    moe_fused._shape_and_route(call, Tensor.from_numpy(hidden), Tensor.from_numpy(scores), None, None, False, False)
    tables = build_ptr_tables(*held)
    try:
        out_md = fused_moe_across_devices(call.hidden, call.flat_indices, call.flat_scores, tables, TOP_K, E, F, 0,
                                          activation=activation)
        DeviceAllocator.sync_device()
        got_md = np.array(out_md.numpy()).view(np.uint16)
    finally:
        tables.release_pins()
    assert np.array_equal(got_md, got_b), f"multi_device {activation} differed from whole"


def test_one_token_half_band_and_decode_on_card_support_all_activations(monkeypatch):
    import nbxtensor.nn.functional as F_nn
    from nbxtensor.device import backend_kernels_read_data_ptr
    from nbxtensor.memory.expert_slots import ExpertSlotStore
    from test_the_expert_slots_hold_what_the_host_copied import _host, _Residency

    if DeviceAllocator.device_count() == 0:
        pytest.skip("no accelerator on this machine")
    DeviceAllocator.set_device(0)
    DeviceAllocator.ensure_launch_device(0)

    hidden, scores, experts = _layer()
    h1, s1 = hidden[:1], scores[:1]
    held = [[Tensor.from_numpy(w) for w in ws] for ws in experts]

    half_calls = []
    orig_half = moe_wrappers.moe_decode_vec_half_pass

    def counting_half(*a, **k):
        half_calls.append(k.get("activation", a[9] if len(a) > 9 else "silu"))
        return orig_half(*a, **k)

    monkeypatch.setattr(moe_wrappers, "moe_decode_vec_half_pass", counting_half)

    # Default silu vs explicit activation="silu" must be bit-identical
    out_default = F_nn.fused_moe(Tensor.from_numpy(s1), Tensor.from_numpy(h1), *held, TOP_K, E, norm_topk_prob=False)
    DeviceAllocator.sync_device()
    bytes_default = np.array(out_default.numpy()).view(np.uint16)

    outputs = {}
    for act in ("silu", "gelu", "gelu_tanh"):
        out = F_nn.fused_moe(Tensor.from_numpy(s1), Tensor.from_numpy(h1), *held, TOP_K, E,
                             activation=act, norm_topk_prob=False)
        DeviceAllocator.sync_device()
        got_f = np.asarray(out.numpy(), dtype=np.float64)
        got_b = np.array(out.numpy()).view(np.uint16)
        ref = _oracle_layer(h1, s1, experts, act)
        rel = float(np.abs(got_f - ref).max() / np.abs(ref).max())
        assert rel < 2e-2, f"one-token half {act}: rel {rel:.3e}"
        outputs[act] = got_b

        # decode_on_card through ExpertSlotStore
        host = [[_host(w) for w in ws] for ws in experts]
        store = ExpertSlotStore(_Residency(4), 0, tuple(ws[0] for ws in host))
        store.enable_device_decode({"L": 0}, E)
        store._copy = (256, 4)
        try:
            if not backend_kernels_read_data_ptr():      # its tables hold data_ptr(): refused, never zeros
                with pytest.raises(RuntimeError, match="do not read a tensor's data_ptr"):
                    F_nn.fused_moe(Tensor.from_numpy(s1), Tensor.from_numpy(h1), *host, TOP_K, E,
                                   activation=act, norm_topk_prob=False, store=store, layer="L")
                continue
            out_doc = F_nn.fused_moe(Tensor.from_numpy(s1), Tensor.from_numpy(h1), *host, TOP_K, E,
                                     activation=act, norm_topk_prob=False, store=store, layer="L")
            DeviceAllocator.sync_device()
            got_doc = np.array(out_doc.numpy()).view(np.uint16)
        finally:
            store.release()
        assert np.array_equal(got_doc, got_b), f"decode_on_card {act} differed from resident half band"

    assert np.array_equal(outputs["silu"], bytes_default), "silu default and explicit silu differed"
    assert not np.array_equal(outputs["silu"], outputs["gelu"]), "gelu matched silu"
    assert not np.array_equal(outputs["silu"], outputs["gelu_tanh"]), "gelu_tanh matched silu"
    assert not np.array_equal(outputs["gelu"], outputs["gelu_tanh"]), "gelu matched gelu_tanh"
    through_slots = 1 if backend_kernels_read_data_ptr() else 0
    assert half_calls == ["silu"] + [act for act in outputs for _ in range(1 + through_slots)], half_calls
