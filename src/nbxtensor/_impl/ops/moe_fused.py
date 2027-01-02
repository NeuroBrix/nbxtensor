"""The fused mixture-of-experts layer of one call, read through the experts' pointer tables.

  1. the routing, on the activations' device: the router's top-k (renormalised when the layer says so), or the indices
     and weights a multi-gate layer already blended in its graph, consumed as they are;
  2. the experts on the device: host experts promoted for this call (zero3), an expert store's slots acquired for the
     routed experts (`memory.expert_slots.ExpertSlotStore`), or the store's own residency on the card for one token;
  3. their pointer tables (`memory.pointer_tables.tables_for_call`: cached for resident weights, built per call
     otherwise);
  4. one path: the one-token SIMT band (int4-g128 or half-precision experts on one device), the grouped GEMMs on one
     device (the routing aligned by expert, gate and up, SwiGLU, down weighted by the scores, the sum over top_k), the
     same in runs of experts when a store holds fewer slots than the call routes to, or the layer split over several
     devices (`ops.moe_multi_device`).

Every path reaches its experts through an [E] int64 table of device addresses; a backend that cannot read through a
pointer loaded from memory is refused before any of them. The caller decides two switches (whether the int4 band is
taken and whether its down projection is split over the grid) and what a diagnostic prints; an expert store hears of
the call's routing through its own methods (`on_routed`, `on_enqueued`, `decodes_on_card`). The current device is the
activations' again on return. Moved from the NeuroBrix engine's triton/moe.py (2026-11-12).
"""
from __future__ import annotations

import nbxtensor.tensor as _nt
import logging

import numpy as np

from nbxtensor.backend.capabilities import backend_loads_pointers_from_memory
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory import pointer_tables as _pt
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor._impl.ops import elementwise_wrappers as _elementwise
from nbxtensor._impl.ops import moe_wrappers as _moe
from nbxtensor._impl.ops import reduction_wrappers as _reduction
from nbxtensor._impl.ops.moe_decode_vec import moe_activation_code
from nbxtensor._impl.ops.moe_multi_device import activate_gate, fused_moe_across_devices, on_device
from nbxtensor.tensor import Tensor
from nbxtensor.backend.runtime import gpu_backend as _gpu_backend

_log = logging.getLogger(__name__)

_HALF = (DType.float16, DType.bfloat16)


class StackedSlabPromotion:
    """A `fetch` for a stacked-slab expert reader that brings a host-resident stacked expert slab to the activation's
    device ONCE and WHOLE - one dense H2D per slab - before the per-expert views are cut from it. Promoting the views
    instead (`fused_moe`'s per-weight promotion) would copy each expert's non-dense half on its own: 2E host-side
    strided copies and 3E transfers per call.

    `per_call` turns True when a slab was promoted: the views then point into memory that lives for THIS call only,
    and the caller hands that to `fused_moe(weights_per_call=...)` so its zero3 rules stay in charge (no pointer-table
    cache entry for per-call addresses, the promoted lists released in the call's frame) - a reused address must never
    meet a stale table."""

    def __init__(self, fetch, device_idx: int):
        self._fetch = fetch
        self._device_idx = device_idx
        self.per_call = False

    def __call__(self, tid):
        t = self._fetch(tid)
        if t is not None and getattr(t, "_device", "cuda") == "cpu":
            self.per_call = True
            return t.to_device(self._device_idx)
        return t


class _Call:
    """One call's routing, experts and placement, filled in by `fused_moe`'s steps."""

    def __init__(self, top_k: int, num_experts: int, store, layer, dump, label: str, activation: str = "silu"):
        self.top_k, self.num_experts, self.store, self.layer = top_k, num_experts, store, layer
        self.dump, self.label, self.memory_log, self.activation = dump, label, False, activation
        self.act_dev = self.orig_shape = self.experts = self.host = self.tables = None
        self.hidden = self.flat_indices = self.flat_scores = self.M = self.K = self.n_gate = None
        self.per_call = False


def fused_moe(gate_scores, hidden_states, gate_weights, up_weights, down_weights, top_k: int, num_experts: int, *,
              activation: str = "silu", norm_topk_prob: bool = True, topk_indices=None, topk_weights=None,
              weights_per_call: bool = False, store=None, layer=None, int4_band: bool = True, split_down: bool = True,
              dump=None, label: str = "", log_memory: bool = False):
    """The routed SwiGLU sum of one mixture-of-experts layer: [M, K] (or the activations' [B, S, K]) on the
    activations' device.

    gate_scores: the router's scores [tokens, E], the weights as they are applied (a creator's softmax or sigmoid is
    run by the caller), None when the routing is supplied (`topk_indices` and
    `topk_weights` together, [tokens, top_k]: a multi-gate layer's blend, consumed verbatim - `norm_topk_prob` is then
    not applied). hidden_states: [tokens, K] or [B, S, K]. gate/up/down_weights: one weight per expert ([N, K] /
    [K, N] linear layout, or int4-g128 `QuantizedTensor`s), on devices or on the host (promoted for this call).
    activation: the gate's, `silu`, `gelu` (the exact one, by erf) or `gelu_tanh`; any other is refused by name.
    weights_per_call: the caller promoted them for this call (`StackedSlabPromotion`): no cached table, released
    before return. store, layer: an `ExpertSlotStore` serving the layer named `layer` (its experts stay on the host).
    int4_band: one int4-g128 token takes the SIMT band (else the grouped GEMMs); split_down: that band's down
    projection puts the experts on the grid (else its fused combine). dump(label, tensor): called with the call's
    intermediate values when given (a diagnostic; `label` names the call in the placement and stride lines it also
    logs then). log_memory: log the device's live bytes around a host promotion."""
    _refuse_unless_routable(hidden_states, gate_scores, topk_indices, topk_weights, activation)
    c = _Call(top_k, num_experts, store, layer, dump, label, activation=activation)
    c.act_dev = hidden_states._device_idx
    _use(c.act_dev)
    blended = topk_indices is not None or topk_weights is not None
    if blended:
        topk_indices, topk_weights = on_device(topk_indices, c.act_dev), on_device(topk_weights, c.act_dev)
    else:
        gate_scores = on_device(gate_scores, c.act_dev)
    c.experts = (gate_weights, up_weights, down_weights)
    any_host = store is None and any(getattr(w, '_device', 'cuda') == 'cpu' for lst in c.experts for w in lst)
    c.per_call, c.memory_log = weights_per_call or any_host or store is not None, log_memory and any_host
    if any_host:
        _promote(c)
    c.orig_shape = hidden_states.shape
    _shape_and_route(c, hidden_states, gate_scores, topk_indices, topk_weights, blended, norm_topk_prob)
    return _dispatch(c, int4_band, split_down)


def _refuse_unless_routable(hidden_states, gate_scores, topk_indices, topk_weights, activation: str = "silu") -> None:
    moe_activation_code(activation)
    if hidden_states is None:
        raise RuntimeError("MoE fused: hidden_states is None")
    # EVERY path reaches an expert's weights through the [E] int64 pointer table (`memory.pointer_tables`): the SIMT
    # decode bands and the grouped GEMM load an address and bitcast it to a pointer. A backend that cannot read through
    # such a pointer returns ZEROS with no exception and no warning - measured on triton-ext, where the band's gateup
    # stage wrote nothing and the two stages after it faithfully combined nothing. The gate sits above the path choice
    # because every path shares the defect.
    if not backend_loads_pointers_from_memory():
        raise RuntimeError(
            "NeuroBrix MoE: this backend cannot read through a pointer loaded "
            "from a tensor, and every MoE path addresses its experts that way "
            "(an [E] int64 table of device addresses). Refusing rather than "
            "returning the zeros it would otherwise produce in silence. "
            "Measured with a one-variable control: an address passed AS a "
            "pointer reads correctly, while the same address loaded from a "
            "table reads all zeros in both Triton spellings and raises "
            "nothing.")
    if (topk_indices is None) != (topk_weights is None):
        raise RuntimeError(
            "MoE fused (multi-gate): topk_indices and topk_weights must be "
            "supplied together - got "
            f"indices={'None' if topk_indices is None else 'OK'}, "
            f"weights={'None' if topk_weights is None else 'OK'}")
    if topk_indices is None and gate_scores is None:
        raise RuntimeError("MoE fused: gate_scores is None and no blended routing")


def _use(dev: int) -> None:
    DeviceAllocator.set_device(dev)
    DeviceAllocator.ensure_launch_device(dev)


def _onto(c: _Call, dev: int, *tensors):
    """`tensors` on `dev`, made the current device, when it is not the activations' own."""
    if dev == c.act_dev:
        return tensors
    _use(dev)
    return tuple(on_device(t, dev) for t in tensors)


def _dump(c: _Call, label: str, tensor) -> None:
    if c.dump is not None:
        c.dump(label, tensor)


def _log_memory(c: _Call, stage: str) -> None:
    _log.debug(f"[Z3_MOE] {c.label} {stage} cuda_live={DeviceAllocator.bytes_in_use(c.act_dev)/1e6:.1f}MB")


def _promote(c: _Call) -> None:
    """Host experts brought to the activations' device for THIS call (zero3): they must be there before a table bakes
    their addresses, and their table is built per call - the promoted copies are freed at the call's end and a later
    allocation may reuse their addresses, which a cached table would then serve stale."""
    if c.memory_log:
        _log_memory(c, "pre-promote")
    c.experts = tuple([w.to_device(c.act_dev) if getattr(w, '_device', 'cuda') == 'cpu' else w for w in lst]
                      for lst in c.experts)
    if c.memory_log:
        _log_memory(c, "post-promote")


def _shape_and_route(c: _Call, hidden, gate_scores, topk_indices, topk_weights, blended: bool, norm: bool) -> None:
    """The activations as [tokens, K] in the experts' dtype, and the flat routing (`flat_indices` int64 and
    `flat_scores` in the experts' dtype, [tokens * top_k])."""
    if hidden.ndim == 3:
        hidden = hidden.reshape(-1, hidden.shape[-1])
    if blended:
        topk_indices = topk_indices.reshape(-1, topk_indices.shape[-1]) if topk_indices.ndim > 2 else topk_indices
        topk_weights = topk_weights.reshape(-1, topk_weights.shape[-1]) if topk_weights.ndim > 2 else topk_weights
    elif gate_scores.ndim == 3:
        gate_scores = gate_scores.reshape(-1, gate_scores.shape[-1])
    w_dtype = c.experts[0][0].nbx_dtype
    if hidden.nbx_dtype != w_dtype:
        hidden = hidden.to(w_dtype)
    c.hidden, (c.M, c.K), c.n_gate = hidden, hidden.shape, c.experts[0][0].shape[0]
    if not blended:
        _dump(c, "gate_scores_in", gate_scores)
    _dump(c, "hidden_states_in", hidden)
    scores, indices = (_blended_routing(c, topk_indices, topk_weights) if blended
                       else _topk_routing(c, gate_scores, norm))
    c.flat_indices = indices.reshape(-1)
    c.flat_scores = scores.reshape(-1).to(w_dtype)
    _dump(c, "flat_scores", c.flat_scores)


def _blended_routing(c: _Call, topk_indices, topk_weights):
    """A multi-gate layer's routing as the graph blended it (each gate's softmax, top-k and normalisation already run,
    blended by per-token modality masks): taken verbatim - a top-k here would discard the modality selection, a
    normalisation would normalise twice. The indices as int64, which the alignment and the split op read."""
    indices = topk_indices
    if indices.nbx_dtype != DType.int64:
        indices = indices.to(DType.int64)
    scores = topk_weights.to(DType.float32)
    _dump(c, "blend_indices", indices)
    _dump(c, "blend_scores", scores)
    return scores, indices


def _topk_routing(c: _Call, gate_scores, norm: bool):
    gate_fp32 = gate_scores.to(DType.float32)
    scores, indices = _elementwise.topk_wrapper(gate_fp32, c.top_k, dim=-1)
    _dump(c, "topk_scores", scores)
    _dump(c, "topk_indices", indices)
    if norm:
        denom = _reduction.sum_wrapper(scores, dim=-1, keepdim=True)
        scores = _elementwise.div(scores, denom)
        _dump(c, "scores_norm", scores)
    return scores, indices


def _dispatch(c: _Call, int4_band: bool, split_down: bool):
    """The call's path, from its shape and its experts' placement."""
    if c.M == 0:            # no token: nothing to route, and a kernel takes no address of an empty tensor
        return _nt.empty(tuple(c.orig_shape), dtype=c.hidden.nbx_dtype, device=f"{_gpu_backend()}:{c.act_dev}")
    if c.store is not None and c.M == 1 and c.store.decodes_on_card(c.layer):
        return _decode_on_card(c)
    routed = None
    if c.store is not None:
        routed = _routed_experts(c)
        if len(routed) > c.store.residency.n_slots:
            return _store_grouped(c)
        c.experts = c.store.acquire(c.layer, routed, c.num_experts, c.host)
    c.tables = _pt.tables_for_call(*c.experts, c.num_experts, c.per_call, c.act_dev)
    band = _one_token_band(c, int4_band)
    if band is not None:
        return _band(c, band, split_down)
    return _finish(c, _grouped(c), routed)


def _shaped_back(c: _Call, output):
    return output.reshape(c.orig_shape) if len(c.orig_shape) == 3 else output


def _pins_of(store):
    return None if store is None else store.table_pins


def _host_reader(experts):
    def host(e):
        return (experts[0][e], experts[1][e], experts[2][e])
    return host


def _decode_on_card(c: _Call):
    """One token through a store-served layer: the residency runs on the card (the store's `decode_on_card`) - no
    routing read back, no host decision, the same launches at every token (the step replays)."""
    sdev = c.store.device_idx
    hidden, scores, indices = _onto(c, sdev, c.hidden, c.flat_scores, c.flat_indices)
    output = c.store.decode_on_card(c.layer, indices, scores, hidden, _host_reader(c.experts), c.top_k, c.K,
                                    c.n_gate, activation=c.activation)
    if sdev != c.act_dev:
        output = on_device(output, c.act_dev)
    output = _shaped_back(c, output)
    _use(c.act_dev)
    return output


def _routed_experts(c: _Call) -> list:
    """The distinct experts this call routes to, read once on the host; the store hears of them with the host reader
    its copies take an expert from."""
    c.host = _host_reader(c.experts)
    routed = sorted({int(e) for e in c.flat_indices.numpy().ravel().tolist()})
    c.store.on_routed(c.layer, routed, c.host)
    return routed


def _group_size(weight, width: int) -> int:
    scales = getattr(weight, "scales", None)
    return width // scales.shape[0] if scales is not None and scales.shape[0] > 0 else 0


def _one_token_band(c: _Call, int4_band: bool):
    """Which one-token SIMT band serves the call: "int4" (int4 experts in groups of `MOE_INT4_GROUP`, verified from
    the weights), "half" (fp16 / bf16 experts), or None (the grouped GEMMs). One token on one device only: at one token
    the grouped GEMM's every 16-row tile carries ONE real row, and the band replaces alignment, three grouped launches,
    the SwiGLU pass and the combine by a fixed-order in-kernel loop (ops/moe_decode_vec.py)."""
    one = c.M == 1 and len(c.tables.device_experts) == 1
    if (one and c.tables.quantized and int4_band and _group_size(c.experts[0][0], c.K) == _moe.MOE_INT4_GROUP
            and _group_size(c.experts[2][0], c.n_gate) == _moe.MOE_INT4_GROUP):
        return "int4"
    if one and not c.tables.quantized and c.experts[0][0].nbx_dtype in _HALF:
        return "half"
    return None


def _band(c: _Call, band: str, split_down: bool):
    dev = next(iter(c.tables.device_experts))
    hidden, scores, indices = _onto(c, dev, c.hidden, c.flat_scores, c.flat_indices)
    if band == "int4":
        output = _moe.moe_decode_vec_int4_pass(hidden, c.tables, dev, indices, scores, c.top_k, c.K, c.n_gate,
                                               split_down, activation=c.activation)
    else:
        output = _moe.moe_decode_vec_half_pass(hidden, c.tables, dev, indices, scores, c.top_k, c.K, c.n_gate,
                                               c.experts[0][0].nbx_dtype == DType.bfloat16, activation=c.activation)
    if dev != c.act_dev:
        output = on_device(output, c.act_dev)
        if band == "int4":          # as the int4 band always did; the half band's device comes back below
            _use(c.act_dev)
    output = _shaped_back(c, output)
    if c.per_call:
        _pt.end_call_pins(c.tables, _pins_of(c.store), sync=True)
    _use(c.act_dev)
    return output


def _grouped(c: _Call):
    """The grouped GEMMs: the routing aligned by expert on the activations' device, then the three passes where the
    experts are (one device), or the layer handed to the split op (several)."""
    if len(c.tables.device_experts) != 1:
        # a layer whose experts sit on several devices: one share per device, summed (the placement is the caller's,
        # read from the tables); each device aligns its own share, so the layer's whole routing is never aligned
        return fused_moe_across_devices(c.hidden, c.flat_indices, c.flat_scores, c.tables, c.top_k, c.num_experts,
                                        c.n_gate, c.act_dev, activation=c.activation)
    aligned = _moe.moe_align_block_size(c.flat_indices, _moe.MOE_BLOCK_M, c.num_experts, c.act_dev)
    dev = next(iter(c.tables.device_experts))
    hidden, scores, *aligned = _onto(c, dev, c.hidden, c.flat_scores, *aligned)
    if c.dump is not None:
        _log_placement(c, dev, hidden, scores, aligned)
    indices = c.flat_indices if dev == c.act_dev else on_device(c.flat_indices, dev)
    made = {_moe.MOE_BLOCK_M: tuple(aligned)}

    def aligned_at(bm: int):
        if bm not in made:
            made[bm] = _moe.moe_align_block_size(indices, bm, c.num_experts, dev)
        return made[bm]
    result = _three_passes(c, dev, hidden, scores, aligned_at)
    if dev != c.act_dev:
        result = on_device(result, c.act_dev)
        _use(c.act_dev)
    return result


def _finish(c: _Call, output, routed):
    """The grouped path's end: per-call tables' pins ended and the per-call weights and tables released IN THIS FRAME
    (their int64 addresses are stale once the weights are freed; kept one tick longer, a 16 GB card held ~800 MB per
    MoE op and ran out after 7-8 blocks), the activations' device current, and the store told the launches are
    enqueued."""
    output = _shaped_back(c, output)
    if c.per_call:
        # Tensor frees its device buffer at refcount zero: no gc.collect() (once per layer per token, it cost a
        # deepseek-moe request its 900 s budget). A per-call table's pins (Metal) end with the call, or with its store.
        _pt.end_call_pins(c.tables, _pins_of(c.store))
        c.experts = c.tables = None
    _use(c.act_dev)
    if c.memory_log:
        _log_memory(c, "post-return")
    if c.store is not None:
        c.store.on_enqueued(c.layer, routed)
    return output


def _log_placement(c: _Call, dev: int, hidden, scores, aligned) -> None:
    s, e, n = aligned
    g = c.tables.gate_ptrs[dev]
    _log.debug(f"[MOE_DIAG] {c.label} dev={dev} act_dev={c.act_dev} "
               f"h=(d{hidden._device_idx},{hidden.shape},{hidden.data_ptr():#x}) "
               f"scores=(d{scores._device_idx},{scores.shape}) "
               f"sorted=(d{s._device_idx},{s.shape}) "
               f"expids=(d{e._device_idx},{e.shape}) "
               f"npad=(d{n._device_idx}) "
               f"tbl_gate=(d{g._device_idx},{g.shape},{g.data_ptr():#x}) "
               f"M={c.M} topk={c.top_k}")


def _log_strides(c: _Call, dev: int, aligned) -> None:
    t = c.tables
    _log.debug(f"[MOE_DIAG] strides gate: bk={t.gate_stride_bk[dev]} bn={t.gate_stride_bn[dev]}")
    _log.debug(f"[MOE_DIAG] strides up:   bk={t.up_stride_bk[dev]} bn={t.up_stride_bn[dev]}")
    _log.debug(f"[MOE_DIAG] strides down: bk={t.down_stride_bk[dev]} bn={t.down_stride_bn[dev]}")
    _log.debug(f"[MOE_DIAG] sorted_token_ids.numel={aligned[0].numel()} expert_ids.numel={aligned[1].numel()} "
               f"M={c.M} top_k={c.top_k} N_gate={c.n_gate} K={c.K}")


def _three_passes(c: _Call, dev: int, hidden, scores, aligned_at):
    """Gate and up, SwiGLU, down weighted by the scores, the sum over top_k: [M, K] on `dev`. `aligned_at`: the
    call's routing aligned at a row block (`moe_wrappers.launch_fused_moe`)."""
    dt = hidden.nbx_dtype
    aligned = aligned_at(_moe.MOE_BLOCK_M)
    padded = aligned[0].shape[0]
    if c.dump is not None:
        _log_strides(c, dev, aligned)
    gate_out = _nt.zeros((padded, c.n_gate), dtype=dt, device=f"{_gpu_backend()}:{dev}")
    _projection(c, c.tables, dev, "gate", hidden, gate_out, scores, aligned_at)
    _dump(c, "gate_out", gate_out)
    up_out = _nt.zeros((padded, c.n_gate), dtype=dt, device=f"{_gpu_backend()}:{dev}")
    _projection(c, c.tables, dev, "up", hidden, up_out, scores, aligned_at)
    _dump(c, "up_out", up_out)
    gate_act = activate_gate(gate_out, c.activation)
    activated = _elementwise.mul(gate_act, up_out)
    _dump(c, "activated", activated)
    down_out = _nt.zeros((padded, c.K), dtype=dt, device=f"{_gpu_backend()}:{dev}")
    _projection(c, c.tables, dev, "down", activated, down_out, scores, aligned_at)
    _dump(c, "down_out", down_out)
    result = down_out.narrow(0, 0, c.M * c.top_k).reshape(c.M, c.top_k, c.K)
    result = _reduction.sum_wrapper(result, dim=1)
    _dump(c, "result_final", result)
    return result


def _projection(c: _Call, t, dev: int, name: str, x, out, scores, aligned_at) -> None:
    """One grouped-GEMM pass over the tables `t`: the gate and the up take the tokens' rows, the down the pairs' rows,
    weighted by their scores. W4 when the tables are quantized, else the kernel the rule gives the pass
    (`moe_wrappers.launch_fused_moe`)."""
    down = name == "down"
    n, k = (c.K, c.n_gate) if down else (c.n_gate, c.K)
    flags = dict(mul_routed_weight=down, topk_divide=not down)
    ptrs, sbk, sbn = (getattr(t, f"{name}_ptrs")[dev], getattr(t, f"{name}_stride_bk")[dev],
                      getattr(t, f"{name}_stride_bn")[dev])
    if t.quantized:
        sc_t, mn_t, sg, sn = t.q_tables[name][dev]
        _moe.invoke_fused_moe_wna16(x, ptrs, sc_t, mn_t, out, scores, *aligned_at(_moe.MOE_BLOCK_M), n, k, sbk, sbn,
                                    sg, sn, c.top_k, **flags)
        return
    _moe.launch_fused_moe(x, ptrs, out, scores, aligned_at, n, k, sbk, sbn, c.top_k, **flags)


def _runs_of_experts(block_experts, n_slots: int) -> list:
    """The experts of the aligned blocks (one entry a block, sorted by expert) cut into runs of at most `n_slots`
    distinct ones, in their order."""
    routed = list(dict.fromkeys(block_experts))
    return [routed[i:i + n_slots] for i in range(0, len(routed), n_slots)]


class _StoreAlignments:
    """The one routing of a call aligned at each row block its passes run at, and the blocks of a run in it: the
    blocks are sorted by expert, so a run of consecutive experts is one range of them at every block size."""

    def __init__(self, c: _Call):
        self._c, self._made = c, {}

    def whole(self, bm: int):
        """(sorted ids, block experts, the experts on the host, one entry a block that holds pairs)."""
        if bm not in self._made:
            c = self._c
            sorted_ids, expert_ids, padded = _moe.moe_align_block_size(c.flat_indices, bm, c.num_experts, c.act_dev)
            blocks = int(padded.numpy().ravel()[0]) // bm
            self._made[bm] = (sorted_ids, expert_ids,
                              [int(e) for e in expert_ids.narrow(0, 0, blocks).numpy().ravel().tolist()])
        return self._made[bm]

    def of_run(self, experts):
        """`aligned_at` of the run of these experts: views of the call's alignment, the run's padded count."""
        views = {}

        def aligned_at(bm: int):
            if bm not in views:
                sorted_ids, expert_ids, held = self.whole(bm)
                lo, count = held.index(experts[0]), sum(e in experts for e in held)
                views[bm] = (sorted_ids.narrow(0, lo * bm, count * bm), expert_ids.narrow(0, lo, count),
                             Tensor.from_numpy(np.array([count * bm], dtype=np.int64)))
            return views[bm]
        return aligned_at


def _store_grouped(c: _Call):
    """One call whose routed experts outnumber the store's slots (a prefill on a cache below one layer's expert set):
    the aligned blocks, sorted by expert, are cut into runs of consecutive experts of at most `n_slots` distinct ones;
    each run acquires its experts and launches the three grouped GEMMs on its own range of blocks (a view of the one
    alignment).

    Byte for byte the ungrouped pass: every block computes the same rows against the same expert on the same kernel
    with the same launch constants, the kernels write rows keyed by token, never by block, the SwiGLU is elementwise,
    and the top_k reduce runs once over the whole result."""
    dev = c.act_dev
    alignments = _StoreAlignments(c)
    sorted_ids, _expert_ids, blk = alignments.whole(_moe.MOE_BLOCK_M)
    dt = c.hidden.nbx_dtype
    padded = sorted_ids.shape[0]
    DeviceAllocator.set_device(dev)
    outs = (_nt.zeros((padded, c.n_gate), dtype=dt, device=f"{_gpu_backend()}:{dev}"),
            _nt.zeros((padded, c.n_gate), dtype=dt, device=f"{_gpu_backend()}:{dev}"),
            _nt.zeros((padded, c.K), dtype=dt, device=f"{_gpu_backend()}:{dev}"))
    for experts in _runs_of_experts(blk, c.store.residency.n_slots):
        _store_run(c, experts, alignments.of_run(experts), outs)
    result = outs[2].narrow(0, 0, c.M * c.top_k).reshape(c.M, c.top_k, c.K)
    output = _shaped_back(c, _reduction.sum_wrapper(result, dim=1))
    _use(c.act_dev)
    return output


def _store_run(c: _Call, experts, aligned_at, outs) -> None:
    """One run of `_store_grouped`: its experts acquired into the slots, the three grouped GEMMs over its blocks."""
    dev = c.act_dev
    gate_out, up_out, down_out = outs
    g, u, d = c.store.acquire(c.layer, experts, c.num_experts, c.host)
    tables = _pt.build_ptr_tables(g, u, d)
    _use(dev)
    _projection(c, tables, dev, "gate", c.hidden, gate_out, c.flat_scores, aligned_at)
    _projection(c, tables, dev, "up", c.hidden, up_out, c.flat_scores, aligned_at)
    activated = _elementwise.mul(activate_gate(gate_out, c.activation), up_out)
    _projection(c, tables, dev, "down", activated, down_out, c.flat_scores, aligned_at)
    _pt.end_call_pins(tables, c.store.table_pins)
