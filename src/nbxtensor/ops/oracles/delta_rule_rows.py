# Copyright NeuroBrix, Apache-2.0
"""The chunked gated delta rule's three kernels, each judged on ROW WINDOWS of its main output (the screen's windowed
path, taken when a call's arguments exceed the screening budget: a long prompt), exactly and at a cost set by the
window. A row is the main output read as [prod(leading), last] (`launcher._flat_rows`).

- prepare (main W [B, L, Hv, dk], a row a (b, t, h)) and output (main o [B, L, Hv, dv], a row a (b, t, h)) are LOCAL
  to a chunk: a window's reference is its stage over the chunks that cover its tokens, read from the live operands of
  those tokens alone (the output's from the live chunk states of those chunks).
- state (main the final state [B, Hv, dk, dv], a row a (b, h, i)): a window's reference is the recurrence of the value
  heads it covers, over the whole length, read from those heads' live operands alone (its key head h // (Hv / Hk)).

Each reference is the float64 stage `oracles.fp64` defines (`delta_rule_prepare_oracle`, `_state_oracle`,
`_output_oracle`) on the slice: the same chunking, since a token window starts at a chunk boundary. `read(tensor,
index)` is the screen's: the slice `tensor[index]` cut where the tensor lives, in float64, only that slice crossing."""
from __future__ import annotations

from typing import Any, Callable, Dict, Tuple

import numpy as np

from nbxtensor.ops.oracles.fp64 import (delta_rule_output_oracle, delta_rule_prepare_oracle,
                                        delta_rule_state_oracle)

__all__ = [
    "Reader", "prepare_rows", "output_rows", "state_rows", "ROWS", "row_bytes",
]

Reader = Callable[[Any, tuple], np.ndarray]


def _attrs(named: Dict[str, Any]) -> Dict[str, Any]:
    return {"qk_l2norm": bool(named["QK_L2NORM"]), "eps": float(named["eps"]), "chunk": int(named["BT"])}


def _shape(t) -> Tuple[int, ...]:
    return tuple(int(x) for x in t.shape)


def _token_rows(rows, B: int, L: int, Hv: int, chunk: int, stage) -> np.ndarray:
    """Rows r0..r1 of a [B, L, Hv, n] output: per batch row the window touches, `stage(b, t0, t1)` ([1, t1 - t0, Hv,
    n] over the chunk-aligned token span covering it), the window's rows gathered from it."""
    r = np.arange(*rows)
    b, t, h = r // (L * Hv), (r // Hv) % L, r % Hv
    out = None
    for bb in np.unique(b):
        sel = b == bb
        t0 = (int(t[sel].min()) // chunk) * chunk
        ref = stage(int(bb), t0, int(t[sel].max()) + 1)
        if out is None:
            out = np.empty((r.size, ref.shape[-1]))
        out[sel] = ref[0, t[sel] - t0, h[sel]]
    return out


def prepare_rows(named: Dict[str, Any], rows, read: Reader) -> np.ndarray:
    """The float64 rows `rows` of the prepare stage's output, from the kernel's `named` arguments read through
    `read`."""
    B, L, Hv, _dk = _shape(named["w_ptr"])
    a = _attrs(named)

    def stage(b, t0, t1):
        k, v, g, beta = (read(named[n], (slice(b, b + 1), slice(t0, t1))) for n in ("k_ptr", "v_ptr", "g_ptr",
                                                                                    "beta_ptr"))
        return delta_rule_prepare_oracle(k, v, g, beta, **a)[0]
    return _token_rows(rows, B, L, Hv, a["chunk"], stage)


def output_rows(named: Dict[str, Any], rows, read: Reader) -> np.ndarray:
    """The float64 rows `rows` of the output stage, from the kernel's `named` arguments read through `read`."""
    B, L, Hv, _dv = _shape(named["o_ptr"])
    a = _attrs(named)
    chunk = a["chunk"]

    def stage(b, t0, t1):
        tok = (slice(b, b + 1), slice(t0, t1))
        q, k, vp, gc = (read(named[n], tok) for n in ("q_ptr", "k_ptr", "u_ptr", "gc_ptr"))
        starts = read(named["hs_ptr"], (slice(b, b + 1), slice(t0 // chunk, -(-t1 // chunk))))
        return delta_rule_output_oracle(q, k, vp, gc, starts, scale=float(named["scale"]), **a)
    return _token_rows(rows, B, L, Hv, chunk, stage)


def state_rows(named: Dict[str, Any], rows, read: Reader) -> np.ndarray:
    """The float64 rows `rows` of the state stage's final state, from the kernel's `named` arguments read through
    `read`."""
    B, Hv, dk, dv = _shape(named["s_out_ptr"])
    Hk = _shape(named["k_ptr"])[2]
    if Hk == 0 or Hv % Hk:
        raise ValueError(f"{Hv} value heads are not a whole multiple of {Hk} key heads")
    a = _attrs(named)
    r = np.arange(*rows)
    bh, i = r // dk, r % dk
    out = np.empty((r.size, dv))
    for head in np.unique(bh):
        b, h = divmod(int(head), Hv)
        kh = h // (Hv // Hk)
        k = read(named["k_ptr"], (slice(b, b + 1), slice(None), slice(kh, kh + 1)))
        w, u, gc = (read(named[n], (slice(b, b + 1), slice(None), slice(h, h + 1)))
                    for n in ("w_ptr", "u_ptr", "gc_ptr"))
        s_in = (read(named["s_in_ptr"], (slice(b, b + 1), slice(h, h + 1))) if named.get("HAS_STATE") else None)
        final = delta_rule_state_oracle(k, w, u, gc, s_in, **a)[2]            # [1, 1, dk, dv]
        sel = bh == head
        out[sel] = final[0, 0, i[sel]]
    return out


#: kernel identity -> its row oracle (named, rows, read) -> [rows, last]
ROWS = {"gated_delta_rule_chunked.prepare": prepare_rows,
        "gated_delta_rule_chunked.state": state_rows,
        "gated_delta_rule_chunked.output": output_rows}


def row_bytes(kernel: str, named: Dict[str, Any]) -> int:
    """What one main-output row costs its reference on the host, in float64 bytes: a token row (prepare, output) its
    operands' and its output's elements plus its share of a chunk's state (output) - a window aligned to a chunk may
    add a chunk; a state row the whole length of its head's operands over the dk rows of that head."""
    if kernel == "gated_delta_rule_chunked.state":
        _B, L, _Hv, dk = _shape(named["w_ptr"])
        dv = _shape(named["u_ptr"])[3]
        return 8 * (L * (2 * dk + dv + 1) // dk + dv) + 8
    _B, _L, _Hv, n = _shape(named["w_ptr"] if kernel == "gated_delta_rule_chunked.prepare" else named["o_ptr"])
    dk = _shape(named["k_ptr"])[3]
    dv = _shape(named["v_ptr" if "v_ptr" in named else "u_ptr"])[3]
    per_token = 2 * dk + 2 * dv + 3 + n
    if kernel == "gated_delta_rule_chunked.output":
        per_token += dk * dv // int(named["BT"]) + 1
    return 8 * per_token
