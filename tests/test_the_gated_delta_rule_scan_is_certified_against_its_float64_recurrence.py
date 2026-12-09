"""The gated delta rule's serial scan (`ops.gated_delta_rule.gated_delta_rule_scan_kernel`) is certifiable: the harness
synthesises a census key (`autotune_harness.synthesize`, its `_gdr` family) and measures every candidate against the
float64 recurrence (`oracles.fp64.delta_rule_oracle`). Before, the table had no family for it, the library's certifier
stopped on "no synthesizer for ...gated_delta_rule_scan_kernel", and every model using the op swept it at first run.

- The oracle IS the recurrence of the kernel and of the PyTorch branch (`S' = exp(g) S`, `u = beta (v - S'^T k)`,
  `S = S' + k u^T`, `o = S^T q` read after the write; q and k L2-normalised with eps under the root, then q scaled; value
  head h reads key head h // (Hv / Hk); the state float32 in and out): met by a scalar loop written from the kernel's
  text within four ulps of the magnitude (the oracle is the chunked form, which sums over a chunk); the scalar loop is
  in turn the token recurrence BIT FOR BIT at dk = dv = 1 (no sum).
- One key certified end to end on the host: drawn through the op's own wrapper, which forms the census key itself; its
  launch intercepted where the certifier intercepts it (`tuner.run`); host stand-ins of the kernel swept through
  `LaunchUnderTest` against the oracle: the faithful one accepted, a configuration that drops the decay, one that reads
  key head h % Hk for value head h (interleaved, not grouped), and one that writes half the tile REFUSED.
- The output the key is filed and judged under is the scan's output (`o_ptr`, v's dtype), not its float32 state out.
- The final state (`s_out_ptr`) is judged too, at its own float32 tolerance (the device file's `autotune_screen_rtol`):
  a configuration with the output exact and one element of the state wrong is refused, naming the state.

Host only: no kernel is compiled or launched (Triton is imported for the tuner's names, skipped by name without it).
Seen red before the change (2026-12-05): `synthesize` returned None for the scan's key, and `output_dtype` named fp32.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from _delta_rule_witness import ULPS_BOUND, recurrence, ulps_of_magnitude
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops import launch_keys as LK
from nbxtensor.ops.oracles import fp64 as F


# ---------------------------------------------------------------------------------------------------------------------
# (c) the oracle against the recurrence written by hand
# ---------------------------------------------------------------------------------------------------------------------
def _by_hand(q, k, v, g, beta, state, eps, scale):
    """The kernel's loop, one scalar at a time, in float64 (`gated_delta_rule_scan_kernel`, line by line)."""
    B, L, Hk, dk = q.shape
    Hv, dv = v.shape[2], v.shape[3]
    out = np.zeros((B, L, Hv, dv))
    s_out = np.zeros((B, Hv, dk, dv))
    for b in range(B):
        for h in range(Hv):
            kh = h // (Hv // Hk)
            s = [[0.0 if state is None else float(state[b, h, i, j]) for j in range(dv)] for i in range(dk)]
            for t in range(L):
                qv = [float(q[b, t, kh, i]) for i in range(dk)]
                kv = [float(k[b, t, kh, i]) for i in range(dk)]
                nq = math.sqrt(sum(x * x for x in qv) + eps)
                nk = math.sqrt(sum(x * x for x in kv) + eps)
                qv = [x / nq * scale for x in qv]
                kv = [x / nk for x in kv]
                d = float(np.exp(g[b, t, h]))        # numpy's exp, the one the oracle calls (libm may differ by an ulp)
                s = [[s[i][j] * d for j in range(dv)] for i in range(dk)]
                u = [(float(v[b, t, h, j]) - sum(s[i][j] * kv[i] for i in range(dk))) * float(beta[b, t, h])
                     for j in range(dv)]
                s = [[s[i][j] + kv[i] * u[j] for j in range(dv)] for i in range(dk)]
                for j in range(dv):
                    out[b, t, h, j] = sum(s[i][j] * qv[i] for i in range(dk))
            s_out[b, h] = s
    return out, s_out


@pytest.mark.parametrize("with_state", [True, False])
@pytest.mark.parametrize("dk, dv", [(1, 1), (3, 2)])
def test_the_oracle_is_the_recurrence_written_by_hand(dk, dv, with_state):
    """The scalar loop and the token recurrence (`_delta_rule_witness.recurrence`) are two writings of the same
    term-for-term sums: at dk = dv = 1 every sum has one term, so they agree bit for bit. The oracle is the chunked form,
    which sums over the chunk (never term for term): it meets the scalar loop within four float64 ulps of the output's
    magnitude, at every width (numpy's einsum may also fuse a multiply into its add, one rounding fewer)."""
    rng = np.random.default_rng(11)
    B, L, Hk, Hv = 2, 5, 1, 2
    q, k = rng.standard_normal((B, L, Hk, dk)), rng.standard_normal((B, L, Hk, dk))
    v = rng.standard_normal((B, L, Hv, dv))
    g, beta = -np.abs(rng.standard_normal((B, L, Hv))), np.abs(rng.standard_normal((B, L, Hv)))
    state = rng.standard_normal((B, Hv, dk, dv)) if with_state else None
    eps, scale = 1e-6, dk ** -0.5
    out, s = F.delta_rule_oracle(q, k, v, g, beta, state, qk_l2norm=True, eps=eps, scale=scale)()
    want_out, want_s = _by_hand(q, k, v, g, beta, state, eps, scale)
    if dk == dv == 1:
        wit_out, wit_s = recurrence(q, k, v, g, beta, state, qk_l2norm=True, eps=eps, scale=scale)
        assert np.array_equal(wit_out, want_out) and np.array_equal(wit_s, want_s)
    for got, want in ((out, want_out), (s, want_s)):
        assert ulps_of_magnitude(got, want) <= ULPS_BOUND
    # and a wrong reference is not met: the decay dropped moves the output far beyond the bound
    no_decay, _ = _by_hand(q, k, v, np.zeros_like(g), beta, state, eps, scale)
    assert np.abs(out - no_decay).max() > 1e-3 * np.abs(want_out).max()


# ---------------------------------------------------------------------------------------------------------------------
# the key: its cell, its operands, its output
# ---------------------------------------------------------------------------------------------------------------------
VOLTA_KEY = (128, 128, "fp16", "fp16", "fp16", "fp32", "fp32", "fp32", "fp16", "fp32")


def test_a_census_key_is_the_launch_the_op_forms_and_is_drawn_at_its_cell():
    assert LK.gated_delta_rule_launches(128, 128, *(DType.float16,) * 3, DType.float32, DType.float32) \
        == [(LK.GATED_DELTA_RULE, VOLTA_KEY)]
    at = H.gdr_drawn_at(128, 128, "fp16")
    assert at == {"B": 1, "Hk": 16, "Hv": 48, "L": 512}          # the census cell's heads, smallest batch, shortest prompt
    ops = H._ops_gdr("gated_delta_rule_scan_kernel", VOLTA_KEY, list(VOLTA_KEY[2:]), None,
                     lambda i, default="fp16": VOLTA_KEY[2:][i] if i < 8 else default)
    assert [(n, s, d) for n, s, d in ops["inputs"]] == [
        ("q", (1, 512, 16, 128), "fp16"), ("k", (1, 512, 16, 128), "fp16"), ("v", (1, 512, 48, 128), "fp16"),
        ("g", (1, 512, 48), "fp32"), ("beta", (1, 512, 48), "fp32"), ("state", (1, 48, 128, 128), "fp32")]
    assert ops["out"] == ((1, 512, 48, 128), "fp16")
    with pytest.raises(ValueError, match="no cell of the op's census for dk 64"):
        H.gdr_drawn_at(64, 128, "fp16")


def test_the_output_a_key_is_filed_and_judged_under_is_the_scans_output():
    pytest.importorskip("triton")
    from nbxtensor.ops import autotune_certified as C
    from nbxtensor._impl.ops.gated_delta_rule import gated_delta_rule_scan_kernel as tuner
    assert C.output_dtype(tuner, VOLTA_KEY) == "fp16"
    apple = (128, 128, "bf16", "bf16", "bf16", "fp32", "bf16", "fp32", "bf16", "fp32")
    assert C.output_dtype(tuner, apple) == "bf16"


# ---------------------------------------------------------------------------------------------------------------------
# (a) + (b) one key certified end to end on the host; wrong candidates refused
# ---------------------------------------------------------------------------------------------------------------------
class _Cfg:
    def __init__(self, mode):
        self.kwargs, self.num_warps, self.num_stages, self.num_ctas, self.maxnreg = {"MODE": mode}, 1, 1, 1, None

    def all_kwargs(self):
        return {"MODE": self.kwargs["MODE"]}


class _HostScan:
    """The scan kernel on the host, in float32, from the launch's own arguments, writing its output AND its final state
    (as the kernel does at every key: `tl.store(s_out_ptr, ...)` is unconditional): "good" as the kernel computes,
    "no_decay" without exp(g), "interleaved" value head h reading key head h % Hk (not h // GROUPS), "half" writing half
    of v's columns, "state_one" the output exact and ONE element of the final state moved by 1e-3 of the state's largest
    magnitude (within the output's fp16 tolerance, beyond the state's float32 one), "state_always_read" exact with a
    state handed in but reading s_in_ptr even without one (HAS_STATE=False), where it holds no state: garbage."""
    compiles_nothing = True              # runs on the host: no Triton kernel to compile


    def __init__(self, arg_names):
        self.arg_names = arg_names

    def run(self, *args, MODE, **kwargs):
        from nbxtensor.tensor import Tensor
        a = {**dict(zip(self.arg_names, args)), **kwargs}
        q, k, v, g, beta = (F.host_values(a[n]).astype(np.float32) for n in ("q_ptr", "k_ptr", "v_ptr", "g_ptr",
                                                                               "beta_ptr"))
        if a["HAS_STATE"] or MODE == "state_always_read":
            s = F.host_values(a["s_in_ptr"]).astype(np.float32).copy()
        else:                                         # a prompt's first call: the state starts at zero, s_in unread
            s = np.zeros((v.shape[0], v.shape[2], q.shape[3], v.shape[3]), dtype=np.float32)
        groups = int(a["GROUPS"])
        heads = np.arange(v.shape[2])
        heads = heads % q.shape[2] if MODE == "interleaved" else heads // groups
        qn, kn = q[:, :, heads], k[:, :, heads]
        qn = qn / np.sqrt((qn * qn).sum(-1, keepdims=True) + np.float32(a["eps"])) * np.float32(a["scale"])
        kn = kn / np.sqrt((kn * kn).sum(-1, keepdims=True) + np.float32(a["eps"]))
        out = np.empty(v.shape, dtype=np.float32)
        for t in range(v.shape[1]):
            if MODE != "no_decay":
                s *= np.exp(g[:, t])[:, :, None, None]
            u = (v[:, t] - np.einsum("bhkv,bhk->bhv", s, kn[:, t])) * beta[:, t][:, :, None]
            s += np.einsum("bhk,bhv->bhkv", kn[:, t], u)
            out[:, t] = np.einsum("bhkv,bhk->bhv", s, qn[:, t])
        o = a["o_ptr"]
        res = F.host_values(o).copy()
        cols = v.shape[3] // 2 if MODE == "half" else v.shape[3]
        res[..., :cols] = out[..., :cols].astype(res.dtype)
        o.copy_(Tensor.from_numpy(res))
        if MODE == "state_one":
            s[0, 0, 0, 0] += np.float32(1e-3) * np.abs(s).max()
        a["s_out_ptr"].copy_(Tensor.from_numpy(np.ascontiguousarray(s)))


def _profile_in_force(monkeypatch) -> dict:
    """The M4 Pro device file as the one in force, whatever this host resolves: the final state's tolerance is read
    from it (`autotune_screen_rtol.float32`), so the test is the same on a host with no device."""
    from nbxtensor.backend import device_files
    from nbxtensor._impl.ops import _configs
    profile = device_files.describe("apple", "apple_m4_pro")
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: dict(profile))
    return profile


def test_one_key_is_certified_end_to_end_and_a_wrong_candidate_is_refused(monkeypatch):
    pytest.importorskip("triton")
    _profile_in_force(monkeypatch)
    from nbxtensor.ops import autotune_cache as atc
    from nbxtensor._impl.ops import gated_delta_rule as GDR
    tuner = GDR.gated_delta_rule_scan_kernel
    key = (8, 8, "fp16", "fp16", "fp16", "fp32", "fp32", "fp32", "fp16", "fp32")
    monkeypatch.setattr(H, "gdr_drawn_at", lambda dk, dv, v_dt: {"B": 2, "Hk": 2, "Hv": 4, "L": 24})
    made = H.synthesize(LK.GATED_DELTA_RULE, tuner, key, np.random.default_rng(5))
    assert made is not None
    run, oracle_fn, out_name = made
    assert out_name == "o_ptr"

    seen = {}

    def certifying_run(*args, **kwargs):           # the certifier's seam: the launch as the autotuner receives it
        seen["args"], seen["kwargs"] = args, kwargs
    monkeypatch.setattr(tuner, "run", certifying_run)
    run()
    args, kwargs = seen["args"], seen["kwargs"]
    assert atc.key_of(tuner, args, kwargs) == key           # the wrapper forms the census key itself
    assert kwargs["HAS_STATE"] and kwargs["QK_L2NORM"]

    oracle = oracle_fn()
    o_ref = getattr(oracle, "main", oracle)
    assert o_ref.shape == (2, 24, 4, 8) and np.isfinite(o_ref).all() and np.abs(o_ref).max() > 0
    fake = type("T", (), {"arg_names": list(tuner.arg_names), "fn": _HostScan(list(tuner.arg_names))})()
    launch = H.LaunchUnderTest(fake, args, kwargs, out_name, "gated_delta_rule test")
    cfgs = [_Cfg("good"), _Cfg("no_decay"), _Cfg("interleaved"), _Cfg("half")]
    accepted, excluded, unrun = launch.sweep(cfgs, oracle, 2e-2)          # the fp16 screen tolerance of the profiles
    assert [c.kwargs["MODE"] for c, _d, _s in accepted] == ["good"], excluded
    assert accepted[0][1] < 2e-3                                           # an fp16 rounding of the float64 values
    assert [e["config"]["kwargs"]["MODE"] for e in excluded] == ["no_decay", "interleaved", "half"] and not unrun
    assert excluded[-1]["deviation"] == float("inf")                       # the poisoned half: NaN, never credited


# ---------------------------------------------------------------------------------------------------------------------
# (d) the final state is an output: judged at its own dtype's tolerance (ORCH 05/12, ruling 3)
# ---------------------------------------------------------------------------------------------------------------------
def test_a_configuration_that_corrupts_only_the_final_state_is_refused_naming_it(monkeypatch):
    """The scan writes two outputs: o (v's dtype, the key's filed output) and the final state (float32, the next call's
    start). A configuration whose o is exact but whose state is wrong is REFUSED, by the state's name, at the state's
    own tolerance: the device file's `autotune_screen_rtol.float32` (the same table the output's tolerance comes from),
    never the output's fp16 one, which a 1e-3 corruption meets. The faithful configuration is still accepted.
    Seen red on 93e44304: `state_one` accepted (only `o_ptr` was measured)."""
    pytest.importorskip("triton")
    from nbxtensor._impl.ops import gated_delta_rule as GDR
    profile = _profile_in_force(monkeypatch)
    fp32_tol = float(profile["autotune_screen_rtol"]["float32"])
    tuner = GDR.gated_delta_rule_scan_kernel
    key = (8, 8, "fp16", "fp16", "fp16", "fp32", "fp32", "fp32", "fp16", "fp32")
    monkeypatch.setattr(H, "gdr_drawn_at", lambda dk, dv, v_dt: {"B": 2, "Hk": 2, "Hv": 4, "L": 24})
    run, oracle_fn, out_name = H.synthesize(LK.GATED_DELTA_RULE, tuner, key, np.random.default_rng(5))
    seen = {}
    monkeypatch.setattr(tuner, "run", lambda *args, **kwargs: seen.update(args=args, kwargs=kwargs))
    run()
    oracle = oracle_fn()
    fake = type("T", (), {"arg_names": list(tuner.arg_names), "fn": _HostScan(list(tuner.arg_names))})()
    launch = H.LaunchUnderTest(fake, seen["args"], seen["kwargs"], out_name, "gated_delta_rule test")
    accepted, excluded, unrun = launch.sweep([_Cfg("good"), _Cfg("state_one")], oracle, 2e-2)
    assert [c.kwargs["MODE"] for c, _d, _s in accepted] == ["good"], excluded
    assert not unrun and [e["config"]["kwargs"]["MODE"] for e in excluded] == ["state_one"]
    refused = excluded[0]
    assert refused["output"] == "s_out_ptr" and refused["tolerance"] == fp32_tol
    assert fp32_tol < refused["deviation"] < 2e-2                     # beyond the state's tolerance, within o's


# ---------------------------------------------------------------------------------------------------------------------
# (e) the call without a state is proven too (ORCH 05/12, condition M2): a request's first prefill launches it
# ---------------------------------------------------------------------------------------------------------------------
def test_a_configuration_wrong_only_without_a_state_is_refused_naming_that_variant(monkeypatch):
    """The engine launches the scan WITHOUT a state on a request's first prefill (no state stored yet: the wrapper's
    `state=None`, HAS_STATE=False, its s_in_ptr the state-out buffer) and WITH one on every later call; HAS_STATE is a
    constexpr outside the key, so the configuration certified with a state is served without one. Every candidate is
    therefore also launched as the wrapper launches it without a state and judged against the oracle from zeros: a
    configuration exact with a state but reading s_in_ptr without one (the poisoned state-out buffer: NaN) is REFUSED,
    naming the variant; the faithful one is still accepted, its time the call with a state (the token step's).
    Seen red on f2718ee2: `state_always_read` accepted (only the call with a state was launched)."""
    pytest.importorskip("triton")
    from nbxtensor._impl.ops import gated_delta_rule as GDR
    _profile_in_force(monkeypatch)
    tuner = GDR.gated_delta_rule_scan_kernel
    key = (8, 8, "fp16", "fp16", "fp16", "fp32", "fp32", "fp32", "fp16", "fp32")
    monkeypatch.setattr(H, "gdr_drawn_at", lambda dk, dv, v_dt: {"B": 2, "Hk": 2, "Hv": 4, "L": 24})
    run, oracle_fn, out_name = H.synthesize(LK.GATED_DELTA_RULE, tuner, key, np.random.default_rng(5))
    seen = {}
    monkeypatch.setattr(tuner, "run", lambda *args, **kwargs: seen.update(args=args, kwargs=kwargs))
    run()
    assert seen["kwargs"]["HAS_STATE"]                       # the launch timed and filed: the call with a state
    oracle = oracle_fn()
    fake = type("T", (), {"arg_names": list(tuner.arg_names), "fn": _HostScan(list(tuner.arg_names))})()
    launch = H.LaunchUnderTest(fake, seen["args"], seen["kwargs"], out_name, "gated_delta_rule test")
    accepted, excluded, unrun = launch.sweep([_Cfg("good"), _Cfg("state_always_read")], oracle, 2e-2)
    assert [c.kwargs["MODE"] for c, _d, _s in accepted] == ["good"], excluded
    assert not unrun and [e["config"]["kwargs"]["MODE"] for e in excluded] == ["state_always_read"]
    refused = excluded[0]
    assert refused["variant"] == "no state" and refused["output"] == "o_ptr"
    assert refused["deviation"] == float("inf")                   # the poisoned state read: NaN, never credited
