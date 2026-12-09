"""The three kernels of the chunked gated delta rule are certifiable: the harness synthesises each census key
(`autotune_harness.synthesize`, its `_gdr_chunked` family) through the op's own chunked wrapper, and judges every
candidate against the kernel's own STAGE in float64 from the launch's own operands (`launch_oracle`, the screen's
entries `screen_oracle.ORACLES`), every buffer it writes. Before, the table had no family for them and the library's
certifier stopped on "no synthesizer for ...gated_delta_rule_chunk_*_kernel".

- Each census key is the launch the wrapper forms, drawn at its census cell, filed under the screen's main output.
- One call certified end to end on the host: the three launches intercepted where the certifier intercepts them
  (`tuner.run`), host stand-ins swept through `LaunchUnderTest`: the faithful one accepted; one that writes half of
  the main output, one wrong only in another buffer it writes, and (state kernel) one wrong only without a state,
  REFUSED, each naming what it got wrong.

Host stand-ins: no kernel is compiled or launched (Triton is imported for the tuners' names)."""
from __future__ import annotations

import numpy as np
import pytest

from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import autotune_harness as H
from nbxtensor.ops import launch_keys as LK
from nbxtensor.ops.oracles import fp64 as F

pytest.importorskip("triton")
from nbxtensor._impl.ops import gated_delta_rule_chunked as G  # noqa: E402
from nbxtensor._impl.ops import screen_oracle as S             # noqa: E402

#: the three kernels by the identity each declares, and their tuners
KERNELS = ("gated_delta_rule_chunked.prepare", "gated_delta_rule_chunked.state", "gated_delta_rule_chunked.output")
_TUNERS = dict(zip(KERNELS, (G.gated_delta_rule_chunk_prepare_kernel, G.gated_delta_rule_chunk_state_kernel,
                             G.gated_delta_rule_chunk_output_kernel)))


def _tuner(short):
    return _TUNERS[short]


@pytest.mark.parametrize("dt", [DType.float32, DType.float16, DType.bfloat16])
def test_every_census_key_is_synthesised_at_its_cell_and_filed_under_the_screens_output(dt):
    launches = LK.gated_delta_rule_chunked_launches(128, 128, dt, dt, dt, DType.float32, dt)
    assert [q for q, _ in launches] == list(KERNELS)
    for qual, key in launches:
        short = qual
        made = H.synthesize(qual, _tuner(short), key, np.random.default_rng(1), values=False)
        assert made is not None, f"no synthesis for {short}"
        assert made[2] == S.ORACLES[short][1]
        assert made[1] is None                                       # values=False: arguments only


class _Cfg:
    def __init__(self, mode):
        self.kwargs, self.num_warps, self.num_stages, self.num_ctas, self.maxnreg = {"MODE": mode}, 1, 1, 1, None

    def all_kwargs(self):
        return {"MODE": self.kwargs["MODE"]}


def _write(buf, ref):
    from nbxtensor.tensor import Tensor
    host = F.host_values(buf)
    buf.copy_(Tensor.from_numpy(np.ascontiguousarray(ref.astype(host.dtype))))


class _HostStage:
    """One chunked kernel on the host: it writes its float64 stage (the screen's entry) from the launch's own
    arguments, at each buffer's dtype. "good" as the kernel; "half" the main output's second half left unwritten;
    "other_one" one element of ANOTHER buffer it writes moved by 1e-3 of its magnitude (beyond float32's tolerance);
    "always_read" (state kernel) reading s_in_ptr even without a state, where it holds no state."""

    compiles_nothing = True                  # writes host buffers: no Triton kernel to compile under the bound

    def __init__(self, short):
        self.short, self.arg_names = short, list(_tuner(short).arg_names)

    def run(self, *args, MODE="good", **kwargs):
        named = {**dict(zip(self.arg_names, args)), **kwargs}
        if MODE == "always_read":
            named["HAS_STATE"] = True
        fn, main = S.ORACLES[self.short]
        refs = fn(named)
        refs = refs if isinstance(refs, dict) else {main: refs}
        for name, ref in refs.items():
            ref = ref.copy()
            if name == main and MODE == "half":
                cur = F.host_values(named[name]).astype(np.float64).reshape(-1)
                flat = ref.reshape(-1)
                flat[flat.size // 2:] = cur[flat.size // 2:]
            if name != main and MODE == "other_one":
                ref.reshape(-1)[0] += 1e-3 * max(np.abs(ref).max(), 1.0)
            _write(named[name], ref)


@pytest.fixture
def one_call(monkeypatch):
    """The fp16 census call at a small cell, its three launches intercepted (`tuner.run`) and run by the faithful
    stand-ins, as on a card the chosen configurations would: {kernel: (qual, key, args, kwargs, synthesized)}."""
    from nbxtensor.backend import device_files
    from nbxtensor._impl.ops import _configs
    from nbxtensor.ops import autotune_cache as atc
    profile = device_files.describe("apple", "apple_m4_pro")
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: dict(profile))
    monkeypatch.setattr(H, "gdr_drawn_at", lambda dk, dv, v_dt: {"B": 1, "Hk": 2, "Hv": 4, "L": 40})
    dt = DType.float16
    launches = LK.gated_delta_rule_chunked_launches(8, 8, dt, dt, dt, DType.float32, dt)
    seen = {}
    for qual, _key in launches:
        short = qual
        stage = _HostStage(short)

        def run(*args, _short=short, _stage=stage, **kwargs):
            seen[_short] = (args, kwargs)
            _stage.run(*args, **{k: v for k, v in kwargs.items() if k != "grid"})
        monkeypatch.setattr(_tuner(short), "run", run)
    qual0, key0 = launches[0]
    run_call, _oracle_fn, _out = H.synthesize(qual0, _tuner(qual0), key0, np.random.default_rng(5))
    run_call()
    out = {}
    for qual, key in launches:
        short = qual
        args, kwargs = seen[short]
        assert tuple(atc.key_of(_tuner(short), args, kwargs)) == key          # the wrapper forms the census key
        out[short] = (qual, key, args, kwargs, H.synthesize(qual, _tuner(short), key, np.random.default_rng(5)))
    return out


def _sweep(one_call, short, modes):
    qual, key, args, kwargs, made = one_call[short]
    tuner = _tuner(short)
    tuner.nargs = dict(zip(tuner.arg_names, args))                            # as the certifier's interception sets
    oracle = H.launch_oracle(qual, tuner, kwargs, None)
    assert oracle is not None, f"{short}: no reference from the launch's operands"
    fake = type("T", (), {"arg_names": list(tuner.arg_names), "fn": _HostStage(short),
                          "restore_value": list(getattr(tuner, "restore_value", None) or [])})()
    launch = H.LaunchUnderTest(fake, args, kwargs, made[2], f"{short} test")
    return launch.sweep([_Cfg(m) for m in modes], oracle, 2e-2)


@pytest.mark.parametrize("short", KERNELS)
def test_the_faithful_stage_is_accepted_and_half_a_main_output_refused(one_call, short):
    accepted, excluded, unrun = _sweep(one_call, short, ["good", "half"])
    assert [c.kwargs["MODE"] for c, _d, _s in accepted] == ["good"], excluded
    assert [e["config"]["kwargs"]["MODE"] for e in excluded] == ["half"] and not unrun


@pytest.mark.parametrize("short", KERNELS[:2])
def test_a_wrong_other_buffer_is_refused_naming_it(one_call, short):
    accepted, excluded, _unrun = _sweep(one_call, short, ["good", "other_one"])
    assert [c.kwargs["MODE"] for c, _d, _s in accepted] == ["good"], excluded
    assert excluded and excluded[0]["config"]["kwargs"]["MODE"] == "other_one"
    assert excluded[0].get("output") not in (None, S.ORACLES[short][1])     # named: another buffer than the main one


def test_the_state_kernel_wrong_only_without_a_state_is_refused_naming_that_variant(one_call):
    short = "gated_delta_rule_chunked.state"
    assert one_call[short][3]["HAS_STATE"]
    accepted, excluded, _unrun = _sweep(one_call, short, ["good", "always_read"])
    assert [c.kwargs["MODE"] for c, _d, _s in accepted] == ["good"], excluded
    assert excluded and "no state" in str(excluded[0])


def test_an_unreadable_launch_is_refused_by_name(one_call):
    qual, key, *_rest, made = one_call["gated_delta_rule_chunked.output"]
    with pytest.raises(RuntimeError, match="could not be read: not certified"):
        made[1]()


@pytest.mark.parametrize("dt", [DType.float16, DType.bfloat16])
@pytest.mark.parametrize("short", KERNELS)
def test_each_kernel_s_own_synthesis_forms_its_own_key(monkeypatch, short, dt):
    """The call drawn for a kernel's key is the call whose launch of THAT kernel carries that key (the certifier
    refuses any other as an unreachable census key): the cell's dtype is read at the right tag of each key."""
    from nbxtensor.ops import autotune_cache as atc
    monkeypatch.setattr(H, "gdr_drawn_at", lambda dk, dv, v_dt: {"B": 1, "Hk": 2, "Hv": 4, "L": 40})
    seen = {}
    for other in KERNELS:
        monkeypatch.setattr(_tuner(other), "run", lambda *a, _s=other, **kw: seen.__setitem__(_s, (a, kw)))
    launches = dict((q, (q, key)) for q, key in
                    LK.gated_delta_rule_chunked_launches(8, 8, dt, dt, dt, DType.float32, dt))
    qual, key = launches[short]
    run, _oracle, _out = H.synthesize(qual, _tuner(short), key, np.random.default_rng(3))
    run()
    args, kwargs = seen[short]
    assert tuple(atc.key_of(_tuner(short), args, kwargs)) == key
