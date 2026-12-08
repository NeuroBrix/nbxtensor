"""An autotuned kernel under `@triton.heuristics` is compiled in the run's worker under the compile bound, with the
constexprs its heuristics add, exactly the launch the parent then runs. Before, the screen handed `precompile` the
heuristics wrapper, which has no `params`: read as a test's stand-in, every candidate (softmax's, on a cold lse case)
compiled in-process with no bound and nothing said. Every autotuned kernel that wears the decorator is checked
(softmax, layer norm, rms norm), and an object that holds no kernel at all is refused by name, never skipped. Host
only: the worker's side is stubbed, the handing is checked."""

import pytest
import triton
import triton.language as tl

from nbxtensor.backend import compile_bound as CB
from nbxtensor._impl.ops.layernorm import layer_norm_forward_kernel
from nbxtensor._impl.ops.rmsnorm import rms_norm_forward_kernel
from nbxtensor._impl.ops.softmax import softmax_forward_kernel


@pytest.fixture
def asked(monkeypatch):
    seen = []
    monkeypatch.setattr(CB, "bound_s", lambda: 120.0)
    monkeypatch.setattr(CB, "_named", lambda kernel: True)
    monkeypatch.setattr(CB, "_compile_in", lambda where, kernel, args, kwargs, bound: seen.append((kernel, kwargs)))
    return seen


@pytest.mark.parametrize("tuner", [softmax_forward_kernel, layer_norm_forward_kernel, rms_norm_forward_kernel],
                         ids=["softmax", "layer_norm", "rms_norm"])
def test_an_autotuned_kernel_reaches_the_worker_as_its_jit_function_with_its_block(asked, tuner):
    wrapper = tuner.fn                                     # what the screen hands on: the autotuner's fn
    assert not hasattr(wrapper, "params")                  # the heuristics wrapper, not the kernel
    names = wrapper.arg_names
    args = tuple(300 if n == "feat_dim" else 0 for n in names[:names.index("feat_dim") + 1])
    CB.precompile(wrapper, args, {"num_warps": 4})
    (kernel, kwargs), = asked
    assert kernel is wrapper.fn and hasattr(kernel, "params")
    assert kwargs == {"num_warps": 4, "BLOCK_SIZE_FEAT": 512}


@triton.heuristics({"B": lambda a: a["n"] * 2})
@triton.heuristics({"A": lambda a: a["n"] + 1})
@triton.jit
def _two_layers(x_ptr, n, A: tl.constexpr, B: tl.constexpr):
    pass


def test_stacked_wrappers_each_add_their_constexpr_in_launch_order(asked):
    CB.precompile(_two_layers, (0, 7), {})
    (kernel, kwargs), = asked
    assert hasattr(kernel, "params") and kwargs == {"B": 14, "A": 8}


def test_an_object_that_holds_no_kernel_is_refused_by_name(asked):
    class StandIn:
        def run(self, *a, **k):
            pass
    with pytest.raises(CB.CompileTargetUnknown, match="asked of a StandIn, which holds no Triton kernel"):
        CB.precompile(StandIn(), (), {})
    assert asked == []


def test_the_screen_and_the_certifier_raise_the_refusal_never_count_it_unrun():
    import inspect
    from nbxtensor.backend import launcher
    from nbxtensor.ops import autotune_harness
    src = inspect.getsource(launcher)
    window = src[src.index("precompile(tuner.fn, args"):][:1200]
    assert window.index("except CompileTargetUnknown:\n            raise") < window.index("except Exception:")
    src = inspect.getsource(autotune_harness)
    window = src[src.index("CB.precompile(self.tuner.fn, self.args"):][:1200]
    assert window.index("CB.CompileTargetUnknown):\n                raise") < window.index("except Exception as exc:")


def test_a_host_stand_in_that_says_so_compiles_nothing(asked):
    class HostOnly:
        compiles_nothing = True
    CB.precompile(HostOnly(), (), {})
    assert asked == []


class _Config:
    def __init__(self, **kw):
        self.kw = kw

    def all_kwargs(self):
        return dict(self.kw)


def test_the_timer_compiles_each_candidate_under_the_bound_before_timing_it(asked):
    from nbxtensor.ops import autotune_refusals as R
    timed = []
    tuner = type("T", (), {"fn": softmax_forward_kernel.fn})()
    names = tuner.fn.arg_names
    args = tuple(300 if n == "feat_dim" else 0 for n in names[:names.index("feat_dim") + 1])
    out = R._bounded_bench(lambda t, *a, config, **k: timed.append(config) or [1.0], tuner, args,
                           _Config(BLOCK_SIZE_BATCH=2, num_warps=4), {})
    assert out == [1.0] and len(timed) == 1
    (kernel, kwargs), = asked
    assert kernel is tuner.fn.fn and kwargs == {"BLOCK_SIZE_BATCH": 2, "num_warps": 4, "BLOCK_SIZE_FEAT": 512}


def test_a_candidate_whose_compile_did_not_end_is_never_timed(monkeypatch):
    from nbxtensor.ops import autotune_refusals as R

    def unbounded(kernel, args, kwargs):
        raise CB.CompileUnbounded("k BLOCK=1: the candidate's compile did not end within 120 s")
    monkeypatch.setattr(CB, "precompile", unbounded)
    timed = []
    out = R._bounded_bench(lambda *a, **k: timed.append(1), type("T", (), {"fn": None})(), (), _Config(), {})
    assert timed == [] and all(x == float("inf") for x in out)


def test_a_compile_asked_twice_in_a_process_asks_the_worker_once(monkeypatch, tmp_path):
    monkeypatch.setattr(CB, "_SETTLED", {})
    monkeypatch.setattr(CB, "compile_worker", lambda: None)    # never reached: `_ask_worker` is stood in
    asks = []
    monkeypatch.setattr(CB, "_ask_worker", lambda *a: asks.append(1))
    kernel = softmax_forward_kernel.fn.fn
    for _ in range(2):
        CB._compile_in(str(tmp_path), kernel, (0, 0, 300), {"BLOCK_SIZE_FEAT": 512}, 120.0)
    assert asks == [1]

    def unbounded(*a):
        asks.append(2)
        raise CB.CompileUnbounded("did not end")
    monkeypatch.setattr(CB, "_ask_worker", unbounded)
    for _ in range(2):
        with pytest.raises(CB.CompileUnbounded):
            CB._compile_in(str(tmp_path), kernel, (0, 0, 301), {"BLOCK_SIZE_FEAT": 512}, 120.0)
    assert asks == [1, 2]                          # an overrun is never waited on twice


def test_the_screen_then_the_timer_of_one_candidate_make_one_worker_job(monkeypatch, tmp_path):
    """One candidate asked by the screen (`{**meta, **config.all_kwargs()}`, as `_screen_configs` asks) and then by
    Triton's timer (`_bounded_bench(original, tuner, args, config, kwargs)`, as the installed `_bench` asks) is ONE
    compile job in the worker: the second ask is answered by the memo, whatever the heuristics wrapper adds."""
    from nbxtensor.ops import autotune_refusals as R
    monkeypatch.setattr(CB, "_SETTLED", {})
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(CB, "bound_s", lambda: 120.0)
    jobs = []
    monkeypatch.setattr(CB, "_ask_worker", lambda where, kernel, kwargs, *a: jobs.append(dict(kwargs)))
    tuner = softmax_forward_kernel                  # the Autotuner; its .fn is the heuristics wrapper
    names = tuner.fn.arg_names
    args = tuple(300 if n == "feat_dim" else 0 for n in names[:names.index("feat_dim") + 1])
    meta = {}
    config = triton.Config({"BLOCK_SIZE_BATCH": 4}, num_warps=4)
    CB.precompile(tuner.fn, args, {**meta, **config.all_kwargs()})                    # the screen
    timed = R._bounded_bench(lambda *a, **k: [1.0], tuner, args, config, meta)          # the timer
    assert timed == [1.0] and len(jobs) == 1, jobs
