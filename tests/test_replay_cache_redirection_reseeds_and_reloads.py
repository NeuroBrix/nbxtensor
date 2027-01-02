"""Device-free tests for replay cache directory redirection in the same process.

The contract of `autotune_cache._dir()` is dynamic: redirecting `NEUROBRIX_REPLAY_CACHE` or calling
`set_replay_cache_dir(...)` after import takes effect immediately for subsequent `_stored()`, `seed_late()`,
`_configs._seed()`, `capture()` and `forget()` calls, without leaking entries from the previous directory.
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from _library_path import child_env
from nbxtensor._impl.ops import _configs as C
from nbxtensor.ops import autotune_cache as A
from nbxtensor.ops import autotune_certified as Cert


def _write_artifact(directory, entries):
    from nbxtensor.ops.autotune_certified import BITS_EPOCH

    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"autotune_configs_test-arch-testgen-e{BITS_EPOCH}.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def _cfg_dict(block: int) -> dict:
    return {"kwargs": {"BLOCK": block}, "num_warps": 4, "num_stages": 2, "num_ctas": 1, "maxnreg": None}


def _tuner(qual: str, blocks=(32, 64, 128)):
    configs = [SimpleNamespace(kwargs={"BLOCK": b}, num_warps=4, num_stages=2) for b in blocks]
    return SimpleNamespace(configs=configs, cache={}, __kernel_name__=qual)


@pytest.fixture
def isolated_replay(monkeypatch):
    """Deterministic artifact naming and clean in-memory cache state restored after each test."""
    monkeypatch.setattr(A, "arch_fingerprint", lambda: "test-arch")
    monkeypatch.setattr(A, "_generator_tag", lambda: "testgen")
    monkeypatch.setattr(A, "_STORED", [None])
    monkeypatch.setattr(A, "_STORED_PATH", [None])
    monkeypatch.setattr(A, "_STORED_BY_QUAL", [None])
    monkeypatch.setattr(A, "_STORED_BY_QUAL_SRC", [None])
    monkeypatch.setattr(A, "config_from_dict", lambda d: ("cfg", d["kwargs"]["BLOCK"]))
    monkeypatch.setattr(A, "qual_of", lambda at: getattr(at, "__kernel_name__", None))
    monkeypatch.setattr(A, "_certified_depths", lambda: ())
    monkeypatch.setattr(C, "_safe_num_stages", lambda n: n)
    A.set_replay_cache_dir(None)
    noted = []
    overridden = []
    monkeypatch.setattr(Cert, "note_local", lambda n: noted.append(n))
    monkeypatch.setattr(Cert, "override_seeded", lambda tuners=None: overridden.append(tuners) or 0)
    try:
        yield SimpleNamespace(noted=noted, overridden=overridden)
    finally:
        A.set_replay_cache_dir(None)


def test_redirect_from_populated_dir_to_empty_dir_does_not_leak_entries(tmp_path, monkeypatch, isolated_replay):
    """Switching NEUROBRIX_REPLAY_CACHE from populated dir A to empty dir B reloads _stored() as {}."""
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    dir_b.mkdir()
    _write_artifact(
        dir_a,
        {
            f"test.t1::{(64, 'fp16')!r}": _cfg_dict(32),
            f"test.t2::{(16777216, 8, 'fp16', 'fp32')!r}": _cfg_dict(64),
        },
    )

    t1 = _tuner("test.t1")
    t2 = _tuner("test.t2")

    # 1. First tuner loads dir A into _STORED[0] (which also holds an entry for t2).
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(dir_a))
    C._seed(t1)
    assert t1.cache == {(64, "fp16"): ("cfg", 32)}
    assert t1._nbx_seeded is True
    assert t1._nbx_seeded_dir == str(dir_a)
    assert A._STORED_PATH[0] == A._artifact_path()

    # 2. Redirect to empty dir B and clear t2.cache: neither C._seed nor seed_late may leak dir A into t2.
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(dir_b))
    t2.cache.clear()
    C._seed(t2)
    assert t2.cache == {}
    assert t2._nbx_seeded is True
    assert t2._nbx_seeded_dir == str(dir_b)
    assert A.seed_late(t2) == 0
    assert t2.cache == {}

    # 3. Switching back to dir A reloads A and seeds t2 on demand.
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(dir_a))
    C._seed(t2)
    assert t2.cache == {(16777216, 8, "fp16", "fp32"): ("cfg", 64)}
    assert t2._nbx_seeded_dir == str(dir_a)


@pytest.mark.parametrize("via", ["env", "setter_path", "setter_callable"])
def test_redirect_same_tuner_from_dir_a_to_dir_c_reseeds_and_keeps_fast_path(
    tmp_path, monkeypatch, isolated_replay, via
):
    """A tuner already seeded on dir A reseeds when redirected to dir C, then fast-paths on C."""
    dir_a = tmp_path / "dir_a"
    dir_c = tmp_path / "dir_c"
    _write_artifact(dir_a, {f"test.t1::{(128, 'fp16')!r}": _cfg_dict(32)})
    _write_artifact(dir_c, {f"test.t1::{(128, 'fp16')!r}": _cfg_dict(128)})

    t1 = _tuner("test.t1")
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(dir_a))
    C._seed(t1)
    assert t1.cache == {(128, "fp16"): ("cfg", 32)}
    assert t1._nbx_seeded is True
    assert t1._nbx_seeded_dir == str(dir_a)
    assert len(isolated_replay.overridden) == 1

    # Clear cache and redirect to dir C using the parametrized mechanism.
    t1.cache.clear()
    if via == "env":
        monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(dir_c))
    elif via == "setter_path":
        A.set_replay_cache_dir(dir_c)
    else:
        active = [dir_c]
        A.set_replay_cache_dir(lambda: active[0])

    C._seed(t1)
    assert t1._nbx_seeded is True
    assert t1._nbx_seeded_dir == str(dir_c)
    assert t1.cache == {(128, "fp16"): ("cfg", 128)}
    assert len(isolated_replay.overridden) == 2
    assert isolated_replay.noted == [1, 1]

    # Second call on dir C without changing directory must short-circuit on the fast-path.
    seed_calls = []
    real_seed_late = A.seed_late
    monkeypatch.setattr(A, "seed_late", lambda at: (seed_calls.append(at), real_seed_late(at))[1])
    C._seed(t1)
    assert seed_calls == []
    assert len(isolated_replay.overridden) == 2


def test_manual_nbx_seeded_without_dir_still_short_circuits_and_cache_is_never_cleared(
    tmp_path, monkeypatch, isolated_replay
):
    """Manual `_nbx_seeded = True` without `_nbx_seeded_dir` short-circuits; redirection never clears `tuned.cache`."""
    dir_a = tmp_path / "dir_a"
    dir_c = tmp_path / "dir_c"
    _write_artifact(dir_a, {"test.manual::(64,)": _cfg_dict(32)})
    _write_artifact(dir_c, {"test.keep::(256,)": _cfg_dict(128)})
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(dir_a))

    manual = _tuner("test.manual")
    manual._nbx_seeded = True
    C._seed(manual)
    assert manual.cache == {}
    assert A.seed_late(manual) == 0
    assert isolated_replay.overridden == []

    # Redirection adds missing keys from dir C without erasing an entry already placed in `tuned.cache`.
    keep = _tuner("test.keep")
    C._seed(keep)
    assert keep._nbx_seeded_dir == str(dir_a)
    keep.cache[(999,)] = ("explicit", 999)
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(dir_c))
    C._seed(keep)
    assert keep.cache[(999,)] == ("explicit", 999)
    assert keep.cache[(256,)] == ("cfg", 128)


def test_forget_and_capture_respect_stored_path_isolation(tmp_path, monkeypatch, isolated_replay):
    """`forget()` does not mutate `_STORED[0]` of another path; `capture()` updates `_STORED[0]` only for its path."""
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    key = (16, "fp16")
    entry_name = f"test.iso::{key!r}"
    path_a = _write_artifact(dir_a, {entry_name: _cfg_dict(32)})
    path_b = _write_artifact(dir_b, {entry_name: _cfg_dict(64)})

    # Load dir A into _STORED[0].
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(dir_a))
    stored_a = A._stored()
    assert entry_name in stored_a
    assert A._STORED_PATH[0] == str(path_a)

    # Switch to dir B WITHOUT calling _stored(), then forget(key) on B:
    # B's file on disk loses the key, while _STORED[0] (still bound to path_a) must NOT be mutated.
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(dir_b))
    assert A.forget("test.iso", key) is True
    assert entry_name not in json.loads(path_b.read_text(encoding="utf-8"))
    assert entry_name in stored_a
    assert entry_name in A._STORED[0]
    assert entry_name in json.loads(path_a.read_text(encoding="utf-8"))

    # Capture a new key into dir B while _STORED[0] is still bound to path_a:
    # dir B's file gets the entry, while _STORED[0] (bound to path_a) is untouched.
    new_key = (32, "fp16")
    new_name = f"test.iso::{new_key!r}"
    fake_cfg = SimpleNamespace(kwargs={"BLOCK": 128}, num_warps=4, num_stages=2, num_ctas=1, maxnreg=None)
    t_cap = SimpleNamespace(cache={new_key: fake_cfg}, __kernel_name__="test.iso")
    monkeypatch.setattr(A, "_autotuners", lambda: iter([("test.iso", t_cap)]))
    assert A.capture() == 1
    assert new_name in json.loads(path_b.read_text(encoding="utf-8"))
    assert new_name not in A._STORED[0]
    assert A._STORED_PATH[0] == str(path_a)

    # Now load dir B into _STORED[0], capture another key on the SAME path, and verify _STORED[0] updates in place.
    assert new_name in A._stored()
    assert A._STORED_PATH[0] == str(path_b)
    third_key = (64, "fp16")
    third_name = f"test.iso::{third_key!r}"
    t_cap.cache[third_key] = fake_cfg
    assert A.capture() == 1
    assert third_name in A._STORED[0]
    assert third_name in A._stored()

    # Forgetting on the SAME path removes from both disk and _STORED[0] and invalidates _STORED_BY_QUAL.
    assert A._stored_by_qual()["test.iso"]
    assert A.forget("test.iso", third_key) is True
    assert third_name not in A._STORED[0]
    assert A._STORED_BY_QUAL[0] is None
    assert third_name not in json.loads(path_b.read_text(encoding="utf-8"))


def test_direct_seed_late_reseeds_when_directory_changes(tmp_path, monkeypatch, isolated_replay):
    """Calling `autotune_cache.seed_late()` directly (without `_configs._seed`) reseeds on directory change."""
    dir_a = tmp_path / "dir_a"
    dir_c = tmp_path / "dir_c"
    _write_artifact(dir_a, {f"test.direct::{(64, 'fp16')!r}": _cfg_dict(32)})
    _write_artifact(dir_c, {f"test.direct::{(64, 'fp16')!r}": _cfg_dict(128)})

    t = _tuner("test.direct")
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(dir_a))
    assert A.seed_late(t) == 1
    assert t.cache == {(64, "fp16"): ("cfg", 32)}
    assert t._nbx_seeded is True
    assert t._nbx_seeded_dir == str(dir_a)
    assert A.seed_late(t) == 0

    t.cache.clear()
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(dir_c))
    assert A.seed_late(t) == 1
    assert t.cache == {(64, "fp16"): ("cfg", 128)}
    assert t._nbx_seeded is True
    assert t._nbx_seeded_dir == str(dir_c)


def test_seed_then_redirect_and_failing_dir_callable_in_seed(tmp_path, monkeypatch, isolated_replay):
    """`seed()` sets `_nbx_seeded_dir`, switching dirs reseeds on `_seed()`, and a failing callable passed to
    `set_replay_cache_dir` is ignored by `_seed()` instead of crashing kernel launch."""
    dir_a = tmp_path / "dir_a"
    dir_b = tmp_path / "dir_b"
    _write_artifact(dir_a, {f"test.bulk::{(64, 'fp16')!r}": _cfg_dict(32)})
    _write_artifact(dir_b, {f"test.bulk::{(64, 'fp16')!r}": _cfg_dict(128)})

    t = _tuner("test.bulk")
    monkeypatch.setattr(A, "_autotuners", lambda: iter([("test.bulk", t)]))
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(dir_a))

    assert A.seed() == 1
    assert t.cache == {(64, "fp16"): ("cfg", 32)}
    assert t._nbx_seeded is True
    assert t._nbx_seeded_dir == str(dir_a)

    # Switching directory after bulk seed() reseeds on C._seed(t)
    t.cache.clear()
    monkeypatch.setenv("NEUROBRIX_REPLAY_CACHE", str(dir_b))
    C._seed(t)
    assert t.cache == {(64, "fp16"): ("cfg", 128)}
    assert t._nbx_seeded_dir == str(dir_b)

    # A failing set_replay_cache_dir callable must never crash C._seed(t)
    def _broken_dir():
        raise OSError("transient cache dir error")

    A.set_replay_cache_dir(_broken_dir)
    C._seed(t)
    assert t.cache == {(64, "fp16"): ("cfg", 128)}
    assert t._nbx_seeded is True


def test_a_shape_whose_first_call_sweeps_is_served_by_its_native_plan_from_the_third_call(needs_device, tmp_path):
    """On a card, with an empty replay folder: the first product of a new shape runs its autotune sweep, whose many
    launches are not the operation's; the second call is the one recorded, and the plan it leaves in the native
    OP_CACHE serves the third. Counted as the operation's own launches, the sweep would put the shape in `_OP_NO_PLAN`
    and every later call would go through Python."""
    body = """
        import numpy as np
        import nbxtensor as nt
        from nbxtensor.backend import launcher as L
        from nbxtensor.functional import linear as F

        registered, swept, served = [], [], []
        register = L._NATIVE.register_op_plan
        L._NATIVE.register_op_plan = lambda *a, **k: (registered.append(a[0]), register(*a, **k))[1]
        note = L._note_autotune_sweep
        L._note_autotune_sweep = lambda *a, **k: (swept.append(1), note(*a, **k))[1]

        rng = np.random.default_rng(4331)
        rows, inner, cols = 37, 389, 733         # under 64 rows a V100's matrix unit, which has nothing to sweep, stays out
        a = rng.integers(-8, 9, (rows, inner)).astype(np.float32)
        b = rng.integers(-8, 9, (inner, cols)).astype(np.float32)
        x, y = nt.tensor(a, device=0), nt.tensor(b, device=0)
        nt.memory.release_cached()

        class Spy:                               # the native door, its answers recorded; everything else as it is
            def __getattr__(self, name):
                real = getattr(L._NATIVE, name)
                if name != "op_matmul_fast":
                    return real
                def door(*args):
                    got = real(*args)
                    served.append(got is not None)
                    return got
                return door
        F._init_fast()
        F._NATIVE = Spy()

        epochs = [L._AUTOTUNE_SWEEP_EPOCH]
        for call in range(3):
            got = nt.matmul(x, y).numpy()
            epochs.append(L._AUTOTUNE_SWEEP_EPOCH)
            assert np.array_equal(got, a @ b), call          # integers below 2^24: the product is exact in fp32
            planless = [k for k in (*L._OP_NO_PLAN, *L._OP_NO_PLAN_TRIES) if k[0] == 3]
            print("CALL", call + 1, "sweep epoch", epochs[-1], "served", served, "registered", registered, planless)
            assert planless == []
        assert epochs[1] > epochs[0], "the first call ran no sweep: the shape is not new"
        assert epochs[3] == epochs[2] == epochs[1]
        assert registered == [3]
        assert served == [False, False, True]
        print("PLANNED")
    """
    # The certified directory off: a shape it serves on this card never sweeps.
    env = child_env(NEUROBRIX_REPLAY_CACHE=str(tmp_path / "replay"), TRITON_CACHE_DIR=str(tmp_path / "triton"),
                    NBX_AUTOTUNE_CERTIFIED="off")
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(body)], env=env, capture_output=True, text=True,
                       timeout=900)
    print(r.stdout[-3000:])
    assert r.returncode == 0 and "PLANNED" in r.stdout, r.stdout[-1500:] + r.stderr[-3000:]
