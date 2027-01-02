"""The CPU pool's split-threshold search is bounded by the call that asks it, and by a time the application gives.

- The search probes only sizes up to the call's own `n`: where splitting never wins it stops there (the work runs
  inline and the kind is remembered as inline up to `n`), and a later, larger call resumes from the next size. The
  probe's memory is then bounded by work the caller already holds; it used to grow to 2^26 positions (16-32 GiB for the
  host decode partial) on a host where splitting never wins.
- A search with no bound is refused by name.
- `set_probe_seconds(s)` caps the whole search of a kind; there is no library default number. On the cap the search
  stops and the bound reached is kept.
- A threshold this process measured is handed once to the application's observer (`on_measured`), so the
  application can store it and give it back with `set_split_threshold` in the next process; the library writes nothing.
"""
import subprocess
import sys
import textwrap
import time
from types import SimpleNamespace

import pytest

from nbxtensor.backend.cpu import pool as P


@pytest.fixture(autouse=True)
def _clean():
    yield
    P.set_threads(None)
    P.set_probe_seconds(None)
    P.on_measured(None)
    for k in ("never", "wins", "slow", "seen"):
        P.set_split_threshold(k, None)


def _never_splits(sizes):
    """A probe whose split is always slower than inline (each piece sleeps), recording the sizes asked."""
    def probe(n):
        sizes.append(n)
        def run(a, b):
            if b - a < n:
                time.sleep(0.0005)
        return run
    return probe


def test_the_search_probes_no_size_above_the_call():
    sizes = []
    P.set_threads(4)
    n = 1 << 14
    P.parallel_for(n, lambda a, b: None, "never", probe=_never_splits(sizes))
    assert sizes and max(sizes) <= n


def test_a_call_under_the_first_probed_size_probes_nothing_and_runs_inline():
    sizes, calls = [], []
    P.set_threads(4)
    P.parallel_for(100, lambda a, b: calls.append((a, b)), "never", probe=_never_splits(sizes))
    assert sizes == [] and calls == [(0, 100)]


def test_a_larger_call_resumes_the_search_above_what_was_probed():
    sizes = []
    P.set_threads(4)
    probe = _never_splits(sizes)
    P.parallel_for(1 << 13, lambda a, b: None, "never", probe=probe)
    first = list(sizes)
    sizes.clear()
    P.parallel_for(1 << 15, lambda a, b: None, "never", probe=probe)
    assert sizes and min(sizes) > max(first) and max(sizes) <= 1 << 15


def test_a_search_without_a_bound_is_refused():
    with pytest.raises(ValueError, match="bounded by the call"):
        P.split_threshold("never", _never_splits([]))


def test_the_time_given_by_the_application_stops_the_search():
    sizes = []
    P.set_threads(4)
    P.set_probe_seconds(0.05)

    def slow(n):
        sizes.append(n)
        return lambda a, b: time.sleep(0.02)
    t0 = time.perf_counter()
    P.parallel_for(1 << 20, lambda a, b: None, "slow", probe=slow)
    assert time.perf_counter() - t0 < 2.0
    assert len(sizes) <= 2


def test_the_probe_seconds_are_refused_unless_positive():
    for bad in (0, -1, "1"):
        with pytest.raises(ValueError):
            P.set_probe_seconds(bad)


def test_a_measured_threshold_is_handed_once_to_the_observer(monkeypatch):
    """The clock the search reads is the probe's own: the 2 ms an inline run costs, and nothing for a piece. A machine
    that is busy cannot make the split look slower."""
    seen, now = [], [0.0]
    monkeypatch.setattr(P, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    P.set_threads(4)
    P.on_measured(lambda kind, n: seen.append((kind, n)))

    def splits_win(n):
        def run(a, b):
            if b - a == n:
                now[0] += 0.002            # inline is slow: splitting wins at the first size
        return run
    P.parallel_for(1 << 13, lambda a, b: None, "seen", probe=splits_win)
    P.parallel_for(1 << 13, lambda a, b: None, "seen", probe=splits_win)
    assert seen == [("seen", 1 << 12)]


def test_the_host_decode_partial_probe_stays_within_the_call_s_memory():
    """A child process: the host decode partial over 2^14 positions with a pool of 2 threads; the memory the library
    allocates for it stays far below the gigabytes an unbounded search reached (17.5 GB on a two-core VM).

    Read with `tracemalloc` (numpy reports its array buffers to it), from inside the child: the child's own
    allocations, never a high-water mark a process inherits across fork and exec (Linux keeps `ru_maxrss` there,
    so a large test process would fail it)."""
    code = textwrap.dedent("""
        import tracemalloc
        import numpy as np
        from nbxtensor.backend.cpu import pool
        from nbxtensor._impl.ops.host_decode_partial import host_decode_partial
        pool.set_threads(2)
        rng = np.random.default_rng(0)
        kv, g, d, n = 2, 2, 64, 1 << 14
        q = rng.standard_normal((kv * g, d)).astype(np.float32)
        k = rng.standard_normal((kv, n, d)).astype(np.float32)
        v = rng.standard_normal((kv, n, d)).astype(np.float32)
        tracemalloc.start()
        host_decode_partial(q, k, v, n, g, 0.125)
        print(tracemalloc.get_traced_memory()[1])
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr[-2000:]
    peak = int(out.stdout.strip().splitlines()[-1])
    assert peak < 256 << 20, f"the call allocated up to {peak} bytes"


@pytest.mark.parametrize("spilled", [64, 128, 160, 260])
def test_a_decode_over_its_spilled_positions_builds_no_probe_and_runs_inline(monkeypatch, spilled):
    """The call of the spilled decode step at its own size (a kv cache past two card pages of 64: 64 to 260 positions
    on the host, two KV heads of 64): the threshold search is bounded by the call, every size it could probe is above
    the call, so no probe's arrays are built at all and the partial runs inline, equal to one piece over the whole."""
    import numpy as np
    from nbxtensor._impl.ops import host_decode_partial as HDP
    built = []
    monkeypatch.setattr(HDP, "_probe", lambda n, *a: built.append(n))
    P.set_threads(4)
    P.set_split_threshold("host_decode_partial", None)
    rng = np.random.default_rng(spilled)
    kv, g, d = 2, 2, 64
    q = rng.standard_normal((kv * g, d)).astype(np.float32)
    k = rng.standard_normal((kv, spilled, d)).astype(np.float32)
    v = rng.standard_normal((kv, spilled, d)).astype(np.float32)
    got = HDP.host_decode_partial(q, k, v, spilled, g, 0.125)
    assert built == []
    want = HDP._piece(q.reshape(kv, g, d), k, v, np.float32(0.125))(0, spilled)
    for a, b in zip(got, (want[0].reshape(kv * g, d), want[1].reshape(kv * g), want[2].reshape(kv * g))):
        assert np.array_equal(a, b)
