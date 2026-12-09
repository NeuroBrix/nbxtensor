"""`memory_pool.release_weights` drops the pointer tables that pin experts (`pointer_tables.release_pinned_tables`),
whatever the weight set is, and a release that fails is raised, never swallowed. The unload boundary moved into the
library (the library's unload hands its weights to `release_weights`): this is the library's half of that contract.

What this test would do if the code were wrong: a pinning table left cached after the release (its experts and arena
wraps kept alive), a table that pins nothing dropped, or a failing release swallowed — RED."""
import pytest

from nbxtensor.memory import memory_pool, pointer_tables


class _Table:
    """A cached pointer table: `pins` true on Metal (it holds expert wraps), false on CUDA (integers only)."""

    def __init__(self, pins, fails=False):
        self.pins = pins
        self.fails = fails
        self.released = 0

    def release_pins(self):
        if self.fails:
            raise RuntimeError("release of a pinned wrap failed")
        self.released += 1


@pytest.fixture
def cache(monkeypatch):
    """A private table cache, so the test neither sees nor drops a real run's tables."""
    tables = type(pointer_tables._ptr_cache)()
    monkeypatch.setattr(pointer_tables, "_ptr_cache", tables)
    return tables


def test_a_release_drops_every_pinning_table_and_keeps_the_others(cache):
    pinning, plain = _Table(pins=True), _Table(pins=False)
    cache[1] = pinning
    cache[2] = plain

    # another library's weights: the dict is left alone, the pinned tables still go
    other = {"w": object()}
    assert memory_pool.release_weights(other) is False
    assert other, "another library's weights must be left untouched"

    assert 1 not in cache and pinning.released == 1, "a table that pins experts outlived the release"
    assert cache.get(2) is plain and plain.released == 0, "a table that pins nothing is not the release's to drop"


def test_a_release_that_fails_is_raised(cache):
    cache[1] = _Table(pins=True, fails=True)
    with pytest.raises(RuntimeError, match="release of a pinned wrap failed"):
        memory_pool.release_weights({"w": object()})
