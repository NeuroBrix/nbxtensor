"""The flash wrapper's shared-memory probe compiles each candidate tile under the profile's bound; a tile whose compile
overruns (or that the compiler refuses) does not fit, and if no tile compiles the kernel is refused by name, never
launched (`_configs.flash_tile_within_bound`). Host only: the compiler's reading stood in per tile."""
import inspect

import pytest

from nbxtensor.backend import compile_bound as CB
from nbxtensor._impl.ops import _configs as C

TILES = [(128, 64), (64, 64), (32, 64)]
BUDGET = 1000


def _reader(over=(), refused=(), shared=None):
    shared = shared or {t: 500 for t in TILES}
    asked = []

    def compiled_shared(tile):
        asked.append(tuple(tile))
        if tuple(tile) in over:
            raise CB.CompileUnbounded(f"{tile}: did not end")
        if tuple(tile) in refused:
            raise CB.CompileRefused(f"{tile}: out of resources")
        return shared[tuple(tile)]
    return compiled_shared, asked


def test_a_tile_over_the_bound_does_not_fit_and_the_next_is_chosen():
    read, _ = _reader(over={(128, 64)})
    sel, costs = C.flash_tile_within_bound(TILES, read, BUDGET)
    assert sel == (64, 64), "a tile whose compile did not end was chosen as fitting"
    assert costs[(128, 64)] is None and costs[(64, 64)] == 500


def test_a_refused_tile_does_not_fit_either():
    read, _ = _reader(refused={(128, 64)})
    assert C.flash_tile_within_bound(TILES, read, BUDGET)[0] == (64, 64)


def test_no_tile_within_the_bound_is_refused_by_name_and_never_launched():
    read, asked = _reader(over=set(TILES))
    with pytest.raises(CB.CompileUnbounded, match="flash attention: no tile"):
        C.flash_tile_within_bound(TILES, read, BUDGET)
    assert set(asked) == set(TILES)          # every tile was tried before the refusal


def test_a_probe_that_fails_otherwise_keeps_the_first_tile_and_says_so():
    said = []

    def broken(tile):
        raise RuntimeError("no reading")
    sel, _ = C.flash_tile_within_bound(TILES, broken, BUDGET, say=said.append)
    assert sel == TILES[0] and said and "probe unavailable" in said[0]


def test_the_flash_wrapper_selects_its_tile_through_it():
    from nbxtensor._impl.ops import attention_wrappers as A
    assert A._flash_tile_within_bound is C.flash_tile_within_bound
    assert "_flash_tile_within_bound(_cands, _compiled_shared, _smem_budget)" in inspect.getsource(A)
