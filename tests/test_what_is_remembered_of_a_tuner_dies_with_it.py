"""What the library remembers of one tuner is not handed to the next tuner built at its address.

CPython gives a freed object's address to the next object of its size, so a table keyed by `id(tuner)` answers for a
tuner that is gone. Whether the address is given again is the allocator's business, so it is stated here
(`one_address`) and not waited for. Seen 2026-12-22 in a card-less run of the suite: a new tuner, taken for one already offered the
stored settings, was not given its own.

What would this file do if the code were wrong? Any of the records keyed by `id(tuner)` again -> its cell RED.
"""
from types import SimpleNamespace

import pytest

from nbxtensor.backend import launcher as L
from nbxtensor.ops import autotune_cache as AC
from nbxtensor.ops import autotune_refusals as R

KEY = (128, "fp16")


class _Tuner:
    """A tuner's fields the records read, under the kernel name `name`."""
    keys, arg_names = ("rows",), ("rows",)

    def __init__(self, name="test.one"):
        self.cache, self.configs, self.nargs = {}, [], {}
        self.fn = SimpleNamespace(__kernel_name__=name)


@pytest.fixture(autouse=True)
def one_address(monkeypatch):
    """Every object read by these modules stands at one address, as two tuners built one after the other may."""
    from nbxtensor._impl.ops import linalg_wrappers as LW
    from nbxtensor.ops import autotune_certified as C
    for module in (AC, C, R, L, LW):
        monkeypatch.setattr(module, "id", lambda _obj: 1, raising=False)


def test_the_next_tuner_is_offered_its_own_stored_settings(monkeypatch):
    offered = []
    monkeypatch.setattr(AC, "_stored_by_qual", lambda: {"test.one": [("test.one::k", {})]})
    monkeypatch.setattr(AC, "_seed_tuner", lambda qual, at, stored: offered.append(qual) or 1)
    first = _Tuner()
    assert AC.seed_late(first) == 1 and AC.seed_late(first) == 0
    assert AC.seed_late(_Tuner()) == 1
    assert offered == ["test.one", "test.one"]


def test_a_tuner_seeded_with_all_the_others_is_not_offered_them_again(monkeypatch):
    tuner = _Tuner()
    monkeypatch.setattr(AC, "_autotuners", lambda: iter([("test.one", tuner)]))
    assert AC._seed_entries({}) == 0
    monkeypatch.setattr(AC, "_stored_by_qual", lambda: pytest.fail("offered a second time"))
    assert AC.seed_late(tuner) == 0


def test_the_next_tuners_key_is_not_taken_for_an_unmeasured_one():
    first = _Tuner()
    AC.mark_unmeasured(first, list(KEY))
    assert AC.is_unmeasured(first, KEY) and not AC.is_unmeasured(first, (256, "fp16"))
    assert not AC.is_unmeasured(_Tuner(), KEY)


def test_the_next_tuners_record_does_not_carry_the_times_of_the_first(monkeypatch, tmp_path):
    import json
    path = tmp_path / "kept.json"
    monkeypatch.setattr(AC, "_artifact_path", lambda: str(path))
    monkeypatch.setattr(AC, "config_to_dict", lambda cfg: {"kwargs": dict(cfg), "num_warps": 4, "num_stages": 2})
    first = _Tuner()
    AC.note_timings(first, KEY, {"a": 1.0, "b": 2.0})

    def written(tuner):
        path.unlink(missing_ok=True)
        tuner.cache[KEY] = {"ROWS": 1}
        monkeypatch.setattr(AC, "_autotuners", lambda: iter([("test.one", tuner)]))
        AC.capture()
        return json.loads(path.read_text())[f"test.one::{KEY!r}"]
    assert written(first)["timing"]["best_ms"] == 1.0
    assert "timing" not in written(_Tuner())


def test_the_next_tuners_key_is_screened_and_a_cleared_screen_starts_again():
    first = _Tuner()
    L._screened_keys(first).add(KEY)
    assert L._screened_keys(first) == {KEY}
    assert L._screened_keys(_Tuner()) == set()
    tuner = _Tuner()
    L._screened_keys(tuner).add(KEY)
    L.clear_screened()
    assert L._screened_keys(tuner) == set()


def test_the_next_kernels_certificate_is_looked_up_under_its_own_name(monkeypatch):
    from nbxtensor.ops import autotune_certified as C
    asked = []
    monkeypatch.setattr(C, "executing_memory_gb", lambda args: 16)
    monkeypatch.setattr(C, "computed_key", lambda *a: None)
    monkeypatch.setattr(C, "lookup", lambda qual, *a, **k: asked.append(qual))
    monkeypatch.setattr(C, "_UNIT_CHOICES", {})
    first = _Tuner("test.one")
    assert C.unit_choice(first, (128,), {}) is None
    assert C.unit_choice(_Tuner("test.two"), (128,), {}) is None
    assert asked == ["test.one", "test.two"]


def test_the_next_tuners_first_candidate_opens_a_sweep(monkeypatch):
    autotuner = pytest.importorskip("triton.runtime.autotuner")

    class Swept(_Tuner):
        def _bench(self, *args, config=None, **kwargs):
            return 1.0

        def prune_configs(self, kwargs):
            return self.configs
    monkeypatch.setattr(autotuner, "Autotuner", Swept)
    opened = []
    monkeypatch.setattr(R, "begin_sweep", lambda: opened.append(1))
    monkeypatch.setattr(R, "note_sweep_swap_baseline", lambda: None)
    monkeypatch.setattr(R, "sweep_grew_the_swap", lambda: None)
    monkeypatch.setattr(R, "_bounded_bench", lambda original, self, args, config, kwargs: 1.0)
    monkeypatch.setattr(R, "_SWEEP", dict(R._SWEEP, tuner=None, token=None))
    assert R.install()

    def tuner():
        t = Swept()
        t.base_fn = SimpleNamespace(__name__="k")
        return t
    first = tuner()
    first._bench(128, config="a"), first._bench(128, config="b")
    assert len(opened) == 1                                   # one key's candidates are one sweep
    first._bench(256, config="a")
    assert len(opened) == 2                                   # another key is another
    second = tuner()
    second._bench(256, config="a")
    assert len(opened) == 3


def test_a_profile_bound_after_another_answers_with_its_own_matrix_unit(monkeypatch):
    """The unit read last is kept with the very object it was read from: never answered to a profile at its address."""
    from nbxtensor._impl.ops import _configs, matrix_units as MU
    monkeypatch.setattr(MU, "_CACHED_KEY", None)
    monkeypatch.setattr(MU, "_CACHED_MU", None)
    profile = {"matrix_unit": {}}
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: profile)
    assert MU.matrix_unit() == {}
    assert MU._CACHED_KEY[0] is profile["matrix_unit"]


def test_two_kernels_of_one_shape_do_not_share_a_route(monkeypatch):
    """A GEMM's route is kept under its kernel's name, which the certificate is filed under."""
    from nbxtensor._impl.ops import linalg_wrappers as LW
    from nbxtensor.ops import autotune_certified as C
    tile = dict.fromkeys(C._UNIT_TILE_FIELDS, 64)
    unit = {**tile, "split_a": False, "split_b": False}
    asked = []
    monkeypatch.setattr(LW, "_GEMM_ROUTE_CACHE", {})
    monkeypatch.setattr(LW, "_matrix_unit", lambda: {"mm": [tile, {**tile, "block_m": 128}]})
    monkeypatch.setattr(C, "certifying", lambda: False)
    monkeypatch.setattr(C, "ruled_unit_tile", lambda tuner, *a: asked.append(tuner.fn.__kernel_name__) or dict(tile))
    operands = (SimpleNamespace(nbx_dtype="fp16"),) * 2
    first = _Tuner("test.one")
    for _ in range(2):
        LW._gemm_route(first, operands, {}, unit, 8, 8, 8, "fp16")
    LW._gemm_route(_Tuner("test.two"), operands, {}, unit, 8, 8, 8, "fp16")
    assert asked == ["test.one", "test.two"]
