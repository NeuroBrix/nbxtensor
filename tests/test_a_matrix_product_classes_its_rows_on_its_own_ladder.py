"""A matrix product (matmul, addmm, batched GEMM) keyed its rows on the `M` ladder, the one the norms, the softmax and the
row reductions read too: 204 classes to 65 536 rows on an M4 Pro, 148 on a V100, each certified apart for every width and
dtype, most of them finding the setting their neighbour had. Its rows now have a ladder of their own, `gemm_rows`, measured
on matrix products (card 3849, 2026-12-23).

What these tests would do if the code were wrong: a top that is no top of the former ladder orphans a stored proof (the
subset case); another kernel reading the new ladder changes keys nobody measured (the neighbours case); a profile that
declares no such ladder must key as it did (the fall-back cases); a launch and the row count its key is drawn at must meet
in one class, on every class (the round trip)."""
from pathlib import Path

import pytest
import yaml

import nbxtensor
from nbxtensor import tuning
from nbxtensor.ops import autotune_bucket as B, launch_keys as LK
from nbxtensor.dtype.nbx_dtype import DType

DEVICES = Path(nbxtensor.__file__).parent / "backend" / "devices"
MEASURED = {"nvidia/volta": (148, 72), "apple/apple_m4_pro": (204, 52)}
FAR = 1 << 22


def _profile(name):
    return yaml.safe_load((DEVICES / f"{name}.yml").read_text(encoding="utf-8"))


def _tops(dim, profile, far=FAR):
    return [t for t in B.class_tops(dim, far, profile) if t <= far]


@pytest.mark.parametrize("name", MEASURED)
def test_every_top_was_a_top_so_every_stored_proof_kept_is_still_read(name):
    p = _profile(name)
    assert set(_tops(B.GEMM_ROWS, p)) <= set(_tops("M", p))


@pytest.mark.parametrize("name", MEASURED)
def test_the_classes_to_65_536_rows(name):
    p = _profile(name)
    assert tuple(len(_tops(d, p, 65536)) for d in ("M", B.GEMM_ROWS)) == MEASURED[name]


@pytest.mark.parametrize("spec, rows, top", [
    ({"M": [{"up_to": None, "step": 8}], "default": [{"up_to": None, "step": 1}]}, 9, 16),
    ({"default": [{"up_to": None, "step": 4}]}, 9, 12),
    ({"gemm_rows": [{"up_to": None, "step": 32}], "M": [{"up_to": None, "step": 8}]}, 9, 32)])
def test_a_profile_without_the_ladder_keys_on_its_m_ladder_then_its_default(spec, rows, top):
    assert B.bucket_of(B.GEMM_ROWS, rows, {"architecture": "test", "autotune": {"buckets": spec}}) == top


@pytest.mark.parametrize("name", MEASURED)
def test_the_launch_and_the_drawn_row_count_meet_in_one_class(name):
    half = DType.float16
    with tuning.bind_hardware_file(DEVICES / f"{name}.yml"):
        for top in _tops(B.GEMM_ROWS, _profile(name), 65536):
            for m in {B.class_floor(B.GEMM_ROWS, top), top}:
                formed = LK.mm_launches(m, 3072, 1024, half, half, False)
                if formed and formed[0][0] == LK.MATMUL:
                    assert formed[0][1][0] == top
                    drawn = LK.gemm_row_representative(top, half, half, unit_keyed=True)
                    assert LK.mm_launches(drawn, 3072, 1024, half, half, False) == formed


BATCHED = {B.BATCHED_COLUMNS: "N", B.BATCHED_DEPTH: "K"}


@pytest.mark.parametrize("dim, stands_for", BATCHED.items())
def test_a_batched_dimension_without_a_ladder_keys_on_the_one_it_stands_for_then_the_default(dim, stands_for):
    step = lambda n: [{"up_to": None, "step": n}]
    spec = {"M": step(64), "default": step(4)}
    for more, top in (({}, 12), ({stands_for: step(8)}, 16), ({stands_for: step(8), dim: step(32)}, 32)):
        assert B.bucket_of(dim, 9, {"architecture": "test", "autotune": {"buckets": {**spec, **more}}}) == top


FINER_THAN_THE_DEFAULT_ABOVE = {("nvidia/volta", B.BATCHED_COLUMNS): 1024}


@pytest.mark.parametrize("name", MEASURED)
@pytest.mark.parametrize("dim", BATCHED)
def test_a_batched_class_of_multiples_of_16_is_named_by_a_top_of_the_default(name, dim):
    """The proofs made there serve (the V100's columns are cut finer than `default` above 1 024); the other sizes form a
    class of their own, never served by a multiple of 16."""
    p = _profile(name)
    shared = FINER_THAN_THE_DEFAULT_ABOVE.get((name, dim), FAR)
    tops = _tops(dim, p)
    assert {t for t in tops if t <= shared and (t <= 16 or t % 16 == 0)} <= set(_tops("default", p))
    assert all((B.bucket_of(dim, n, p) % 16 == 0) == (n % 16 == 0) for n in range(17, 9001))


BATCHED_CLASSES = {"nvidia/volta": {B.BATCHED_COLUMNS: 411, B.BATCHED_DEPTH: 99},
                   "apple/apple_m4_pro": {B.BATCHED_COLUMNS: 151, B.BATCHED_DEPTH: 99}}


@pytest.mark.parametrize("name, dim, classes", [(n, d, c) for n, of in BATCHED_CLASSES.items() for d, c in of.items()])
def test_the_classes_of_a_batched_dimension_to_32_768(name, dim, classes):
    """Sixteen exact, then each class of an octave twice (the multiples of 16, the others) wherever it holds both."""
    p = _profile(name)
    assert len({B.bucket_of(dim, n, p) for n in range(1, 32769)}) == classes


@pytest.mark.parametrize("columns, top", [(1023, 1023), (1024, 1024), (1025, 1055), (1040, 1056),
                                          (1793, 1823), (1921, 1951), (2049, 2175),
                                          (4097, 4223), (16385, 16639), (26879, 26879)])
def test_the_columns_a_v100_product_lost_at_have_a_near_top(columns, top):
    """1 921 columns served by 2 047 lose 15.6 %, 26 879 by 27 135 lose 4 %: each row's step is pinned here."""
    assert B.bucket_of(B.BATCHED_COLUMNS, columns, _profile("nvidia/volta")) == top


@pytest.mark.parametrize("name", MEASURED)
def test_a_batched_product_drawn_at_its_key_forms_that_key(name):
    """The certifier draws operands of the key's own columns and depth: they must key where the launch that asked did."""
    f = DType.float32
    with tuning.bind_hardware_file(DEVICES / f"{name}.yml"):
        for n, k in ((17, 23), (747, 84), (752, 80), (1791, 1), (33279, 1), (34816, 1), (113663, 1), (131073, 1), (4097, 511), (4112, 512), (24577, 1000)):
            for launches in (lambda n, k: LK.bmm_launches(32, k, n, f, f, False),
                             lambda n, k: LK.baddbmm_launches(32, k, n, f, f, f)):
                (formed,) = launches(n, k)
                top_n, top_k = formed[1][1:3]
                assert top_n >= n and top_k >= k and launches(top_n, top_k) == [formed]


def test_only_the_batched_products_read_the_two_ladders(monkeypatch):
    """Columns by 100 and depth by 1 000: `bmm` and `baddbmm` key on them, matmul keeps both exact."""
    own = {B.BATCHED_COLUMNS: [(None, 100)], B.BATCHED_DEPTH: [(None, 1000)]}
    monkeypatch.setattr(B, "ladder_for", lambda dim, profile=None: own.get(dim, [(None, 1)]))
    f = DType.float32
    with tuning.bind_hardware_file(DEVICES / "apple/apple_m4_pro.yml"):      # no matrix unit: every product keys
        assert LK.bmm_launches(640, 512, 747, f, f, False)[0][1][:3] == (640, 800, 1000)
        assert LK.baddbmm_launches(640, 512, 747, f, f, f)[0][1][:3] == (640, 800, 1000)
        assert LK.mm_launches(640, 512, 747, f, f, False)[0][1][:3] in ((640, 747, 512), (640, 512, 747))


def test_a_product_the_v100_s_matrix_unit_takes_forms_no_key():
    f = DType.float32
    with tuning.bind_hardware_file(DEVICES / "nvidia/volta.yml"):
        assert LK.bmm_launches(640, 512, 747, f, f, False) == []
        assert LK.baddbmm_launches(640, 512, 747, f, f, f) == []
        assert LK.mm_launches(640, 512, 747, f, f, False) == []


VOLTA_ROWS = {B.LAYER_NORM_ROWS: 26, B.RMS_NORM_ROWS: 48, B.SOFTMAX_ROWS: 48, B.REDUCE_ROWS: 48}
ROWS = [("nvidia/volta", d, n) for d, n in VOLTA_ROWS.items()] + [("apple/apple_m4_pro", d, 26) for d in VOLTA_ROWS]


@pytest.mark.parametrize("name, dim, classes", ROWS)
def test_the_rows_of_a_norm_a_softmax_and_a_reduction_have_tops_of_the_m_ladder(name, dim, classes):
    p = _profile(name)
    tops = _tops(dim, p, 65536)
    assert set(_tops(dim, p)) <= set(_tops("M", p)) and len(tops) == classes


@pytest.mark.parametrize("name", MEASURED)
def test_the_splits_of_a_decode_are_exact_to_sixteen_then_an_eighth_of_an_octave(name):
    p = _profile(name)
    assert _tops(B.SPLITS, p, 64) == [*range(1, 17), *range(18, 33, 2), *range(36, 65, 4)]


def test_each_row_kernel_is_keyed_on_the_ladder_of_its_name():
    """33 rows: 40 on `M`, 48 at half an octave; 33 splits: 36 - and the group norm stays on `M`."""
    f, w = DType.float32, DType.float32
    with tuning.bind_hardware_file(DEVICES / "nvidia/volta.yml"):
        assert LK.layer_norm_launches(33, 64, True, True, f, w, w, f)[0][1][0] == 48
        assert LK.rms_norm_launches(70, 64, True, f, w, f)[0][1][0] == 80
        assert LK.softmax_launches(1100, 64, False, f, f)[0][1][0] == 1280
        assert LK.row_reduce_launches("sum", 1100, 64, f)[0][1][0] == 1280
        assert LK.group_norm_launches(35, 32, 64, 32, True, True, f, w, w)[0][1][0] == B.bucket_of("M", 1120) == 1152
        assert LK.paged_decode_launches(8, 2, 33 * 256, 64, 64, f, DType.float16, 64)[0][1][0] == 36
        assert LK.paged_decode_launches(8, 2, 33 * 256, 64, 64, f, DType.float16, 64)[1][1][0] == 33


LENGTHS = (B.ONE_DEEP_COLUMNS, B.ATTENTION_ROWS, B.ATTENTION_KEYS)


def test_a_walk_of_lengths_that_steps_past_each_class_end_meets_every_class():
    p = _profile("nvidia/volta")
    dims = ("M", "N", "K", B.GEMM_ROWS, *BATCHED, *VOLTA_ROWS, B.CONV_PATCHES, *LENGTHS)
    for start, stop in ((1, 9000), (1057, 1200), (1056, 1100), (8209, 9000)):
        met, n, steps = set(), start, 0
        while n <= stop:
            met |= {(d, B.bucket_of(d, n, p)) for d in dims}
            n, steps = B.class_end(n, p) + 1, steps + 1
        assert {(d, B.bucket_of(d, n, p)) for d in dims for n in range(start, stop + 1)} == met
        assert steps <= 84 + (stop - start) // 8 + 2                 # the patches' ladder adds 20, all below 256


@pytest.mark.parametrize("dim", ["M", "N", "K", B.GEMM_ROWS, *BATCHED, *VOLTA_ROWS, B.CONV_PATCHES, *LENGTHS])
def test_a_class_ends_where_any_one_ladder_ends_it(dim):
    """One ladder by 7, the others by 1 000: a ladder `class_end` forgot would let the length run to 1 000."""
    dims = ("M", "N", "K", B.GEMM_ROWS, *BATCHED, *VOLTA_ROWS, B.CONV_PATCHES, *LENGTHS)
    rows = {d: [{"up_to": None, "step": 7 if d == dim else 1000}] for d in dims}
    assert B.class_end(8, {"architecture": "test", "autotune": {"buckets": rows}}) == 14


def test_no_other_kernel_reads_the_products_ladder():
    p = _profile("apple/apple_m4_pro")
    assert B.bucket_of("M", 2100, p) == 2176 and B.bucket_of(B.GEMM_ROWS, 2100, p) == 2560
    sources = [f for f in Path(nbxtensor.__file__).parent.rglob("*.py") if "GEMM_ROWS" in f.read_text(encoding="utf-8")]
    assert {f.name for f in sources} == {"autotune_bucket.py", "launch_keys.py", "linalg_wrappers.py"}
    # The batched products' two ladders are read in one place, `launch_keys.batched_product_classes`.
    for name in ("BATCHED_COLUMNS", "BATCHED_DEPTH"):
        assert {f.name for f in Path(nbxtensor.__file__).parent.rglob("*.py")
                if name in f.read_text(encoding="utf-8")} == {"autotune_bucket.py", "launch_keys.py"}
