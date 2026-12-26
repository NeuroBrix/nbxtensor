"""A certificate chooses among settings. Where the matrix unit takes a product and the profile declares one tile for how
it carries the operands, there is nothing to choose: the launch forms no key, reads no certificate and records none in a
census shadow. Before, a V100's product of 64 rows or more with an fp32 operand formed one, whose certification measured
the FMA kernel, which never runs there (512 of the 781 matmul and addmm keys of six containers, 2026-12-23)."""
import itertools
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import nbxtensor
from nbxtensor._impl.ops import _configs, linalg_wrappers as LW, matrix_units as MU
from nbxtensor.dtype import DType
from nbxtensor.ops import autotune_bucket as B, autotune_certified as C, autotune_harness as H, launch_keys as LK

F16, BF16, F32 = DType.float16, DType.bfloat16, DType.float32
DEVICES = Path(nbxtensor.__file__).parent / "backend" / "devices"


def _bind(monkeypatch, rel):
    profile = yaml.safe_load((DEVICES / rel).read_text())
    monkeypatch.setattr(_configs, "active_vendor_profile", lambda: profile)
    monkeypatch.setattr(MU, "_OVERRIDE", None)
    return profile


def _keys(M, a, b, **kw):
    return (LK.mm_launches(M, 3584, 3584, a, b, False) , LK.addmm_launches(M, 3584, 3584, a, b, b, False, **kw))


@pytest.mark.parametrize("a,b", [(F32, F16), (F32, F32), (BF16, BF16), (F16, F32)])
def test_on_a_v100_a_wide_operand_forms_no_key_from_64_rows_on(monkeypatch, a, b):
    _bind(monkeypatch, "nvidia/volta.yml")
    for M in (64, 65, 1000, 32768):
        assert LK.matrix_unit_rules(a, b, M) and _keys(M, a, b) == ([], [])
    for M in (16, 63):
        assert not LK.matrix_unit_rules(a, b, M) and all(len(k) == 1 for k in _keys(M, a, b))


def test_two_tiles_leave_a_choice_and_keep_the_key(monkeypatch):
    _bind(monkeypatch, "nvidia/volta.yml")
    assert not LK.matrix_unit_rules(F16, F16, 1024) and all(len(k) == 1 for k in _keys(1024, F16, F16))


@pytest.mark.parametrize("rel", ["nvidia/volta.yml", "apple/apple_m4_pro.yml"])
def test_a_bias_per_row_launches_nothing_above_the_decode_rows(monkeypatch, rel):
    """The launch refuses it by name, so the rule must not announce a key no launch forms."""
    _bind(monkeypatch, rel)
    for M in (5, 63, 1024):
        for a in (F16, F32):
            assert _keys(M, a, F16, bias_row=False)[1] == []
    assert len(_keys(4, F32, F16, bias_row=False)[1]) == 1                # the addmv rows serve it
    monkeypatch.setattr(LW._core, "_ensure_cuda", lambda t: t)
    monkeypatch.setattr(LW._core, "_compute", lambda: SimpleNamespace(native_bf16=False))
    with pytest.raises(ValueError, match="per-row bias"):
        LW.addmm(*(SimpleNamespace(nbx_dtype=F32, shape=s, ndim=2) for s in ((8, 3), (8, 2), (2, 3))))


def test_a_device_without_a_unit_keeps_every_key(monkeypatch):
    _bind(monkeypatch, "apple/apple_m4_pro.yml")
    for a, b in ((F32, F16), (BF16, BF16), (F16, F16)):
        assert not LK.matrix_unit_rules(a, b, 1024) and all(len(k) == 1 for k in _keys(1024, a, b))


@pytest.mark.parametrize("tiles,shadow,certifying,route,asked", [
    (1, False, False, "unit", 0), (1, True, False, "unit", 0), (1, False, True, "fma", 0),
    (2, False, False, "unit", 1), (2, True, False, "fma", 0), (2, False, True, "fma", 0)])
def test_the_launch_agrees_with_its_key(monkeypatch, tiles, shadow, certifying, route, asked):
    tile = dict.fromkeys(C._UNIT_TILE_FIELDS, 64)
    seen = []
    monkeypatch.setattr(LW, "_GEMM_ROUTE_CACHE", {})
    monkeypatch.setattr(LW, "_matrix_unit", lambda: {"mm": [tile, {**tile, "block_m": 128}][:tiles]})
    monkeypatch.setattr(LW, "_CERT_MOD", SimpleNamespace(_UNIT_TILE_FIELDS=C._UNIT_TILE_FIELDS, certifying=lambda: certifying,
                                                         ruled_unit_tile=lambda *a: seen.append(1) or dict(tile)))
    monkeypatch.setattr(LW, "_LAUNCH_OBSERVER_FN", lambda: SimpleNamespace(active=lambda: shadow))
    operands = (SimpleNamespace(nbx_dtype=F16),) * 2
    got = LW._gemm_route(SimpleNamespace(__kernel_name__="matmul"), operands, {}, {**tile, "split_a": False, "split_b": False},
                         128, 64, 64, F32)
    assert (got is not None) == (route == "unit") and len(seen) == asked


def test_a_stored_key_says_whether_it_leaves_a_choice(monkeypatch):
    wide, native = (1024, 3584, 3584, True, False, "fp32", "fp16", "fp32"), (1024, 3584, 3584, True, False, "fp16", "fp16", "fp32")
    few = (48,) + wide[1:]
    _bind(monkeypatch, "nvidia/volta.yml")
    assert [LK.key_has_a_choice("matmul", k) for k in (wide, native, few)] == [False, True, True]
    assert not LK.key_has_a_choice("matmul.addmm", wide[:-1] + ("fp16", "fp32"))
    assert LK.key_has_a_choice("baddbmm", wide)
    _bind(monkeypatch, "apple/apple_m4_pro.yml")
    assert LK.key_has_a_choice("matmul", wide)


@pytest.mark.parametrize("native_bf16", [False, True])
@pytest.mark.parametrize("rel,exact", [("nvidia/volta.yml", False), ("nvidia/volta.yml", True),
                                       ("apple/apple_m4_pro.yml", False)])
def test_a_key_is_kept_when_and_only_when_a_row_count_of_its_class_forms_it(monkeypatch, rel, exact, native_bf16):
    """Every class of rows to 2 048, every pair of operand types, both products. A V100's unit takes 64 rows of an fp32
    product and leaves 57 to 63 to the FMA kernel under the key of 64: judged at 64 alone, 315 settings a launch reads
    were dropped by the certifier without a word (2026-12-26). `exact`: a class per row count, where the five rows the
    V100's GEMV takes from `mm` and not from `addmm` are a class of their own."""
    profile = _bind(monkeypatch, rel)
    if exact:
        profile["autotune"]["buckets"][B.GEMM_ROWS] = [{"up_to": None, "step": 1}]
    rows, N, K = range(1, 2049), 1024, 3584
    tops = {M: B.bucket_of(B.GEMM_ROWS, M) for M in rows}
    kept = {True: 0, False: 0}
    for a, b in itertools.product((F16, BF16, F32), repeat=2):
        products = {LK.MATMUL: (lambda M: LK.mm_launches(M, K, N, a, b, native_bf16),
                                LK.mm_dtypes(a, b, native_bf16)[:2]),
                    LK.ADDMM: (lambda M: LK.addmm_launches(M, K, N, a, b, b, native_bf16),
                               LK.addmm_dtypes(a, b, b, native_bf16)[:3])}
        for kernel, (launches, cast) in products.items():
            formed = {}
            for M in rows:
                for name, key in launches(M):
                    if name == kernel:
                        assert key[0] == tops[M]
                        formed.setdefault(key[0], {}).setdefault(key, []).append(M)
            for top in sorted(set(tops.values())):
                names = [LK.key_dtype_name(d) for d in cast]
                keys = formed.get(top) or {(top, N, K, True, False, *names, "fp32"): []}
                for key, by in keys.items():
                    assert LK.key_has_a_choice(kernel, key) == bool(by), (kernel, key, by[:3])
                    kept[bool(by)] += 1
                    if by:                                                 # and it is certified at rows that form it
                        assert H.gemm_rows(key, names, unit_keyed=True) == max(by)
    assert kept[True] and kept[False]


def test_the_class_the_unit_takes_in_part_is_drawn_below_it(monkeypatch):
    _bind(monkeypatch, "nvidia/volta.yml")
    top = B.bucket_of(B.GEMM_ROWS, 63)
    assert top == B.bucket_of(B.GEMM_ROWS, 64) and LK.matrix_unit_rules(F32, F32, 64)
    key = (top, 1024, 2048, True, False, "fp32", "fp32", "fp32")
    assert LK.key_has_a_choice("matmul", key) and H.gemm_rows(key, ["fp32", "fp32"], unit_keyed=True) == 63
    with pytest.raises(ValueError, match="no row count forms"):
        H.gemm_rows((1024,) + key[1:], ["fp32", "fp32"], unit_keyed=True)


def test_a_batched_product_is_drawn_where_the_unit_does_not_take_it(monkeypatch):
    """`bmm` forms no key on the unit's route, however many tiles it has; `mm` keeps its own there."""
    _bind(monkeypatch, "nvidia/volta.yml")
    assert LK.matrix_unit_takes(F16, F16, 64) and not LK.matrix_unit_rules(F16, F16, 64)
    key = (64, 1024, 2048, True, False, "fp16", "fp16", "fp32")
    assert [H.gemm_rows(key, ["fp16", "fp16"], unit_keyed=u) for u in (False, True)] == [63, 64]
