"""A flash attention keyed its queries and its keys on the `M` and `N` ladders, and an fp32 batched product of depth 1 its
columns on `batched_columns`: up to a class every 512 positions above 4 096, though the sweeps found one setting for them.
The three lengths have ladders of their own, `attention_rows`, `attention_keys` and `one_deep_columns` (card 4079).

Injections, each to be seen red: a ladder read from another dimension; a chain of ladders that stops at its first link; an
octave cut in two, or begun under 4 096 (32 768 columns); a measured bound moved or removed; the split of the columns by 16 removed; the short classes moved;
a product of another depth or dtype read on the new ladder; a wrapper that keys on other classes than the census; a class
named by another length than its largest, so that a launch takes the setting proved in the middle of its class."""
from __future__ import annotations

import ast
import inspect
import pathlib

import pytest
import yaml

import nbxtensor
from nbxtensor import tuning
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import autotune_bucket as B
from nbxtensor.ops import launch_keys as LK

DEVICES = pathlib.Path(nbxtensor.__file__).parent / "backend" / "devices"
VOLTA = DEVICES / "nvidia" / "volta.yml"
V = yaml.safe_load(VOLTA.read_text(encoding="utf-8"))
F32, F16 = DType.float32, DType.float16
FAR = 1 << 20
STANDS_FOR = {B.ATTENTION_ROWS: "M", B.ATTENTION_KEYS: "N", B.ONE_DEEP_COLUMNS: B.BATCHED_COLUMNS}
LAST_SHORT = {B.ATTENTION_ROWS: 4096, B.ATTENTION_KEYS: 4096, B.ONE_DEEP_COLUMNS: 32768}


def _profile(**ladders):
    return {"architecture": "test", "autotune": {"buckets": {d: [{"up_to": None, "step": n}] for d, n in ladders.items()}}}


@pytest.mark.parametrize("dim", STANDS_FOR)
def test_a_short_length_keeps_the_class_it_had(dim):
    before = V["autotune"]["buckets"]
    before = {"architecture": "test", "autotune": {"buckets": {d: r for d, r in before.items() if d not in STANDS_FOR}}}
    assert [n for n in range(1, LAST_SHORT[dim] + 1) if B.bucket_of(dim, n, V) != B.bucket_of(dim, n, before)] == []
    assert B.bucket_of(dim, LAST_SHORT[dim] + 1, V) != B.bucket_of(dim, LAST_SHORT[dim] + 1, before)


#: The lengths at which the measured setting of a head-64 flash changes: the ends of the classes that cut two octaves.
BOUNDS = [20480, 30720, 40960, 45056]


@pytest.mark.parametrize("dim", [B.ATTENTION_ROWS, B.ATTENTION_KEYS])
def test_a_long_attention_has_one_class_an_octave_and_the_measured_bounds(dim):
    tops = [t for t in B.class_tops(dim, FAR, V) if t > 4096]
    assert tops == sorted([1 << e for e in range(13, 21)] + BOUNDS)
    for before, top in zip([4096, *tops], tops):
        assert {B.bucket_of(dim, n, V) for n in (before + 1, (before + top) // 2, top)} == {top}
    assert set(tops) <= set(B.class_tops(STANDS_FOR[dim], FAR, V))


#: The square lengths at which the head-64 fp16 flash is fastest with four rows a tile, their neighbours with eight.
OTHER_WINNERS = [*range(21504, 30721, 1024), *range(43008, 45057, 2048)]


def test_a_long_flash_takes_the_setting_proved_at_the_top_of_its_class(monkeypatch):
    from nbxtensor.ops import autotune_certified as C

    class Tuner:
        arg_names, keys = [], ["CACHE_KEY_SEQLEN_Q", "CACHE_KEY_SEQLEN_K", "headdim"]

        def __init__(self):
            self.cache = {}

    entry = lambda mb: {"config": {"kwargs": {"MB": mb, "NS": 4}, "num_warps": 4, "num_stages": 1}}
    with tuning.bind_hardware_file(VOLTA):
        key = lambda n: LK.unit_flash_launches(n, n, 64, F16, F16, F16)[0][1]
        tail = key(8192)[2:]
        tops = (8192, 16384, 20480, 30720, 32768, 40960, 45056, 65536)
        held = {(t, t) + tail: entry(4 if t in OTHER_WINNERS else 8) for t in tops}
        monkeypatch.setattr(C, "enabled", lambda: True)
        monkeypatch.setattr(C, "lookup", lambda qual, tuner, k, **kw: held.get(tuple(k)))
        lengths = sorted({4097, 5120, 8192, 8193, 16384, 16385, 32768, 20480, 20481, 30720, 30721, 32769, 40960, 40961, 45056, 45057, 65535, 65536, *OTHER_WINNERS})
        for n in lengths:
            t, k = Tuner(), key(n)
            assert k[0] == k[1] == next(top for top in tops if top >= n), n
            assert C.apply(LK.UNIT_FLASH, t, k, memory_gb=16), n
            assert t.cache[k].kwargs == {"MB": 4 if 20480 < n <= 30720 or 40960 < n <= 45056 else 8, "NS": 4}, n


def test_the_columns_of_a_one_deep_product_have_two_classes_an_octave_split_by_16():
    of = lambda n: B.bucket_of(B.ONE_DEEP_COLUMNS, n, V)
    assert [of(n) for n in (32769, 34816, 65535, 65536, 65537, 113663, 114688, 131072)] == [
        65535, 65536, 65535, 65536, 131071, 131071, 131072, 131072]
    assert {of(n) for n in range(32769, 262145)} == {65535, 65536, 131071, 131072, 262143, 262144}


def test_a_profile_without_the_ladders_keys_down_the_chain_of_the_general_ones():
    of = lambda dim, **ladders: B.bucket_of(dim, 9, _profile(**ladders))
    assert of(B.ONE_DEEP_COLUMNS, default=4) == 12
    assert of(B.ONE_DEEP_COLUMNS, default=4, N=5) == 10
    assert of(B.ONE_DEEP_COLUMNS, default=4, N=5, batched_columns=7) == 14
    assert of(B.ONE_DEEP_COLUMNS, default=4, N=5, batched_columns=7, one_deep_columns=11) == 11
    for dim, general in ((B.ATTENTION_ROWS, "M"), (B.ATTENTION_KEYS, "N")):
        assert of(dim, default=4) == 12 and of(dim, default=4, **{general: 5}) == 10
        assert of(dim, default=4, M=5, N=5, **{dim: 11}) == 11


M4_PRO = DEVICES / "apple" / "apple_m4_pro.yml"                         # states the three ladders it measured on its own chip


@pytest.mark.parametrize("path", sorted(p for p in DEVICES.rglob("*.yml") if p not in (VOLTA, M4_PRO)), ids=lambda p: p.stem)
def test_no_other_profile_changes_a_class(path):
    p = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert not set(STANDS_FOR) & set(((p.get("autotune") or {}).get("buckets") or {}))
    if not ((p.get("autotune") or {}).get("buckets") or {}).get("default"):
        return                                                              # no ladder at all: refused by name for every length
    for dim, general in STANDS_FOR.items():
        assert [B.bucket_of(dim, n, p) for n in (9, 700, 5000, 40000)] == [B.bucket_of(general, n, p) for n in (9, 700, 5000, 40000)]


def test_a_flash_keys_its_two_lengths_each_on_its_own_ladder():
    with tuning.bind_hardware_file(VOLTA):
        ((name, key),) = LK.unit_flash_launches(5000, 9000, 64, F16, F16, F16)
        assert name == LK.UNIT_FLASH and key[:3] == (8192, 16384, 64)
        assert LK.unit_flash_launches(*key[:2], 64, F16, F16, F16) == [(name, key)]
        assert LK.square_default_key(name, (128, 16384, 64, False)) == (16384, 16384, 64, False)


def test_the_tl_dot_flash_reads_the_same_two_ladders(monkeypatch):
    monkeypatch.setattr(LK, "bucket_of", lambda dim, n: (dim, n))
    monkeypatch.setattr(LK, "flash_tiles_certified", lambda: True)
    assert LK.flash_launches(5, 9, 64, F32, F32, F32)[0][1][:2] == ((B.ATTENTION_ROWS, 5), (B.ATTENTION_KEYS, 9))
    monkeypatch.setattr(LK, "bucket_of", lambda dim, n: {B.ATTENTION_ROWS: 77}[dim])
    assert LK.square_default_key(LK.FLASH, (1, 9, 64))[:2] == (77, 9)


def test_only_an_fp32_product_of_depth_one_reads_the_one_deep_ladder():
    n = 40000                                                               # a multiple of 16
    with tuning.bind_hardware_file(VOLTA):
        wide = B.bucket_of(B.BATCHED_COLUMNS, n)
        assert wide != 65536
        columns = lambda *a: LK.batched_product_classes(32, n, *a)[1]
        assert columns(1, F32, F32, F32, F32) == 65536
        assert columns(2, F32, F32, F32, F32) == wide
        for odd in range(4):
            assert columns(1, *(F16 if i == odd else F32 for i in range(4))) == wide
        assert LK.bmm_launches(32, 1, n, F32, F32, False)[0][1][:3] == (32, 65536, 1)
        assert LK.baddbmm_launches(32, 1, n, F32, F32, F32)[0][1][:3] == (32, 65536, 1)
        assert LK.baddbmm_launches(32, 1, n, F32, F32, F16)[0][1][:3] == (32, wide, 1)
        assert LK.bmm_launches(32, 32, n, F32, F32, False)[0][1][1] == wide


def test_a_walk_of_lengths_meets_each_class_once():
    for dim in STANDS_FOR:
        alone = {"architecture": "test", "autotune": {"buckets": {
            dim: V["autotune"]["buckets"][dim], "default": [{"up_to": None, "step": 1 << 21}]}}}
        n, met = 30000, []
        while n <= 1 << 18:
            met.append(B.bucket_of(dim, n, alone))
            n = B.class_end(n, alone) + 1
        assert set(met) == {B.bucket_of(dim, n, V) for n in range(30000, (1 << 18) + 1)}, dim
        if dim != B.ONE_DEEP_COLUMNS:
            assert met == [30720, 32768, 40960, 45056, 65536, 131072, 262144]


def _calls(module, ends):
    return [n for n in ast.walk(ast.parse(inspect.getsource(module)))
            if isinstance(n, ast.Call) and ast.unparse(n.func).endswith(ends)]


def test_the_wrappers_hand_their_kernels_the_census_s_classes():
    from nbxtensor._impl.ops import attention_wrappers as AW, linalg_wrappers as LW
    assert [[ast.unparse(a) for a in c.args] for c in _calls(LW, ".batched_product_classes")] == [
        ["M", "N", "K", "a.nbx_dtype", "b.nbx_dtype", "out_dtype", "out_dtype"],
        ["M", "N", "K", "batch1.nbx_dtype", "batch2.nbx_dtype", "batch1.nbx_dtype", "input.nbx_dtype"]]
    launched = [[ast.unparse(a) for a in c.args] for c in _calls(LW, "_autotune_headroom_guard(baddbmm_kernel[grid])")]
    assert len(launched) == 2 and all(a[a.index("*classes") - 3:a.index("*classes")] == ["M", "N", "K"] for a in launched)
    pair = ["_lk.bucket_of(_lk.ATTENTION_ROWS, seqlen_q)", "_lk.bucket_of(_lk.ATTENTION_KEYS, seqlen_k)"]
    flashes = [c for c in _calls(AW, "]") if "flash_attention_" in ast.unparse(c.func)]
    keyed = [c for c in flashes if set(pair) & {ast.unparse(a) for a in c.args}]
    assert len(keyed) == 2
    for c in keyed:
        args = [ast.unparse(a) for a in c.args]
        assert args[args.index("headdim") + 1:][:2] == pair
