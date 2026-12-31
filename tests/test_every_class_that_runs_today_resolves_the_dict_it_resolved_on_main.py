"""Nothing changes for a class that runs today: every compute capability a device file lists (its
`compute_capability` and the minors of its `memory.by_capability`) resolves, through the library's own path
(`_configs._profiles_for`: exact file, major base with its `by_capability` figures, declared prefix), to the device
dict and shared-memory budget it resolved to on library main 50597afcc7a3.

Main's dicts are the fixture `_device_dicts_on_main_50597afcc7a3.json`, written by `_record_device_dicts_on_main.py`
(beside this file) from a worktree of that commit as it stands. No card: resolution reads the device files only.

No difference is allowed: every capability's budget and dict must be identical to main's, byte for byte as JSON
(8.6 resolves to ampere.yml with its memory.by_capability "8.6" figures, 12.x to blackwell_consumer.yml, as on main).
A future device-file change that moves a value a listed capability reads must name and justify its difference here.

What it catches: a device file given to a capability that resolved elsewhere (422a351 gave 8.6 a file of its own and
so dropped ampere.yml's block sizes, SDPA thresholds and three memory values from its resolution) - red."""
import json
from pathlib import Path

import pytest

from _record_device_dicts_on_main import listed_capabilities, resolve

FIXTURE = Path(__file__).with_name("_device_dicts_on_main_50597afcc7a3.json")
MAIN = json.loads(FIXTURE.read_text())["capabilities"]


pytestmark = pytest.mark.usefixtures("device_profile_comes_back")


def test_the_fixture_was_recorded_on_main_for_every_capability_listed_today():
    """Every capability a device file lists today is in main's fixture, and each resolved to a dict on main."""
    listed = set(listed_capabilities())
    assert listed == set(MAIN), sorted(listed ^ set(MAIN))
    unresolved = {c for c in listed if (MAIN.get(c) or {}).get("profile") is None}
    assert not unresolved, f"listed today, no resolution on main: {sorted(unresolved)}"


#: Named, justified difference since main 50597afcc7a3 (GitHub issue #6): Maxwell, Pascal, Turing, Ada,
#: Blackwell and Blackwell-consumer device profiles now declare the `autotune.buckets` ladder
#: (`elements`, `default`, `W`) so Triton autotuning on those architectures (e.g. RTX 4070 sm_89) no longer
#: fails on a missing `autotune.buckets` block. Every other key and every shared-memory budget remain
#: byte-for-byte identical to main's fixture.
_ADDED_AUTOTUNE_BUCKETS_CAPABILITIES = frozenset({
    "5.0", "5.2", "5.3", "6.0", "6.1", "6.2", "7.5", "8.9",
    "10.0", "10.1", "10.3", "10.7", "12.0", "12.1",
})


#: Every device file states the dtype an attention's softmaxed weights meet a half V at: `single` on Apple, where a
#: second rounding was measured, V's own elsewhere, which those kernels already did.
_ADDED_ATTENTION_WEIGHTS = ("precision", "attention_weights")

#: Named, justified difference since main 50597afcc7a3 (GitHub issue #34): the same capabilities' device files now
#: declare the autotune correctness screen's settings, which a Triton launch refuses without ("the hardware profile
#: declares no `autotune_screen_max_bytes`" on an RTX 4070). The values are volta's, ampere's and hopper's, with their
#: source: they belong to the dtype and the host, not the card. The same files state, each with its source, the
#: settings they left to an absence: the pipelining cap and the math attention's budget (by whether the class has
#: asynchronous copies, compute capability 8.0 and up), the math prefill's row floor and the pool's parked cap (the
#: policy bounds of volta, ampere and hopper). Each added key is popped below; nothing else may move.
_ADDED_SCREEN_KEYS = (
    ("autotune_screen_rtol",), ("autotune_screen_max_bytes",), ("pipelining",),
    ("memory", "sdpa_math_max_scores_bytes"), ("memory", "sdpa_math_min_chunk_rows"),
    ("memory", "alloc_pool_parked_cap_fraction"),
)


#: Named, justified difference since main 50597afcc7a3: the M=1 dequant-GEMV grid target is
#: two waves times the device's live multiprocessor count (`linalg_wrappers._dequant_gemv_min_programs`), so these
#: classes' device files no longer state `block_sizes.dequant_gemv.min_programs` (each was 2 waves x one named card's
#: count). It is popped from main's side and must be absent now; nothing else may move.
_REMOVED_DEQUANT_GEMV_CAPABILITIES = frozenset({"7.0", "7.2", "8.0", "8.6", "8.7", "9.0", "gfx908", "gfx90a", "gfx942"})


#: Named, justified difference since main: the `block_sizes` rows nothing reads
#: (`test_no_device_file_carries_a_block_size_nothing_reads`) are gone from every device file. Each is popped from
#: main's side where main had it and must be absent now; a `block_sizes` left empty is the file's section removed.
_REMOVED_UNREAD_BLOCK_SIZES = ("bmm", "conv2d", "default", "reduction")


#: Named, justified difference since main 50597afcc7a3 (3a30ca1, 2026-12-05, "A sweep candidate that never completes is
#: refused by name and the sweep goes on"): every device file states `autotune.completion_bound_s`, the bound on one
#: autotune candidate's first launch (`backend/completion_bound.py`), 60 s with its source. Before it a launch that never
#: completed held the run for ever. It is popped from now's side for every capability and must be 60; nothing else may
#: move.
_ADDED_COMPLETION_BOUND = (("autotune", "completion_bound_s"), 60)

#: Named, justified difference since main 9d778e2ffeef (2026-12-23): every device file states `autotune.timed_interval`,
#: what one timed interval of a sweep candidate lasts at least and the most launches it holds (`launcher.do_bench`), with
#: its source. It is popped from now's side for every capability; nothing else may move.
_ADDED_TIMED_INTERVAL = ("autotune", "timed_interval")

#: Named, justified difference since main 65b0ed47295b: every device file states `memory.last_level_cache_bytes`, the
#: last cache before memory, with its source; an autotune sweep sizes its one cache-flush scratch from it
#: (`launcher.bench_flush_bytes`) where it took 256 MiB per call. It is popped from now's side for every capability and
#: must be a positive integer; a `memory` section left empty is the key's own; nothing else may move.
_ADDED_LAST_LEVEL_CACHE = ("memory", "last_level_cache_bytes")

#: Named, justified difference since main e39aa252a736: Volta's device file states `gemv_rows.max_rows` (5), how far above
#: 4 rows `mm` still runs as one weight-once GEMV launch (`launch_keys.gemv_rows_max`; absent = 4). Popped from now's side
#: for these capabilities and it must be 5; nothing else may move.
_ADDED_GEMV_ROWS_CAPABILITIES = frozenset({"7.0", "7.2"})


#: Named, justified difference since main d3fee48dcd7c: the device files of the architectures whose default fp32 `tl.dot`
#: runs TF32 (Ampere, Ada, Hopper, Blackwell, Blackwell-consumer, and AMD CDNA3's gfx942) state `fp32_dot.tf32_default` (true), read by
#: `launch_keys.fp32_dot_takes_tf32`; absent means strict fp32. Popped from now's side for these capabilities and it must
#: be true; nothing else may move.
_ADDED_FP32_DOT_CAPABILITIES = frozenset({
    "8.0", "8.6", "8.7", "8.9", "9.0", "10.0", "10.1", "10.3", "10.7", "12.0", "12.1", "gfx942",
})


#: Named, justified difference since main 4a9a6ebc6328 (card 3702, 2026-12-21): the OPEN row of a bucket ladder
#: (`up_to: null`) is a quarter-octave (`per_octave: 4`, `autotune_bucket.PerOctave`), as the files' comments already
#: called those rows, instead of a fixed step forever. Every bounded row stays. On main's side each ladder's open row is
#: rewritten so, and it must then equal now's; the `elements` ladder (not a dimension) keeps its open step.
_OPEN_ROW_PER_OCTAVE = {"up_to": None, "per_octave": 4}


#: Named, justified difference since main 6fe1f56c (card 3849, 2026-12-23): Volta's and the M4 Pro's device files state
#: the measured ladders of a kernel family's rows, of a decode's splits and (2026-12-25) of a batched product's columns
#: and depth, which keyed on `M` or `default` before.
#: Popped from now's side for these capabilities; that every class top of them was one before is held by
#: `test_a_matrix_product_classes_its_rows_on_its_own_ladder`; nothing else may move.
_ADDED_ROW_LADDERS_CAPABILITIES = frozenset({"7.0", "7.2", "apple-m4-pro"})
_ROW_LADDERS = ("gemm_rows", "softmax_rows", "layer_norm_rows", "rms_norm_rows", "reduce_rows", "splits",
                "batched_columns", "batched_depth")

#: Named, justified difference since main 0f58a97 (2026-12-25): Volta's and the M4 Pro's device files state the measured
#: ladder of a 2-D convolution's output width, which keyed exact before. Popped from now's side for these capabilities;
#: the keys it forms are held by `test_a_two_d_convolution_keys_its_output_width_by_class`; nothing else may move.
_CONV_OUT_WIDTH_CAPABILITIES = frozenset({"7.0", "7.2", "apple-m4-pro"})

#: Named, justified difference since main e6ed5c06 (2026-12-27): Volta's device file states the measured ladder of the
#: patches a convolution embeds, which keyed exact before. Popped from now's side; the keys it forms are held by
#: `test_a_patch_convolution_classes_its_number_of_patches`; nothing else may move.
#: Since 2026-12-31 the M4 Pro's device file states its own measured ladder too (apple_m4_pro.yml).
_CONV_PATCHES_CAPABILITIES = frozenset({"7.0", "7.2", "apple-m4-pro"})

#: Named, justified difference since main e6ed5c06 (2026-12-27): Volta's device file states the measured ladders of a
#: flash attention's queries and keys and of the columns of an fp32 batched product of depth 1, which keyed on `M`, `N` and
#: `batched_columns`. Popped from now's side; the keys they form are held by
#: `test_a_long_attention_and_a_one_deep_product_class_a_length_by_the_octave`; nothing else may move.
#: Since 2026-12-31 the M4 Pro's device file states its own three, measured on that chip (apple_m4_pro.yml).
_LENGTH_LADDERS_CAPABILITIES = frozenset({"7.0", "7.2", "apple-m4-pro"})
_LENGTH_LADDERS = ("attention_rows", "attention_keys", "one_deep_columns")


#: Named, justified difference since main d3d1daf (2026-12-24): Volta's one-row convolution widths step by a fraction of
#: their octave (`autotune.buckets.W`), measured with no width losing more than 3 % (volta.yml). On main's side that one
#: ladder is replaced by these rows; that each of their tops was a top before is held by
#: `test_a_one_row_convolution_width_steps_by_a_fraction_of_its_octave_on_volta`; nothing else may move.
_WIDTH_LADDER_CAPABILITIES = frozenset({"7.0", "7.2"})
_WIDTH_LADDER = [{"up_to": 4, "step": 1}, {"up_to": 256, "per_octave": 4}, {"up_to": 8192, "per_octave": 8},
                 {"up_to": None, "per_octave": 4}]

#: Named, justified difference since 2026-12-31: the M4 Pro's output widths under 64 step by 8 and those of 8 193 to
#: 65 536 by 8 192, measured on that chip (apple_m4_pro.yml); held by
#: `test_the_m4_pro_classes_an_audio_length_on_its_measured_ladders`; nothing else may move.
_M4_PRO_WIDTH_LADDER_CAPABILITIES = frozenset({"apple-m4-pro"})
_M4_PRO_WIDTH_ROWS = {"under_64": {"up_to": 64, "step": 8}, "above_8192": [{"up_to": 65536, "step": 8192}]}


def _open_rows_per_octave(profile):
    """`profile` with each dimension ladder's open row written as a quarter-octave (main's side of the difference)."""
    for dim, rows in ((profile.get("autotune") or {}).get("buckets") or {}).items():
        if dim != "elements" and rows and isinstance(rows[-1], dict) and rows[-1].get("up_to") is None:
            rows[-1] = dict(_OPEN_ROW_PER_OCTAVE)
    return profile


def _pop(profile, path):
    """Remove the key at `path` (a tuple of keys) from `profile`; its value, or None when absent."""
    *parents, leaf = path
    node = profile
    for key in parents:
        node = node.get(key) if isinstance(node, dict) else None
    return node.pop(leaf, None) if isinstance(node, dict) else None


@pytest.mark.parametrize("capability", sorted(MAIN))
def test_the_capability_resolves_the_dict_it_resolved_on_main(capability):
    """The capability's shared-memory budget and device dict are main's, identical (modulo named diffs)."""
    import copy
    now, then = resolve(capability), MAIN[capability]
    assert now["budget"] == then["budget"], (capability, then["budget"], now["budget"])
    profile = copy.deepcopy(now["profile"])
    path, bound = _ADDED_COMPLETION_BOUND
    assert _pop(profile, path) == bound, (capability, path)
    assert set(_pop(profile, _ADDED_TIMED_INTERVAL)) == {"ms", "launches"}, capability
    cache = _pop(profile, _ADDED_LAST_LEVEL_CACHE)
    assert isinstance(cache, int) and cache > 0, (capability, cache)
    if profile.get("memory") == {} and "memory" not in then["profile"]:
        del profile["memory"]
    if capability in _ADDED_AUTOTUNE_BUCKETS_CAPABILITIES:
        buckets = (profile.get("autotune") or {}).pop("buckets", None)
        assert isinstance(buckets, dict) and set(buckets) == {"elements", "default", "W"}, capability
        for path in _ADDED_SCREEN_KEYS:
            assert _pop(profile, path) is not None, (capability, path)
    weights = "single" if capability.startswith("apple") else "operand"
    assert _pop(profile, _ADDED_ATTENTION_WEIGHTS) == weights, capability
    if capability in _ADDED_FP32_DOT_CAPABILITIES:
        assert _pop(profile, ("fp32_dot", "tf32_default")) is True, capability
        assert profile.pop("fp32_dot") == {}, capability
    if capability in _ADDED_GEMV_ROWS_CAPABILITIES:
        assert _pop(profile, ("gemv_rows", "max_rows")) == 5, capability
        assert profile.pop("gemv_rows") == {}, capability
    if capability in _ADDED_ROW_LADDERS_CAPABILITIES:
        for dim in _ROW_LADDERS:
            assert _pop(profile, ("autotune", "buckets", dim)), (capability, dim)
    if capability in _CONV_OUT_WIDTH_CAPABILITIES:
        assert _pop(profile, ("autotune", "buckets", "conv_out_width")), capability
    if capability in _CONV_PATCHES_CAPABILITIES:
        assert _pop(profile, ("autotune", "buckets", "conv_patches")), capability
    if capability in _LENGTH_LADDERS_CAPABILITIES:
        for dim in _LENGTH_LADDERS:
            assert _pop(profile, ("autotune", "buckets", dim)), (capability, dim)
    main = then["profile"]
    if capability in _REMOVED_DEQUANT_GEMV_CAPABILITIES:
        main = copy.deepcopy(main)
        assert _pop(main, ("block_sizes", "dequant_gemv")) is not None, capability
        assert _pop(copy.deepcopy(profile), ("block_sizes", "dequant_gemv")) is None, capability
    main = copy.deepcopy(main)
    for key in _REMOVED_UNREAD_BLOCK_SIZES:
        _pop(main, ("block_sizes", key))
        assert _pop(copy.deepcopy(profile), ("block_sizes", key)) is None, (capability, key)
    if main.get("block_sizes") == {}:
        del main["block_sizes"]
    _open_rows_per_octave(main)
    if capability in _WIDTH_LADDER_CAPABILITIES:
        main["autotune"]["buckets"]["W"] = _WIDTH_LADDER
    if capability in _M4_PRO_WIDTH_LADDER_CAPABILITIES:
        rows = main["autotune"]["buckets"]["W"]
        kept = [r for r in rows if r.get("up_to") is None or not 8192 < r["up_to"] <= 65536]
        main["autotune"]["buckets"]["W"] = ([_M4_PRO_WIDTH_ROWS["under_64"]] + kept[1:4] + _M4_PRO_WIDTH_ROWS["above_8192"]
                                            + kept[4:])
    assert profile == main, capability
