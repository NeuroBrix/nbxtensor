"""Autotune tiles are filtered by the hardware's real shared-memory budget.

Every vendor profile has declared `memory.max_shared_memory_per_block` since
the profiles were written, and until 2026-09-03 nothing read it. The autotune
space was picked by architecture NAME, with the stated reasoning that anything
unrecognised should take "the Volta subset, which fits the smallest budget".

That reasoning is false in both directions:

* **Apple** has 32 KB of threadgroup memory against Volta's 96 KB. The largest
  Volta tile wants 72 KB and cannot run on an Apple GPU at all.
* **CDNA1/2** declare 64 KB, so the same 72 KB tile is out of reach there too -
  and CDNA reached the Volta space by accident in the first place (a string
  arch failing an `isinstance(cap, int)` test), which the selection docstring
  already flagged as a first-light task.

The binding constraint of this file is the FIRST test: filtering must not move
a single config on the hardware the library is validated on. A "portability"
change that quietly narrows Volta's measured space would be a regression
wearing a feature's clothes.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from nbxtensor.backend import device_files
from nbxtensor._impl.ops._configs import arch_smem_budget, configs_within_smem_budget, smem_bytes_for_config
from nbxtensor._impl.ops.matmul import _MATMUL_AUTOTUNE_AMPERE_PLUS, _MATMUL_AUTOTUNE_VOLTA


def _accelerator_vendor_files():
    import yaml
    out = sorted(p for _v, _n, p in device_files.names()
                 if (yaml.safe_load(p.read_text()) or {}).get("device_prefix") != "cpu")
    assert out, "no accelerator device file found"
    return out


def _documentation_sourced_unmeasured(path) -> bool:
    import yaml
    text = Path(path).read_text()
    memory = (yaml.safe_load(text) or {}).get("memory") or {}
    return "DOCUMENTATION-SOURCED AND UNMEASURED" in text and "deferred_drain_cliff_bytes" not in memory


def _vendor_file(path):
    p = Path(path)
    return device_files.read(p.parent.name, p.stem)


pytestmark = pytest.mark.usefixtures("device_profile_comes_back")


def _budget(vendor: str, arch: str) -> int:
    cfg = device_files.read(vendor, arch)
    return int(cfg["memory"]["max_shared_memory_per_block"])


# --- the change must be invisible where the library is validated -------------

def test_volta_keeps_every_config_it_had():
    """The measured Phase 1.5 space is untouched on the hardware that measured
    it. If this ever fails, the filter is deleting validated configs."""
    kept = configs_within_smem_budget(_MATMUL_AUTOTUNE_VOLTA,
                                      _budget("nvidia", "volta"))
    assert len(kept) == len(_MATMUL_AUTOTUNE_VOLTA)


def test_ampere_keeps_every_config_it_had():
    kept = configs_within_smem_budget(_MATMUL_AUTOTUNE_AMPERE_PLUS,
                                      _budget("nvidia", "ampere"))
    assert len(kept) == len(_MATMUL_AUTOTUNE_AMPERE_PLUS)


# --- the physics ------------------------------------------------------------

def test_the_working_set_is_both_operand_slabs_times_the_stage_count():
    """A blocked matmul stages [BLOCK_M,BLOCK_K] of A and [BLOCK_K,BLOCK_N] of
    B per pipeline stage. That quantity is what spilled on Volta at 98-145 ms
    in the Phase 1.5 measurement."""
    import triton

    cfg = triton.Config({'BLOCK_M': 64, 'BLOCK_N': 128, 'BLOCK_K': 64,
                         'GROUP_M': 8}, num_stages=3, num_warps=4)
    assert smem_bytes_for_config(cfg, dtype_bytes=2) == (64 * 64 + 64 * 128) * 2 * 3
    assert smem_bytes_for_config(cfg, dtype_bytes=2) == 73728          # 72 KB


def test_a_config_with_no_tile_declares_no_constraint():
    """Element-wise spaces name BLOCK_SIZE, not a tile. They must pass the
    filter untouched rather than be measured with a formula that does not
    describe them - which is also why conv2d's BLOCK_BHW space is not
    filtered here."""
    import triton

    assert smem_bytes_for_config(triton.Config({'BLOCK_SIZE': 1024})) == 0


# --- what the budget actually excludes --------------------------------------

def test_the_largest_volta_tile_cannot_run_on_apple():
    """32 KB against a 72 KB tile. This is the concrete reason 'send Apple to
    the Volta subset' was wrong."""
    biggest = max(_MATMUL_AUTOTUNE_VOLTA, key=smem_bytes_for_config)
    assert smem_bytes_for_config(biggest) > _budget("apple", "apple_silicon")
    kept = configs_within_smem_budget(_MATMUL_AUTOTUNE_VOLTA,
                                      _budget("apple", "apple_silicon"))
    assert biggest not in kept
    assert 0 < len(kept) < len(_MATMUL_AUTOTUNE_VOLTA)


def test_cdna_excludes_the_tile_it_used_to_inherit():
    """CDNA1/2 declare 64 KB, so the 72 KB tile was never viable there - it was
    offered only because the space was chosen by name."""
    kept = configs_within_smem_budget(_MATMUL_AUTOTUNE_VOLTA,
                                      _budget("amd", "cdna2"))
    assert len(kept) < len(_MATMUL_AUTOTUNE_VOLTA)
    assert all(smem_bytes_for_config(c) <= 65536 for c in kept)


# --- refusing to guess ------------------------------------------------------

def test_no_profile_means_no_filtering():
    """Filtering on an invented budget would silently delete working configs.
    A config never offered can never be chosen; one that spills is measured by
    the autotuner and rejected. So the safe direction is to leave it alone."""
    assert configs_within_smem_budget(_MATMUL_AUTOTUNE_VOLTA, None) is _MATMUL_AUTOTUNE_VOLTA
    assert configs_within_smem_budget(_MATMUL_AUTOTUNE_VOLTA, 0) is _MATMUL_AUTOTUNE_VOLTA


def test_the_space_is_never_emptied():
    """An empty autotune list is an import-time crash. A single too-large
    config is a slow kernel. The second is survivable."""
    kept = configs_within_smem_budget(_MATMUL_AUTOTUNE_VOLTA, 1)
    assert len(kept) == 1


# --- the profiles are the source of truth -----------------------------------

@pytest.mark.parametrize("path", _accelerator_vendor_files(),
                         ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_every_profile_declares_the_budget(path):
    """A new architecture that forgets this key gets no filtering at all, and
    would silently inherit tiles it cannot run."""
    cfg = _vendor_file(path)
    assert (cfg.get("memory") or {}).get("max_shared_memory_per_block"), (
        f"{path.parent.name}/{path.name} declares no "
        f"memory.max_shared_memory_per_block")


@pytest.mark.parametrize("path", _accelerator_vendor_files(),
                         ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_every_profile_is_findable_by_its_compute_capability(path):
    """Resolution is data, not a mapping table: the budget is found by matching
    the Triton target against `compute_capability`. A profile that omits it is
    unreachable, and the failure would be invisible - no filtering, no error."""
    cfg = _vendor_file(path)
    assert str(cfg.get("compute_capability", "")).strip(), (
        f"{path.parent.name}/{path.name} declares no compute_capability, so no "
        f"Triton target can ever resolve to it")


def test_the_running_machine_resolves_to_its_own_profile():
    budget = arch_smem_budget()
    if budget is None:
        pytest.skip("no GPU / no matching profile on this host")
    declared = {_budget(p.parent.name, p.stem) for p in _accelerator_vendor_files()}
    assert budget in declared, (
        "the resolved budget came from somewhere other than a vendor profile")


# --- the schema is uniform, or consumers must branch on vendor --------------

_REFERENCE = "nvidia/volta"

# Keys the reference declares that another profile may legitimately omit,
# each with the reason. Anything NOT on this list is a schema gap.
_MAY_OMIT = {
    "memory.sdpa_math_max_chunks":
        "the deterministic-SDPA routing budget is a Volta-SIMT remedy "
        "(P-TRITON-MOE-DETERMINISM-RESIDUAL); the race does not transfer to "
        "other backends, and every other profile records that as 0 or absent",
    "memory.sdpa_math_scores_device_fraction": "same routing budget",
    "memory.compiled_allocator_settings":
        "optional by contract (core/runtime/torch_allocator.py): a profile that declares none "
        "runs torch's own allocator default. The value is a fact proven on a stack, declared "
        "where a plan was measured under it (NVIDIA). Apple's MPS allocator does not read the "
        "caching-allocator settings at all; on ROCm expandable segments are vendor-gated per "
        "release and architecture (pytorch/pytorch#192814 unskips its tests only on ROCm 10.0+, "
        "pytorch/pytorch#184880), so CDNA declares it once a plan is proven under it",
    "autotune.buckets.elements":
        "optional by contract (kernels/autotune_bucket.ladder_for): the element-wise classes are a ladder MEASURED "
        "per architecture (volta.yml's comment names the measurement); a profile that has not measured it keys "
        "the element count on its own `default` ladder - more classes, each certified, none wrong",
    "memory.compiled_allocator_retention":
        "stated as a table where the compiled allocator keeps the heaps it frees (Apple: dedicated_heap_min_bytes, "
        "round_bytes) and as null where it reuses freed memory (NVIDIA): the reference's null leaf is the other "
        "profiles' table; AMD states it once a compiled plan runs there "
        "(pytorch/core/runtime/graph/compiled_sequence.py refuses a vendor file that states nothing)",
}
_MAY_OMIT.update({
    "fp32_dot.tf32_default":
        "optional by contract (nbxtensor ops/launch_keys.fp32_dot_takes_tf32): absent, the device's default fp32 dot is "
        "strict fp32; stated true where it runs reduced precision (TF32 on Ampere and newer, xf32 on CDNA3)",
    "gemv_rows.max_rows":
        "optional by contract (nbxtensor ops/launch_keys.gemv_rows_max): absent, `mm` runs rows 1 to 4 as GEMVs and the rest "
        "on the GEMM route; a device states more only where that route is MEASURED slower than the weight-once GEMV rows "
        "(Volta's FMA GEMM at 5 to 15 rows; an M4 Pro's matrix GEMM there is faster, so Apple states none)",
    "block_sizes.dequant_gemv.min_programs":
        "optional by contract (nvidia/volta.yml: key absent or 0 -> no width adaptation): two waves of the device's "
        "compute units, stated where those units are counted on a card (AMD CDNA4/RDNA, Intel: owed at first light)",
    "memory.triton_runtime_growth_mb":
        "a MEASURED fact of a device (the runtime's growth during a run, outside every allocator): optional by contract "
        "(pytorch/prism/solver._runtime_growth_fact - unmeasured, not priced, and the plan says so); a device states it once "
        "measured there, never borrowed",
    "memory.compiled_runtime_growth_mb": "same contract, the compiled engine's growth",
    "memory.state_page_granule_bytes":
        "optional by contract (core/state/price.py refuses by name a paged state priced on a device that states no "
        "page granule): stated where the state engine's pages were measured",
    "memory.async_release": "same contract, read with the page granule (core/state/price.py)",
    "memory.compiled_conv3d_workspace_input_fraction":
        "the compiled engine's 3-D convolution workspace, measured per convolution library (cuDNN on NVIDIA, MPS on "
        "Apple): optional by contract - pytorch/prism/op_workspace.conv3d_workspace_bytes refuses by name a plan that "
        "prices a compiled conv3d on a device that states none (AMD's MIOpen: not measured, so refused, never borrowed)",
    "memory.compiled_conv3d_workspace_floor_bytes": "the same workspace's floor, the same contract (op_workspace.conv3d_workspace_bytes)",
    "autotune.buckets.M":
        "optional by contract (nbxtensor ops/autotune_bucket.ladder_for): absent, M keys on the file's own `default` "
        "dimension ladder, and a file without one is refused by name; a dedicated M ladder is adopted on measurement "
        "(/bucket-loss) only",
    "autotune.buckets.gemm_rows":
        "the rows of a matrix product alone, the same contract: absent, a product keys on the file's `M` ladder, then on "
        "its `default`; the ladder is declared where the loss of its classes was measured (volta, apple_m4_pro)",
    **{f"autotune.buckets.{dim}": "the same contract as `gemm_rows`, for the rows of this kernel family"
       for dim in ("softmax_rows", "layer_norm_rows", "rms_norm_rows", "reduce_rows")},
    **{f"autotune.buckets.{dim}": f"the same contract, for one dimension of the batched GEMM: absent, it keys on the "
       f"file's `{of}` ladder, then on its `default`" 
       for dim, of in (("batched_columns", "N"), ("batched_depth", "K"))},
    "autotune.buckets.one_deep_columns":
        "the same contract, for the columns of an fp32 batched GEMM of depth 1: absent, they key on the file's "
        "`batched_columns` ladder, and so on down; declared where the loss of its classes was measured (volta)",
    **{f"autotune.buckets.{dim}": f"the same contract, for one length of a flash attention: absent, it keys on the file's "
       f"`{of}` ladder, then on its `default`; declared where the loss of its classes was measured (volta)"
       for dim, of in (("attention_rows", "M"), ("attention_keys", "N"))},
    "autotune.buckets.splits": "the splits of a paged decode, the same contract: absent, they key on the file's `default`",
    "autotune.buckets.conv_out_width":
        "the output width of a 2-D convolution: absent, it keys exact (ops/autotune_bucket.CONV_OUT_WIDTH); the ladder is "
        "declared where the loss of its classes was measured (volta, apple_m4_pro)",
    "autotune.buckets.conv_patches":
        "the patches of a patch embedding: absent, they key exact (ops/autotune_bucket.CONV_PATCHES); the ladder is declared "
        "where the loss of its classes was measured (volta)",
    "sdpa_thresholds":
        "absent BY DESIGN where the flash attention is measured correct at every head dim (flash.any_head_dim_correct, "
        "Apple): a head dim routes like a power of two on the device's scores budget, no threshold table "
        "(tests/test_the_flash_takes_every_head_dim_where_measured.py holds that no Apple file carries one)",
    "memory.max_registers_per_thread":
        "optional by contract (ops/_configs.fits_thread_registers): a profile that declares no per-thread bound bounds "
        "nothing there - Apple's lowering bounds a reduced extent itself (backend.capabilities.reduced_extent_max)",
    "memory.deferred_drain_cliff_bytes":
        "stated where measured (V100, M4 Pro); elsewhere the library policy's fraction of the device's memory "
        "(config/vendors/policies.yml, derived from Volta; the branch twin hardware_facts.resolve)",
    "memory.deferred_drain_pressure_reserve_bytes": "the same: stated where measured, else the policy's fraction",
    "memory.deferred_drain_floor_bytes":
        "MEASURED once on a card of the family; unmeasured, the reader drains at the cliff and says so "
        "(triton/prism/memory_budget.deferred_drain_policy_of)",
    "memory.deferred_drain_freecheck_interval": "read with its default, 8 ops (the same reader)",
    "memory.compiled_stream_driver_over_price":
        "stated as a table where measured (the M4 Pro: `vae: {ratio, source}`) and as null where not (V100): the "
        "reference's null leaf is the measured profiles' table",
})
#: Whole sections a profile may omit, by prefix, each with the reason.
_MAY_OMIT_PREFIX = {
    "measured.":
        "a machine's MEASURED facts (bandwidths, matmul and GEMV rates, the loaders' rates; pytorch/prism/facts_probe, "
        "tools/profile_facts.py), measured at a machine's first launch: optional by contract - pytorch/prism/time_estimate "
        "ranks plans without a time estimate until then and the explanation says so; never borrowed from another chip",
}
_MAY_OMIT.update({f"matrix_unit.{k}": (
    "optional by contract (nbxtensor._impl.ops.matrix_units.matrix_unit): only an arch whose matrix unit Triton does "
    "not lower `tl.dot` onto declares one (Volta, triton-lang/triton#5066); absent, every kernel keeps tl.dot")
    for k in ("shape", "operand_dtype", "accumulator_dtype", "flash", "mm", "fp32_split.operands", "fp32_split.mm", "fp32_split.flash", "fp32_split.conv")})


def _per_capability(value) -> bool:
    """A map keyed by device capability ("8.6", "10.7": a minor and its own figures) is DATA, not schema: which minors
    a vendor documents is a fact of that vendor's hardware, so neither the map nor its entries are keys every profile
    must declare."""
    import re
    return isinstance(value, dict) and bool(value) and all(re.fullmatch(r"\d+\.\d+", str(k)) for k in value)


def _flatten(d, prefix=""):
    out = {}
    for key, value in (d or {}).items():
        full = f"{prefix}{key}"
        if _per_capability(value):
            continue
        if isinstance(value, dict):
            out.update(_flatten(value, full + "."))
        else:
            out[full] = value
    return out


#: What a DOCUMENTATION-SOURCED AND UNMEASURED profile (its header says so: written with no such card, every value
#: read from the vendor's documentation, nvidia/ada.yml for GitHub issue 6) may leave unstated, and why: no vendor
#: document gives these; each is MEASURED on a card (tiles, thresholds, ladders, screens, the dead-tensor queue, the
#: pool) and the owner's rule of 2026-11-17 forbids copying them from a neighbouring architecture. All belong to the
#: Triton branch, and such a profile states no `memory.deferred_drain_cliff_bytes`, so a Triton plan on it is refused
#: by name (pytorch/prism/memory_budget.deferred_drain_policy_of; held by
#: tests/prism/test_every_nvidia_architecture_the_detector_names_has_a_profile_or_is_refused_by_name.py). The
#: compiled engine reads none of them. A key outside this list is still required of such a profile.
_UNMEASURED_MAY_OMIT_PREFIX = ("autotune.", "autotune_screen_rtol.", "block_sizes.", "pipelining.")
_UNMEASURED_MAY_OMIT = {
    "autotune_screen_max_bytes",
    "tiling.extent_lattice", "memory.alloc_pool_fit_slack_fraction", "memory.alloc_pool_parked_cap_fraction",
    "memory.deferred_drain_cliff_bytes", "memory.deferred_drain_floor_bytes", "memory.deferred_drain_freecheck_interval",
    "memory.deferred_drain_pressure_reserve_bytes", "memory.sdpa_math_max_scores_bytes",
    "memory.sdpa_math_min_chunk_rows",
}



@pytest.mark.parametrize("path", _accelerator_vendor_files(),
                         ids=lambda p: f"{p.parent.name}/{p.stem}")
def test_every_profile_declares_what_the_reference_declares(path):
    """One hardware concept, one key name, in every profile.

    The AMD profiles declared 64-wide wavefronts as `memory.wavefront_size`
    while every other profile called the same concept `memory.warp_size`. No
    consumer existed yet, which is exactly what made it dangerous: the first
    reader of `memory.warp_size` would have got nothing on AMD and fallen back
    to 32 - wrong by 2x, silently, on every CDNA card.

    A schema whose key names depend on the vendor forces every consumer to
    branch on vendor to find a value, which is the anti-pattern the data-driven
    hardware engine exists to remove.
    """
    name = f"{path.parent.name}/{path.stem}"
    if name == _REFERENCE:
        return
    reference = set(_flatten(device_files.read("nvidia", "volta")))
    cfg = _vendor_file(path)
    mine = set(_flatten(cfg))
    missing = sorted(k for k in reference - mine - set(_MAY_OMIT) if not k.startswith(tuple(_MAY_OMIT_PREFIX)))
    if _documentation_sourced_unmeasured(path):
        missing = [k for k in missing if k not in _UNMEASURED_MAY_OMIT and not k.startswith(_UNMEASURED_MAY_OMIT_PREFIX)]
    assert not missing, (
        f"{name} does not declare, and has no recorded reason to omit:\n  "
        + "\n  ".join(missing)
        + "\n\nEither add the key, or add it to _MAY_OMIT in this file with "
          "the reason it does not apply to this architecture."
    )


# --- the resolver must agree with runtime detection -------------------------

def test_capability_resolution_covers_more_than_three_cards(monkeypatch):
    """Only three NVIDIA profiles exist (7.0, 8.0, 9.0). Matching the
    capability EXACTLY therefore covered V100, A100 and H100 and nothing else:
    a T4 (7.5), an A10 or 3090 (8.6), and an L4 or 4090 (8.9) resolved to no
    profile and got no filtering at all.

    Prism's runtime detection maps these by capability MAJOR
    (`_NVIDIA_ARCH_MAP`: "8" -> ampere), so a card whose runtime profile is
    ampere while its autotune space was chosen as if no profile existed is a
    disagreement inside the library about its own hardware.
    """
    import types

    from nbxtensor._impl.ops import _configs
    from nbxtensor.backend import launcher

    # The capability comes from the launcher's target (engine data), never
    # from Triton's driver probe (backend isolation, universal since 2026-09-05).
    # 7.5 and 8.9 resolve to their own profiles since 2026-11-17 (GitHub issue 6): before, a T4 took Volta's 96 KB
    # and an RTX 4070 Ampere's 164 KB, budgets larger than the 64 KB and 99 KB NVIDIA documents for them. 8.6 resolves
    # to Ampere's file, the profile its shipped hardware files plan and launch on (no 8.6 profile ships), and reads the
    # figure that file documents for 8.6 itself (its per-capability map, nbxtensor since 1188: 99 KB), not 8.0's.
    for sm, expect in ((70, "nvidia/volta"), (75, "nvidia/turing"),
                       (80, "nvidia/ampere"), (86, "nvidia/ampere"),
                       (89, "nvidia/ada"), (90, "nvidia/hopper"), (100, "nvidia/blackwell")):
        monkeypatch.setattr(launcher, "target",
                            lambda sm=sm: types.SimpleNamespace(arch=sm, backend="cuda"))
        got = _configs.arch_smem_budget()
        vendor, arch = expect.split("/")
        own = ((device_files.read(vendor, arch).get("memory") or {}).get("by_capability") or {})
        want = int((own.get(f"{sm // 10}.{sm % 10}") or {}).get("max_shared_memory_per_block") or _budget(vendor, arch))
        assert got == want and _configs.active_vendor_profile().get("_profile") == arch, (
            f"sm_{sm} resolved to {got} ({_configs.active_vendor_profile().get('_profile')}), expected {expect}'s "
            f"{want}")


def test_an_unknown_capability_still_declines_to_guess(monkeypatch):
    """A major with no profile at all, on a card whose driver answers nothing, must return None, not the nearest
    number - filtering on an invented budget deletes working configs. (A card no device file covers runs on its own
    driver's answer, `_read_budget`: a reading, not a guess; so the test states that the driver answers nothing.)"""
    from nbxtensor._impl.ops import _configs
    from nbxtensor.backend import launcher
    monkeypatch.setattr(launcher, "arch_name", lambda: 30)
    monkeypatch.setattr(_configs, "_device_facts", lambda: (None, {"facts": {}, "documented": {}, "refused": {}}))
    assert _configs.arch_smem_budget() is None
