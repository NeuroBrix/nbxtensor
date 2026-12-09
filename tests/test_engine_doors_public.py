"""Cardless tests for additional public nbxtensor doors needed by the library."""
from __future__ import annotations

import inspect

import nbxtensor
from nbxtensor import device as D, dtype as DT, inspect as I, io as IO, memory as M, nn, random as R, tuning as T


def test_engine_needed_public_doors_present_and_documented():
    for name in ("rand", "randn", "randn_like", "apply_token_bitmask", "outside_nucleus", "penalize_repeats"):
        assert name in nbxtensor.__all__
        assert inspect.getdoc(getattr(nbxtensor, name))

    for name in (
        "set_compute_dtype",
        "get_compute_dtype",
        "set_activations_fp16_safe",
        "get_activations_fp16_safe",
        "attention_operand_alignment",
        "contraction_accumulator_dtype",
        "saturate_scalar",
        "bf16_bits_to_f32",
        "amp_fp32_output_dtype",
        "built_output_dtype_name",
        "built_output_is_complex",
        "itemsize",
    ):
        assert name in DT.__all__
        assert inspect.getdoc(getattr(DT, name))

    for name in ("unit_flash_takes", "sdpa_route", "seed_autotune", "capture_autotune"):
        assert name in T.__all__
        assert inspect.getdoc(getattr(T, name))

    for name in ("pool_hidden", "gated_delta_rule", "group_norm_statistics", "group_norm_apply"):
        assert name in nn.functional.__all__
        assert inspect.getdoc(getattr(nn.functional, name))

    for name in (
        "SeededDrawStream",
        "seeded_gaussian",
        "draw_from_probabilities",
        "draw_from_masked_logits",
        "apply_repetition_penalty",
        "pinned_seed",
        "pinned_normal",
    ):
        assert name in R.__all__
        assert inspect.getdoc(getattr(R, name))

    for name in (
        "release_flow_memory",
        "break_aliases",
        "parse_device_idx",
        "parse_device_idxs",
        "needs_move",
        "transfer_tensor",
        "StepStabilizer",
        "ExpertSlotStore",
        "HeldExperts",
        "HostSpill",
        "HostPages",
        "DeferredFrees",
        "arena_layout",
        "tensor_nbytes",
        "keys_seq_major",
        "one_head_per_group",
        "held_ids",
        "chunk_rows",
    ):
        assert name in M.__all__
        assert inspect.getdoc(getattr(M, name))

    assert "host_values" in I.__all__
    assert inspect.getdoc(I.host_values)
    assert "gpu_backend" in D.__all__
    assert "set_cpu_threads" in D.__all__
    assert inspect.getdoc(D.gpu_backend)
    assert inspect.getdoc(D.set_cpu_threads)
    for name in (
        "set_fp64_support",
        "backend_kernels_read_data_ptr",
        "device_label",
        "invalidate_device_cache",
        "is_apple_silicon",
        "cpu_backend_installed",
        "prewarm_compiler",
        "device_facts",
        "device_files",
    ):
        assert name in D.__all__
        assert inspect.getdoc(getattr(D, name))

    for name in ("arch_fingerprint", "launch_keys", "tiling_sizes", "certified", "matrix_unit", "OperandSpec"):
        assert name in T.__all__
        assert inspect.getdoc(getattr(T, name))

    for name in ("host_memory_state", "oom_advice"):
        assert name in M.__all__
        assert inspect.getdoc(getattr(M, name))

    for name in ("ShardMaps", "can_drop_pages", "SF_DTYPE_INFO", "mapped_view", "fp16_range_scan",
                 "load_to_pinned_host", "held_form", "place_in_arena", "place_held"):
        assert name in IO.__all__
        assert inspect.getdoc(getattr(IO, name))

    for name in ("autotune_bucket", "autotune_cache", "autotune_harness", "autotune_settings", "launch_observer",
                 "declare_proof_cards", "kernel_qual", "TileBlend", "BroadcastClonePyroxy",
                 "FusionUpsampleProxy", "ChainSentinel", "axis_slices"):
        assert name in T.__all__
        assert inspect.getdoc(getattr(T, name))

    for name in ("tile_window", "add_inplace", "make_upsample_proxy_interceptor",
                 "pair", "resolve_chain_weights", "band_streamed_chain", "l2_normalize"):
        assert name in nn.functional.__all__
        assert inspect.getdoc(getattr(nn.functional, name))

    for name in ("install_help", "cpu_backend", "metal_backend", "backend_floor", "level_zero",
                 "device_names", "process_memory", "device_measure", "install_metal", "runtime"):
        assert name in D.__all__
        assert inspect.getdoc(getattr(D, name))

    for name in ("shadow_launch", "spill_bytes_per_position", "kv_host_tier", "KVSession",
                 "block_upload", "pool_simulate"):
        assert name in M.__all__
        assert inspect.getdoc(getattr(M, name))

    for name in ("constant_load_dtype", "contraction_accumulator_bytes"):
        assert name in DT.__all__
        assert inspect.getdoc(getattr(DT, name))

    assert "shape" in nbxtensor.__all__

    from nbxtensor import quant as Q
    assert "STORAGE_LEAVES" in Q.__all__
    for name in ("cpu_blas", "host_measure", "frozen_plan", "install_launcher"):
        assert name in D.__all__
        assert inspect.getdoc(getattr(D, name))
    assert "conv3d_chunked" in nn.functional.__all__
    assert inspect.getdoc(nn.functional.conv3d_chunked)
    for name in ("cold_read_gbps", "evict"):
        assert name in IO.__all__
        assert inspect.getdoc(getattr(IO, name))
    for name in ("device", "kernel_names"):
        assert name in nbxtensor.__all__
        assert inspect.getdoc(getattr(nbxtensor, name))
    for name in ("chunk_rule", "paged_kv"):
        assert name in M.__all__
        assert inspect.getdoc(getattr(M, name))
    assert "policy" in DT.__all__
    assert inspect.getdoc(DT.policy)
    assert "safetensors" in IO.__all__
    assert inspect.getdoc(IO.safetensors)


def test_module_getter_doors_actually_resolve():
    for getter_name in (
        "tiling_sizes",
        "autotune_bucket",
        "autotune_cache",
        "autotune_harness",
        "autotune_settings",
        "launch_observer",
        "launch_keys",
        "certified",
        "oracles",
    ):
        mod = getattr(T, getter_name)()
        assert mod is not None, f"tuning.{getter_name}() returned None"

    for getter_name in (
        "install_help",
        "cpu_backend",
        "metal_backend",
        "backend_floor",
        "level_zero",
        "device_names",
        "process_memory",
        "device_measure",
        "install_metal",
        "runtime",
        "cpu_blas",
        "host_measure",
        "frozen_plan",
        "device_facts",
        "device_files",
    ):
        mod = getattr(D, getter_name)()
        assert mod is not None, f"device.{getter_name}() returned None"
