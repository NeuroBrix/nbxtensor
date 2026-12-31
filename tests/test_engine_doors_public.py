"""Cardless tests for additional public nbxtensor doors needed by the library."""
from __future__ import annotations

import inspect

import numpy as np
import pytest

import nbxtensor
from nbxtensor import device as D, dtype as DT, host_ops, inspect as I, io as IO, memory as M, nn, random as R
from nbxtensor import tuning as T


def test_engine_needed_public_doors_present_and_documented():
    for name in ("rand", "randn", "randn_like", "apply_token_bitmask", "outside_nucleus", "penalize_repeats"):
        assert name in nbxtensor.__all__
        assert inspect.getdoc(getattr(nbxtensor, name))

    for name in (
        "set_compute_dtype",
        "get_compute_dtype",
        "attention_operand_alignment",
        "attention_weights_precision",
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

    for name in ("pool_hidden", "gated_delta_rule", "group_norm_statistics", "group_norm_partial_sums",
                 "group_norm_from_sums", "group_norm_apply"):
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
        "KV_STAGE_BYTES",
        "kv_stage_bytes",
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
                 "load_to_pinned_host", "held_form", "place_in_arena", "place_held", "place_host_tensors",
                 "convert_workspace_bytes"):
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


def test_the_paged_cache_modes_are_the_ones_the_cache_takes():
    from nbxtensor._impl.ops.paged_kv_quant import validate_kv_quant_mode
    assert M.VALID_KV_QUANT_MODES == ("none", "int8", "int4_asymmetric", "fp8")
    for mode in M.VALID_KV_QUANT_MODES:
        assert validate_kv_quant_mode(mode, 64, 64) == mode
    with pytest.raises(ValueError):
        validate_kv_quant_mode("int2", 64, 64)


def test_the_host_share_of_an_attention_is_the_softmax_it_stands_for():
    rng = np.random.default_rng(3)
    q = rng.standard_normal((4, 8), np.float32)
    k, v = rng.standard_normal((2, 6, 8), np.float32), rng.standard_normal((2, 6, 5), np.float32)
    acc, top, total = host_ops.host_decode_partial(q, k, v, 5, 2, 0.5)
    for head in range(4):
        scores = 0.5 * k[head // 2, :5] @ q[head]
        weights = np.exp(scores - scores.max())
        np.testing.assert_allclose(top[head], scores.max(), rtol=1e-5)
        np.testing.assert_allclose(total[head], weights.sum(), rtol=1e-5)
        np.testing.assert_allclose(acc[head], weights @ v[head // 2, :5], rtol=1e-4, atol=1e-5)
    with pytest.raises(RuntimeError, match="host budget"):
        host_ops.host_decode_partial(q, k, v, 5, 2, 0.5, scores_bytes=1)
