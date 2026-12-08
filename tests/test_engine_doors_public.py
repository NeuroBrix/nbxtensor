"""Cardless tests for additional public nbxtensor doors needed by the engine."""
from __future__ import annotations

import inspect

import nbxtensor
from nbxtensor import device as D, dtype as DT, inspect as I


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
    ):
        assert name in DT.__all__
        assert inspect.getdoc(getattr(DT, name))

    assert "host_values" in I.__all__
    assert inspect.getdoc(I.host_values)
    assert "gpu_backend" in D.__all__
    assert "set_cpu_threads" in D.__all__
    assert inspect.getdoc(D.gpu_backend)
    assert inspect.getdoc(D.set_cpu_threads)
