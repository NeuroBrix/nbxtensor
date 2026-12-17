"""Conservative fp16 convolution output store widens to fp32 for wider-graph models when activations_fp16_safe is False."""
from __future__ import annotations

import dataclasses

from nbxtensor import DType
from nbxtensor._impl.ops.conv_wrappers import _conv_out_dtype
from nbxtensor.dtype import compute, set_compute


def test_conv_out_dtype_widens_only_for_wider_graph_on_fp16_conservative_path():
    prev = compute()
    try:
        # fp32 or bf16 graph coerced to fp16 without calibration -> fp32 store
        set_compute(dtype=DType.float16, activations_fp16_safe=False, graph_dtype=DType.float32)
        assert _conv_out_dtype(DType.float16) == DType.float32

        set_compute(dtype=DType.float16, activations_fp16_safe=False, graph_dtype=DType.bfloat16)
        assert _conv_out_dtype(DType.float16) == DType.float32

        # Vendor-native fp16 graph stays fp16 (VRAM-preserving)
        set_compute(dtype=DType.float16, activations_fp16_safe=False, graph_dtype=DType.float16)
        assert _conv_out_dtype(DType.float16) == DType.float16

        # Calibrated fp32 graph narrows back to fp16
        set_compute(dtype=DType.float16, activations_fp16_safe=True, graph_dtype=DType.float32)
        assert _conv_out_dtype(DType.float16) == DType.float16

        # bf16 hardware never widens
        set_compute(dtype=DType.bfloat16, activations_fp16_safe=False, graph_dtype=DType.float32)
        assert _conv_out_dtype(DType.bfloat16) == DType.bfloat16

        # Standalone (no compute dtype) keeps fallback
        set_compute(dtype=None, activations_fp16_safe=False, graph_dtype=DType.float32)
        assert _conv_out_dtype(DType.float16) == DType.float16
        assert _conv_out_dtype(DType.float32) == DType.float32
    finally:
        set_compute(**dataclasses.asdict(prev))
