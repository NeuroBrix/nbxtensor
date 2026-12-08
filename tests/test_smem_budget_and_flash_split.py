"""Card-less unit tests for SMEM tile filtering and flash attention split sizing."""
from __future__ import annotations

import pytest

pytestmark = pytest.mark.cardless


def test_smem_budget_filters_matmul_autotune_configs() -> None:
    from nbxtensor.ops._configs import configs_within_smem_budget, smem_bytes_for_config
    from nbxtensor.ops.matmul import _MATMUL_AUTOTUNE_AMPERE_PLUS, _MATMUL_AUTOTUNE_VOLTA

    assert len(_MATMUL_AUTOTUNE_VOLTA) > 0
    assert len(_MATMUL_AUTOTUNE_AMPERE_PLUS) > 0
    for cfg in _MATMUL_AUTOTUNE_VOLTA:
        assert smem_bytes_for_config(cfg, dtype_bytes=2) > 0

    budget = min(smem_bytes_for_config(c, dtype_bytes=2) for c in _MATMUL_AUTOTUNE_VOLTA)
    kept = configs_within_smem_budget(_MATMUL_AUTOTUNE_VOLTA, budget, dtype_bytes=2)
    assert len(kept) >= 1
    assert all(smem_bytes_for_config(c, dtype_bytes=2) <= budget for c in kept)


def test_flash_attention_head_parts_and_staged_shared_bytes() -> None:
    from nbxtensor.ops.flash_attention_m8n8k4 import head_parts, staged_shared_bytes

    da, db = head_parts(80)
    assert da == 64 and db == 16
    assert head_parts(64) == (64, 0)

    unsplit = staged_shared_bytes(64, 64, 64, 0, False)
    split = staged_shared_bytes(64, 64, 64, 0, True)
    assert unsplit > 0 and split > unsplit
