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
MEASURED = {"nvidia/volta": (148, 72), "apple/apple_m4_pro": (204, 26)}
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


def test_no_other_kernel_reads_the_products_ladder():
    p = _profile("apple/apple_m4_pro")
    assert B.bucket_of("M", 3000, p) == 3072 and B.bucket_of(B.GEMM_ROWS, 3000, p) == 4096
    sources = [f for f in Path(nbxtensor.__file__).parent.rglob("*.py") if "GEMM_ROWS" in f.read_text(encoding="utf-8")]
    assert {f.name for f in sources} == {"autotune_bucket.py", "launch_keys.py", "linalg_wrappers.py"}
