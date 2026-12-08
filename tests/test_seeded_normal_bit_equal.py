"""Verify `nbxtensor.random`'s seeded normal draw matches `torch.randn` on CPU bit for bit."""
from __future__ import annotations

import numpy as np
import pytest

import nbxtensor

torch = pytest.importorskip("torch")

SEEDS = (0, 1, 7, 42, (1 << 31) - 1, (1 << 32) - 1)
SHAPES = (
    (0,), (1,), (5,), (15,), (16,), (17,), (31,), (32,), (33,),
    (4, 4), (3, 5, 7), (1000,), (1024,),
)


def _as_bits(arr: np.ndarray, dtype_name: str) -> np.ndarray:
    if dtype_name == "float32":
        return np.ascontiguousarray(arr).view(np.uint32)
    if dtype_name in ("float16", "bfloat16"):
        return np.ascontiguousarray(arr).view(np.uint16)
    return np.ascontiguousarray(arr).view(np.uint64)


def _torch_as_bits(t: "torch.Tensor", dtype_name: str) -> np.ndarray:
    if dtype_name == "bfloat16":
        return t.view(torch.uint16).numpy()
    return _as_bits(t.numpy(), dtype_name)


@pytest.mark.parametrize("dtype_name,torch_dtype", [
    ("float32", torch.float32),
    ("float16", torch.float16),
    ("bfloat16", torch.bfloat16),
])
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("shape", SHAPES)
def test_mt_randn_bit_equal(dtype_name, torch_dtype, seed, shape):
    got = nbxtensor.random.mt_randn(seed, shape, dtype=dtype_name)
    gen = torch.Generator("cpu").manual_seed(seed)
    want = torch.randn(shape, generator=gen, dtype=torch_dtype)
    assert got.shape == tuple(shape)
    assert np.array_equal(_as_bits(got, dtype_name), _torch_as_bits(want, dtype_name))


@pytest.mark.parametrize("seed", (0, 7, 42))
@pytest.mark.parametrize("shape", ((0,), (1,), (5,), (15,), (16,), (17,), (32,)))
def test_mt_randn_float64_small_bit_equal(seed, shape):
    got = nbxtensor.random.mt_randn(seed, shape, dtype="float64")
    gen = torch.Generator("cpu").manual_seed(seed)
    want = torch.randn(shape, generator=gen, dtype=torch.float64)
    assert np.array_equal(_as_bits(got, "float64"), _torch_as_bits(want, "float64"))


def test_mt_randn_float64_large_within_one_ulp():
    # On Linux with glibc >= 2.29, PyTorch's manylinux wheel binds log@GLIBC_2.2.5 while Python's
    # libm binds log@@GLIBC_2.29, so ~0.2% of float64 n >= 16 draws can differ by at most 1 ULP.
    got = nbxtensor.random.mt_randn(42, (1000,), dtype="float64")
    gen = torch.Generator("cpu").manual_seed(42)
    want = torch.randn((1000,), generator=gen, dtype=torch.float64).numpy()
    ulp = np.abs(got.view(np.int64) - want.view(np.int64))
    assert int(np.max(ulp)) <= 1
    assert int(np.sum(ulp == 0)) >= 995


@pytest.mark.parametrize("dtype_name,torch_dtype", [
    ("float32", torch.float32),
    ("float16", torch.float16),
    ("bfloat16", torch.bfloat16),
])
def test_generator_and_rng_stream_sequential_bit_equal(dtype_name, torch_dtype):
    seed = 123456
    shapes = ((5,), (17,), (16,), (3, 7))

    nbx_gen = nbxtensor.random.Generator(seed)
    t_gen = torch.Generator("cpu").manual_seed(seed)
    for shape in shapes:
        got = nbx_gen.normal(shape, dtype=dtype_name)
        want = torch.randn(shape, generator=t_gen, dtype=torch_dtype)
        assert np.array_equal(_as_bits(got, dtype_name), _torch_as_bits(want, dtype_name))

    nbxtensor.random.set_run_seed(seed)
    try:
        t_gen2 = torch.Generator("cpu").manual_seed(seed)
        got0 = nbxtensor.random.init_draw(shapes[0], dtype=dtype_name)
        want0 = torch.randn(shapes[0], generator=t_gen2, dtype=torch_dtype)
        assert np.array_equal(_as_bits(got0, dtype_name), _torch_as_bits(want0, dtype_name))
        for shape in shapes[1:]:
            got = nbxtensor.random.next_normal(shape, dtype=dtype_name)
            want = torch.randn(shape, generator=t_gen2, dtype=torch_dtype)
            assert np.array_equal(_as_bits(got, dtype_name), _torch_as_bits(want, dtype_name))
    finally:
        nbxtensor.random.set_run_seed(None)


def test_mt_randn_refuses_unsupported_dtype():
    with pytest.raises(ValueError, match="unsupported dtype"):
        nbxtensor.random.mt_randn(42, (4,), dtype="int32")
