"""The seeded normal draw of `torch.randn` on CPU written in NumPy: the generator's words (NumPy's own MT19937), the
24-bit uniforms, ATen's `avx_mathfun.h` with a fused multiply-add computed in float64, the blocks of 16. Independent of
the library's native draw, which `test_seeded_normal_bit_equal.py` compares to it word for word."""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np


def _fma_f32(a: np.ndarray | np.float32, b: np.ndarray | np.float32, c: np.ndarray | np.float32) -> np.ndarray:
    """Exact IEEE-754 `fmaf(a, b, c)` for float32 operands via float64 TwoSum + round-to-odd."""
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    c64 = np.asarray(c, dtype=np.float64)
    p = a64 * b64  # exact for float32 * float32 (<= 48 mantissa bits)
    s = p + c64
    v = s - p
    e = (p - (s - v)) + (c64 - v)
    bits = s.view(np.uint64)
    odd_needed = (e != 0.0) & ((bits & np.uint64(1)) == 0) & np.isfinite(s) & (s != 0.0)
    same_sign = (e > 0.0) == (s > 0.0)
    delta = np.where(odd_needed, np.where(same_sign, np.int64(1), np.int64(-1)), np.int64(0))
    return (bits.view(np.int64) + delta).view(np.float64).astype(np.float32)


def _avx_log256_ps(x: np.ndarray) -> np.ndarray:
    """Exact reproduction of ATen `avx_mathfun.h`'s `log256_ps` (with FMA contraction)."""
    x = np.asarray(x, dtype=np.float32)
    one = np.float32(1.0)
    half = np.float32(0.5)
    invalid = x <= np.float32(0.0)
    min_norm = np.uint32(0x00800000).view(np.float32)
    x = np.maximum(x, min_norm)
    xi = x.view(np.uint32)
    imm0 = (xi >> np.uint32(23)).astype(np.int32)
    x = ((xi & np.uint32(~0x7F800000 & 0xFFFFFFFF)) | np.uint32(0x3F000000)).view(np.float32)
    imm0 = imm0 - np.int32(0x7F)
    e = imm0.astype(np.float32) + one
    mask = x < np.float32(0.707106781186547524)
    tmp = np.where(mask, x, np.float32(0.0))
    x = x - one
    e = e - np.where(mask, one, np.float32(0.0))
    x = x + tmp
    z = x * x
    y = np.float32(7.0376836292E-2)
    for c in (
        -1.1514610310E-1, 1.1676998740E-1, -1.2420140846E-1, 1.4249322787E-1,
        -1.6668057665E-1, 2.0000714765E-1, -2.4999993993E-1, 3.3333331174E-1,
    ):
        y = _fma_f32(y, x, np.float32(c))
    y = y * x
    y = _fma_f32(y, z, e * np.float32(-2.12194440e-4))
    y = y - z * half
    x = _fma_f32(e, np.float32(0.693359375), x + y)
    return np.where(invalid, np.float32(np.nan), x)


def _avx_sincos256_ps(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Exact reproduction of ATen `avx_mathfun.h`'s `sincos256_ps` (with FMA contraction)."""
    x = np.asarray(x, dtype=np.float32)
    xi = x.view(np.uint32)
    sign_bit_sin = xi & np.uint32(0x80000000)
    x = (xi & np.uint32(0x7FFFFFFF)).view(np.float32)
    y = x * np.float32(1.27323954473516)
    imm2 = np.trunc(y).astype(np.int32)
    imm2 = (imm2 + np.int32(1)) & np.int32(~1)
    y = imm2.astype(np.float32)
    imm4 = imm2.copy()

    swap_sign_bit_sin = ((imm2 & np.int32(4)).astype(np.uint32)) << np.uint32(29)
    poly_mask = (imm2 & np.int32(2)) == np.int32(0)

    x = _fma_f32(y, np.float32(-0.78515625), x)
    x = _fma_f32(y, np.float32(-2.4187564849853515625e-4), x)
    x = _fma_f32(y, np.float32(-3.77489497744594108e-8), x)

    sign_bit_cos = ((~((imm4 - np.int32(2)) & np.int32(4)) & np.int32(4)).astype(np.uint32)) << np.uint32(29)
    sign_bit_sin = sign_bit_sin ^ swap_sign_bit_sin

    z = x * x
    tmp = z * np.float32(0.5)
    yc = np.float32(2.443315711809948E-005)
    yc = _fma_f32(yc, z, np.float32(-1.388731625493765E-003))
    yc = _fma_f32(yc, z, np.float32(4.166664568298827E-002))
    yc = yc * z
    yc = _fma_f32(yc, z, -tmp)
    yc = yc + np.float32(1.0)

    ys = np.float32(-1.9515295891E-4)
    ys = _fma_f32(ys, z, np.float32(8.3321608736E-3))
    ys = _fma_f32(ys, z, np.float32(-1.6666654611E-1))
    ys = ys * z
    ys = _fma_f32(ys, x, x)

    xmm1 = np.where(poly_mask, ys, yc)
    xmm2 = np.where(poly_mask, yc, ys)
    s = (xmm1.view(np.uint32) ^ sign_bit_sin).view(np.float32)
    c = (xmm2.view(np.uint32) ^ sign_bit_cos).view(np.float32)
    return s, c


def _fill16_f32(dst: np.ndarray, base: int, u: np.ndarray) -> None:
    b = u.reshape(-1, 16)
    u1 = np.float32(1.0) - b[:, :8]
    u2 = b[:, 8:]
    radius = np.sqrt(np.float32(-2.0) * _avx_log256_ps(u1))
    theta = np.float32(2.0 * math.pi) * u2   # ATen: 2.0f * pi<double> * u2 -> float
    sinth, costh = _avx_sincos256_ps(theta)
    view = dst[base : base + b.size].reshape(-1, 16)
    view[:, :8] = radius * costh
    view[:, 8:] = radius * sinth


def normals(seed: int, n: int, upfront: bool) -> np.ndarray:
    """`n` >= 16 float32 normals at `seed`. `upfront`: the `n` uniforms are drawn first (a float32 draw), else 16 a
    block (a narrower one); a last partial block is redrawn whole at the end."""
    source = np.random.RandomState(seed)._bit_generator

    def uniforms(count):
        words = source.random_raw(count) & np.uint64((1 << 24) - 1)
        return (words.astype(np.float64) / (1 << 24)).astype(np.float32)

    whole = n - n % 16
    out = np.empty(n, np.float32)
    _fill16_f32(out, 0, uniforms(n if upfront else whole)[:whole])
    if n % 16:
        _fill16_f32(out, n - 16, uniforms(16))
    return out
