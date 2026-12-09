"""ONE draw for both engines: the vendor's CPU draw, torch-free.

the maintainer's rule (2026-10-13 02:05): a model's initial noise is one draw, data-driven (the request's
seed), identical between the compiled and the Triton branch and to the vendor at equal seed. Diffusers
draws its initial latents on torch's CPU generator — `torch.Generator("cpu").manual_seed(seed)` then
`randn` — which is MT19937 seeded by `init_genrand(seed)` (the low 32 bits), uniforms made of the 24
low bits of a 32-bit word (`float32`/`float16`/`bfloat16`) or 53 low bits of two 32-bit words (`float64`),
and ATen's `normal_fill`: Box-Muller over blocks of 16 (the first eight uniforms of a block are the radii,
the last eight the angles), the tail of `n % 16` values recomputed from 16 FRESH uniforms. For `n < 16`,
ATen uses the serial `normal_distribution<double>` path over 53-bit uniforms with cached second sample.

For `float32`, `float16`, and `bfloat16` (`n >= 16`), ATen's `NormalFill16<float>` uses `avx_mathfun.h`
(`log256_ps` and `sincos256_ps` with FMA contraction) rather than `libm`, and `float16`/`bfloat16` draw
16 uniforms per 16-element block (not `n` upfront) before narrowing from `float32` (`bfloat16` is returned
as `uint16` bit patterns via `nbxtensor.dtype.convert.f32_to_bf16_bits`). Reproducing those exact IEEE-754
operations in NumPy makes `float32`, `float16`, and `bfloat16` bit-identical to `torch.randn` on CPU.

No torch, no device: numpy only (R33 holds; the compiled branch wraps the array in a tensor).
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Tuple

import numpy as np

from nbxtensor.dtype.convert import f32_to_bf16_bits
from nbxtensor.dtype.itemsize import canonical_name

_N, _M = 624, 397
_MATRIX_A = np.uint32(0x9908B0DF)
_UPPER, _LOWER = np.uint32(0x80000000), np.uint32(0x7FFFFFFF)
_SUPPORTED_DTYPES = {
    "float32": "float32", "fp32": "float32", "f32": "float32",
    "float16": "float16", "fp16": "float16", "f16": "float16",
    "bfloat16": "bfloat16", "bf16": "bfloat16",
    "float64": "float64", "fp64": "float64", "f64": "float64",
}
_NP_DTYPE = {
    "float32": np.float32,
    "float16": np.float16,
    "bfloat16": np.uint16,
    "float64": np.float64,
}


def _normalize_dtype(dtype: Any) -> str:
    """Normalize a dtype name, enum member, or numpy dtype to one of the four supported float names."""
    if isinstance(dtype, np.dtype):
        name = dtype.name
    elif isinstance(dtype, type) and issubclass(dtype, np.generic):
        name = np.dtype(dtype).name
    else:
        name = canonical_name(dtype)
    norm = _SUPPORTED_DTYPES.get(name)
    if norm is None:
        raise ValueError(
            f"mt_randn: unsupported dtype {dtype!r} (expected float32, float16, bfloat16, or float64)"
        )
    return norm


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


class MT19937:
    """The generator as torch's CPU `Generator` runs it: `manual_seed(s)` = `init_genrand(s & 0xffffffff)`."""

    def __init__(self, seed: int) -> None:
        mt = np.zeros(_N, dtype=np.uint32)
        mt[0] = np.uint32(int(seed) & 0xFFFFFFFF)
        for i in range(1, _N):   # the recurrence is sequential by definition; 624 steps once per run
            prev = int(mt[i - 1])
            mt[i] = np.uint32((1812433253 * (prev ^ (prev >> 30)) + i) & 0xFFFFFFFF)
        self._mt = mt
        self._i = _N
        self._cached = None   # the second Box-Muller sample of the scalar path, as torch caches it

    def _twist(self) -> None:
        """The reference twist, vectorised in the order it reads: `mt[k] = mt[(k + M) % N] ^ f(y_k)` with
        `y_k` over the ORIGINAL `mt[k], mt[k+1]` for every k but the last. The second segment reads entries
        rewritten earlier in the same pass, so it runs in chunks of N-M, each reading only chunks already
        produced (a single vector expression read uninitialised values — the stream departed at word 454,
        2026-10-13)."""
        mt = self._mt
        y = (mt & _UPPER) | (np.roll(mt, -1) & _LOWER)
        shifted = (y >> np.uint32(1)) ^ np.where(y & np.uint32(1), _MATRIX_A, np.uint32(0))
        new = np.empty_like(mt)
        s = _N - _M                                   # 227: the stride a segment reads behind itself
        new[:s] = mt[_M:] ^ shifted[:s]
        k = s
        while k < _N - 1:
            e = min(k + s, _N - 1)
            new[k:e] = new[k - s : e - s] ^ shifted[k:e]
            k = e
        y_last = (mt[_N - 1] & _UPPER) | (new[0] & _LOWER)
        new[_N - 1] = new[_M - 1] ^ ((y_last >> np.uint32(1)) ^ (_MATRIX_A if int(y_last) & 1 else np.uint32(0)))
        self._mt = new
        self._i = 0

    def words(self, n: int) -> np.ndarray:
        """`n` tempered 32-bit words, in stream order."""
        out = np.empty(n, dtype=np.uint32)
        k = 0
        while k < n:
            if self._i >= _N:
                self._twist()
            take = min(n - k, _N - self._i)
            y = self._mt[self._i : self._i + take].copy()
            y ^= y >> np.uint32(11)
            y ^= (y << np.uint32(7)) & np.uint32(0x9D2C5680)
            y ^= (y << np.uint32(15)) & np.uint32(0xEFC60000)
            y ^= y >> np.uint32(18)
            out[k : k + take] = y
            self._i += take
            k += take
        return out

    def uniform_f32(self, n: int) -> np.ndarray:
        """ATen `uniform_real_distribution<float>(0, 1)`: the 24 low bits of each word over 2^24."""
        return ((self.words(n) & np.uint32((1 << 24) - 1)).astype(np.float64) * (1.0 / (1 << 24))).astype(np.float32)

    def uniform_f64(self, n: int) -> np.ndarray:
        """ATen `uniform_real_distribution<double>(0, 1)`: 53 low bits of two 32-bit words over 2^53."""
        if n <= 0:
            return np.empty(0, dtype=np.float64)
        w = self.words(2 * n).astype(np.uint64).reshape(n, 2)
        v = ((w[:, 0] << np.uint64(32)) | w[:, 1]) & np.uint64((1 << 53) - 1)
        return v.astype(np.float64) * (1.0 / (1 << 53))

    def randn(self, n: int, dtype: Any = "float32") -> np.ndarray:
        """`n` standard normals matching `torch.randn(n, generator=cpu, dtype=...)` bit for bit.

        Supports `float32`, `float16`, `bfloat16` (returned as `uint16` bit patterns), and `float64`.
        For `n < 16`, uses ATen's serial `normal_distribution<double>` over 53-bit uniforms with cached
        second sample. For `n >= 16`, uses ATen's `NormalFill16` over blocks of 16 (and a fresh 16-uniform
        tail when `n % 16 != 0`): `float32`/`float16`/`bfloat16` use `avx_mathfun.h` (`log256_ps` and
        `sincos256_ps` with FMA contraction), with `float16`/`bfloat16` drawing 16 uniforms per block
        before narrowing from `float32`.
        """
        norm = _normalize_dtype(dtype)
        if n == 0:
            return np.empty(0, dtype=_NP_DTYPE[norm])
        if n < 16:
            return self._randn_scalar(n, norm)
        m = n - n % 16
        if norm == "float64":
            u = self.uniform_f64(n)
            out = np.empty(n, dtype=np.float64)
            if m:
                _fill16_f64(out, 0, u[:m])
            if n % 16:
                _fill16_f64(out, n - 16, self.uniform_f64(16))
            return out
        out = np.empty(n, dtype=np.float32)
        if norm == "float32":
            u = self.uniform_f32(n)
            if m:
                _fill16_f32(out, 0, u[:m])
            if n % 16:
                _fill16_f32(out, n - 16, self.uniform_f32(16))
            return out
        # float16 / bfloat16: ATen fills a 16-float stack buffer per block (no upfront `n` uniform fill).
        if m:
            _fill16_f32(out, 0, self.uniform_f32(m))
        if n % 16:
            _fill16_f32(out, n - 16, self.uniform_f32(16))
        if norm == "float16":
            return out.astype(np.float16)
        return f32_to_bf16_bits(out)

    def _randn_scalar(self, n: int, dtype: str = "float32") -> np.ndarray:
        """ATen's path for fewer than 16 values (`normal_kernel`'s serial branch): `normal_distribution<double>`
        over 53-bit uniforms (two words per uniform, `random64`), Box-Muller in double with the second sample
        of each pair cached in the generator and served next — exactly the vendor's small draws."""
        out = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            if self._cached is not None:
                out[i] = self._cached
                self._cached = None
                i += 1
                continue
            # ATen normal_distribution<double>: u1 then u2; r = sqrt(-2 log1p(-u2)); theta = 2 pi u1;
            # the sine sample cached for the next call, the cosine returned.
            u1 = self._uniform_f64()
            u2 = self._uniform_f64()
            radius = math.sqrt(-2.0 * math.log1p(-u2))
            theta = 2.0 * math.pi * u1
            self._cached = radius * math.sin(theta)
            out[i] = radius * math.cos(theta)
            i += 1
        if dtype == "float64":
            return out
        f32 = out.astype(np.float32)
        if dtype == "float32":
            return f32
        if dtype == "float16":
            return f32.astype(np.float16)
        return f32_to_bf16_bits(f32)

    def _uniform_f64(self) -> float:
        """ATen `uniform_real_distribution<double>(0, 1)`: the low 53 bits of a 64-bit word made of two 32-bit
        words (`random64()` = `make64BitsFrom32Bits(random(), random())`: the first word high, the second low)."""
        hi, lo = (int(x) for x in self.words(2))
        v = ((hi << 32) | lo) & ((1 << 53) - 1)
        return v * (1.0 / (1 << 53))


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


def _fill16_f64(dst: np.ndarray, base: int, u: np.ndarray) -> None:
    b = u.reshape(-1, 16)
    u1 = 1.0 - b[:, :8]
    u2 = b[:, 8:]
    radius = np.sqrt(-2.0 * np.log(u1))
    theta = 2.0 * math.pi * u2
    view = dst[base : base + b.size].reshape(-1, 16)
    view[:, :8] = radius * np.cos(theta)
    view[:, 8:] = radius * np.sin(theta)


def mt_randn(seed: int, shape: Iterable[int], dtype: Any = "float32") -> np.ndarray:
    """A fresh MT19937 generator seeded with `seed`, its first `prod(shape)` standard normals reshaped —
    matching `torch.randn(shape, generator=torch.Generator("cpu").manual_seed(seed), dtype=...)` bit for bit,
    torch-free.

    Supports `float32`, `float16`, `bfloat16` (returned as `uint16` bit patterns), and `float64`.
    """
    shape_t: Tuple[int, ...] = tuple(int(s) for s in shape)
    n = 1
    for s in shape_t:
        n *= s
    return MT19937(seed).randn(n, dtype=dtype).reshape(shape_t)


__all__ = ["MT19937", "mt_randn"]


import sys as _sys
import types as _types


class _CallableMtRandnModule(_types.ModuleType):
    """Callable module so `import nbxtensor.random.mt_randn` never shadows `nbxtensor.random.mt_randn(...)`."""

    def __call__(self, seed: int, shape: Iterable[int], dtype: Any = "float32") -> np.ndarray:
        return mt_randn(seed, shape, dtype=dtype)


_sys.modules[__name__].__class__ = _CallableMtRandnModule
