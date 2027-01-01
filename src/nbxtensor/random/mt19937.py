"""ONE draw for both engines: the vendor's CPU draw, torch-free.

the maintainer's rule (2026-10-13 02:05): a model's initial noise is one draw, data-driven (the request's
seed), identical between the compiled and the Triton branch and to the vendor at equal seed. Diffusers
draws its initial latents on torch's CPU generator - `torch.Generator("cpu").manual_seed(seed)` then
`randn` - which is MT19937 seeded by `init_genrand(seed)` (the low 32 bits), uniforms made of the 24
low bits of a 32-bit word (`float32`/`float16`/`bfloat16`) or 53 low bits of two 32-bit words (`float64`),
and ATen's `normal_fill`: Box-Muller over blocks of 16 (the first eight uniforms of a block are the radii,
the last eight the angles), the tail of `n % 16` values recomputed from 16 FRESH uniforms. For `n < 16`,
ATen uses the serial `normal_distribution<double>` path over 53-bit uniforms with cached second sample.

For `float32`, `float16`, and `bfloat16` (`n >= 16`), ATen's `NormalFill16<float>` uses `avx_mathfun.h`
(`log256_ps` and `sincos256_ps` with FMA contraction) rather than `libm`, and `float16`/`bfloat16` draw
16 uniforms per 16-element block (not `n` upfront) before narrowing from `float32` (`bfloat16` is returned
as `uint16` bit patterns via `nbxtensor.dtype.convert.f32_to_bf16_bits`). The native module runs those exact
IEEE-754 operations (`native/src/mt19937_native.rs`: the words, the uniforms and the blocks of 16), which makes
`float32`, `float16`, and `bfloat16` bit-identical to `torch.randn` on CPU.

No torch, no device: numpy and the native module only (R33 holds; the compiled branch wraps the array in a tensor).
"""
from __future__ import annotations

import math
from typing import Any, Iterable, Tuple

import numpy as np

from nbxtensor._native_loader import load_native
from nbxtensor.dtype.convert import f32_to_bf16_bits
from nbxtensor.dtype.itemsize import canonical_name

_N = 624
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

    def _draw(self, door, out: np.ndarray, *more) -> np.ndarray:
        """`out` filled by a native draw: the state is advanced in place, the rank of its next word kept."""
        self._i = door(self._mt.ctypes.data, self._i, out.ctypes.data, out.size, *more)
        return out

    def words(self, n: int) -> np.ndarray:
        """`n` tempered 32-bit words, in stream order."""
        return self._draw(load_native().mt19937_words, np.empty(n, dtype=np.uint32))

    def uniform_f32(self, n: int) -> np.ndarray:
        """ATen `uniform_real_distribution<float>(0, 1)`: the 24 low bits of each word over 2^24."""
        return self._draw(load_native().mt19937_uniform_f32, np.empty(n, dtype=np.float32))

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
        # ATen draws float32's `n` uniforms before its first block, float16's and bfloat16's 16 at a time
        out = self._draw(load_native().mt19937_normal_f32, np.empty(n, dtype=np.float32), norm == "float32")
        if norm == "float32":
            return out
        if norm == "float16":
            return out.astype(np.float16)
        return f32_to_bf16_bits(out)

    def _randn_scalar(self, n: int, dtype: str = "float32") -> np.ndarray:
        """ATen's path for fewer than 16 values (`normal_kernel`'s serial branch): `normal_distribution<double>`
        over 53-bit uniforms (two words per uniform, `random64`), Box-Muller in double with the second sample
        of each pair cached in the generator and served next - exactly the vendor's small draws."""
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
    """A fresh MT19937 generator seeded with `seed`, its first `prod(shape)` standard normals reshaped -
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
