"""What a picture goes through before a model sees it: the antialiased bicubic change of size of torchvision.

It is no network: a picture is read once, on the host, before the first launch. It is computed there, in numpy, so
every backend gives the same numbers and no kernel key is asked of a card. The definition is the public one torchvision
follows: a cubic convolution of a = -1/2 (Keys 1981) stretched to the source's pixels when the picture shrinks, its
weights made to sum to 1, one axis after the other, the width first."""
from __future__ import annotations

from typing import Tuple

import numpy as np

__all__ = ["resize_bicubic"]

_WEIGHT_BITS = 15               # a whole-number weight fits a signed 16-bit word
_MAX_SHIFT = 22                 # and 255 times their sum a signed 32-bit one


def _cubic_weights(source: int, target: int, real) -> Tuple[np.ndarray, np.ndarray]:
    """(at, weights), both [target, taps]: output pixel i is the sum of source[at[i]] * weights[i], every step of the
    weights taken in `real`. A tap outside the picture weighs 0."""
    scale = real(source) / real(target)
    stretch = max(scale, real(1))
    support, inverse, half, a = real(2) * stretch, real(1) / stretch, real(0.5), real(-0.5)
    centre = (np.arange(target, dtype=real) + half) * scale
    first = np.maximum((centre - support + half).astype(np.int64), 0)
    count = np.minimum((centre + support + half).astype(np.int64), source) - first
    tap = np.arange(2 * int(np.ceil(support)) + 1)
    x = np.abs(((tap + first[:, None]).astype(real) - centre[:, None] + half) * inverse)
    near = ((a + real(2)) * x - (a + real(3))) * x * x + real(1)
    far = (((x - real(5)) * x + real(8)) * x - real(4)) * a
    weights = np.where(tap < count[:, None], np.where(x < 1, near, np.where(x < 2, far, real(0))), real(0))
    total = np.zeros(target, real)
    for column in weights.T:                # in order, as the creator adds them: a pairwise sum rounds elsewhere
        total += column
    return np.minimum(first[:, None] + tap, source - 1), weights / total[:, None]


def _resize_axis_whole(pixels: np.ndarray, target: int, axis: int) -> np.ndarray:
    """One axis of an 8-bit picture in whole numbers: weights rounded to 16 bits, the sum shifted back to 8."""
    at, weights = _cubic_weights(pixels.shape[axis], target, np.float64)
    top, shift = weights.max(), 0
    while shift < _MAX_SHIFT and int(0.5 + top * (1 << (shift + 1))) < 1 << _WEIGHT_BITS:
        shift += 1
    whole = np.trunc(weights * (1 << shift) + np.where(weights < 0, -0.5, 0.5)).astype(np.int32)
    out = _weighted_sum(pixels, at, whole, axis, 1 << (shift - 1))
    return np.clip(out >> shift, 0, 255).astype(np.uint8)


def _resize_axis_real(pixels: np.ndarray, target: int, axis: int) -> np.ndarray:
    return _weighted_sum(pixels, *_cubic_weights(pixels.shape[axis], target, np.float32), axis, 0)


def _weighted_sum(pixels, at, weights, axis, start) -> np.ndarray:
    """`start` plus the taps in order, in the weights' dtype, along `axis` (-1 or -2)."""
    shape = list(pixels.shape)
    shape[axis] = len(at)
    out = np.full(shape, start, weights.dtype)
    for tap in range(at.shape[1]):
        weight = weights[:, tap] if axis == -1 else weights[:, tap, None]
        out += np.take(pixels, at[:, tap], axis=axis).astype(weights.dtype, copy=False) * weight
    return out


def resize_bicubic(pixels: np.ndarray, height: int, width: int, *, in_float32: bool) -> np.ndarray:
    """`pixels`, a host array [.., H, W] of uint8 or float32, resized to [.., height, width] in the same dtype by an
    antialiased bicubic filter; `pixels` itself when it has that size already.

    `in_float32` says in what an 8-bit picture is computed, which two torchvision functions do differently. False:
    whole numbers, rounded to 8 bits after each axis, as `torchvision.transforms.v2.functional.resize` on the host.
    True: fp32, clamped to 0..255 and rounded half to even once, as `torchvision.transforms.functional.resize`. A
    float32 picture is computed in fp32 by both, neither clamped nor rounded."""
    name = "nbxtensor.vision.resize_bicubic"
    if not isinstance(pixels, np.ndarray) or pixels.dtype not in (np.uint8, np.float32):
        raise TypeError(f"{name}: a numpy array of uint8 or float32 is needed, got "
                        f"{getattr(pixels, 'dtype', type(pixels).__name__)}")
    if pixels.ndim < 2 or 0 in pixels.shape[-2:]:
        raise ValueError(f"{name}: a picture [.., H, W] is needed, got shape {pixels.shape}")
    for label, value in (("height", height), ("width", width)):
        if int(value) != value or value <= 0:
            raise ValueError(f"{name}: {label} is a positive whole number, got {value!r}")
    if pixels.shape[-2:] == (height, width):
        return pixels
    whole = pixels.dtype == np.uint8 and not in_float32
    out = pixels if whole else pixels.astype(np.float32, copy=False)
    for axis, target in ((-1, int(width)), (-2, int(height))):
        if out.shape[axis] != target:
            out = (_resize_axis_whole if whole else _resize_axis_real)(out, target, axis)
    return np.rint(np.clip(out, 0, 255)).astype(np.uint8) if out.dtype != pixels.dtype else out
