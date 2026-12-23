"""`nbxtensor.vision.resize_bicubic` against torchvision's own numbers and against its definition.

The numbers were read from torchvision 0.29.0 (torch 2.14.0) on the host, so no test needs it: its whole-number resize
of an 8-bit picture is the same to the byte on every processor, so a digest holds it; its fp32 one differs in the last
place with the processor's vector instructions, so a tolerance does. Red if the weights are made in another precision,
if the height goes first, if a picture is rounded once where the creator rounds after each axis, or the reverse."""
import hashlib
import random

import numpy as np
import pytest

import nbxtensor
from nbxtensor import vision

#: (H, W, height, width): the first 16 digits of the sha256 of torchvision.transforms.v2's answer
WHOLE = {
    (64, 48, 28, 28): "637aa9cc77db610f",
    (31, 57, 90, 200): "a37cf907e487ddf1",
    (200, 301, 17, 301): "b64e500555de36de",
    (120, 90, 120, 33): "539a0d01aca05f08",
    (1, 1, 5, 4): "5c5ba009d451c12e",
    (333, 500, 448, 448): "46b59dd728d73ff2",
    (7, 900, 3, 2): "22a1dcec299cef36",
}
#: the 9 x 11 picture at 4 x 5: 8 bits in whole numbers, 8 bits in fp32, fp32
WHOLE_SMALL = [[116, 118, 114, 128, 135],
               [141, 113, 119, 160, 104],
               [156, 154, 137, 171, 139],
               [112, 157, 118, 106, 131]]
ONCE_ROUNDED = [[116, 118, 114, 128, 134],
                [140, 113, 119, 160, 104],
                [157, 154, 136, 171, 139],
                [112, 157, 118, 106, 131]]
REAL = [[116.1258, 118.3184, 113.8736, 128.1284, 134.434],
        [140.4587, 112.6336, 119.4328, 160.3188, 104.4396],
        [156.5432, 153.642, 136.4635, 170.5677, 139.2187],
        [112.1262, 156.9951, 117.8578, 105.5455, 130.602]]


def _picture(height, width, channels=3):
    held = random.Random(height * 1000 + width).randbytes(channels * height * width)
    return np.frombuffer(held, np.uint8).reshape(channels, height, width)


@pytest.mark.parametrize("sizes", WHOLE, ids=lambda s: "%dx%d-to-%dx%d" % s)
def test_an_8_bit_picture_in_whole_numbers_is_torchvision_s_to_the_byte(sizes):
    out = vision.resize_bicubic(_picture(*sizes[:2]), *sizes[2:], in_float32=False)
    assert out.dtype == np.uint8 and out.shape == (3, *sizes[2:])
    assert hashlib.sha256(out.tobytes()).hexdigest()[:16] == WHOLE[sizes]


def test_the_two_ways_of_an_8_bit_picture_and_the_fp32_one():
    a = _picture(9, 11, 1)
    assert vision.resize_bicubic(a, 4, 5, in_float32=False)[0].tolist() == WHOLE_SMALL
    assert vision.resize_bicubic(a, 4, 5, in_float32=True)[0].tolist() == ONCE_ROUNDED != WHOLE_SMALL
    for flag in (False, True):
        real = vision.resize_bicubic(a.astype(np.float32), 4, 5, in_float32=flag)
        assert real.dtype == np.float32
        np.testing.assert_allclose(real[0], REAL, atol=1e-3)


def _by_definition(line, target):
    """One line resized from the formula, in fp64, one output pixel at a time."""
    scale, a, out = len(line) / target, -0.5, []
    stretch = max(scale, 1.0)
    for i in range(target):
        x = np.abs(np.arange(len(line)) + 0.5 - (i + 0.5) * scale) / stretch
        w = np.where(x < 1, (a + 2) * x ** 3 - (a + 3) * x ** 2 + 1,
                     np.where(x < 2, a * x ** 3 - 5 * a * x ** 2 + 8 * a * x - 4 * a, 0.0))
        out.append(w @ line / w.sum())
    return np.array(out)


@pytest.mark.parametrize("source,target", [(40, 13), (13, 40), (300, 7), (5, 5), (1, 6), (6, 1)])
def test_an_fp32_line_is_its_definition_along_either_axis(source, target):
    line = _picture(1, source, 1)[0].astype(np.float32)
    want = _by_definition(line[0].astype(np.float64), target)
    np.testing.assert_allclose(vision.resize_bicubic(line, 1, target, in_float32=True)[0], want, atol=2e-3)
    np.testing.assert_allclose(vision.resize_bicubic(line.T, target, 1, in_float32=True)[:, 0], want, atol=2e-3)


def _by_fp32_steps(line, target):
    """The same line in fp32 throughout, each sum taken tap after tap from the left, as torchvision writes it."""
    f = np.float32
    scale, a = f(len(line)) / f(target), f(-0.5)
    stretch = max(scale, f(1))
    out = np.zeros(target, f)
    for i in range(target):
        centre = (f(i) + f(0.5)) * scale
        first = max(int(centre - f(2) * stretch + f(0.5)), 0)
        weights, total = [], f(0)
        for j in range(first, min(int(centre + f(2) * stretch + f(0.5)), len(line))):
            x = abs((f(j) - centre + f(0.5)) * (f(1) / stretch))
            near, far = ((a + f(2)) * x - (a + f(3))) * x * x + f(1), (((x - f(5)) * x + f(8)) * x - f(4)) * a
            weights.append(near if x < 1 else far if x < 2 else f(0))
            total += weights[-1]
        for j, weight in enumerate(weights):
            out[i] += line[first + j] * (weight / total)
    return out


@pytest.mark.parametrize("source,target", [(300, 41), (97, 40), (40, 13)])
def test_an_fp32_line_is_summed_in_order_to_its_last_digit(source, target):
    line = _picture(1, source, 1)[0].astype(np.float32)
    got = vision.resize_bicubic(line, 1, target, in_float32=True)[0]
    np.testing.assert_array_equal(got, _by_fp32_steps(line[0], target))


def test_an_fp32_picture_keeps_what_leaves_0_to_255_and_an_8_bit_one_is_clamped():
    edge = np.repeat(np.array([[0, 0, 0, 255, 255, 255]], np.uint8), 6, axis=0)
    real = vision.resize_bicubic(edge.astype(np.float32), 9, 9, in_float32=True)
    assert real.min() < -1 and real.max() > 256
    for flag in (False, True):
        out = vision.resize_bicubic(edge, 9, 9, in_float32=flag).astype(np.float32)
        assert np.abs(out - np.clip(real, 0, 255)).max() <= 1


def test_every_leading_axis_is_a_picture_of_its_own_and_the_input_is_left_alone():
    a = _picture(20, 30, 8).copy()
    kept = a.copy()
    for flag in (False, True):
        out = vision.resize_bicubic(a.reshape(2, 4, 20, 30), 11, 17, in_float32=flag)
        assert out.shape == (2, 4, 11, 17)
        for i in range(8):
            np.testing.assert_array_equal(out[i // 4, i % 4], vision.resize_bicubic(a[i], 11, 17, in_float32=flag))
        assert vision.resize_bicubic(a, 20, 30, in_float32=flag) is a
        real = a.astype(np.float32)
        assert vision.resize_bicubic(real, 20, 30, in_float32=flag) is real
    np.testing.assert_array_equal(a, kept)


@pytest.mark.parametrize("pixels,size,error,says", [
    (np.zeros((4, 4)), (2, 2), TypeError, "float64"), ([[1]], (2, 2), TypeError, "list"),
    (np.zeros(4, np.uint8), (2, 2), ValueError, "H, W"), (np.zeros((3, 0, 4), np.uint8), (2, 2), ValueError, "H, W"),
    (np.zeros((4, 4), np.uint8), (0, 2), ValueError, "height"),
    (np.zeros((4, 4), np.uint8), (2, 2.5), ValueError, "width")])
def test_what_is_no_picture_or_no_size_is_refused(pixels, size, error, says):
    with pytest.raises(error, match=f"nbxtensor.vision.resize_bicubic: .*{says}"):
        vision.resize_bicubic(pixels, *size, in_float32=False)


def test_the_way_is_stated_never_assumed_and_the_module_is_public():
    with pytest.raises(TypeError, match="in_float32"):
        nbxtensor.vision.resize_bicubic(_picture(4, 4), 2, 2)
