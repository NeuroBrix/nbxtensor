"""`nbxtensor.host_ops`: ATen operations on the host, at the width of their arrays."""
import math

import numpy as np
import pytest

from nbxtensor import host_ops

E = host_ops.evaluate


def test_a_rotary_table_is_the_fp64_one():
    d, theta = 56, 256.0
    t = E("aten::arange", (0, d, 2), {"dtype": "float64"})
    freqs = E("aten::reciprocal", (E("aten::pow", (theta, E("aten::div", (t, d)))),))
    angles = E("aten::mul", (E("unsqueeze", (E("arange", (512,), {"dtype": "float64"}), 1)), freqs))
    assert angles.dtype == np.float64 and angles.shape == (512, 28)
    for i, j in ((511, 27), (37, 5), (1, 0)):
        assert angles[i, j] == pytest.approx(i / math.pow(theta, 2 * j / d), rel=4e-16)
    out = E("aten::_to_copy", (angles,), {"dtype": "float32"})
    assert out.dtype == np.float32


def test_a_number_takes_the_dtype_of_the_array_beside_it():
    x = np.arange(4, dtype=np.float32)
    assert E("aten::mul", (x, 0.1)).dtype == np.float32
    assert E("aten::add", (x.astype(np.float64), 0.1)).dtype == np.float64
    assert E("aten::mul", (x, x.astype(np.float64))).dtype == np.float64


@pytest.mark.parametrize("args,kwargs,want", [((5,), {}, [0, 1, 2, 3, 4]), ((2, 9, 3), {}, [2, 5, 8]), ((3, 0, -1), {}, [3, 2, 1]),
                                              ((0, 1, 0.25), {"dtype": "float64"}, [0, .25, .5, .75]), ((4, 4), {}, [])])
def test_arange_is_atens(args, kwargs, want):
    out = E("aten::arange", args, kwargs)
    assert out.tolist() == want and out.dtype == np.dtype(kwargs.get("dtype", "int64"))


def test_the_layout_operations():
    x = np.arange(12.0).reshape(3, 4)
    assert np.array_equal(E("aten::slice", (x, 1, 0, 2 ** 62)), x)
    assert E("aten::slice", (x, 1, 1, 4, 2)).tolist() == [[1, 3], [5, 7], [9, 11]]
    assert E("aten::unsqueeze", (x, -1)).shape == (3, 4, 1)
    assert E("aten::expand", (E("unsqueeze", (x, 0)), [5, -1, -1])).shape == (5, 3, 4)
    assert E("aten::view", (x, [2, -1])).shape == (2, 6)
    assert E("aten::flatten", (np.zeros((2, 3, 4, 5)), 1, 2)).shape == (2, 12, 5)
    assert E("aten::cat", ([x, x], 1)).shape == (3, 8)
    assert E("aten::add.Tensor", (x, x), {"alpha": 2})[1, 1] == 15


def test_an_array_of_no_dimension_never_widens_one_that_has_some():
    x, point = np.arange(4, dtype=np.float32), np.array(3.0)
    for op in ("add", "sub", "mul", "div", "pow"):
        assert E(op, (x, point)).dtype == np.float32 and E(op, (point, x)).dtype == np.float32, op
    assert E("div", (x.astype(np.float64), np.array(3, np.float32))).dtype == np.float64
    assert E("mul", (np.arange(3), np.array(0.5, np.float32))).dtype.kind == "f"


@pytest.mark.parametrize("extent,patch", [(18, 2), (22, 2), (128, 1), (9, 2)])
def test_a_graph_that_counts_its_own_rows_is_followed(extent, patch):
    """A grid counted as a graph counts it: ones of the input's length, a convolution of ones at the patch's step."""
    rows = E("aten::ones_like", (np.empty(extent, np.float32),), {"dtype": "float32"})
    grid = E("aten::convolution", (rows[None, None], E("aten::ones", ([1, 1, patch],), {"dtype": "float32"}), None, [patch], [0], [1],
                                   False, [0], 1))
    assert grid.shape == (1, 1, extent // patch) and (grid == patch).all()
    count = E("aten::sum", (E("aten::ones_like", (grid[0, 0],)),), {"dtype": None})
    place = E("aten::sub", (E("aten::cumsum", (np.ones(extent // patch, np.float32), 0), {"dtype": None}), 1.0, 1))
    assert float(count) == extent // patch and count.dtype == np.float32
    assert place.tolist() == list(range(extent // patch)) and place.dtype == np.float32


def _conv2d_fp64(x, w, b, stride, pad, dil):
    n, ci, h, w_in = x.shape
    co, _, kh, kw = w.shape
    sh, sw = stride
    ph, pw = pad
    dh, dw = dil
    xp = np.pad(x.astype(np.float64), ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
    oh = (h + 2 * ph - dh * (kh - 1) - 1) // sh + 1
    ow = (w_in + 2 * pw - dw * (kw - 1) - 1) // sw + 1
    out = np.zeros((n, co, oh, ow), dtype=np.float64)
    wf = w.astype(np.float64)
    for r in range(kh):
        for c in range(kw):
            patch = xp[:, :, r * dh:r * dh + oh * sh:sh, c * dw:c * dw + ow * sw:sw]
            out += np.einsum("nihw,oi->nohw", patch, wf[:, :, r, c])
    if b is not None:
        out += b.astype(np.float64)[None, :, None, None]
    return out


def test_the_convolution_is_torchs():
    rng = np.random.default_rng(3)
    x, w, b = rng.standard_normal((2, 3, 9, 11)), rng.standard_normal((4, 3, 2, 3)), rng.standard_normal(4)
    for stride, pad, dil in (([1, 1], [0, 0], [1, 1]), ([2, 3], [1, 2], [2, 1])):
        want = _conv2d_fp64(x, w, b, stride, pad, dil)
        assert np.allclose(E("aten::convolution", (x, w, b, stride, pad, dil, False, [0, 0], 1)), want, rtol=1e-12)
    with pytest.raises(NotImplementedError, match="transposed"):
        E("aten::convolution", (x, w, None, [1, 1], [0, 0], [1, 1], True, [0, 0], 1))


def test_what_it_does_not_compute_is_refused_by_name():
    assert not host_ops.supports("aten::matmul") and host_ops.supports("aten::sin")
    assert {"arange", "sin", "cat"} <= host_ops.operations()
    with pytest.raises(NotImplementedError, match="aten::matmul"):
        E("aten::matmul", (np.eye(2), np.eye(2)))
    with pytest.raises(TypeError, match="int64"):
        E("aten::div", (np.arange(3), 2))


@pytest.mark.parametrize("left, right, common", [
    ("float16[4]", "int64[4]", "float16"), ("int32[2,4]", "float32[4]", "float32"), ("float32[4]", "float64[4]", "float64"),
    ("float32[4]", "float64[]", "float32"), ("int64[4]", "float16[]", "float16"), ("int32[4]", "int64[]", "int32"),
    ("bool[4]", "int64[]", "int64"), ("int64[4]", 2.5, "float32"), ("bool[4]", 2, "int64"), ("float16[4]", 2.5, "float16"),
    ("bool[]", 2.5, "float32")])
def test_operands_of_several_dtypes_meet_at_atens_common_one(left, right, common):
    """`c10::result_type`: a number is an int64 or the default float, and only a higher kind widens what has dimensions."""
    def made(v):
        if not isinstance(v, str):
            return v
        dtype, shape = v[:-1].split("[")
        return np.ones([int(n) for n in shape.split(",") if n], dtype)
    a, b = made(left), made(right)
    for op in ("aten::add", "aten::mul"):
        assert E(op, (a, b)).dtype == E(op, (b, a)).dtype == common, op
    if common != "bool":
        assert E("aten::rsub", (a, b)).dtype == common
    if isinstance(b, np.ndarray) and a.shape == b.shape:
        assert E("aten::cat", ([a, b], 0)).dtype == E("aten::stack", ([a, b], 0)).dtype == common


def test_alpha_scales_what_is_subtracted():
    """`aten::rsub(self, other, alpha)` is other - alpha * self, `aten::sub` self - alpha * other."""
    x, y = np.array([1.0, 2.0]), np.array([10.0, 20.0])
    assert E("aten::rsub", (x, y, 3)).tolist() == [7.0, 14.0] and E("aten::sub", (x, y, 3)).tolist() == [-29.0, -58.0]


def test_a_range_of_floats_is_computed_in_fp64_and_booleans_are_counted():
    """0, 0.1, .. at fp32 is each term rounded once; stepped in fp32 the last ones are a bit away."""
    want = np.array([i * 0.1 for i in range(1000)], np.float32)
    assert np.array_equal(E("aten::arange", (0.0, 100.0, 0.1), {"dtype": "float32"}), want)
    assert not np.array_equal(np.arange(1000, dtype=np.float32) * np.float32(0.1), want)
    total = E("aten::sum", (np.ones((3, 5), bool), [1]))
    assert total.dtype == np.int64 and total.tolist() == [5, 5, 5]
