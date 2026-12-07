"""The functional names (`nbxtensor.zeros`, `cat`, `topk`, `quantile`, ...) on a device: each computes what its op
of the op map computes, and the values torch gives — exact where the answer is exact (creation, joins, selection,
padding, bytes). `quantile` is bit for bit its ops (`sort`, `narrow`, `lerp`) and torch 2.14's answer
(`_lot2_quantile_goldens.json`, recorded on the CPU by campagnes/2026-12-07_sep_a/lot2/goldens.py) to the last
rounding of the interpolation: that rounding is the `lerp` op's, and torch's own CPU and Metal answers differ there
(10 units in the last place on a value near zero, measured 2026-12-07)."""
import json
from pathlib import Path

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor.dtype.nbx_dtype import NBXDtype
from nbxtensor.ops.dispatch import dispatch

GOLD = json.loads((Path(__file__).parent / "_lot2_quantile_goldens.json").read_text())


def host(t):
    return t.numpy()


def test_creation_names_fill_as_their_ops():
    assert np.array_equal(host(nt.zeros(2, 3)), np.zeros((2, 3), np.float32))
    assert np.array_equal(host(nt.ones((4,), dtype="float16")), np.ones(4, np.float16))
    assert nt.empty([3, 1]).shape == (3, 1)
    assert np.array_equal(host(nt.full((2, 2), 7)), np.full((2, 2), 7, np.int64))
    assert nt.full((2,), 1.5).nbx_dtype == NBXDtype.float32 and nt.full((1,), True).nbx_dtype == NBXDtype.bool_
    assert np.array_equal(host(nt.arange(5)), np.arange(5, dtype=np.int64))
    assert np.array_equal(host(nt.arange(1.0, 2.0, 0.25)), np.arange(1.0, 2.0, 0.25, dtype=np.float32))


def test_tensor_takes_torch_s_dtype_of_python_data():
    assert nt.tensor([1, 2]).nbx_dtype == NBXDtype.int64 and nt.tensor(2.5).nbx_dtype == NBXDtype.float32
    assert nt.tensor([True]).nbx_dtype == NBXDtype.bool_
    a = np.arange(6, dtype=np.int32).reshape(2, 3)
    assert np.array_equal(host(nt.tensor(a)), a) and nt.tensor(a).nbx_dtype == NBXDtype.int32
    assert np.array_equal(host(nt.tensor([1.7, -2.2], dtype="int64")), np.array([1, -2], np.int64))


def test_tensor_in_bfloat16_holds_the_rounded_float32_values():
    t = nt.tensor([1.0, 0.1, -3.14159], dtype="bfloat16")
    f32 = np.array([1.0, 0.1, -3.14159], np.float32).view(np.uint32).astype(np.uint64)
    rne = ((f32 + 0x7FFF + ((f32 >> 16) & 1)) >> 16).astype(np.uint16)          # round to nearest even
    assert t.nbx_dtype == NBXDtype.bfloat16 and np.array_equal(host(t).view(np.uint16), rne)


def test_joins_selection_and_padding_are_their_ops():
    a = nt.tensor(np.arange(6, dtype=np.float32).reshape(2, 3))
    b = nt.tensor(np.arange(6, 12, dtype=np.float32).reshape(2, 3))
    assert np.array_equal(host(nt.cat([a, b], 1)), np.concatenate([host(a), host(b)], 1))
    assert np.array_equal(host(nt.stack((a, b))), np.stack([host(a), host(b)]))
    c = nt.tensor(np.array([[True, False, True], [False, True, False]]))
    assert np.array_equal(host(nt.where(c, a, b)), np.where(host(c), host(a), host(b)))
    v, i = nt.topk(nt.tensor(np.array([3.0, 9.0, 1.0, 7.0], np.float32)), 2)
    assert host(v).tolist() == [9.0, 7.0] and host(i).tolist() == [1, 3]
    assert np.array_equal(host(nt.pad(a, (1, 2))), np.pad(host(a), ((0, 0), (1, 2))))
    assert np.array_equal(host(nt.pad(a, [1, 1], value=-1.0)), np.pad(host(a), ((0, 0), (1, 1)), constant_values=-1))


def test_frombuffer_reads_the_bytes_as_their_dtype():
    raw = np.array([1.5, -2.0, 3.25], np.float32).tobytes()
    assert host(nt.frombuffer(raw, "float32")).tolist() == [1.5, -2.0, 3.25]
    assert host(nt.frombuffer(raw, "float32", count=1, offset=4)).tolist() == [-2.0]
    bits = np.array([0x3F80, 0xC000], np.uint16)
    t = nt.frombuffer(bits.tobytes(), "bfloat16")
    assert t.nbx_dtype == NBXDtype.bfloat16 and np.array_equal(host(t).view(np.uint16), bits)
    with pytest.raises(ValueError, match="not"):
        nt.frombuffer(b"\x00" * 6, "float32")


@pytest.mark.parametrize("case", GOLD["quantile"], ids=lambda c: f"{c['shape']}-q{c['q']}-dim{c['dim']}")
def test_quantile_is_its_ops_bit_for_bit_and_torch_s_to_the_interpolation(case):
    x = np.array(case["x"], np.uint32).view(np.float32).reshape(case["shape"])
    out = nt.quantile(nt.tensor(x), case["q"], dim=case["dim"], keepdim=case["keepdim"])
    assert list(out.shape) == case["out_shape"]
    # the ops, composed by hand along the last dimension
    d = case["dim"]
    v = x.reshape(-1) if d is None else np.moveaxis(x, d, -1)
    n = v.shape[-1]
    rank = float(np.float32(case["q"]) * np.float32(n - 1))
    lo, hi = int(np.floor(rank)), int(np.ceil(rank))
    s = dispatch("sort")(nt.tensor(np.ascontiguousarray(v)), -1, False)[0]
    last = s.ndim - 1
    want = dispatch("lerp")(dispatch("narrow")(s, last, lo, 1), dispatch("narrow")(s, last, hi, 1), rank - lo)
    assert np.array_equal(host(out).ravel(), host(want).ravel())
    torch_says = np.array(case["out"], np.uint32).view(np.float32)
    assert np.allclose(host(out).ravel(), torch_says, rtol=0, atol=2 ** -20)


def test_quantile_of_a_slice_with_nan_is_nan():
    out = nt.quantile(nt.tensor(np.array([1.0, np.nan, 3.0, 2.0], np.float32)), 0.5)
    assert np.isnan(host(out))


def test_quantile_refuses_what_torch_refuses():
    with pytest.raises(TypeError, match="float32 or float64"):
        nt.quantile(nt.tensor([1, 2, 3]), 0.5)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        nt.quantile(nt.tensor([1.0, 2.0]), 1.5)


def test_vector_norm_and_conv3d_are_their_ops():
    rs = np.random.RandomState(0)
    x = nt.tensor(rs.randn(3, 4).astype(np.float32))
    for ord_, dim in [(2.0, None), (1.0, 1), (float("inf"), 0)]:
        a, b = nt.linalg.vector_norm(x, ord_, dim), dispatch("linalg_vector_norm")(x, ord_, dim, False)
        assert np.array_equal(host(a), host(b))
    v = nt.tensor(rs.randn(1, 2, 3, 5, 5).astype(np.float32))
    w = nt.tensor(rs.randn(4, 2, 2, 3, 3).astype(np.float32))
    a = nt.conv3d(v, w, None, 1, 1)
    b = dispatch("convolution")(v, w, None, 1, 1, 1, False, 0, 1)
    assert a.shape == (1, 4, 4, 5, 5) and np.array_equal(host(a), host(b))
    with pytest.raises(ValueError, match="five-dimensional"):
        nt.conv3d(x, x)
