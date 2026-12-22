"""A tensor made from a value has that value's shape and dtype, to the last unit; a value nobody gave is refused; an
upsampling has the size it is given, a scale beside it setting the sampling step alone; `nonzero` and `histc` answer as
ATen's; a copy asked is a copy; a transform's window may be shorter than its frame.

Expected values are written from ATen's definitions with NumPy; torch's own answers for `histc` and `nonzero` are
recorded in the doors' goldens."""
import numpy as np
import pytest

import nbxtensor
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.ops import launch_keys
from nbxtensor.tensor import Tensor
from nbxtensor.tuning import resolve_op

pytestmark = pytest.mark.usefixtures("needs_device")
BIG = 2 ** 40 + 1                       # a whole number no float32 holds


def _t(a):
    return Tensor.from_numpy(np.asarray(a))


@pytest.mark.parametrize("value,dtype", [(True, np.bool_), (7, np.int64), (BIG, np.int64), (0, np.int64),
                                         (1.5, np.float32), (float("-inf"), np.float32)])
def test_a_full_tensor_without_a_dtype_takes_its_value_s(value, dtype):
    got = resolve_op("full")([2, 3], value).numpy()
    assert got.dtype == dtype and got.shape == (2, 3) and (got == value).all()


@pytest.mark.parametrize("value,dtype,held", [(BIG, DType.int64, BIG), (1.75, DType.int64, 1), (3, DType.float32, 3.0),
                                              (True, DType.int32, 1)])
def test_a_value_goes_into_the_dtype_asked(value, dtype, held):
    like = resolve_op("full_like")(_t(np.zeros((2, 2), np.float32)), value, dtype=dtype)
    for out in (resolve_op("full")([2, 2], value, dtype=dtype), like):
        assert out.nbx_dtype == dtype and (out.numpy() == held).all()


def test_a_scalar_tensor_has_no_axis():
    for value, dtype, held in ((2.5, None, DType.float32), (7, None, DType.float32), (BIG, DType.int64, DType.int64)):
        out = resolve_op("scalar_tensor")(value, dtype=dtype)
        assert tuple(out.shape) == () and out.nbx_dtype == held and out.numpy().item() == value
    x = np.array([[1.0, -2.0]], np.float32)
    picked = resolve_op("where")(_t(x > 0), _t(x), resolve_op("scalar_tensor")(float("-inf"), dtype=DType.float32))
    np.testing.assert_array_equal(picked.numpy(), [[1.0, -np.inf]])


@pytest.mark.parametrize("op", ["fill", "fill_"])
def test_a_fill_without_its_value_is_refused(op):
    with pytest.raises(ValueError, match="aten::fill's value is None"):
        resolve_op(op)(_t(np.ones(3, np.float32)), None)


def test_a_creation_without_its_value_is_refused():
    with pytest.raises(TypeError, match="fill_value"):
        resolve_op("full")([2])
    with pytest.raises(TypeError, match="value"):
        resolve_op("scalar_tensor")()


@pytest.mark.parametrize("op,shape,size,scales", [
    ("upsample_nearest1d", (1, 2, 5), [9], (2.0,)), ("upsample_linear1d", (1, 2, 5), [9], (False, 2.0)),
    ("upsample_nearest2d", (1, 2, 3, 5), [5, 9], (2.0, 2.0)),
    ("upsample_bilinear2d", (1, 2, 3, 5), [5, 9], (False, 2.0, 2.0)),
    ("upsample_nearest3d", (1, 2, 2, 3, 5), [3, 5, 9], (2.0, 2.0, 2.0))])
def test_an_upsampling_keeps_the_size_it_is_given_and_steps_by_its_scale(op, shape, size, scales):
    x = _t(np.random.default_rng(0).normal(size=shape).astype(np.float32))
    given = resolve_op(op)(x, size, *scales).numpy()
    whole = resolve_op(op)(x, [2 * n for n in shape[2:]], *scales).numpy()
    assert given.shape == shape[:2] + tuple(size)
    np.testing.assert_array_equal(given, whole[(..., *(slice(n) for n in size))])


@pytest.mark.parametrize("op,flags", [("upsample_nearest1d", ()), ("upsample_linear1d", (False,))])
def test_a_size_left_to_the_scale_is_rounded_down(op, flags):
    x = _t(np.arange(5, dtype=np.float32).reshape(1, 1, 5))
    assert tuple(resolve_op(op)(x, None, *flags, [1.5]).shape) == (1, 1, 7)
    assert tuple(resolve_op(op)(x, None, *flags, [1.9]).shape) == (1, 1, 9)


@pytest.mark.parametrize("dtype", [np.bool_, np.int64, np.int32, np.float32, np.float16])
@pytest.mark.parametrize("shape", [(1500,), (40, 60), (3, 4, 5), (1, 7), (2, 0)])
def test_nonzero_gives_the_coordinates_in_row_major_order(dtype, shape):
    x = np.random.default_rng(1).integers(0, 3, shape).astype(dtype)
    if x.size and np.issubdtype(dtype, np.floating):
        x.flat[0] = np.nan
    got = resolve_op("nonzero")(_t(x)).numpy()
    assert got.dtype == np.int64
    np.testing.assert_array_equal(got, np.argwhere(x))


def test_nonzero_of_a_view_reads_the_view_and_of_zeros_is_empty():
    x = np.random.default_rng(2).integers(0, 2, (6, 9))
    np.testing.assert_array_equal(resolve_op("nonzero")(_t(x).transpose(0, 1)).numpy(), np.argwhere(x.T))
    assert tuple(resolve_op("nonzero")(_t(np.zeros((3, 4), np.int64))).shape) == (0, 2)


@pytest.mark.parametrize("n,bins,low,high", [(16, 64, 0, 63), (5000, 64, 0, 63), (700, 17, -1.0, 1.0), (300, 1, 0, 2)])
def test_histc_counts_each_equal_bin_the_last_with_its_end(n, bins, low, high):
    rng = np.random.default_rng(n)
    x = (rng.integers(-1, 65, n) if high == 63 else rng.normal(size=n)).astype(np.float32)
    x[:4] = low, high, np.nan, np.inf
    held = x[(x >= low) & (x <= high)]
    at = np.minimum(((held - np.float32(low)) * bins / np.float32(high - low)).astype(np.int64), bins - 1)
    got = resolve_op("histc")(_t(x), bins, low, high).numpy()
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, np.bincount(at, minlength=bins))


def test_histc_without_a_range_takes_the_input_s():
    x = np.array([[1.0, 2.0], [4.0, 5.0]], np.float32)
    assert resolve_op("histc")(_t(x), 4).numpy().tolist() == [1.0, 1.0, 0.0, 2.0]
    assert resolve_op("histc")(_t(np.full(6, 3.0, np.float32)), 4).numpy().tolist() == [0.0, 0.0, 6.0, 0.0]
    assert resolve_op("histc")(_t(np.zeros(0, np.float32)), 3).numpy().tolist() == [0.0, 0.0, 0.0]
    half = resolve_op("histc")(_t(x.astype(np.float16)), 4, 1, 5)
    assert half.nbx_dtype == DType.float16 and half.numpy().tolist() == [1.0, 1.0, 0.0, 2.0]


@pytest.mark.parametrize("x,args,says", [
    (np.ones(3, np.int64), (4, 0, 1), "self is 'int64'"), (np.ones(3, np.float32), (0, 0, 1), "bins is 0"),
    (np.ones(3, np.float32), (4, 2, 1), "range is"), (np.ones(3, np.float32), (4, 0, float("inf")), "range is"),
    (np.array([1.0, np.nan], np.float32), (4,), "range is")])
def test_a_histogram_that_cannot_be_is_refused(x, args, says):
    with pytest.raises(ValueError, match=f"aten::histc's {says}"):
        resolve_op("histc")(_t(x), *args)


@pytest.mark.parametrize("args,kwargs", [((DType.float32, False, True), {}),
                                         ((), {"dtype": DType.float32, "copy": True}),
                                         ((), {"copy": True})])
def test_a_copy_asked_shares_no_memory(args, kwargs):
    x = _t(np.arange(6, dtype=np.float32).reshape(2, 3))
    out = resolve_op("to")(x, *args, **kwargs)
    out.fill_(9.0)
    assert x.numpy().tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]] and (out.numpy() == 9.0).all()
    assert resolve_op("to")(x, DType.float32) is x


def test_a_lone_value_after_the_window_is_refused_and_a_named_one_is_read():
    x, w = _t(np.random.default_rng(3).normal(size=64).astype(np.float32)), _t(np.hanning(16).astype(np.float32))
    stft = resolve_op("stft")
    with pytest.raises(ValueError, match="aten::stft's argument after the window is True"):
        stft(x, 16, 4, 16, w, True)
    assert tuple(stft(x, 16, 4, 16, w, normalized=False).shape) == (9, 13)
    for centred in (stft(x, 16, 4, 16, w, center=True), stft(x, 16, 4, 16, w, True, normalized=False),
                    stft(x, 16, 4, 16, w, True, pad_mode="reflect"), stft(x, 16, 4, 16, w, True, "reflect")):
        assert tuple(centred.shape) == (9, 17)


def test_a_window_shorter_than_the_frame_is_centred_in_it():
    """As torch documents it: the window is padded with zeros on both sides to n_fft."""
    x, w = np.random.default_rng(4).normal(size=64).astype(np.float32), np.hanning(8).astype(np.float32)
    wide = np.zeros(16, np.float32)
    wide[4:12] = w
    frames = np.stack([x[i:i + 16] * wide for i in range(0, 49, 4)])
    got = resolve_op("stft")(_t(x), 16, 4, 8, _t(w), False, None, True)
    np.testing.assert_allclose(got.view_as_real().contiguous().numpy(),
                               np.stack([np.fft.rfft(frames).T.real, np.fft.rfft(frames).T.imag], -1), atol=1e-5)
    centred = resolve_op("stft")(_t(x), 16, 2, 8, _t(np.hanning(10)[1:9].astype(np.float32)), center=True)
    back = resolve_op("istft")(centred, 16, 2, 8, _t(np.hanning(10)[1:9].astype(np.float32)), True)
    np.testing.assert_allclose(back.numpy(), x, atol=1e-5)
    assert tuple(resolve_op("istft")(centred, 16, 2, 8, None, True, length=70).shape) == (70,)


@pytest.mark.parametrize("length,n_fft,hop,window", [(64, 12, 4, 8), (64, 12, 4, 12), (50, 12, None, 5)])
def test_the_keys_of_a_transform_count_the_frames_it_computes(length, n_fft, hop, window):
    """The kernel key of an stft is its product's, whose rows are the frames: whole frames of n_fft, whatever the
    window's length."""
    x = _t(np.random.default_rng(5).normal(size=(2, length)).astype(np.float32))
    frames = resolve_op("stft")(x, n_fft, hop, window, None, False, True, True).shape[-1]
    assert launch_keys.stft_launches(2, length, n_fft, hop, window, True, False) \
        == launch_keys.dft_r2c_launches(2 * frames, n_fft, True, False) != []


def test_the_public_doors_are_the_operations():
    x = _t(np.array([[0.0, 2.0], [1.0, 0.0]], np.float32))
    assert nbxtensor.nonzero(x).numpy().tolist() == [[0, 1], [1, 0]]
    assert nbxtensor.histc(x, 2, 0, 2).numpy().tolist() == [2.0, 2.0]
    with pytest.raises(NotImplementedError, match="as_tuple"):
        nbxtensor.nonzero(x, as_tuple=True)
