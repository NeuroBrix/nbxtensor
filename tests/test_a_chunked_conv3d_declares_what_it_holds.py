"""`nbxtensor.tuning.conv3d_chunked_cost` declares what `nbxtensor.nn.functional.conv3d_chunked` holds: by hand on a
convolution small enough to add up, and against the allocator's own peak on a card."""
import numpy as np
import pytest

import nbxtensor
from nbxtensor import memory
from nbxtensor._impl.ops import conv_wrappers
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.nn import functional as F
from nbxtensor.ops import launch_keys as LK, tiling_sizes
from nbxtensor.shape import contiguous_strides
from nbxtensor.tuning import OperandSpec, conv3d_chunked_cost, conv3d_cost


def _spec(shape, dtype="float32"):
    return OperandSpec(tuple(shape), contiguous_strides(shape), dtype)


def _chunks_of(monkeypatch, nbytes):
    monkeypatch.setattr(tiling_sizes, "conv3d_chunk_bytes", lambda: nbytes)


X, W = (1, 2, 4, 3, 3), (5, 2, 3, 1, 1)     # a frame of the input takes 72 bytes, a frame of the output 180
PAD, SLICES, FOLD, OUT = 2 * 6 * 9 * 4, 3 * 5 * 2 * 4, 2 * 2 * 9 * 4, 5 * 4 * 9 * 4


def _peak(monkeypatch, chunk_bytes, x=X, w=W, **asked):
    _chunks_of(monkeypatch, chunk_bytes)
    cost = conv3d_chunked_cost(_spec(x), _spec(w), out_dtype="float32", **asked)
    return cost.peak_bytes, sum(b.nbytes for b in cost.outputs)


def test_two_chunks_hold_the_padded_input_the_slices_the_output_and_three_chunks(monkeypatch):
    chunk = 2 * 180                          # the sum so far, a tap's result, their sum (or the sum, the bias's, ...)
    assert _peak(monkeypatch, chunk, padding=(1, 0, 0)) == (PAD + SLICES + OUT + 3 * chunk, OUT)
    assert _peak(monkeypatch, chunk, padding=(1, 0, 0), bias=True) == (PAD + SLICES + OUT + 3 * chunk, OUT)


def test_a_smaller_chunk_holds_less_and_one_frame_is_the_least(monkeypatch):
    assert _peak(monkeypatch, 1, padding=(1, 0, 0)) == (PAD + SLICES + OUT + 3 * 180, OUT)
    assert _peak(monkeypatch, 3 * 180, padding=(1, 0, 0)) == (PAD + SLICES + 3 * 3 * 180, OUT)     # 3 frames, then 1


def test_one_chunk_allocates_its_output_beside_its_result_alone(monkeypatch):
    # the peak is the three buffers of a sum, before the output exists
    assert _peak(monkeypatch, 1 << 30, padding=(1, 0, 0)) == (PAD + SLICES + 3 * OUT, OUT)


def test_one_tap_reads_the_weight_where_it_lies(monkeypatch):
    # no pad, no slice, no sum: the output beside the chunk and its copy in the output's order (or with its bias)
    assert _peak(monkeypatch, 2 * 180, w=(5, 2, 1, 1, 1)) == (OUT + 2 * 2 * 180, OUT)
    assert _peak(monkeypatch, 2 * 180, w=(5, 2, 1, 1, 1), bias=True) == (OUT + 2 * 2 * 180, OUT)


def test_a_temporal_stride_keeps_the_frames_it_gathered(monkeypatch):
    # stride 2 of 4 frames, one tap: two frames gathered (kept to the next gather) and folded, their 8-byte indices
    peak, out = _peak(monkeypatch, 1 << 30, w=(5, 2, 1, 1, 1), stride=(2, 1, 1))
    assert (peak, out) == (2 * 8 + FOLD + 3 * 360 - 360, 360)


def test_a_long_clip_holds_its_output_and_a_few_chunks_where_the_whole_path_holds_its_folds():
    x, w = _spec((1, 256, 131, 258, 258), "float16"), _spec((256, 256, 3, 3, 3), "float16")
    whole = conv3d_cost(x, w, bias=True, out_dtype="float16")
    chunked = conv3d_chunked_cost(x, w, bias=True, out_dtype="float16")
    assert sum(b.nbytes for b in chunked.outputs) == sum(b.nbytes for b in whole.outputs)
    assert chunked.flops == whole.flops
    transient = chunked.peak_bytes - sum(b.nbytes for b in chunked.outputs)
    assert transient < 4 * tiling_sizes.conv3d_chunk_bytes() < whole.peak_bytes - sum(b.nbytes for b in whole.outputs)


def test_the_keys_of_a_chunked_conv3d_are_those_of_its_chunks(monkeypatch):
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda *a: None)      # a card's matrix unit reads no key: name all
    F32 = nbxtensor.DType.float32
    x, w, pad = (2, 8, 7, 16, 16), (8, 8, 3, 3, 3), (1, 1, 1)
    frame = 2 * 8 * 16 * 16 * 4                                      # both samples' output of one frame

    def keys(shape, weight, padding, **more):
        return LK.conv_launches(shape, weight, 1, padding, 1, False, 1, F32, F32, F32, 1 << 30, **more)

    def fold(batch):
        return keys((batch, *x[1:2], *x[3:]), (8, 8, 3, 3), 1)
    _chunks_of(monkeypatch, 3 * frame)
    assert keys(x, w, pad) == fold(7)                                # the whole path: a sample's frames at a time
    assert keys(x, w, pad, chunked=True) == fold(2 * 3) + fold(2 * 1)
    _chunks_of(monkeypatch, 7 * frame)
    assert keys(x, w, pad, chunked=True) == fold(2 * 7)
    _chunks_of(monkeypatch, 1 << 30)                                 # a chunk is never longer than the clip
    assert keys(x, w, pad, chunked=True) == fold(2 * 7)
    # a store wider than the input makes a frame longer: float16 read, float32 stored
    F16 = nbxtensor.DType.float16
    _chunks_of(monkeypatch, 2 * frame)
    stored_wide = LK.conv_launches(x, w, 1, pad, 1, False, 1, F16, F16, F16, 1 << 30, graph=F32, chunked=True)
    stored_half = LK.conv_launches(x, w, 1, pad, 1, False, 1, F16, F16, F16, 1 << 30, graph=F32, contract_half=True,
                                   chunked=True)
    assert [k[1][0] for k in stored_wide] == [4, 2] and [k[1][0] for k in stored_half] == [8, 6]


def _gpu() -> bool:
    try:
        DeviceAllocator.set_device(0)
        return True
    except Exception:
        return False


@pytest.mark.skipif(not _gpu(), reason="no device")
@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("stride,padding,groups,bias", [((1, 1, 1), (1, 1, 1), 1, True), ((1, 1, 1), (0, 1, 1), 1, False),
                                                       ((2, 2, 2), (1, 1, 1), 1, True), ((1, 1, 1), (1, 1, 1), 2, True)])
def test_the_allocator_s_peak_is_the_declared_one_and_the_result_is_the_whole_path_s(monkeypatch, dtype, stride, padding,
                                                                                      groups, bias):
    _chunks_of(monkeypatch, 24 << 20)
    monkeypatch.setattr(DeviceAllocator, "_pool_enabled_init", True)     # every block asked of the driver and given back to it:
    monkeypatch.setattr(DeviceAllocator, "_pool_enabled", False)         # what is live is then what the peak counts
    rng = np.random.default_rng(5)
    host = {"x": rng.standard_normal((1, 32, 17, 128, 128)), "w": rng.standard_normal((64, 32 // groups, 3, 3, 3)) / 30,
            "b": rng.standard_normal(64)}
    x, w, b = (nbxtensor.Tensor.from_numpy(host[k].astype(np.float32), device=0).to(nbxtensor.DType[dtype]) for k in "xwb")
    b = b if bias else None
    asked = dict(stride=stride, padding=padding, groups=groups)
    whole = F.conv3d(x, w, b, contract_half=True, **asked).float().numpy()
    F.conv3d_chunked(x, w, b, contract_half=True, **asked)          # the constants a first call builds stay out of the peak
    folds, conv2d = [], conv_wrappers.conv2d_wrapper
    monkeypatch.setattr(conv_wrappers, "conv2d_wrapper", lambda fold, *a, **k: folds.append(fold.shape[0]) or conv2d(fold, *a, **k))
    memory.reset_bytes_peak(0)
    held = memory.bytes_peak(0)
    chunked = F.conv3d_chunked(x, w, b, contract_half=True, **asked)
    peak = memory.bytes_peak(0) - held
    declared = conv3d_chunked_cost(_spec(x.shape, dtype), _spec(w.shape, dtype), bias=bias, contract_half=True, **asked)
    gap = np.abs(chunked.float().numpy() - whole).max()
    print(f"{dtype} {stride} {padding} {groups} {bias}: peak {peak} declared {declared.peak_bytes}, gap to the whole path {gap}")
    assert abs(declared.peak_bytes - peak) <= max(1 << 20, declared.peak_bytes // 50)      # the allocator's rounding
    assert gap == 0.0
    monkeypatch.setattr(LK, "matrix_unit_conv_operands", lambda *a: None)      # a card's matrix unit reads no key: name all
    width = nbxtensor.DType[dtype]
    derived = LK.conv_launches(x.shape, w.shape, stride, padding, 1, False, groups, width, width, width, 1 << 30, chunked=True)
    assert {k[1][0] for k in derived} == set(folds)                 # the batch every key names is one the run folded


def test_conv3d_chunked_refuses_transposed():
    with pytest.raises(ValueError, match="transposed=True"):
        F.conv3d_chunked(None, None, transposed=True)


def test_pixel_shuffle_broadcast_proxy_validates_factor_and_channels():
    from nbxtensor._impl.ops.fused_upsample_conv import BroadcastClonePyroxy
    from nbxtensor._impl.ops.shape_wrappers import pixel_shuffle_wrapper

    class _FakeView:
        ndim = 5
        shape = (1, 3, 2, 4, 4)

    proxy = BroadcastClonePyroxy(bcast_view=_FakeView(), bcast_dim=2, bcast_factor=2, post_clone_shape=(1, 3, 2, 4, 4), post_view_shape=(1, 6, 4, 4))
    for bad in (0, -2, True, 1.5):
        with pytest.raises(ValueError, match="factor"):
            pixel_shuffle_wrapper(proxy, bad)
    with pytest.raises(ValueError, match="does not divide"):
        pixel_shuffle_wrapper(proxy, 2)


@pytest.mark.skipif(not _gpu(), reason="no device")
def test_conv2d_out_handles_empty_operands():
    # 0-batch output: out is returned untouched without launching a kernel
    x0 = nbxtensor.empty((0, 2, 5, 5), device=0, dtype="float32")
    w = nbxtensor.ones((3, 2, 3, 3), device=0, dtype="float32")
    out0 = nbxtensor.empty((0, 3, 3, 3), device=0, dtype="float32")
    got0 = conv_wrappers.conv2d_wrapper(x0, w, out=out0)
    assert got0 is out0 and tuple(got0.shape) == (0, 3, 3, 3)

    # 0-input-channel: out is zeroed (sum of 0 terms)
    xc0 = nbxtensor.empty((2, 0, 5, 5), device=0, dtype="float32")
    wc0 = nbxtensor.empty((3, 0, 3, 3), device=0, dtype="float32")
    out_z = nbxtensor.full((2, 3, 3, 3), 7.0, device=0, dtype="float32")
    got_z = conv_wrappers.conv2d_wrapper(xc0, wc0, out=out_z)
    assert got_z is out_z and np.array_equal(got_z.numpy(), np.zeros((2, 3, 3, 3), dtype=np.float32))

    # Wrong out shape or bias with out= is refused even on empty operands
    wrong_out = nbxtensor.empty((2, 4, 3, 3), device=0, dtype="float32")
    with pytest.raises(RuntimeError, match="conv2d out="):
        conv_wrappers.conv2d_wrapper(xc0, wc0, out=wrong_out)


@pytest.mark.skipif(not _gpu(), reason="no device")
@pytest.mark.parametrize("shape,wshape,stride,padding,dilation,groups,bias", [
    ((1, 2, 3, 3, 3), (3, 2, 2, 2, 2), (1, 1, 1), (0, 0, 0), (1, 1, 1), 1, True),
    ((1, 2, 3, 3, 3), (3, 2, 1, 1, 1), (1, 1, 1), (0, 0, 0), (1, 1, 1), 1, False),
    ((1, 2, 3, 3, 3), (2, 2, 2, 3, 2), (2, 1, 2), (1, 1, 1), (2, 1, 1), 1, True),
    ((1, 4, 2, 2, 3), (4, 2, 2, 2, 2), (1, 1, 1), (1, 1, 1), (1, 1, 1), 2, True),
    ((1, 4, 2, 2, 3), (4, 1, 2, 3, 2), (1, 1, 1), (1, 1, 1), (1, 1, 1), 4, True),
    ((2, 3, 5, 4, 4), (6, 3, 3, 3, 3), (1, 1, 1), (1, 1, 1), (1, 1, 1), 1, True),
    ((2, 4, 7, 5, 3), (4, 1, 3, 2, 2), (2, 1, 1), (1, 0, 1), (1, 1, 1), 4, False),
])
def test_conv3d_chunked_small_float16_multi_shapes(monkeypatch, shape, wshape, stride, padding, dilation, groups, bias):
    _chunks_of(monkeypatch, 1)  # force 1-frame chunks so multiple chunks + strided scatter always execute
    rng = np.random.default_rng(4333)
    x = nbxtensor.Tensor.from_numpy(rng.standard_normal(shape).astype(np.float16), device=0)
    w = nbxtensor.Tensor.from_numpy((rng.standard_normal(wshape) / 8.0).astype(np.float16), device=0)
    b = nbxtensor.Tensor.from_numpy(rng.standard_normal(wshape[0]).astype(np.float16), device=0) if bias else None
    whole = F.conv3d(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=groups, contract_half=True)
    chunked = F.conv3d_chunked(x, w, b, stride=stride, padding=padding, dilation=dilation, groups=groups, contract_half=True)
    assert tuple(chunked.shape) == tuple(whole.shape)
    assert np.allclose(chunked.float().numpy(), whole.float().numpy(), rtol=1e-2, atol=1e-2)
