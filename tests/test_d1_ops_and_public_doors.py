"""The public doors of the library v0.2.2, each held against NumPy in float64: the biases of `layer_norm` and `addmm`,
grouped attention, the refusals of whole-number tensors, the single rounding of a transposed convolution, resizing by a
factor, and the names `nbxtensor.io`, `memory`, `dtype`, `device` and `tuning` re-export.

The cases that launch a kernel run with NBX_CARD_TEST=1 on device 0, whatever its maker."""
import json
import os
import struct
import types

import numpy as np
import pytest

import nbxtensor
import nbxtensor.nn.functional as F
from nbxtensor import device, dtype, io, linalg, memory, shape, tuning
from nbxtensor.errors import DTypeRefused

card = pytest.mark.skipif(os.environ.get("NBX_CARD_TEST") != "1", reason="launches kernels: NBX_CARD_TEST=1")
both_floats = pytest.mark.parametrize("floats", [np.float16, np.float32])

UNIT = {np.float16: 2.0 ** -11, np.float32: 2.0 ** -24}     # half the gap between neighbours, relative
TINY = {np.float16: 2.0 ** -25, np.float32: 2.0 ** -150}    # the same below the smallest normal number


def _draw(seed, *extents, floats=np.float32, spread=1.0):
    return (np.random.default_rng(seed).standard_normal(extents) * spread).astype(floats)


def _on_card(array):
    return nbxtensor.from_numpy(np.ascontiguousarray(array), device=0)


def _wide(array):
    return np.asarray(array, dtype=np.float64)


def _rounded_once(answer, exact, magnitude, terms, *stores):
    """`answer` is `exact` summed in float32 over `terms` terms of total `magnitude`, then rounded once to its type,
    one of `stores`."""
    assert answer.dtype in stores and answer.shape == exact.shape
    floats = answer.dtype.type
    allowed = UNIT[floats] * np.abs(exact) + TINY[floats] + (terms + 4) * UNIT[np.float32] * 2 * magnitude
    gap = np.abs(_wide(answer) - exact)
    assert np.all(gap <= allowed), f"worst {np.max(gap / allowed):.3g} times the rounding allowed"


# layer_norm

@card
@both_floats
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("biased", [False, True])
@pytest.mark.parametrize("rows, width", [(1, 1), (3, 7), (17, 256), (1024, 2048), (0, 16)])
def test_layer_norm_adds_its_bias_with_and_without_a_weight(floats, weighted, biased, rows, width):
    x = _draw(1, rows, width, floats=floats, spread=2.0)
    weight = _draw(2, width, floats=floats) if weighted else None
    bias = _draw(3, width, floats=floats, spread=3.0) if biased else None
    answer = F.layer_norm(_on_card(x), (width,), None if weight is None else _on_card(weight),
                          None if bias is None else _on_card(bias), 1e-5).numpy()
    wide = _wide(x)
    centred = wide - wide.mean(-1, keepdims=True)
    exact = centred / np.sqrt((centred ** 2).mean(-1, keepdims=True) + 1e-5)
    exact = exact * (1.0 if weight is None else _wide(weight)) + (0.0 if bias is None else _wide(bias))
    assert answer.dtype == floats and answer.shape == exact.shape
    np.testing.assert_allclose(_wide(answer), exact, rtol=4 * UNIT[floats], atol=(4e-3 if floats is np.float16 else 2e-5))


# addmm

BIASES = {"scalar": lambda m, n: (), "row": lambda m, n: (n,), "one row": lambda m, n: (1, n),
          "column": lambda m, n: (m, 1), "one": lambda m, n: (1, 1), "whole": lambda m, n: (m, n)}


@card
@both_floats
@pytest.mark.parametrize("bias", sorted(BIASES))
@pytest.mark.parametrize("rows", [0, 1, 3, 17, 256, 2048])
def test_addmm_takes_every_bias_that_broadcasts(floats, bias, rows):
    """A half product is stored in float32 where the machine has no wide half, unless its caller says it fits."""
    for columns, inner in ((1, 5), (33, 64), (256, 128)):
        added = _draw(4, *BIASES[bias](rows, columns), floats=floats, spread=2.0)
        left = _draw(5, rows, inner, floats=floats, spread=0.25)
        right = _draw(6, inner, columns, floats=floats, spread=0.25)
        for beta, alpha, fits in ((1, 1, False), (0.5, -2.0, True)):
            answer = nbxtensor.addmm(_on_card(added), _on_card(left), _on_card(right), beta=beta, alpha=alpha,
                                     contract_half=fits).numpy()
            exact = np.broadcast_to(beta * _wide(added), (rows, columns)) + alpha * (_wide(left) @ _wide(right))
            magnitude = np.abs(beta * _wide(added)) + abs(alpha) * (np.abs(_wide(left)) @ np.abs(_wide(right)))
            _rounded_once(answer, exact, magnitude, inner, floats, *(() if fits and rows > 4 else (np.float32,)))


@card
@both_floats
def test_addmm_with_nothing_to_multiply_or_a_bias_of_no_weight(floats):
    added = _draw(7, 3, 4, floats=floats)
    nothing = nbxtensor.addmm(_on_card(added), _on_card(np.zeros((3, 0), floats)), _on_card(np.zeros((0, 4), floats)),
                              beta=0.5).numpy()
    np.testing.assert_array_equal(nothing, (_wide(added) * 0.5).astype(floats))
    empty = nbxtensor.addmm(_on_card(np.zeros((3, 1), floats)), _on_card(np.zeros((3, 2), floats)),
                            _on_card(np.zeros((2, 0), floats)))
    assert tuple(empty.shape) == (3, 0)
    left, right = _draw(8, 3, 5, floats=floats), _draw(9, 5, 4, floats=floats)
    unread = nbxtensor.addmm(_on_card(np.full((3, 4), np.nan, floats)), _on_card(left), _on_card(right), beta=0).numpy()
    _rounded_once(unread, _wide(left) @ _wide(right), np.abs(_wide(left)) @ np.abs(_wide(right)), 5, floats, np.float32)


# scaled_dot_product_attention

def _attention(query, key, value, causal=False, mask=None):
    """Attention in float64, each key head repeated for the query heads it serves."""
    shared = query.shape[1] // key.shape[1]
    q, k, v = _wide(query), np.repeat(_wide(key), shared, 1), np.repeat(_wide(value), shared, 1)
    scores = q @ np.swapaxes(k, -1, -2) / np.sqrt(q.shape[-1])
    if causal:
        scores = np.where(np.tril(np.ones(scores.shape[-2:], bool)), scores, -np.inf)
    if mask is not None:
        scores = scores + _wide(mask)
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    return weights / weights.sum(-1, keepdims=True) @ v


@card
@both_floats
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("heads, key_heads", [(8, 2), (6, 1), (4, 4)])
@pytest.mark.parametrize("length", [1, 7, 130, 1024])
def test_attention_shares_its_key_heads_under_enable_gqa(floats, causal, heads, key_heads, length):
    query = _draw(10, 2, heads, length, 64, floats=floats)
    key, value = (_draw(s, 2, key_heads, length, 64, floats=floats) for s in (11, 12))
    answer = F.scaled_dot_product_attention(_on_card(query), _on_card(key), _on_card(value), is_causal=causal,
                                            enable_gqa=True).numpy()
    assert answer.dtype == floats
    np.testing.assert_allclose(_wide(answer), _attention(query, key, value, causal), rtol=0,
                               atol=(1e-2 if floats is np.float16 else 2e-5))


@card
def test_grouped_attention_adds_its_mask_and_serves_an_empty_batch():
    query, key, value = _draw(13, 1, 8, 9, 32), _draw(14, 1, 2, 12, 32), _draw(15, 1, 2, 12, 32)
    mask = _draw(16, 1, 1, 9, 12)
    answer = F.scaled_dot_product_attention(_on_card(query), _on_card(key), _on_card(value), _on_card(mask),
                                            enable_gqa=True).numpy()
    np.testing.assert_allclose(answer, _attention(query, key, value, mask=mask), rtol=0, atol=2e-5)
    empty = F.scaled_dot_product_attention(_on_card(query[:0]), _on_card(key[:0]), _on_card(value[:0]), enable_gqa=True)
    assert tuple(empty.shape) == (0, 8, 9, 32)


@card
@pytest.mark.parametrize("heads, key_heads, enable, reason",
                         [(8, 2, False, "only with enable_gqa=True"), (6, 1, False, "only with enable_gqa=True"),
                          (8, 3, True, "a whole multiple of the key heads"),
                          (2, 4, True, "a whole multiple of the key heads")])
def test_attention_refuses_head_counts_that_do_not_group(heads, key_heads, enable, reason):
    query = _on_card(_draw(17, 1, heads, 5, 16))
    key = _on_card(_draw(18, 1, key_heads, 5, 16))
    with pytest.raises(ValueError, match=reason):
        F.scaled_dot_product_attention(query, key, key, enable_gqa=enable)


# whole numbers

FRACTIONS = {"mean": nbxtensor.mean, "std": nbxtensor.std, "var": nbxtensor.var, "norm": nbxtensor.norm,
             "linalg.vector_norm": linalg.vector_norm}


@card
@pytest.mark.parametrize("extents", [(4, 6), (0,), (3, 0)])
@pytest.mark.parametrize("kind", [np.bool_, np.uint8, np.int8, np.int16, np.int32, np.int64])
@pytest.mark.parametrize("name", sorted(FRACTIONS))
def test_a_fraction_of_whole_numbers_is_refused(name, kind, extents):
    with pytest.raises(DTypeRefused, match="cast it"):
        FRACTIONS[name](_on_card(np.ones(extents, kind)))


@card
def test_whole_numbers_are_averaged_in_the_type_asked_for():
    counts = np.arange(24, dtype=np.int32).reshape(4, 6)
    np.testing.assert_allclose(nbxtensor.mean(_on_card(counts), dtype="float32").numpy(), 11.5)
    np.testing.assert_allclose(nbxtensor.mean(_on_card(counts), 1, dtype="float32").numpy(), counts.mean(1))
    length = np.sqrt((counts.astype(np.float64) ** 2).sum())
    np.testing.assert_allclose(nbxtensor.norm(_on_card(counts), dtype="float32").numpy(), length, rtol=1e-6)
    np.testing.assert_allclose(linalg.norm(_on_card(counts), dtype="float32").numpy(), length, rtol=1e-6)


# conv_transpose

def _transposed(x, weight, bias, stride, padding):
    """A transposed convolution over one axis in float64, and the sum of its terms' magnitudes."""
    batch, _, length = x.shape
    _, out, size = weight.shape
    full = (length - 1) * stride + size
    exact, magnitude = np.zeros((2, batch, out, full))
    for at in range(size):
        places = slice(at, at + (length - 1) * stride + 1, stride)
        exact[:, :, places] += np.einsum("bil,io->bol", _wide(x), _wide(weight[:, :, at]))
        magnitude[:, :, places] += np.einsum("bil,io->bol", np.abs(_wide(x)), np.abs(_wide(weight[:, :, at])))
    kept = slice(padding, full - padding)
    added = _wide(bias)[None, :, None]
    return exact[:, :, kept] + added, magnitude[:, :, kept] + np.abs(added)


@card
@both_floats
@pytest.mark.parametrize("rows, inner, columns", [(0, 3, 5), (2, 3, 0), (8, 3, 0), (0, 0, 0), (1, 0, 5), (3, 0, 5),
                                                   (8, 0, 5)])
def test_a_product_with_an_empty_side_is_empty_or_zero(floats, rows, inner, columns):
    """No row or no column leaves nothing to write; no term leaves the sum of none, zero."""
    answer = nbxtensor.mm(_on_card(np.ones((rows, inner), floats)), _on_card(np.ones((inner, columns), floats))).numpy()
    np.testing.assert_array_equal(answer, np.zeros((rows, columns)))


@card
@both_floats
@pytest.mark.parametrize("rows", [1, 3, 8, 33])
def test_every_product_of_no_term_is_zero_or_its_weighted_bias(floats, rows):
    """The sum of no term is 0: a product alone is 0 everywhere, and beside a bias it is the bias times its weight."""
    left, right = np.zeros((2, rows, 0), floats), np.zeros((2, 0, 5), floats)
    np.testing.assert_array_equal(nbxtensor.bmm(_on_card(left), _on_card(right)).numpy(), np.zeros((2, rows, 5)))
    np.testing.assert_array_equal(nbxtensor.mv(_on_card(left[0]), _on_card(right[0, :, 0])).numpy(), np.zeros(rows))
    nothing = nbxtensor.dot(_on_card(right[0, :, 0]), _on_card(right[0, :, 0])).numpy()
    assert nothing.shape == () and nothing == 0
    for added in (_draw(50, 2, rows, 5, floats=floats), _draw(51, rows, 1, floats=floats), _draw(52, 5, floats=floats)):
        want = np.broadcast_to((_wide(added) * 0.75).astype(floats), (2, rows, 5))
        batched = nbxtensor.baddbmm(_on_card(added), _on_card(left), _on_card(right), beta=0.75, alpha=3.0).numpy()
        np.testing.assert_array_equal(batched, want)
        if added.ndim < 3:
            flat = nbxtensor.addmm(_on_card(added), _on_card(left[0]), _on_card(right[0]), beta=0.75, alpha=3.0).numpy()
            np.testing.assert_array_equal(flat.astype(floats), want[0])
    added = _draw(53, rows, floats=floats)
    beside = nbxtensor.addmv(_on_card(added), _on_card(left[0]), _on_card(right[0, :, 0]), beta=0.75).numpy()
    np.testing.assert_array_equal(beside.astype(floats), (_wide(added) * 0.75).astype(floats))


@card
@both_floats
@pytest.mark.parametrize("batch, into, out, length, size, stride, padding",
                         [(1, 1, 1, 1, 1, 1, 0), (2, 3, 5, 11, 4, 2, 1), (1, 64, 32, 300, 16, 8, 4),
                          (2, 128, 64, 4096, 7, 3, 2), (0, 3, 5, 11, 4, 2, 1)])
def test_a_transposed_convolution_rounds_once_after_its_bias(floats, batch, into, out, length, size, stride, padding):
    """Every product is near 100 and the bias near -100: a product rounded to half width before the bias is added would
    leave an error a hundred times the one of the answer."""
    x = 1.0 + _draw(20, batch, into, length, spread=0.01)
    weight = 100.0 / into * (1.0 + _draw(21, into, out, size, spread=0.01))
    bias = np.full(out, -100.0) + _draw(22, out, spread=0.05)
    x, weight, bias = (a.astype(floats) for a in (x, weight, bias))
    exact, magnitude = _transposed(x, weight, bias, stride, padding)
    flat = F.conv_transpose1d(_on_card(x), _on_card(weight), _on_card(bias), stride, padding).numpy()
    terms = into * -(-size // stride)
    _rounded_once(flat, exact, magnitude, terms, floats)
    square = F.conv_transpose2d(_on_card(x[:, :, None]), _on_card(weight[:, :, None]), _on_card(bias), (1, stride),
                                (0, padding)).numpy()
    _rounded_once(square, exact[:, :, None], magnitude[:, :, None], terms, floats)


# interpolate

def _sources(size, halves):
    """For a factor of halves / 2: the entry `nearest` reads, the one `nearest-exact` reads, and the two `bilinear`
    mixes with the part of the second."""
    places = np.arange(size * halves // 2)
    nearest = np.minimum(2 * places // halves, size - 1)
    centred = np.minimum((2 * places + 1) // halves, size - 1)
    between = np.maximum((2 * places + 1) / halves - 0.5, 0.0)
    low = np.minimum(np.floor(between).astype(int), size - 1)
    return nearest, centred, (low, np.minimum(low + 1, size - 1), between - low)


@card
@both_floats
@pytest.mark.parametrize("halves", [1, 3])
@pytest.mark.parametrize("batch, height, width", [(2, 2, 2), (2, 7, 9), (1, 64, 48), (1, 513, 1024), (0, 8, 8)])
def test_interpolate_resizes_by_a_factor(floats, halves, batch, height, width):
    x = _draw(30, batch, 3, height, width, floats=floats)
    rows, columns = _sources(height, halves), _sources(width, halves)
    for which, mode in enumerate(("nearest", "nearest-exact")):
        answer = F.interpolate(_on_card(x), scale_factor=halves / 2, mode=mode).numpy()
        np.testing.assert_array_equal(answer, x[:, :, rows[which]][:, :, :, columns[which]])
    (top, bottom, down), (left, right, across) = rows[2], columns[2]
    wide, down = _wide(x), down[:, None]
    upper = wide[:, :, top][:, :, :, left] * (1 - across) + wide[:, :, top][:, :, :, right] * across
    lower = wide[:, :, bottom][:, :, :, left] * (1 - across) + wide[:, :, bottom][:, :, :, right] * across
    answer = F.interpolate(_on_card(x), scale_factor=halves / 2, mode="bilinear").numpy()
    exact = upper * (1 - down) + lower * down
    assert answer.dtype == floats and answer.shape == exact.shape
    # Three float32 roundings place a pixel (the factor, the product, the half step): at most 3 half-units of the
    # side it is on, paid along the slope between the two entries mixed. The mix itself rounds a few times, the store once.
    unit, peak = 2.0 ** -24, np.abs(wide).max(initial=0.0)
    slopes = np.abs(wide[:, :, :, right] - wide[:, :, :, left])
    steep = np.maximum(slopes[:, :, top], slopes[:, :, bottom])
    allowed = 3 * unit * (width * steep + height * np.abs(lower - upper)) + 8 * unit * peak
    if floats is np.float16:
        allowed = allowed + 2.0 ** -11 * np.abs(exact) + 2.0 ** -25
    assert (np.abs(_wide(answer) - exact) <= allowed).all()


def test_interpolate_refuses_by_name_the_mode_it_does_not_hold():
    with pytest.raises(RuntimeError, match="bicubic"):
        F.interpolate(nbxtensor.from_numpy(np.ones((1, 1, 4, 4), np.float32), device="cpu"), scale_factor=0.5,
                      mode="bicubic")


# nbxtensor.io

@pytest.fixture
def stored(tmp_path):
    """Three tensors in one safetensors file, and the references that name them."""
    arrays = {f"piece.{i}": _draw(40 + i, 3, 4) for i in range(3)}
    header, at = {}, 0
    for name, array in arrays.items():
        header[name] = {"dtype": "F32", "shape": list(array.shape), "data_offsets": [at, at + array.nbytes]}
        at += array.nbytes
    text = json.dumps(header).encode()
    path = tmp_path / "pieces.safetensors"
    path.write_bytes(struct.pack("<Q", len(text)) + text + b"".join(a.tobytes() for a in arrays.values()))
    return list(arrays.values()), [io.ShardRef(str(path), name) for name in arrays]


def test_stored_pieces_are_stacked_and_joined(stored):
    arrays, pieces = stored
    np.testing.assert_array_equal(io.stack_shards(pieces, 1).numpy(), np.stack(arrays, 1))
    np.testing.assert_array_equal(io.concat_shards(pieces, 0).numpy(), np.concatenate(arrays, 0))


def test_a_declaration_of_pieces_is_a_piece(stored):
    arrays, pieces = stored
    joined, stacked = io.ShardConcat(tuple(pieces), 1), io.ShardStack(tuple(pieces), 0)
    np.testing.assert_array_equal(io.stack_shards([joined, joined], 0).numpy(),
                                  np.stack([np.concatenate(arrays, 1)] * 2))
    np.testing.assert_array_equal(io.concat_shards([stacked, stacked], 2).numpy(),
                                  np.concatenate([np.stack(arrays)] * 2, 2))


# nbxtensor.memory

def test_host_pages_are_taken_and_given_back():
    pool = memory.HostPagePool(2)
    first, second = pool.take(), pool.take()
    assert {first, second} == {0, 1} and pool.free_pages == 0
    with pytest.raises(RuntimeError):
        pool.take()
    pool.give(first)
    assert pool.free_pages == 1 and pool.take() == first


def test_a_prefix_is_found_by_its_whole_pages():
    index = memory.PrefixIndex(4)
    kept = index.insert(list(range(8)), [5, 6])
    assert len(kept) == 2
    assert list(index.match(list(range(8)) + [99])) == list(kept)
    assert list(index.match([0, 1, 2, 3, 77, 5, 6, 7])) == list(kept)[:1]
    assert list(index.match([1, 2, 3, 4])) == []
    with pytest.raises(ValueError):
        memory.PrefixIndex(0)


def test_host_tier_pages_counts_whole_pages():
    page = 2 * (4096 + 1024)                                # two layers, keys and values
    assert [memory.host_tier_pages(b, 2, 4096, 1024) for b in (0, page - 1, page, 7 * page + 5)] == [0, 0, 1, 7]


def test_sequence_pages_lists_the_one_sequence():
    tables = [types.SimpleNamespace(pages=(3, 1, 2))]
    assert memory.sequence_pages(tables, 1) == [3, 1, 2]
    with pytest.raises(RuntimeError):
        memory.sequence_pages(tables, 2)


# nbxtensor.dtype, nbxtensor.shape

def test_default_classes_names_the_class_of_an_operation():
    classes = dtype.default_classes()
    assert "mm" in classes["lower"] and "softmax" in classes["float32"] and "addcmul" in classes["promote"]
    assert not classes["lower"] & classes["float32"]


def test_a_tensor_of_the_most_dimensions_keeps_its_shape():
    extents = (1,) * (shape.MAX_NDIM - 1) + (5,)
    assert shape.numel(extents) == 5 and len(shape.contiguous_strides(extents)) == shape.MAX_NDIM


# nbxtensor.device

def test_memory_is_filed_under_whole_gigabytes():
    assert [device.memory_gb(mb) for mb in (16384, 16160, 32510, 0, None)] == [16, 16, 32, None, None]


def test_extension_facts_name_the_extension_behind_each_fact():
    assert device.EXTENSION_FACTS["has_fp64"] == "cl_khr_fp64"
    assert all(extension.startswith("cl_") for extension in device.EXTENSION_FACTS.values())


def test_launch_facts_state_a_value_and_its_source():
    facts = device.launch_facts("cuda")
    assert set(facts) == {"async_release", "host_reads_device_address"}
    assert all(set(fact) == {"value", "source"} for fact in facts.values())
    facts["async_release"]["value"] = "changed"
    assert device.launch_facts("cuda")["async_release"]["value"] != "changed"


def test_an_ordinary_error_is_no_backend_refusal():
    assert device.is_backend_refusal(ValueError("a shape")) is False


def test_the_launcher_is_one_module():
    assert isinstance(device.launcher(), types.ModuleType) and device.launcher() is device.launcher()


@card
def test_the_device_doors_answer_for_the_machine_they_run_on():
    backend = device.gpu_backend()
    assert device.launch_facts() == device.launch_facts(backend)
    if backend == "metal":
        assert isinstance(device.selected_metal_backend(), str) and device.selected_metal_backend()
        assert isinstance(device.backend_compiler_class(), type)
        assert device.metal_target().warp_size == 32
    else:
        for door in (device.selected_metal_backend, device.backend_compiler_class):
            with pytest.raises(RuntimeError, match="(?i)metal"):
                door()


# nbxtensor.tuning

def test_bucket_of_holds_the_value_it_stands_for():
    exact = [tuning.bucket_of("M", value, {}) for value in (1, 17, 100, 4097)]
    assert exact == [1, 17, 100, 4097]                      # a profile without a ladder keys each size by itself
    held = [tuning.bucket_of("M", value) for value in range(1, 600)]
    assert held == sorted(held) and all(top >= value for value, top in enumerate(held, 1))


def test_tolerance_for_reads_the_device_file():
    assert 0 < tuning.tolerance_for("nvidia", "volta", "float32") < tuning.tolerance_for("nvidia", "volta", "fp16") < 1
    assert tuning.tolerance_for("nvidia", "volta", "fp16") == tuning.tolerance_for("nvidia", "volta", "float16")
    assert tuning.tolerance_for("nvidia", "no such profile", "float32") is None


@pytest.mark.parametrize("height, factor, halo", [(1, 1, 0), (64, 16, 2), (65, 4, 3), (418, 8, 1)])
def test_residual_chain_bands_cover_the_height_once(height, factor, halo):
    bands = tuning.residual_chain_bands(height, factor, halo)
    assert [row for start, end, _, _ in bands for row in range(start, end)] == list(range(height))
    for start, end, read_from, read_to in bands:
        assert (read_from, read_to) == (max(0, start - halo), min(height, end + halo))
