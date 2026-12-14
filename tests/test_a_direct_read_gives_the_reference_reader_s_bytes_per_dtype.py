"""The direct reader (`nbxtensor.io.read_safetensors`) gives, for every dtype of the format table, the bytes the
`safetensors` package's own reader gives (bfloat16, which numpy cannot name, against the bytes written), through the host
path (tensors as views of their run's buffer), the staged path (a page-locked ring to a card with memory of its own,
the stand-in `_direct_card.HostCard` whose uploads run only when their event is waited) and the unified path (a card that
draws on host memory: no ring), across read sizes from one alignment unit to more than the file, so lone tensors are
cut at the bound and small ones share a run. A held dtype is the library's host conversion (`convert_into`) on every path,
and bfloat16 held as float16 the same bits whether narrowed on the card or on the host.

What this test would do if the code were wrong: a run read from the wrong offset, a tensor cut at a bound that splits an
element, a chunk of a lone tensor skipped or uploaded twice, a view over another tensor's bytes, a widened tensor's
chunk overflowing its slot, a slot reused before its copies ran - RED on the byte comparison."""
import numpy as np
import pytest

from _direct_card import EDGES, HostCard, RecordingReader, device_bytes, edge_bits, write_safetensors
from nbxtensor.dtype.convert import bf16_bits_to_f16, f32_to_bf16_bits
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.io import read_safetensors

st_numpy = pytest.importorskip("safetensors.numpy")

NUMPY = {"F16": np.float16, "F32": np.float32, "F64": np.float64, "I8": np.int8, "I16": np.int16, "I32": np.int32,
         "I64": np.int64, "U8": np.uint8, "BOOL": np.bool_}
# shapes: a scalar-like, a small one, one past one 4 KiB alignment unit, one past several
SHAPES = [(1,), (3, 5), (40, 33), (3, 1100)]


def _values(code, shape, seed):
    rng = np.random.default_rng(seed)
    n = int(np.prod(shape))
    if code == "BOOL":
        return rng.integers(0, 2, shape).astype(np.bool_)
    if code in ("F16", "F32", "F64"):
        return (rng.standard_normal(shape) * 7).astype(NUMPY[code])
    info = np.iinfo(NUMPY[code])
    return rng.integers(info.min, info.max, n, dtype=np.int64 if code != "U8" else np.uint8).astype(
        NUMPY[code]).reshape(shape)


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    """One file per numpy dtype written by the reference writer, and the reference reader's bytes of each."""
    root = tmp_path_factory.mktemp("direct")
    files = {}
    for code in NUMPY:
        arrays = {f"{code}.{i}": _values(code, shape, i) for i, shape in enumerate(SHAPES)}
        path = root / f"{code}.safetensors"
        st_numpy.save_file(arrays, str(path))
        files[code] = (path, {k: v.tobytes() for k, v in st_numpy.load_file(str(path)).items()})
    return files


@pytest.fixture(scope="module")
def bf16_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("bf16") / "bf16.safetensors"
    tensors = {}
    for i, shape in enumerate(SHAPES):
        v = (np.random.default_rng(40 + i).standard_normal(int(np.prod(shape))) * 7).astype(np.float32)
        tensors[f"BF16.{i}"] = ("BF16", shape, f32_to_bf16_bits(v).tobytes())
    write_safetensors(path, tensors, gaps={"BF16.2": 3000})
    return path, {k: raw for k, (_, _, raw) in tensors.items()}


CHUNKS = [1, 4096, 8192, 1 << 20]
PATHS = ["host", "staged", "unified"]


def _read(path, where, chunk, slots=2, hold_as=None):
    card = None if where == "host" else HostCard(unified=where == "unified")
    reader = RecordingReader(card)
    try:
        got = read_safetensors(path, device="cpu" if where == "host" else "cuda:0", reader=reader, chunk_bytes=chunk,
                               slots=slots, hold_as=hold_as, _card=card)
        return got, card
    finally:
        reader.close()


@pytest.mark.parametrize("chunk", CHUNKS)
@pytest.mark.parametrize("where", PATHS)
@pytest.mark.parametrize("code", list(NUMPY))
def test_every_dtype_is_the_reference_reader_s_bytes(model, code, where, chunk):
    path, want = model[code]
    got, card = _read(path, where, chunk)
    assert sorted(got) == sorted(want)
    for k, t in got.items():
        assert t.nbx_dtype == {"F16": DType.float16, "F32": DType.float32, "F64": DType.float64, "I8": DType.int8,
                               "I16": DType.int16, "I32": DType.int32, "I64": DType.int64, "U8": DType.uint8,
                               "BOOL": DType.bool_}[code]
        assert tuple(t.shape) == SHAPES[int(k.split(".")[1])]
        assert device_bytes(t) == want[k], f"{code} {k} via {where} at chunk {chunk}"
        assert t._device == ("cpu" if where == "host" else "cuda")
    if card is not None and where == "staged":
        assert len(card.freed) == 2 and all(e in card.waited for e in card.events)


@pytest.mark.parametrize("chunk", CHUNKS)
@pytest.mark.parametrize("where", PATHS)
def test_bfloat16_is_the_bytes_written(bf16_file, where, chunk):
    path, want = bf16_file
    got, _ = _read(path, where, chunk)
    assert {k: device_bytes(t) for k, t in got.items()} == want
    assert all(t.nbx_dtype == DType.bfloat16 for t in got.values())


def _held_rule(stored):
    """An application's rule: bfloat16 and float32 held as float16, float16 as bfloat16, the rest as stored."""
    return {DType.bfloat16: DType.float16, DType.float32: DType.float16, DType.float16: DType.bfloat16}.get(stored,
                                                                                                           stored)


@pytest.mark.parametrize("chunk", [4096, 8192, 1 << 20])
@pytest.mark.parametrize("where", PATHS)
def test_a_held_dtype_is_the_host_conversion_on_every_path(model, bf16_file, where, chunk):
    f32_path, f32 = model["F32"]
    got, _ = _read(f32_path, where, chunk, hold_as=_held_rule)
    for k, t in got.items():
        assert t.nbx_dtype == DType.float16
        assert device_bytes(t) == np.frombuffer(f32[k], np.float32).astype(np.float16).tobytes()
    f16_path, f16 = model["F16"]
    got, _ = _read(f16_path, where, chunk, hold_as=_held_rule)
    for k, t in got.items():
        assert t.nbx_dtype == DType.bfloat16
        assert device_bytes(t) == f32_to_bf16_bits(np.frombuffer(f16[k], np.float16).astype(np.float32)).tobytes()
    bf_path, bf = bf16_file
    got, card = _read(bf_path, where, chunk, hold_as=_held_rule)
    for k, t in got.items():
        assert t.nbx_dtype == DType.float16
        assert device_bytes(t) == bf16_bits_to_f16(np.frombuffer(bf[k], np.uint16), saturate=True).tobytes()
    if where == "staged":                     # narrowed on the card, in the bytes it landed in
        assert any(entry[0] == "half" for entry in card.log)
    if where == "unified":                    # on the host, straight into the card's bytes: no ring
        assert not any(entry[0] in ("pinned", "half") for entry in card.log)


@pytest.mark.parametrize("chunk", [1, 4096, 8192])
@pytest.mark.parametrize("where", PATHS)
def test_a_widened_tensor_is_cut_so_its_held_bytes_fit_a_slot(model, bf16_file, where, chunk):
    """bfloat16 and float16 held as float32 (twice the width), float32 as float64: the chunk read is the bound over
    the widening, and every held byte lands."""
    from nbxtensor.dtype.convert import bf16_bits_to_f32
    wide = {DType.bfloat16: DType.float32, DType.float16: DType.float32, DType.float32: DType.float64}
    bf_path, bf = bf16_file
    got, _ = _read(bf_path, where, chunk, hold_as=lambda d: wide.get(d, d))
    assert {k: device_bytes(t) for k, t in got.items()} == {k: bf16_bits_to_f32(np.frombuffer(v, np.uint16)).tobytes()
                                                            for k, v in bf.items()}
    for code, np_wide in (("F16", np.float32), ("F32", np.float64)):
        path, want = model[code]
        got, _ = _read(path, where, chunk, hold_as=lambda d: wide.get(d, d))
        assert {k: device_bytes(t) for k, t in got.items()} == {
            k: np.frombuffer(v, NUMPY[code]).astype(np_wide).tobytes() for k, v in want.items()}


def test_a_key_list_reads_only_its_keys_and_skips_what_the_file_lacks(model):
    path, want = model["F32"]
    got, _ = _read(path, "host", 4096)
    reader = RecordingReader()
    got = read_safetensors(path, ["F32.1", "F32.3", "elsewhere"], reader=reader, chunk_bytes=1 << 20, slots=1)
    reader.close()
    assert sorted(got) == ["F32.1", "F32.3"]
    assert {k: device_bytes(t) for k, t in got.items()} == {k: want[k] for k in ("F32.1", "F32.3")}
    assert sum(n for _, n, _ in reader.reads) < sum(len(v) for v in want.values())


def test_an_empty_tensor_is_returned_with_its_shape(tmp_path):
    path = tmp_path / "e.safetensors"
    write_safetensors(path, {"e": ("F32", (0, 4), b""), "x": ("F32", (2,), np.ones(2, np.float32).tobytes())})
    for where in PATHS:
        got, _ = _read(path, where, 4096)
        assert tuple(got["e"].shape) == (0, 4) and got["e"].nbytes() == 0
        assert device_bytes(got["x"]) == np.ones(2, np.float32).tobytes()


@pytest.mark.parametrize("chunk", [4096, 1 << 20])
def test_on_the_card_the_staged_read_is_the_reference_reader_s_bytes(model, bf16_file, needs_device, tmp_path,
                                                                     chunk):
    """The real card (`direct._Card`: page-locked slots, non-blocking uploads, events, the saturating device
    narrowing), read back after a device synchronize, on the backend the machine has (`device.gpu_backend()`). The
    bfloat16 edges (past 65504, +-inf, NaN; `_direct_card.EDGES`) are narrowed by the device kernel itself
    (`safetensors.half_in_place`): without its saturation they land as infinities."""
    from nbxtensor import device
    from nbxtensor.io import Reader
    on_card = f"{device.gpu_backend()}:0"
    reader = Reader(2)
    try:
        for code in ("F32", "F16", "I64", "BOOL"):
            path, want = model[code]
            got = read_safetensors(path, device=on_card, reader=reader, chunk_bytes=chunk, slots=2)
            device.synchronize()
            assert {k: t.numpy().tobytes() for k, t in got.items()} == want
        bf_path, bf = bf16_file
        got = read_safetensors(bf_path, device=on_card, reader=reader, chunk_bytes=chunk, slots=2,
                               hold_as=_held_rule)
        device.synchronize()
        for k, t in got.items():
            assert t.numpy().tobytes() == bf16_bits_to_f16(np.frombuffer(bf[k], np.uint16), saturate=True).tobytes()
        edges = tmp_path / "edges.safetensors"
        write_safetensors(edges, {"w": ("BF16", (edge_bits().size,), edge_bits().tobytes())})
        got = read_safetensors(edges, device=on_card, reader=reader, chunk_bytes=chunk, slots=2, hold_as=_held_rule)
        device.synchronize()
        held = got["w"].numpy().view(np.float16).reshape(-1)
        assert held[:len(EDGES)].tolist() == list(EDGES.values())
        assert np.isnan(held[len(EDGES):]).all()
    finally:
        reader.close()
