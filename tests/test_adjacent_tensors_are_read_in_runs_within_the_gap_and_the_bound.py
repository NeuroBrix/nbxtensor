"""The direct reader groups the tensors a load asks for into runs (`nbxtensor.io.direct.coalesce`): in file order, a
tensor joins the run before it when it starts at most `gap` bytes (`MERGE_GAP`, 64 KiB) after that run's end and the
run stays within the bound; a tensor larger than the bound is a run of its own; an empty tensor reads nothing. The
bound (`read_bound`) is the caller's read size, never above the largest tensor read, rounded up to 4096. A load reads
each run in one read of the weight reader; on the host a tensor held as stored and one converted are read in runs
apart, so no view keeps a converted tensor's raw bytes; a kept tensor that starts off its element in its run's buffer
is viewed over an aligned copy. On a card that draws on host memory a tensor alone in its run and held as stored is read
straight into its own bytes.

What this test would do if the code were wrong: a gap of 64 KiB + 1 joined, one of 64 KiB split, a run past the bound
or one exactly at it split, a tensor read twice, the bound left above the largest tensor or not a multiple of 4096, a
view off its element's alignment, a lone tensor read through a buffer of the reader's - RED."""
import ctypes

import numpy as np
import pytest

from _direct_card import HostCard, RecordingReader, write_safetensors
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.io import read_safetensors
from nbxtensor.io.direct import MERGE_GAP, READ_ALIGN, ShardLayout, coalesce, read_bound


def _layout(tmp_path, sizes, gaps):
    path = tmp_path / "c.safetensors"
    write_safetensors(path, {k: ("U8", (n,), bytes(n)) for k, n in sizes.items()}, gaps=gaps)
    return ShardLayout(path)


def test_the_gap_joins_at_64_kib_and_splits_one_byte_past(tmp_path):
    assert MERGE_GAP == 65536 and READ_ALIGN == 4096
    lay = _layout(tmp_path, {"a": 100, "b": 100, "c": 100}, {"b": 65536, "c": 65537})
    runs = coalesce(lay, ["c", "a", "b"], max_run=1 << 30)
    assert [r.keys for r in runs] == [["a", "b"], ["c"]]
    a, b = lay.entries["a"], lay.entries["b"]
    assert (runs[0].begin, runs[0].end) == (a.begin, b.end) and b.begin - a.end == 65536


def test_a_run_stays_within_the_bound_and_a_larger_tensor_is_its_own(tmp_path):
    lay = _layout(tmp_path, {"a": 3000, "b": 1000, "c": 200, "d": 9000, "e": 10}, {})
    runs = coalesce(lay, list("abcde"), max_run=4096)
    assert [r.keys for r in runs] == [["a", "b"], ["c"], ["d"], ["e"]]
    assert runs[0].end - runs[0].begin == 4000            # c would take it to 4200
    assert all(r.end - r.begin <= 4096 for r in runs if len(r.keys) > 1)


def test_an_empty_tensor_reads_nothing(tmp_path):
    lay = _layout(tmp_path, {"a": 10, "z": 0, "b": 10}, {})
    assert [r.keys for r in coalesce(lay, ["a", "z", "b"], 4096)] == [["a", "b"]]


@pytest.mark.parametrize("largest, chunk, bound", [(100, 1 << 20, 4096), (10_000, 1, 4096), (10_000, 4097, 8192),
                                                  (1 << 24, 1 << 20, 1 << 20), (5000, 1 << 20, 8192), (0, 7, 4096)])
def test_the_bound(largest, chunk, bound):
    assert read_bound(largest, chunk) == bound


def test_small_adjacent_tensors_are_one_read_and_a_large_one_is_cut(tmp_path):
    path = tmp_path / "r.safetensors"
    small = {f"s{i}": ("F32", (10,), np.full(10, i, np.float32).tobytes()) for i in range(20)}
    write_safetensors(path, {**small, "big": ("F32", (5000,), np.zeros(5000, np.float32).tobytes())})
    reader = RecordingReader()
    got = read_safetensors(path, reader=reader, chunk_bytes=8192, slots=1)
    reader.close()
    assert len(got) == 21
    assert [n for _, n, _ in reader.reads] == [800, 20000]          # the 20 small ones in one read, the large alone
    assert sum(n for _, n, _ in reader.reads) == 20800                # nothing read twice


def test_kept_and_converted_tensors_are_read_in_runs_apart_on_the_host(tmp_path):
    path = tmp_path / "k.safetensors"
    write_safetensors(path, {"f16": ("F16", (8,), np.ones(8, np.float16).tobytes()),
                             "f32": ("F32", (8,), np.ones(8, np.float32).tobytes()),
                             "f16b": ("F16", (8,), np.ones(8, np.float16).tobytes())})
    reader = RecordingReader()
    got = read_safetensors(path, reader=reader, chunk_bytes=1 << 20, slots=1,
                           hold_as=lambda d: DType.float16)
    reader.close()
    lay = ShardLayout(path)
    # the two kept float16 tensors in one run spanning the float32 one (a gap under 64 KiB); the float32 one alone
    assert sorted((o, n) for o, n, _ in reader.reads) == sorted([(lay.entries["f16"].begin, 64),
                                                                (lay.entries["f32"].begin, 32)])
    run = got["f16"]._base.base                     # each kept tensor's base is its slice of its run's one buffer
    assert got["f16b"]._base.base is run and got["f32"]._base is not run and got["f32"]._base.base is not run


def test_a_run_exactly_the_bound_is_one_run(tmp_path):
    lay = _layout(tmp_path, {"a": 3000, "b": 1096, "c": 1}, {})
    runs = coalesce(lay, list("abc"), max_run=4096)
    assert [r.keys for r in runs] == [["a", "b"], ["c"]]
    assert runs[0].end - runs[0].begin == 4096


def test_a_kept_tensor_off_its_element_in_its_run_s_buffer_is_copied_to_an_aligned_start(tmp_path):
    """A 1-byte tensor then a float32 one right after it: in the run's buffer the float32 tensor starts one byte in,
    off its 4-byte element; its view is made over an aligned copy, with the same bytes."""
    path = tmp_path / "m.safetensors"
    w = np.arange(8, dtype=np.float32)
    write_safetensors(path, {"b": ("U8", (1,), b"\x07"), "w": ("F32", (8,), w.tobytes())})
    reader = RecordingReader()
    got = read_safetensors(path, reader=reader, chunk_bytes=1 << 20, slots=1)
    reader.close()
    assert len(reader.reads) == 1                                     # one run holds both
    assert got["w"].data_ptr() % 4 == 0
    assert np.ctypeslib.as_array((ctypes.c_float * 8).from_address(got["w"].data_ptr())).tolist() == w.tolist()
    assert ctypes.string_at(got["b"].data_ptr(), 1) == b"\x07"


def test_a_lone_tensor_held_as_stored_is_read_straight_into_its_bytes_on_a_unified_card(tmp_path):
    """No host buffer between the read and the card's bytes: the read lands at the tensor's own address. A tensor
    converted, or one sharing its run, goes through a buffer of the reader's."""
    path = tmp_path / "u.safetensors"
    big = np.arange(5000, dtype=np.float32)
    small = np.ones(4, np.float16)
    write_safetensors(path, {"big": ("F32", (5000,), big.tobytes()), "s": ("F16", (4,), small.tobytes())},
                      gaps={"s": 1 << 17})
    card = HostCard(unified=True)
    reader = RecordingReader(card)
    got = read_safetensors(path, device="cuda:0", reader=reader, chunk_bytes=1 << 20, slots=1, _card=card,
                           hold_as=lambda d: DType.float32)
    reader.close()
    lay = ShardLayout(path)
    landed = dict(zip((o for o, _, _ in reader.reads), reader.outs))
    assert landed[lay.entries["big"].begin] == got["big"].data_ptr()
    assert landed[lay.entries["s"].begin] is None                    # float16 held as float32: converted from a buffer
    assert np.frombuffer(ctypes.string_at(got["big"].data_ptr(), big.nbytes), np.float32).tolist() == big.tolist()
