"""The direct reader (`nbxtensor.io.direct`) refuses by name (`errors.ReadRefused`), before any tensor is placed: a
range outside the payload (past the file's end, reversed, before the payload's first byte), a range that is not its
shape's size, two tensors that overlap (one nested in a larger one included, and across the groups a load reads
apart), a dtype code the format table lacks when a load asks for it (a file holding one is still read for its other
tensors), a truncated file (shorter than the header's length, a header longer than the file, a tensor past the end),
a header that is not JSON, and a read size or a ring depth that is not an integer >= 1. `load_into_arenas` refuses
the same through the same layout.

What this test would do if the code were wrong: any of these read as if it were well formed (bytes of another tensor
or of nothing handed out as a weight) - RED."""
import struct

import numpy as np
import pytest

from _direct_card import RecordingReader, write_safetensors
from nbxtensor.errors import ReadRefused
from nbxtensor.io import direct, read_safetensors
from nbxtensor.io import safetensors as sf

F32_4 = np.arange(4, dtype=np.float32).tobytes()


def _raw_file(path, header: bytes, blob: bytes = b""):
    path.write_bytes(struct.pack("<Q", len(header)) + header + blob)
    return path


def _header(entries):
    import json
    return json.dumps(entries).encode()


def _read(path, **kw):
    reader = RecordingReader()
    try:
        return read_safetensors(path, reader=reader, **{"chunk_bytes": 4096, "slots": 2, **kw})
    finally:
        reader.close()


@pytest.mark.parametrize("offsets, why", [([0, 32], "past the end"), ([12, 4], "reversed"),
                                          ([-4, 12], "before the payload")])
def test_a_range_outside_the_payload(tmp_path, offsets, why):
    path = _raw_file(tmp_path / "f.safetensors",
                     _header({"w": {"dtype": "F32", "shape": [4], "data_offsets": offsets}}), F32_4)
    with pytest.raises(ReadRefused, match=r"'w' \(F32 \[4\]\) at bytes .* outside the payload"):
        _read(path)


def test_a_range_that_is_not_its_shape_s_size(tmp_path):
    path = _raw_file(tmp_path / "f.safetensors",
                     _header({"w": {"dtype": "F32", "shape": [3], "data_offsets": [0, 16]}}), F32_4)
    with pytest.raises(ReadRefused, match=r"gives 'w' \(F32 \[3\]\) 16 bytes, not its shape's 12"):
        _read(path)


@pytest.mark.parametrize("second", [[8, 24], [4, 8]], ids=["overlapping", "nested"])
def test_two_tensors_that_overlap(tmp_path, second):
    path = _raw_file(tmp_path / "f.safetensors",
                     _header({"a": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]},
                              "b": {"dtype": "U8", "shape": [second[1] - second[0]], "data_offsets": second}}),
                     F32_4 + bytes(16))
    with pytest.raises(ReadRefused, match="'b' overlaps 'a'"):
        _read(path, keys=["b"])           # one key asked: the overlap is checked over the whole file


def test_an_overlap_across_the_groups_a_load_reads_apart(tmp_path):
    """`a` kept as stored and `b` converted are read in runs apart: the file-wide check still sees them overlap."""
    from nbxtensor.dtype.nbx_dtype import DType
    path = _raw_file(tmp_path / "f.safetensors",
                     _header({"a": {"dtype": "F16", "shape": [4], "data_offsets": [0, 8]},
                              "b": {"dtype": "F32", "shape": [2], "data_offsets": [4, 12]}}), bytes(16))
    with pytest.raises(ReadRefused, match="'b' overlaps 'a'"):
        _read(path, hold_as=lambda d: DType.float16)


def test_a_dtype_code_the_table_lacks_when_asked_for(tmp_path):
    path = _raw_file(tmp_path / "f.safetensors",
                     _header({"q": {"dtype": "F8_E4M3", "shape": [4], "data_offsets": [0, 4]},
                              "w": {"dtype": "F32", "shape": [4], "data_offsets": [4, 20]}}), bytes(4) + F32_4)
    with pytest.raises(ReadRefused, match="stores 'q' as 'F8_E4M3'"):
        _read(path)
    got = _read(path, keys=["w"])          # the file's other tensors still read
    assert list(got) == ["w"]


def test_a_truncated_file(tmp_path):
    short = tmp_path / "short.safetensors"
    short.write_bytes(b"\x10\x00")
    with pytest.raises(ReadRefused, match="shorter than a safetensors header's 8-byte length"):
        _read(short)
    long_header = tmp_path / "long.safetensors"
    long_header.write_bytes(struct.pack("<Q", 4096) + b"{}")
    with pytest.raises(ReadRefused, match="declares a 4096-byte header in a 10-byte file"):
        _read(long_header)
    cut = tmp_path / "cut.safetensors"
    write_safetensors(cut, {"w": ("F32", (4,), F32_4)})
    cut.write_bytes(cut.read_bytes()[:-1])
    with pytest.raises(ReadRefused, match="past the end"):
        _read(cut)


def test_a_header_that_is_not_json(tmp_path):
    path = _raw_file(tmp_path / "f.safetensors", b"{not json")
    with pytest.raises(ReadRefused, match="header is not JSON"):
        _read(path)


@pytest.mark.parametrize("bad", [0, -1, True, 1.5, None])
def test_a_read_size_or_ring_depth_that_is_not_a_positive_integer(tmp_path, bad):
    path = tmp_path / "f.safetensors"
    write_safetensors(path, {"w": ("F32", (4,), F32_4)})
    with pytest.raises(ReadRefused, match="a direct read size of"):
        _read(path, chunk_bytes=bad)
    with pytest.raises(ReadRefused, match="a staging ring of"):
        _read(path, slots=bad)
    with pytest.raises(ReadRefused, match="a direct read size of"):
        direct.read_bound(16, bad)


def test_load_into_arenas_refuses_through_the_same_layout(tmp_path):
    bad = {"z": {"dtype": "Q7", "shape": [1], "data_offsets": [0, 1]}}
    path = _raw_file(tmp_path / "bad.safetensors", _header(bad), b"\0")
    reader = RecordingReader()
    common = dict(reader=reader, arenas=None, held_dtype=lambda s: s, devices={}, default_device=0)
    with pytest.raises(ReadRefused, match="stores 'z' as 'Q7'"):
        sf.load_into_arenas(str(path), bad, 8 + len(_header(bad)), chunk_bytes=4096, slots=2, **common)
    good = tmp_path / "good.safetensors"
    start = write_safetensors(good, {"w": ("F32", (4,), F32_4)})
    header = {"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}
    with pytest.raises(ReadRefused, match="a staging ring of 0"):
        sf.load_into_arenas(str(good), header, start, chunk_bytes=4096, slots=0, **common)
    with pytest.raises(ReadRefused, match="a direct read size of 0"):
        sf.load_into_arenas(str(good), header, start, chunk_bytes=0, slots=1, **common)
    reader.close()


def test_a_read_into_a_buffer_of_another_size_is_refused(tmp_path):
    path = tmp_path / "f.safetensors"
    write_safetensors(path, {"w": ("F32", (4,), F32_4)})
    import os
    fd = os.open(path, os.O_RDONLY)
    try:
        with pytest.raises(ValueError, match="lands in a writable contiguous uint8 array of 16 bytes"):
            sf.read_bytes(fd, 0, 16, (1, None), out=np.empty(8, np.uint8))
    finally:
        os.close(fd)
