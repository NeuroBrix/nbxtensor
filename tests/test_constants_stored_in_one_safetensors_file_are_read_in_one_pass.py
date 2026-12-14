"""`read_stored_constants`: a container's constants kept in one safetensors file, read in one positioned read."""
import json
import struct

import numpy as np
import pytest

from nbxtensor.dtype.convert import f32_to_bf16_bits
from nbxtensor.io import StoredConstant, constant_array, read_stored_constants


def _write(path, tensors, extra_header=None, cut=0):
    """A safetensors file of `tensors` ({key: (code, array)}), its last `cut` bytes dropped."""
    header, body, at = {"__metadata__": {"format": "pt"}}, b"", 0
    for key, (code, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[key] = {"dtype": code, "shape": list(arr.shape), "data_offsets": [at, at + len(raw)]}
        body, at = body + raw, at + len(raw)
    header.update(extra_header or {})
    h = json.dumps(header).encode()
    blob = struct.pack("<Q", len(h)) + h + body
    path.write_bytes(blob[:len(blob) - cut] if cut else blob)
    return path


@pytest.fixture
def stored(tmp_path):
    rot = np.arange(12, dtype=np.float32).reshape(3, 4) / 7
    win = np.hanning(20).astype(np.float64)
    idx = np.array([3, 1, 2], dtype=np.int64)
    half = f32_to_bf16_bits(np.array([1.0, -2.5, 0.15625], dtype=np.float32))
    path = _write(tmp_path / "constants.safetensors",
                  {"c_rot": ("F32", rot), "c_win": ("F64", win), "c_idx": ("I64", idx), "c_half": ("BF16", half)})
    return path, {"c_rot": rot, "c_win": win, "c_idx": idx}


def test_every_constant_comes_back_with_its_bytes_dtype_and_shape(stored):
    path, want = stored
    got = read_stored_constants(path)
    assert sorted(got) == ["c_half", "c_idx", "c_rot", "c_win"]
    assert all(isinstance(v, StoredConstant) for v in got.values())
    assert (got["c_rot"].dtype, got["c_rot"].shape) == ("float32", (3, 4))
    assert (got["c_win"].dtype, got["c_idx"].dtype, got["c_half"].dtype) == ("float64", "int64", "bfloat16")
    for k, arr in want.items():
        assert bytes(got[k].raw) == arr.tobytes()


def test_a_subset_is_read_alone_and_a_key_asked_twice_once(stored):
    path, want = stored
    got = read_stored_constants(path, ["c_win", "c_win"])
    assert list(got) == ["c_win"]
    assert bytes(got["c_win"].raw) == want["c_win"].tobytes()


def test_the_values_share_one_buffer(stored):
    path, _ = stored
    got = read_stored_constants(path)
    assert len({v.raw.obj is got["c_rot"].raw.obj for v in got.values()}) == 1


def test_a_stored_constant_becomes_the_array_the_engine_binds(stored):
    path, want = stored
    got = read_stored_constants(path)
    c = got["c_rot"]
    arr, bits = constant_array(c.raw, c.dtype, c.shape, "float32", True)
    assert bits is None and np.array_equal(arr, want["c_rot"])
    h = got["c_half"]
    arr, bits = constant_array(h.raw, h.dtype, h.shape, "float32", True)
    assert bits is None and np.array_equal(arr, np.array([1.0, -2.5, 0.15625], dtype=np.float32))
    c = got["c_win"]
    arr, _ = constant_array(c.raw, c.dtype, c.shape, "float16", False)
    assert arr.dtype == np.float32 and np.allclose(arr, want["c_win"].astype(np.float32))


def test_a_key_the_file_lacks_is_refused_by_name(stored):
    path, _ = stored
    with pytest.raises(KeyError, match="c_gone"):
        read_stored_constants(path, ["c_rot", "c_gone"])
    with pytest.raises(KeyError, match="__metadata__"):
        read_stored_constants(path, ["__metadata__"])


def test_an_unknown_dtype_code_is_refused_by_name(tmp_path):
    path = _write(tmp_path / "c.safetensors", {"c_a": ("F32", np.ones(2, np.float32))},
                  extra_header={"c_b": {"dtype": "F8_E4M3", "shape": [2], "data_offsets": [0, 2]}})
    with pytest.raises(ValueError, match="F8_E4M3"):
        read_stored_constants(path)


def test_a_truncated_file_is_refused(tmp_path):
    path = _write(tmp_path / "c.safetensors", {"c_a": ("F32", np.ones(64, np.float32))}, cut=16)
    with pytest.raises(RuntimeError, match="short"):
        read_stored_constants(path)


def test_an_empty_request_reads_nothing(stored):
    path, _ = stored
    assert read_stored_constants(path, []) == {}


def test_only_the_range_covering_the_keys_asked_is_read(stored, monkeypatch):
    """The read starts at the first byte of the lowest key asked and stops at the end of the highest: a key at the
    end of the file reads that key's bytes alone. Injection: reading from the start of the data -> RED."""
    import nbxtensor.io.safetensors as sf
    path, want = stored
    calls = []
    real = sf._read_at

    def recorded(fd, view, offset):
        calls.append((offset, len(view)))
        return real(fd, view, offset)
    monkeypatch.setattr(sf, "_read_at", recorded)
    header_len = int.from_bytes(path.read_bytes()[:8], "little")
    got = read_stored_constants(path, ["c_idx"])
    assert bytes(got["c_idx"].raw) == want["c_idx"].tobytes()
    starts_at = 8 + header_len + 12 * 4 + 20 * 8          # after c_rot (3x4 f32) and c_win (20 f64)
    assert calls == [(starts_at, want["c_idx"].nbytes)]


@pytest.mark.parametrize("span", [(-4, 0), (8, 4), (0, 8)])
def test_a_span_that_is_not_the_keys_own_bytes_is_refused(tmp_path, span):
    """A header entry whose byte span starts before the data, runs backwards, or is not its dtype and shape's size
    (F32 [1] = 4 bytes) is refused by name before any read: never header bytes or a neighbour read as a constant."""
    import json, struct
    head = json.dumps({"c": {"dtype": "F32", "shape": [1], "data_offsets": list(span)}}).encode()
    path = tmp_path / "constants.safetensors"
    path.write_bytes(struct.pack("<Q", len(head)) + head + bytes(16))
    with pytest.raises(ValueError, match="places 'c' at bytes"):
        read_stored_constants(path)
