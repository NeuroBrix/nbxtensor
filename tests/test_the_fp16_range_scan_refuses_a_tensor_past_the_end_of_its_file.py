"""`io.safetensors.fp16_range_scan` refuses a header whose `data_offsets` lie outside the file's payload.

A truncated shard (or a corrupt header) declares a tensor past the end of the file: a slice of the read-only map past
its end is silently short or empty, so the scan counted the declared elements as scanned, checked none of the missing
values, and answered `fits=True` — a caller then loads the model in float16 on a verdict nobody read. What each test
would do if the code were wrong: the truncated file answers `fits` (red); offsets that run backwards or start before
the payload answer `fits` (red); a file whose last tensor ends exactly at the end of the file is refused (red)."""
import json
import struct

import numpy as np
import pytest

from nbxtensor.io.safetensors import fp16_range_scan


def _file(path, offsets, payload: bytes, dtype="F32", shape=(2,)):
    h = json.dumps({"w": {"dtype": dtype, "shape": list(shape), "data_offsets": list(offsets)}}).encode()
    path.write_bytes(struct.pack("<Q", len(h)) + h + payload)
    return path


def test_a_tensor_past_the_end_of_a_truncated_file_is_refused_by_name(tmp_path):
    p = _file(tmp_path / "cut.safetensors", (0, 8), np.float32([1.0]).tobytes())      # 8 bytes declared, 4 stored
    with pytest.raises(ValueError, match="data_offsets.*'w'.*outside"):
        fp16_range_scan([p])


def test_a_tensor_wholly_past_the_end_is_refused(tmp_path):
    p = _file(tmp_path / "gone.safetensors", (64, 72), np.float32([1.0, 2.0]).tobytes())
    with pytest.raises(ValueError, match="data_offsets"):
        fp16_range_scan([p])


def test_offsets_that_run_backwards_or_start_before_the_payload_are_refused(tmp_path):
    body = np.float32([1.0, 2.0]).tobytes()
    with pytest.raises(ValueError, match="data_offsets"):
        fp16_range_scan([_file(tmp_path / "back.safetensors", (8, 0), body)])
    with pytest.raises(ValueError, match="data_offsets"):
        fp16_range_scan([_file(tmp_path / "neg.safetensors", (-4, 4), body)])


def test_a_tensor_ending_exactly_at_the_end_of_the_file_is_scanned(tmp_path):
    p = _file(tmp_path / "ok.safetensors", (0, 8), np.float32([1.0, -7e4]).tobytes())
    r = fp16_range_scan([p])
    assert not r.fits and r.key == "w" and r.scanned == 2
