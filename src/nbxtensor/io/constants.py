"""A graph constant's stored bytes as the host array a tensor is built from - no tensor library opens them.

A built graph embeds its small constants (a rotary table, a window, a frequency grid) as the archive `torch.save`
writes: a ZIP whose `archive/data/<n>` members are the raw storages. `archived_storage` reads the first storage out of
it; `constant_array` turns stored bytes into the array the device receives, in the dtype the engine binds the
constant in (`dtype.operands.constant_load_dtype`). A container may instead keep its constants in one safetensors file
beside its graph: `read_stored_constants` reads the ones asked for in ONE positioned read and hands each back as its raw
bytes, stored dtype and shape, ready for `constant_array`.
"""
from __future__ import annotations

import io
import math
import os
import zipfile
from typing import Dict, Iterable, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from nbxtensor.dtype import itemsize as _isz
from nbxtensor.dtype.convert import bf16_bits_to_f16, bf16_bits_to_f32
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.dtype.operands import constant_load_dtype

__all__ = ["StoredConstant", "archived_storage", "constant_array", "read_stored_constants"]


def archived_storage(blob: bytes) -> Optional[bytes]:
    """The bytes of the first storage of a `torch.save` archive (its first `archive/data/` member); None when the
    archive holds no storage."""
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        names = [n for n in zf.namelist() if n.startswith("archive/data/")]
        return zf.read(names[0]) if names else None


def constant_array(raw: bytes, stored: str, shape: Sequence[int], compute: str,
                   stores_fp64: bool) -> Tuple[np.ndarray, Optional[DType]]:
    """`raw` (elements of the `stored` dtype, row-major `shape`) as the contiguous host array of the dtype
    `constant_load_dtype(stored, compute, stores_fp64)` names, and the dtype its BITS are when numpy cannot name it
    (bfloat16 kept as bfloat16 travels as uint16: pass it to `Tensor.from_numpy(dtype=)`), else None.

    bfloat16 is widened exactly (it is the top half of a float32) or narrowed to float16; it is never handed over as
    the uint16 it travels in under another dtype's name: a float32 engine then read each PAIR of bf16 values as one
    float (TinyLlama's rotary table, 2026-09-07: its first row of ones arrived as 1.0019378 = 0x3f803f80). A dtype
    numpy cannot name (float8) is refused by numpy itself, never read as float32 bytes."""
    shape = tuple(int(d) for d in shape)
    held = constant_load_dtype(stored, compute, stores_fp64)
    if stored == "bfloat16":
        bits = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        if held == "bfloat16":
            return np.ascontiguousarray(bits), DType.bfloat16
        return (bf16_bits_to_f16(bits) if held == "float16" else bf16_bits_to_f32(bits)), None
    np_dt = np.dtype(stored)
    if np_dt.itemsize != _isz.itemsize(stored):
        raise RuntimeError(f"constant_array: numpy's {stored} is {np_dt.itemsize} bytes, the dtype table says "
                           f"{_isz.itemsize(stored)}")
    arr = np.frombuffer(raw, dtype=np_dt).reshape(shape)
    return np.ascontiguousarray(arr if held == stored else arr.astype(np.dtype(held))), None


class StoredConstant(NamedTuple):
    """One constant as a safetensors file stores it: its `raw` bytes (row-major), the `dtype` they are (the dtype
    table's name: `float32`, `bfloat16`, ...) and its `shape`."""
    raw: memoryview
    dtype: str
    shape: Tuple[int, ...]


def read_stored_constants(path, keys: Optional[Iterable[str]] = None) -> Dict[str, StoredConstant]:
    """{key: StoredConstant} for `keys` of the safetensors file at `path` (every tensor of it when None), read in ONE
    positioned read (`os.preadv` / `pread` / `ReadFile`, never the file position, no mapping kept) of the byte range
    that covers them: one system read for a file of small tensors in place of one decode per constant. Every value
    is a view into that one buffer, so a key asked twice is read once. A key the file lacks, a dtype code the format
    table does not know, a byte span that is not its dtype and shape's from inside the data, or a file
    shorter than its header says, is refused by name."""
    from nbxtensor.io.safetensors import SF_DTYPE_INFO, _read_at, _shard_header

    header, data_start = _shard_header(path, {})
    wanted = sorted({k for k in header if k != "__metadata__"} if keys is None else set(keys))
    missing = [k for k in wanted if k == "__metadata__" or k not in header]
    if missing:
        raise KeyError(f"read_stored_constants: {path} holds no constant {missing[0]!r} ({len(missing)} missing)")
    if not wanted:
        return {}
    for k in wanted:
        if header[k].get("dtype") not in SF_DTYPE_INFO:
            raise ValueError(f"read_stored_constants: {path} stores {k!r} as {header[k].get('dtype')!r}, a dtype "
                             f"code the safetensors table does not know")
        a, b = header[k]["data_offsets"]
        n = math.prod(int(d) for d in header[k]["shape"]) * SF_DTYPE_INFO[header[k]["dtype"]][2]
        if not 0 <= a <= b or b - a != n:
            raise ValueError(f"read_stored_constants: {path} places {k!r} at bytes [{a}, {b}) of its data, not the "
                             f"{n} bytes its dtype and shape take from an offset at or after the data's start")
    lo = min(header[k]["data_offsets"][0] for k in wanted)
    hi = max(header[k]["data_offsets"][1] for k in wanted)
    buf = bytearray(hi - lo)
    view = memoryview(buf)
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        done = 0
        while done < len(buf):
            got = _read_at(fd, view[done:], data_start + lo + done)
            if got <= 0:
                raise RuntimeError(f"read_stored_constants: {path} ended {len(buf) - done} bytes short of its header "
                                   f"(file truncated?)")
            done += got
    finally:
        os.close(fd)
    out = {}
    for k in wanted:
        a, b = header[k]["data_offsets"]
        out[k] = StoredConstant(view[a - lo:b - lo], SF_DTYPE_INFO[header[k]["dtype"]][1].name.rstrip("_"),
                                tuple(int(d) for d in header[k]["shape"]))
    return out
