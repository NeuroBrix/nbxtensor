"""safetensors -> Tensor primitives (moved from the engine's Triton weight loader, M2): the dtype table of the
format, the parallel read of a tensor's bytes, the host-side conversions to the dtype it is held at, its placement in a
device arena or in page-locked host memory. The loading POLICY - which weight goes to which device or stays on the host,
the dtype a stored weight takes under a compute dtype, whether an fp16 target is widened - is the application's: it
passes each decision in. So are the I/O workers: every function that splits its work takes `io = (workers, executor)`,
the application's pool (its size is a fact of the machine the application owns).

Torch-free.
"""
from __future__ import annotations
from nbxtensor.errors import ShardsRefused

import ctypes
import functools
import json
import math
import mmap
import os
import struct
from concurrent.futures import wait
from typing import Any, Dict, Mapping, NamedTuple, Optional, Sequence, Set, Union

import numpy as np

from nbxtensor.tensor import Tensor
from nbxtensor.dtype.nbx_dtype import DType, parse_dtype
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.dtype.itemsize import FP16_MAX, itemsize
from nbxtensor.dtype.convert import (bf16_abs_max, bf16_bits_to_f16, bf16_bits_to_f32, f32_to_bf16_bits,
                                     _f32_to_bf16_workspace)
from nbxtensor.shape import contiguous_strides, numel
from nbxtensor.memory.memory_pool import ComponentArena, HostPinnedArena, WeightArenas

_STEP = 1 << 18
PAGE = mmap.PAGESIZE      # os.sysconf does not exist on Windows (its import stopped every plan there)


def bf16_abs_maxima(path, header: dict, data_start: int):
    """(key, element count, largest magnitude) of every bfloat16 tensor of the safetensors file at `path`, read as its
    stored 16-bit patterns by positioned reads, a fixed step at a time (`_tensor_steps`) - no tensor is built, no
    tensor library opens the file, the file is never mapped. `header` and `data_start`: the file's header and the
    offset its data starts at. A caller compares the magnitude to a narrower dtype's `finite_max` to know whether the
    weights fit it."""
    fd = os.open(str(path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        for key, entry in header.items():
            if key == "__metadata__" or entry.get("dtype") != "BF16":
                continue
            begin, end = entry["data_offsets"]
            top = 0.0
            for step in _tensor_steps(fd, data_start + begin, data_start + end, np.uint16):
                top = max(top, bf16_abs_max(step))
            yield key, numel(entry["shape"]), top
    finally:
        os.close(fd)


def _tensor_steps(fd: int, begin: int, end: int, np_dtype):
    """The elements of the file's bytes [begin, end) as `np_dtype` arrays of at most `_STEP` elements, each read by
    positioned reads into one buffer reused from step to step (a consumer is done with a step before the next)."""
    unit = np.dtype(np_dtype).itemsize
    buf = np.empty(min(_STEP, (end - begin) // unit) * unit, np.uint8)
    for at in range(begin, end, _STEP * unit):
        n = min(_STEP * unit, end - at)
        _read_exact(fd, at, buf[:n])
        yield buf[:n].view(np_dtype)


def _read_exact(fd: int, offset: int, out: np.ndarray) -> np.ndarray:
    """`out.nbytes` bytes of the file at `offset` into `out` (C-contiguous), one positioned read after another until
    full; a file that ends first is refused by name."""
    view = memoryview(out).cast("B")
    got = 0
    while got < len(view):
        n = _read_at(fd, view[got:], offset + got)
        if n <= 0:
            raise RuntimeError(f"weight read: {len(view)} bytes at offset {offset} of fd {fd} ended {len(view) - got} "
                               f"bytes short (file truncated?)")
        got += n
    return out


class Fp16RangeScan(NamedTuple):
    """What `fp16_range_scan` found. `fits`: every scanned floating value is within +-FP16_MAX. `scanned`: the number of
    floating values read (0 = the files hold none: the caller says what that means, the library does not). When not
    `fits`: `path`, `key`, `abs_max` name the first tensor holding a value outside the range and its largest magnitude."""
    fits: bool
    scanned: int
    path: Optional[str] = None
    key: Optional[str] = None
    abs_max: Optional[float] = None


_SCAN_NUMPY = {"F16": np.float16, "F32": np.float32, "F64": np.float64}


def _abs_max_numpy(arr: np.ndarray) -> float:
    top = 0.0
    for i in range(0, arr.size, _STEP):
        v = np.abs(arr[i:i + _STEP].astype(np.float32 if arr.dtype != np.float64 else np.float64))
        v = v[~np.isnan(v)]
        if v.size:
            top = max(top, float(v.max()))
    return top


def fp16_range_scan(paths) -> Fp16RangeScan:
    """Do all floating weights (BF16, F16, F32, F64) of the safetensors files `paths` fit float16's range (+-FP16_MAX)?
    The decision a caller takes from it - load directly in the narrow type when they fit, fp32 when not - is the
    caller's. Files are read by this library by positioned reads, one tensor at a time in fixed steps (_STEP elements,
    `_tensor_steps`), never mapped: the peak extra memory is a few steps of float32 (about 3 MB) whatever the model's
    size, never the model widened to fp32. Non-finite values: NaN is ignored, an infinity is outside the range. Stops at
    the first tensor outside the range, in the order of `paths` then of the file's header. Integer and other dtypes are
    not floating and are skipped; a bad header raises - among it, `data_offsets` outside the file's payload (a
    truncated shard): values never read would be counted as in range."""
    scanned = 0
    for path in paths:
        path = str(path)
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            (hsize,) = struct.unpack("<Q", _read_exact(fd, 0, np.empty(8, np.uint8)).tobytes())
            header = json.loads(_read_exact(fd, 8, np.empty(hsize, np.uint8)).tobytes())
            payload = os.fstat(fd).st_size - 8 - hsize
            for key, entry in header.items():
                if key == "__metadata__":
                    continue
                dt = entry.get("dtype")
                begin, end = entry["data_offsets"]
                if not 0 <= begin <= end <= payload:
                    raise ValueError(f"{path}: the data_offsets {[begin, end]} of {key!r} lie outside the file's "
                                     f"{payload}-byte payload (a truncated or corrupt shard): no range is read from it")
                if dt == "BF16":
                    steps, top_of = _tensor_steps(fd, 8 + hsize + begin, 8 + hsize + end, np.uint16), bf16_abs_max
                elif dt in _SCAN_NUMPY:
                    steps = _tensor_steps(fd, 8 + hsize + begin, 8 + hsize + end, _SCAN_NUMPY[dt])
                    top_of = _abs_max_numpy
                else:
                    continue
                top = max((top_of(step) for step in steps), default=0.0)
                scanned += numel(entry["shape"])
                if top > FP16_MAX:
                    return Fp16RangeScan(False, scanned, path, key, top)
        finally:
            os.close(fd)
    return Fp16RangeScan(True, scanned)


def spans(n: int, unit: int, align: int, workers: int):
    """[start, end) element spans of an n-element run, one per worker, each a multiple of `align`
    elements; a run under one page per worker stays whole (a split costs more than it shares)."""
    if workers < 2 or n * unit < workers * PAGE:
        return [(0, n)]
    step = -(-n // workers)
    step = -(-step // align) * align
    return [(a, min(a + step, n)) for a in range(0, n, step)]


# macOS/BSD preadv(2) and pread(2) reject counts > INT_MAX (0x7FFFFFFF) with EINVAL
# ([Errno 22] Invalid argument), whereas Linux silently caps at MAX_RW_COUNT (0x7FFFF000).
# Cap every single positioned read to a 64 KiB-aligned size strictly below INT_MAX so
# tensors >= 2 GiB (e.g. UMT5-XXL fp32 shared.weight = 4.20 GB) loop cleanly on all OSes.
_MAX_PREAD_BYTES = 0x7FFF0000


def _read_at(fd: int, view: memoryview, offset: int) -> int:
    """Read into `view` from the file's byte `offset`, at that offset and never through a shared file position (the
    workers read one file at once): `os.preadv` where the system has it (Linux, macOS); on Windows, which has neither
    preadv nor pread, `ReadFile` with an OVERLAPPED offset on the descriptor's handle - a positioned read. Returns the
    bytes read (0 at the end of the file)."""
    if hasattr(os, "preadv"):
        chunk = view[:_MAX_PREAD_BYTES] if len(view) > _MAX_PREAD_BYTES else view
        return os.preadv(fd, [chunk], offset)
    if hasattr(os, "pread"):
        n = min(len(view), _MAX_PREAD_BYTES)
        data = os.pread(fd, n, offset)
        view[:len(data)] = data
        return len(data)
    import msvcrt
    from ctypes import wintypes

    class _Overlapped(ctypes.Structure):
        _fields_ = [("Internal", ctypes.c_void_p), ("InternalHigh", ctypes.c_void_p), ("Offset", wintypes.DWORD),
                    ("OffsetHigh", wintypes.DWORD), ("hEvent", wintypes.HANDLE)]

    n = min(len(view), 0x7FFFFFFF)                   # one ReadFile reads at most a DWORD's worth
    ov = _Overlapped(0, 0, offset & 0xFFFFFFFF, offset >> 32, None)
    got = wintypes.DWORD(0)
    buf = (ctypes.c_char * n).from_buffer(view)
    ok = ctypes.windll.kernel32.ReadFile(wintypes.HANDLE(msvcrt.get_osfhandle(fd)), buf, n, ctypes.byref(got),
                                         ctypes.byref(ov))
    if not ok:
        err = ctypes.windll.kernel32.GetLastError()
        if err == 38:                                # ERROR_HANDLE_EOF: a read at or past the end
            return 0
        raise OSError(err, f"ReadFile at offset {offset} of fd {fd}")
    return int(got.value)


#: The fewest bytes one thread reads: under it the threads wait for each other more than they read. 3 MB reads in
#: 1 / 4 / 8 / 16 / 40 parts, network store: 1.06 / 1.57 / 2.09 / 1.71 / 0.72 GB/s; from the page cache:
#: 3.67 / 6.11 / 4.90 / 1.83 / 0.88 GB/s.
_READ_PART = 512 << 10


def _read_width(nbytes: int, workers: int) -> int:
    """The threads a read of `nbytes` uses of `workers`: never more than it has `_READ_PART`, at least one."""
    return max(1, min(workers, nbytes // _READ_PART))


def read_bytes(fd: int, offset: int, nbytes: int, io, out: Optional[np.ndarray] = None) -> np.ndarray:
    """nbytes of the file at offset, read by the loader's workers into one buffer (page-aligned
    spans, `_read_width` of them; `preadv` may return short, so each span reads until it is full). `out`: a writable
    contiguous uint8 array of `nbytes` the bytes land in (a page-locked staging slot, a tensor's own host bytes), else a
    new one."""
    buf = np.empty(nbytes, dtype=np.uint8) if out is None else out
    if buf.dtype != np.uint8 or buf.nbytes != nbytes or not buf.flags.c_contiguous or not buf.flags.writeable:
        raise ValueError(f"a read of {nbytes} bytes lands in a writable contiguous uint8 array of {nbytes} bytes, not "
                         f"{buf.dtype} of {buf.nbytes} bytes")
    view = memoryview(buf).cast("B")

    def _one(span):
        a, b = span
        while a < b:
            got = _read_at(fd, view[a:b], offset + a)
            if got <= 0:
                raise RuntimeError(f"weight read: {nbytes} bytes at offset {offset} of fd {fd} ended "
                                   f"{b - a} bytes short (file truncated?)")
            a += got

    list(io[1].map(_one, spans(nbytes, 1, PAGE, _read_width(nbytes, io[0]))))
    return buf


#: The fewest stored bytes a conversion hands one thread. A numpy conversion holds the interpreter's lock between its
#: calls: parts of a few tens of KB make the threads wait for each other. A load of 3 MB bfloat16 weights held as float16, 8
#: threads, Xeon Gold 80 cores, parts of 512 KiB / 1 / 2 / 3 MiB: 1.95 / 2.05 / 2.37 / 2.31 GB/s.
_CONVERT_PART = 2 << 20
#: The most threads that convert at once, whatever the processors: past it the same lock takes the gain back. 3 MB
#: weights, same machine, 1 / 4 / 8 / 12 / 20 / 40 threads: 1.3 / 4.7 / 7.2 / 6.8 / 5.9 / 2.9 GB/s.
_CONVERT_THREADS = 8


def _part_elements(size: int, nbytes: int, workers: int) -> int:
    """The elements of each part `_convert_together` cuts a source of `size` elements and `nbytes` bytes into, for
    `workers` threads (already capped at `_CONVERT_THREADS`): one part per `_CONVERT_PART` it holds, at most one per
    worker, the whole source when it holds less than two."""
    cut = max(1, min(workers, nbytes // _CONVERT_PART))
    return max(1, -(-size // cut))


def _convert_together(jobs, io) -> None:
    """Every `(convert, src, dst)` of `jobs` run as `convert(src[a:b], out=dst[a:b])` over the whole of `src` (1-D
    arrays of one element count), shared between the workers of `io` by the WORK there is, not by their number: a source
    of several `_CONVERT_PART` is cut into that many parts, at most one per worker, smaller ones are handed whole,
    several to one worker until they make a part. What fits one part, or no `io`, runs in the calling thread. Returns
    once every part has ended, so the caller may reuse or free the buffers, and then raises the first part's error
    as it is."""
    workers = 1 if io is None else min(io[0], _CONVERT_THREADS)
    batches, open_bytes = [], _CONVERT_PART
    for convert, src, dst in jobs:
        step = _part_elements(src.size, src.nbytes, workers)
        for a in range(0, src.size, step):
            if open_bytes >= _CONVERT_PART:
                batches.append([])
                open_bytes = 0
            part = src[a:a + step]
            batches[-1].append((convert, part, dst[a:a + step]))
            open_bytes += part.nbytes

    def _run(batch):
        for convert, src, dst in batch:
            convert(src, out=dst)

    if workers < 2 or len(batches) < 2:
        for batch in batches:
            _run(batch)
        return
    running = []
    try:
        for batch in batches:
            running.append(io[1].submit(_run, batch))
    finally:
        wait(running)
    for done in running:
        done.result()


def split_across_workers(src: np.ndarray, out: np.ndarray, convert, io) -> np.ndarray:
    """`convert(src[a:b], out=flat_out[a:b])` over the parts of one host-held weight, in parallel when it holds several
    parts' worth of bytes, whole in the calling thread otherwise (`_convert_together`). The workers are the caller's;
    the conversion is nbxtensor's."""
    _convert_together([(convert, np.ascontiguousarray(src).reshape(-1), out.reshape(-1))], io)
    return out


def _elements(raw, dtype: DType) -> np.ndarray:
    """The 1-D elements of `dtype` over the bytes `raw` (bytes, a memoryview or a uint8 array; bfloat16 as its 16-bit
    patterns), no copy."""
    return np.frombuffer(raw, dtype=np.uint16 if dtype == DType.bfloat16 else _NUMPY_OF[dtype])


@functools.lru_cache(maxsize=None)
def _converter(stored: DType, held: DType):
    """`fn(src, out=)`: the host conversion of elements stored as `stored` into `held` - bfloat16 narrowed to float16
    saturating at +-65504 (`bf16_bits_to_f16`), widened exactly (`bf16_bits_to_f32`), a float rounded to bfloat16 to
    nearest even (`f32_to_bf16_bits`), numpy's cast otherwise. A pair outside these is refused by name."""
    bf16 = DType.bfloat16
    if stored == held:
        return lambda s, out: np.copyto(out, s)
    if stored == bf16 and held == DType.float16:
        return functools.partial(bf16_bits_to_f16, saturate=True)
    if stored == bf16 and held == DType.float32:
        return lambda s, out: np.copyto(out, bf16_bits_to_f32(s))
    if held == bf16 and stored in (DType.float16, DType.float32, DType.float64):
        return lambda s, out: f32_to_bf16_bits(s.astype(np.float32, copy=False), out=out)
    if stored != bf16 and held != bf16 and stored in _NUMPY_OF and held in _NUMPY_OF:
        return lambda s, out: np.copyto(out, s, casting="unsafe")
    raise ValueError(f"ZERO FALLBACK: no host conversion of a weight stored as {stored!r} to {held!r}")


def _part_workspace(stored: DType, held: DType, elements: int) -> int:
    """The temporary host bytes one part of `elements` elements holds while `_converter(stored, held)` converts it
    (source and destination apart): bfloat16 -> float32 the widened `uint32` copy, a float -> bfloat16 the float32 copy
    of a source that is not float32 and the rounding's two step buffers; bfloat16 -> float16 (native) and numpy's cast
    hold none."""
    bf16 = DType.bfloat16
    if stored == bf16 and held == DType.float32:
        return elements * np.dtype(np.uint32).itemsize
    if held == bf16:
        copy = 0 if stored == DType.float32 else elements * np.dtype(np.float32).itemsize
        return copy + _f32_to_bf16_workspace(elements)
    return 0


def _dtype_named(dtype, role: str) -> DType:
    """`dtype` as a `DType`: a member as it is, a canonical name (``"bfloat16"``) looked up; anything else refused by
    name."""
    if isinstance(dtype, DType):
        return dtype
    if isinstance(dtype, str):
        try:
            return parse_dtype(dtype)
        except KeyError:
            pass
    raise ValueError(f"ZERO FALLBACK: convert_workspace_bytes: {role} {dtype!r} is not a DType nor a dtype name")


def convert_workspace_bytes(stored, held, nbytes: int, *, workers: Optional[int] = None) -> int:
    """The host bytes `convert_into` holds, beyond the source and the destination, to convert one weight of `nbytes`
    stored bytes from `stored` to `held` (DType members or canonical names): every part's own temporaries at once, as
    `_convert_together` runs them side by side. bfloat16 -> float16 holds none.
    `workers`: the threads the conversion is given (`io[0]`); None, the loader's own (`io.direct._convert_workers`),
    one when a single core leaves the loader no pool. 0 for no byte or a weight held as stored. A pair `convert_into`
    refuses, a negative size or one that is not whole elements of `stored` is refused by name (ValueError)."""
    stored, held = _dtype_named(stored, "stored"), _dtype_named(held, "held")
    if isinstance(nbytes, bool) or not isinstance(nbytes, (int, np.integer)) or nbytes < 0:
        raise ValueError(f"ZERO FALLBACK: convert_workspace_bytes: nbytes must be a byte count >= 0, not {nbytes!r}")
    if workers is not None and (isinstance(workers, bool) or not isinstance(workers, (int, np.integer))
                                or workers < 1):
        raise ValueError(f"ZERO FALLBACK: convert_workspace_bytes: workers must be a thread count >= 1, "
                         f"not {workers!r}")
    if stored == held:
        return 0
    _converter(stored, held)                          # refuses by name what convert_into refuses
    width = itemsize(stored)
    if nbytes % width:
        raise ValueError(f"ZERO FALLBACK: convert_workspace_bytes: {nbytes} bytes are not whole {stored!r} "
                         f"elements ({width} bytes each)")
    if nbytes == 0:
        return 0
    if workers is None:
        from nbxtensor.io.direct import _convert_workers
        workers = _convert_workers()
    threads = min(int(workers), _CONVERT_THREADS)     # 1 is no pool (`_convert_pool`): one part, in the caller
    size = nbytes // width
    step = _part_elements(size, nbytes, threads)
    parts = [min(step, size - a) for a in range(0, size, step)]
    return sum(_part_workspace(stored, held, n) for n in parts)


def _conversion(raw, stored: DType, held: DType, out: np.ndarray):
    """The `(convert, src, dst)` job (`_convert_together`) of `convert_into`'s arguments; another element count than the
    destination's is refused by name."""
    src, dst = _elements(raw, stored), out.view(np.uint16 if held == DType.bfloat16 else _NUMPY_OF[held])
    if src.size != dst.size:
        raise ValueError(f"weight conversion would overflow: {src.size} {stored!r} elements into {dst.size} "
                         f"{held!r} elements")
    return _converter(stored, held), src, dst


def convert_into(raw, stored: DType, held: DType, out: np.ndarray, io=None) -> np.ndarray:
    """The elements stored as `stored` in the bytes `raw` written into `out` (a writable uint8 array of the held
    bytes: a staging slot, a tensor's own bytes) as `held` - the one host conversion of every loader of the library
    (`_converter`), a large weight split across the loader's workers when `io` is given (`_convert_together`). Returns
    `out`."""
    _convert_together([_conversion(raw, stored, held, out)], io)
    return out


# safetensors dtype → (numpy dtype for reading, DType, bytes per element)
SF_DTYPE_INFO = {
    "F16":  (np.float16,  DType.float16,  2),
    "BF16": (None,        DType.bfloat16, 2),
    "F32":  (np.float32,  DType.float32,  4),
    "F64":  (np.float64,  DType.float64,  8),
    "I8":   (np.int8,     DType.int8,     1),
    "I16":  (np.int16,    DType.int16,    2),
    "I32":  (np.int32,    DType.int32,    4),
    "I64":  (np.int64,    DType.int64,    8),
    "U8":   (np.uint8,    DType.uint8,    1),
    "BOOL": (np.bool_,    DType.bool_,    1),
}


def mapped_view(mapping, offset: int, shape: tuple, sf_dtype: str) -> Tensor:
    """A host tensor over the stored bytes of one weight inside a read-only mapped shard (`mmap.ACCESS_READ`): its
    address read from the mapping without a writable export, no byte copied, the mapping held as the tensor's base so
    the pages live as long as the view (2026-11-13: built by the engine's executor until then)."""
    address = np.frombuffer(mapping, dtype=np.uint8).ctypes.data
    return Tensor.from_raw(address + int(offset), tuple(shape), SF_DTYPE_INFO[sf_dtype][1], device="cpu",
                              owns_data=False, base=mapping)


class ShardRef(NamedTuple):
    """One stored tensor: the safetensors file `path` and the tensor's `name` in its header (the header `fp16_range_scan`
    and `bf16_abs_maxima` read: 8-byte little-endian size, then the JSON)."""
    path: str
    name: str


class ShardConcat(NamedTuple):
    """A declaration: `sources` joined along existing axis `axis`. A source is a `ShardRef` or another declaration."""
    sources: tuple
    axis: int


class ShardStack(NamedTuple):
    """A declaration: `sources` stacked along a NEW axis `axis` (0..ndim of a source). A source is a `ShardRef` or
    another declaration."""
    sources: tuple
    axis: int


ShardSource = Union[ShardRef, ShardConcat, ShardStack]


def _shard_label(node) -> str:
    while not isinstance(node, ShardRef):
        node = node.sources[0]
    return f"{node.path}:{node.name}"


def _shard_header(path, cache: dict) -> tuple:
    path = str(path)
    if path not in cache:
        with open(path, "rb") as f:
            (hsize,) = struct.unpack("<Q", f.read(8))
            cache[path] = (json.loads(f.read(hsize)), 8 + hsize)
    return cache[path]


def _shard_plan(node, cache: dict):
    """(shape, safetensors dtype code) of a source, every declared source checked (a leaf's byte range against its
    shape's size among them, so every read of `_shard_fill` is the tensor's own bytes), nothing read but headers."""
    if isinstance(node, ShardRef):
        header, _ = _shard_header(node.path, cache)
        entry = header.get(node.name)
        if node.name == "__metadata__" or entry is None:
            raise ShardsRefused(f"{node.path} holds no tensor named {node.name!r}: name a tensor of its header")
        if entry["dtype"] not in SF_DTYPE_INFO:
            raise ShardsRefused(f"{node.path}:{node.name} is stored as {entry['dtype']}, which has no dtype here")
        shape = tuple(entry["shape"])
        begin, end = entry["data_offsets"]
        if end - begin != math.prod(shape) * SF_DTYPE_INFO[entry["dtype"]][2]:
            raise ShardsRefused(f"ZERO FALLBACK: {node.path}:{node.name} ({entry['dtype']} {list(shape)}) is given "
                                f"{end - begin} bytes by its data_offsets {[begin, end]}, not its shape's "
                                f"{math.prod(shape) * SF_DTYPE_INFO[entry['dtype']][2]}")
        return shape, entry["dtype"]
    if not isinstance(node, (ShardConcat, ShardStack)) or not len(node.sources):
        raise ShardsRefused(f"a source is a ShardRef or a non-empty ShardConcat / ShardStack, got {node!r}")
    plans = [_shard_plan(s, cache) for s in node.sources]
    first_shape, first_dt = plans[0]
    stacking = isinstance(node, ShardStack)
    nd = len(first_shape) + (1 if stacking else 0)
    if not -nd <= node.axis < nd:
        raise ShardsRefused(f"axis {node.axis} is outside a {nd}-dimensional result (from {_shard_label(node)})")
    axis = node.axis % nd
    total = 0
    for src, (shape, dt) in zip(node.sources[1:], plans[1:]):
        a, b = _shard_label(node), _shard_label(src)
        if dt != first_dt:
            raise ShardsRefused(f"sources {a} ({first_dt}) and {b} ({dt}) differ in dtype: no source is widened or "
                                f"converted, store them alike")
        rest = lambda sh: sh if stacking else sh[:axis] + sh[axis + 1:]
        if len(shape) != len(first_shape) or rest(shape) != rest(first_shape):
            raise ShardsRefused(f"sources {a} {first_shape} and {b} {shape} do not agree on every axis but "
                                f"{'the new one' if stacking else axis}")
    if stacking:
        return first_shape[:axis] + (len(plans),) + first_shape[axis:], first_dt
    total = sum(sh[axis] for sh, _ in plans)
    return first_shape[:axis] + (total,) + first_shape[axis + 1:], first_dt


def _shard_fill(node, dest: np.ndarray, cache: dict) -> None:
    """Write `node` into `dest`, a view of the result: a leaf reads its one tensor by positioned reads, straight into
    `dest` when that slice is contiguous, else into one buffer of its size copied into it; a declaration hands each
    part its own slice of `dest`, so a nested declaration never builds an intermediate."""
    if isinstance(node, ShardRef):
        header, start = _shard_header(node.path, cache)
        begin, end = header[node.name]["data_offsets"]
        fd = os.open(str(node.path), os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            if dest.flags.c_contiguous:
                _read_exact(fd, start + begin, dest.reshape(-1).view(np.uint8))
            else:
                dest[...] = _read_exact(fd, start + begin, np.empty(end - begin, np.uint8)).view(dest.dtype).reshape(
                    dest.shape)
        finally:
            os.close(fd)
        return
    stacking = isinstance(node, ShardStack)
    axis = node.axis % dest.ndim
    at = 0
    for src in node.sources:
        index = [slice(None)] * dest.ndim
        if stacking:
            index[axis] = at
            at += 1
        else:
            width = _shard_plan(src, cache)[0][axis]
            index[axis] = slice(at, at + width)
            at += width
        _shard_fill(src, dest[tuple(index)], cache)


def _build_shards(node, out_dtype) -> Tensor:
    cache: dict = {}
    shape, code = _shard_plan(node, cache)
    np_dtype, nbx_dtype, size = SF_DTYPE_INFO[code]
    if out_dtype is not None and out_dtype != nbx_dtype:
        raise ShardsRefused(f"the sources of {_shard_label(node)} are stored as {nbx_dtype!r} and out_dtype is "
                            f"{out_dtype!r}: this function never converts a stored weight, load it alike or convert "
                            f"it with the loader")
    out = Tensor.empty_host(shape, nbx_dtype)
    if out.numel():
        bits = {1: np.uint8, 2: np.uint16, 4: np.uint32, 8: np.uint64}[size]
        dest = np.ctypeslib.as_array((ctypes.c_uint8 * out.nbytes()).from_address(out.data_ptr()))
        _shard_fill(node, dest.view(bits).reshape(shape), cache)
    return out


def stack_shards(sources: Sequence[ShardSource], axis: int, out_dtype: Optional[DType] = None) -> Tensor:
    """ONE host tensor: the stored tensors `sources` (each a `ShardRef`, or a `ShardConcat` / `ShardStack` declaration)
    stacked along a new `axis`, bit-equal to `nbxtensor.stack` of the same tensors read whole. Peak memory = the result
    plus at most ONE source: the result is allocated once, from the headers, and each source is read by positioned
    reads straight into its slice of it (through one buffer of its size when the slice is strided), in the order given;
    a nested declaration writes into the slice of its parent, so `ShardStack` of `ShardConcat`s holds no intermediate.
    Sources keep their stored dtype; `out_dtype` None means that dtype, and a different one is refused (nothing is
    widened or converted). Sources that differ in dtype or shape, a missing tensor, a tensor whose byte range is not
    its shape's size and a bad axis raise `ShardsRefused` naming the sources, before any byte is read."""
    return _build_shards(ShardStack(tuple(sources), axis), out_dtype)


def concat_shards(sources: Sequence[ShardSource], axis: int, out_dtype: Optional[DType] = None) -> Tensor:
    """The same as `stack_shards`, the sources joined along their existing `axis` (bit-equal to `nbxtensor.cat`)."""
    return _build_shards(ShardConcat(tuple(sources), axis), out_dtype)


def half_in_place(ptr: int, count: int, device_idx: int):
    """The loader's raw bf16 weight buffer at `ptr` rewritten in place as float16 by nbxtensor's one device
    conversion (`ops.wrappers.bf16_to_fp16_gpu` with `out=` the same buffer), saturating at +-65504 as the host
    conversion of the loaders does (`convert_into`)."""
    from nbxtensor._impl.ops.elementwise_wrappers import bf16_to_fp16_gpu

    DeviceAllocator.set_device(device_idx)
    DeviceAllocator.ensure_launch_device(device_idx)
    flat = (count,)
    strides = contiguous_strides(flat)
    bits = Tensor(ptr, flat, strides, DType.int16, 'cuda', owns_data=False, device_idx=device_idx)
    half = Tensor(ptr, flat, strides, DType.float16, 'cuda', owns_data=False, device_idx=device_idx)
    bf16_to_fp16_gpu(bits, out=half, saturate=True)


def load_to_pinned_host(
    raw,
    shape: tuple,
    source_dtype: DType,
    target_dtype: DType,
    io,
    host_arena: Optional[HostPinnedArena] = None,
) -> Tensor:
    """A weight's stored bytes `raw` (stored as `source_dtype`) in a page-locked host Tensor at `target_dtype`: a slice
    of `host_arena` when given, else its own block. The conversion is the loaders' one (`convert_into`), written by the
    workers straight into the destination: no temporary of the weight's size (18 864 of Qwen3-30B-A3B's weights, 57 GB,
    take the bf16 -> fp16 pair on a card without bfloat16, 2026-10-30), and a pair the library cannot convert is
    refused by name before any byte is written, never copied at the wrong width."""
    dst = _host_destination(shape, target_dtype, host_arena)
    if dst.numel():
        convert_into(raw, source_dtype, target_dtype, _host_array(dst.data_ptr(), dst.nbytes()), io)
    return dst


def _host_array(ptr: int, nbytes: int) -> np.ndarray:
    """A writable uint8 array over `nbytes` of host memory at `ptr`."""
    return np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(ptr))


def _host_destination(shape: tuple, target_dtype: DType, host_arena: Optional[HostPinnedArena]) -> Tensor:
    """A host weight's destination: a slice of the component's one block when the load sized it, else its own
    page-locked block."""
    if host_arena is not None:
        from nbxtensor.dtype.nbx_dtype import dtype_size as _dsize
        ptr = host_arena.alloc((math.prod(shape) if shape else 1) * _dsize(target_dtype))
        return Tensor(ptr, tuple(shape), contiguous_strides(tuple(shape)), target_dtype, 'cpu',
                         owns_data=False, device_idx=0, base=host_arena, pinned=True)
    return Tensor.empty_host(shape, target_dtype, pinned=True)


def host_weight_layout(arr: np.ndarray, krsc: bool):
    """The host array to copy to the device and the element strides of the logical tensor over
    it. A KRSC weight (`launch_keys.conv_weight_krsc`) is written channels-innermost, once, here,
    and stays a logical (K, C, R, S) tensor: the original order is never on the device."""
    if not krsc:
        return arr, contiguous_strides(arr.shape)
    K, C, R, S = arr.shape
    return np.ascontiguousarray(arr.transpose(0, 2, 3, 1)), (R * S * C, 1, S * C, C)


def _safetensors_dtype(dt, *, where: str, role: str, key=None) -> DType:
    """`dt` as the DType a safetensors placement reads or writes: any spelling `parse_dtype` reads (a DType, a numpy
    dtype, a dtype object or name, a safetensors code), refused by name (`where`, `role`, `key`, `dt`) when it names
    no dtype or one the format has no code for (complex)."""
    named = f"{where}: {role}" + (f" of {key!r}" if key is not None else "")
    try:
        nbx = parse_dtype(dt)
    except (KeyError, ValueError, TypeError) as e:
        raise ValueError(f"{named} {dt!r} is no dtype ({e})") from None
    if nbx not in _NUMPY_OF:
        raise ValueError(f"{named} {dt!r} ({nbx.name}) has no safetensors code: the format stores "
                         f"{sorted(m.name for m in _NUMPY_OF)}")
    return nbx


def place_in_arena(raw, shape: tuple, nbx_dtype: DType, np_dtype, target_dtype: DType, krsc: bool,
                   arena: ComponentArena, target_dev: int, io) -> Tensor:
    """One safetensors tensor's raw bytes (stored as `nbx_dtype`, read through `np_dtype`; None reads it through the
    stored dtype's own numpy type, bfloat16's bits for bfloat16) placed in `arena` on `target_dev` at `target_dtype` -
    channels-innermost when `krsc` (`host_weight_layout`) - and the Tensor over the arena's sub-allocation. Both dtypes
    take any spelling `parse_dtype` reads (a DType, a dtype object, ``"BF16"``, ``np.float16``), a dtype the format has
    no code for refused by name. bfloat16 held as float16 is copied as stored and narrowed on the device in its own
    bytes (`half_in_place`); any other dtype change is the host conversion (`convert_into`). A weight of no element
    copies nothing. The current device is the caller's to set."""
    nbx_dtype = _safetensors_dtype(nbx_dtype, where="place_in_arena", role="stored dtype")
    target_dtype = _safetensors_dtype(target_dtype, where="place_in_arena", role="target dtype")
    if np_dtype is None:
        np_dtype = _NUMPY_OF[nbx_dtype]
    on_device = nbx_dtype == DType.bfloat16 and target_dtype == DType.float16
    if nbx_dtype == target_dtype or on_device:
        arr = np.frombuffer(raw, dtype=np.uint16 if nbx_dtype == DType.bfloat16 else np_dtype)
    else:
        arr = convert_into(raw, nbx_dtype, target_dtype, np.empty(numel(shape) * itemsize(target_dtype), np.uint8),
                           io).view(np.uint16 if target_dtype == DType.bfloat16 else _NUMPY_OF[target_dtype])
    arr, strides = host_weight_layout(arr.reshape(shape), krsc)
    ptr = 0
    if arr.nbytes:
        ptr = arena.alloc(arr.nbytes)
        DeviceAllocator.memcpy(ptr, arr.ctypes.data, arr.nbytes, kind=1)  # H2D
        if on_device:
            half_in_place(ptr, arr.size, target_dev)
    return Tensor(ptr, shape, strides, target_dtype, 'cuda', owns_data=False, device_idx=target_dev)


#: numpy's dtype for a stored safetensors dtype (bfloat16: none, read as its bits)
_NUMPY_OF = {nbx: np_dtype for np_dtype, nbx, _ in SF_DTYPE_INFO.values()}


def held_form(raw, shape: tuple, nbx_dtype: DType, np_dtype, target_dtype: DType, io):
    """A weight's stored bytes in the form a streamed piece held in host RAM keeps them: (bytes, dtype, numpy dtype)
    that `place_in_arena` places to the very bytes it places from the stored ones. The host conversions are the
    placement's own, made once here (`convert_into`: fp32 -> half, fp32 or fp16 -> bfloat16), so the held
    bytes are the bytes the device receives; bfloat16 under a float16 compute stays as stored (the placement widens it
    on the device, `half_in_place`), and a weight stored in its compute dtype stays as read. The host holds what the
    plan priced (the compute dtype's bytes) and the device gets the disk path's bytes. Both dtypes take any spelling
    `parse_dtype` reads; the dtype returned is a DType, and the numpy dtype the stored one's own when `np_dtype` is
    None."""
    nbx_dtype = _safetensors_dtype(nbx_dtype, where="held_form", role="stored dtype")
    target_dtype = _safetensors_dtype(target_dtype, where="held_form", role="target dtype")
    if nbx_dtype == target_dtype or nbx_dtype == DType.bfloat16:
        return raw, nbx_dtype, np_dtype if np_dtype is not None else _NUMPY_OF[nbx_dtype]
    held = convert_into(raw, nbx_dtype, target_dtype, np.empty(numel(shape) * itemsize(target_dtype), np.uint8), io)
    return held, target_dtype, _NUMPY_OF[target_dtype]


def _place_batch(items: Dict[str, tuple], device_idx: int, targets: Mapping[str, Any], krsc: Optional[Set[str]],
                 io, where: str) -> Dict[str, Tensor]:
    """{key: (bytes, shape, stored dtype)} placed on `device_idx` in one weight arena sized at each weight's target
    dtype, each by `place_in_arena`: the placement `place_held` and `place_host_tensors` share. A weight with no
    target is refused by name; a batch of no byte reserves no arena."""
    missing = [key for key in items if key not in targets]
    if missing:
        raise RuntimeError(f"{where}: no target dtype for weight(s) {missing[:4]!r} "
                           f"({len(missing)} of {len(items)}): the application names each weight's target")
    stored = {key: _safetensors_dtype(nbx, where=where, role="stored dtype", key=key)
              for key, (_, _, nbx) in items.items()}
    wanted = {key: _safetensors_dtype(targets[key], where=where, role="target dtype", key=key) for key in items}
    memory = WeightArenas()
    for key, (_, shape, _) in items.items():
        nbytes = numel(shape) * itemsize(wanted[key])
        if nbytes:
            memory.reserve(device_idx, nbytes)
    memory.allocate()
    arena = memory.devices.get(device_idx)
    weights: Dict[str, Tensor] = {}
    for key, (raw, shape, _) in items.items():
        weights[key] = place_in_arena(raw, shape, stored[key], None, wanted[key], bool(krsc) and key in krsc,
                                      arena, device_idx, io)
    weights['_arenas'] = memory.devices  # type: ignore
    return weights


def place_held(held: Dict[str, tuple], device_idx: int, targets: Mapping[str, DType],
               krsc: Optional[Set[str]] = None) -> Dict[str, Tensor]:
    """A streamed piece held in host RAM (`held`: {key: (bytes, shape, dtype)}, each in its `held_form`) placed on
    `device_idx` as its disk load places it, with no container read: one weight arena sized at each weight's target
    dtype (`targets`: {key: dtype}, the application's rule for the dtype a weight takes in memory), each weight by
    `place_in_arena`, channels-innermost when its key is in `krsc`. Every dtype takes any spelling `parse_dtype` reads
    (a DType, a dtype object, ``"BF16"``, ``np.float16``); a held weight with no target, or a dtype the format has no
    code for, is refused by name. A weight of no element copies nothing; a piece of no byte reserves no arena. The
    current device is the caller's to set; the arenas are returned under `_arenas`, the loader's own key."""
    return _place_batch(held, device_idx, targets, krsc, None, "place_held")


def place_host_tensors(tensors: Mapping[str, Tensor], device_idx: int, targets: Mapping[str, Any],
                       krsc: Optional[Set[str]] = None, io=None) -> Dict[str, Tensor]:
    """Host tensors (`tensors`: {key: Tensor on the host, page-locked or not}) placed on `device_idx` as a disk load
    places the same bytes, with no copy on the host: each tensor's own memory is read in place (`Tensor.bits`,
    `Tensor.host_view`), a strided one read once in its row-major order, and placed by `place_in_arena` at its
    target dtype (`targets`: {key: dtype}, any spelling `parse_dtype` reads) in one weight arena on the device,
    channels-innermost when its key is in `krsc`; `io` is the application's pool for a host conversion. A value that
    is not a host Tensor, a key with no target or a dtype the format has no code for is refused by name. The current
    device is the caller's to set; returns {key: device Tensor, '_arenas': {device: arena}}, the arenas kept alive by
    the caller for as long as the tensors are used."""
    items: Dict[str, tuple] = {}
    for key, t in tensors.items():
        if not isinstance(t, Tensor) or not t.is_cpu:
            where = f"a {t.device} Tensor" if isinstance(t, Tensor) else f"a {type(t).__qualname__}"
            raise ValueError(f"place_host_tensors: {key!r} is {where}, not a host Tensor: place a host tensor on "
                             f"device {device_idx} (Tensor.cpu() first)")
        stored = _safetensors_dtype(t.nbx_dtype, where="place_host_tensors", role="stored dtype", key=key)
        # the tensor's own memory, in place when contiguous; numpy reads a strided one once in its row-major order
        raw = t.bits().host_view().reshape(-1).view(np.uint8)
        items[key] = (raw, tuple(t.shape), stored)
    return _place_batch(items, device_idx, targets, krsc, io, "place_host_tensors")


def load_into_arenas(path, header: dict, data_offset: int, *, reader, arenas: WeightArenas, held_dtype,
                     devices: Mapping[str, int], default_device: int, chunk_bytes: int, slots: int,
                     host_keys: Set[str] = frozenset(), only: Optional[Set[str]] = None,
                     krsc: Optional[Set[str]] = None, keep: Optional[Dict[str, tuple]] = None,
                     weights: Optional[Dict[str, Tensor]] = None) -> Dict[str, Tensor]:
    """Read the tensors of one safetensors shard into `arenas` (`WeightArenas`): every tensor of `header` (its parsed
    JSON header; `data_offset` the byte where its data starts), or the ones in `only`. Returns {name: Tensor},
    added to `weights` when given.

    Each decision is the caller's, passed in as data:
    * `held_dtype(stored)` - the dtype a tensor stored as `stored` (a DType) is held at in memory;
    * `devices` - a device ordinal for a tensor by name; one it does not name goes to `default_device`;
    * `host_keys` - the tensors that stay in page-locked host memory (`arenas.host`), at their held dtype;
    * `krsc` - the convolution weights laid out channels-innermost (`host_weight_layout`);
    * `keep` - when given, each device tensor's bytes are also kept there in the form a host copy is read in
      (`held_form`), as (bytes, shape, dtype);
    * `chunk_bytes`, `slots` - the read size and the staging ring's depth of the direct reader (`io.direct`).
    `reader` is the application's `nbxtensor.io.reader.Reader` (`read_bytes` and its `io` pool).

    The file is never mapped (`io.direct`): the header's ranges are checked first (`direct.ShardLayout`, every refusal
    by name, a dtype the format table lacks among them when a load asks for it), then the tensors are read in runs of
    adjacent byte ranges. A host-held tensor lands in its slice of the page-locked block straight from the read (read
    into it when alone in its run and held as stored, else converted into it, the conversions of one read together). A
    device tensor goes through the card's staging ring, or straight into its bytes on a card that draws on host
    memory; a tensor kept for the host (`keep`) or laid out channels-innermost (`krsc`) is placed whole from its run's
    host buffer (`place_in_arena`)."""
    from nbxtensor.io import direct as _direct
    layout = _direct.ShardLayout(path, header, data_offset)
    keys = [k for k in layout.entries if only is None or k in only]
    held = _direct._held_map(layout, keys, held_dtype)
    bound = _direct.read_bound(max((layout.entries[k].nbytes for k in keys), default=1), chunk_bytes)
    _direct._positive(slots, "a staging ring")
    out = weights if weights is not None else {}
    krsc = krsc or set()
    host = [k for k in keys if k in host_keys]
    whole = [k for k in keys if k not in host_keys and (keep is not None or k in krsc)]
    staged = [k for k in keys if k not in host_keys and k not in set(whole)]
    fd = _direct._open(layout.path)
    try:
        ld = _direct._Load(fd, layout, held, bound, reader, chunk_bytes)
        dests = {k: _host_destination(layout.entries[k].shape, held[k], arenas.host) for k in host}
        _direct._into_host_memory(ld, [k for k in host if dests[k].numel()],
                                  lambda k: _host_array(dests[k].data_ptr(), dests[k].nbytes()))
        out.update(dests)
        _place_whole(ld, whole, arenas, devices, default_device, krsc, keep, out)
        by_device: Dict[int, list] = {}
        for k in staged:
            by_device.setdefault(default_device if devices.get(k) is None else devices[k], []).append(k)
        for dev, ks in by_device.items():
            card = _direct._Card(dev)
            card.select()
            ptrs: Dict[str, int] = {}

            def dest(k, arena=arenas.devices[dev], ptrs=ptrs):
                if k not in ptrs:
                    ptrs[k] = arena.alloc(_direct._held_nbytes(ld, k))
                return ptrs[k]

            _direct._to_card(ld, ks, card, slots, dest)
            for k in ks:
                shape = layout.entries[k].shape
                out[k] = Tensor(dest(k), shape, contiguous_strides(shape), held[k], 'cuda', owns_data=False,
                                device_idx=dev)
    finally:
        os.close(fd)
    return out


def _place_whole(ld, keys, arenas, devices, default_device, krsc, keep, out) -> None:
    """Device tensors placed one by one from their run's host buffer (`place_in_arena`), each kept in its `held_form`
    when `keep` is given. A tensor whose held form is its stored bytes and one converted on the host are read in runs
    apart, so a kept view holds no converted tensor's raw bytes."""
    from nbxtensor import device as _device
    from nbxtensor.io import direct as _direct
    as_read = [k for k in keys if ld.held[k] == ld.stored(k) or ld.stored(k) == DType.bfloat16]
    for group in (as_read, [k for k in keys if k not in set(as_read)]):
        for run in _direct.coalesce(ld.layout, group, ld.bound):
            buf = ld.read(run.begin, run.end)
            for k in run.keys:
                e = ld.layout.entries[k]
                raw, stored, np_dtype = buf[e.begin - run.begin:e.end - run.begin], e.dtype, _NUMPY_OF[e.dtype]
                if keep is not None:
                    raw, stored, np_dtype = held_form(raw, e.shape, stored, np_dtype, ld.held[k], ld.reader.io)
                    keep[k] = (raw, e.shape, stored)
                dev = default_device if devices.get(k) is None else devices[k]
                _device.select(dev)
                out[k] = place_in_arena(raw, e.shape, stored, np_dtype, ld.held[k], k in krsc, arenas.devices[dev],
                                        dev, ld.reader.io)
            del buf
    for k in keys:                                  # an empty tensor has no bytes to read
        if k not in out:
            e = ld.layout.entries[k]
            empty = np.empty(0, np.uint8)
            if keep is not None:
                keep[k] = (empty, e.shape, ld.held[k])
            dev = default_device if devices.get(k) is None else devices[k]
            out[k] = place_in_arena(empty, e.shape, ld.held[k], _NUMPY_OF[ld.held[k]], ld.held[k], k in krsc,
                                    arenas.devices[dev], dev, ld.reader.io)


__all__ = [
    "PAGE",
    "Fp16RangeScan",
    "SF_DTYPE_INFO",
    "ShardConcat",
    "ShardRef",
    "ShardSource",
    "ShardStack",
    "bf16_abs_maxima",
    "convert_into",
    "convert_workspace_bytes",
    "concat_shards",
    "fp16_range_scan",
    "half_in_place",
    "held_form",
    "host_weight_layout",
    "load_into_arenas",
    "load_to_pinned_host",
    "mapped_view",
    "place_held",
    "place_host_tensors",
    "place_in_arena",
    "read_bytes",
    "spans",
    "split_across_workers",
    "stack_shards",
]
