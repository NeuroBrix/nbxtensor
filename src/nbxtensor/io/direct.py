"""Direct reads of safetensors files: the tensors a load asks for, read by positioned reads into the memory they end in,
never through a mapping of the file.

A mapped file faults its pages in one at a time, and on Windows a copy-on-write mapping is charged to the commit limit
whole for as long as a view of it lives. Here:

* `ShardLayout(path)`: the file's header, read once by two positioned reads, every tensor's absolute byte range in the
  file (`Entry`). Refused by name (`errors.ReadRefused`): a header longer than the file or not JSON, a range outside the
  payload or reversed, a range that is not its shape's size, two tensors that overlap (checked over the whole file, so
  a load that reads its tensors in groups still sees them), and, when a load asks for it, a tensor of a dtype code the
  format table lacks (`safetensors.SF_DTYPE_INFO`).
* `coalesce`: the tensors asked for, in file order, grouped into RUNS of adjacent byte ranges at most `gap` bytes apart
  (`MERGE_GAP`), a run never larger than the load's bound unless one tensor alone is. Each run is read by positioned
  reads split across the process's weight reader (`io.reader.Reader`: its width grows by the load's own measure).
* `read_bound(largest, chunk_bytes)`: the bound of one load, the caller's `chunk_bytes`, never above the largest tensor
  read, rounded up to `READ_ALIGN` (which every dtype's width divides, so a cut at a multiple of the bound holds whole
  elements).
* `convert_read_bound(bound, chunk_bytes, converted)`: the bytes read at a time for the tensors converted on the host
  into host-addressable memory: `bound`, raised to `_CONVERT_READ` (never above `chunk_bytes`, nor above the bytes the
  load converts), so that one read of small tensors holds work for every conversion thread.

Where the bytes go (`read_safetensors`; `safetensors.load_into_arenas` runs the same three paths into its arenas):

* the host: a tensor held in its stored dtype is a view of its run's buffer; a tensor held in another dtype is
  converted on the host into bytes of its own. The two groups are read in runs apart, so a
  converted tensor's raw bytes are never kept by a view, other than as a gap of at most `MERGE_GAP` bytes between two
  kept tensors. The converted ones pass through one read buffer of the load's (`convert_read_bound`).
* a card with memory of its own (CUDA, HIP): a ring of `slots` page-locked staging slots of the bound's size (`_Ring`).
  A chunk is read straight into a slot and uploaded by non-blocking copies; the slot is handed out again only once the
  event recorded after its copies has completed, so the read of chunk k+1 overlaps the upload of chunk k. A tensor held
  as stored, or in a dtype of the same width the device converts (bfloat16 held as float16), is uploaded as stored and,
  for the latter, converted ON THE DEVICE in its own bytes (`safetensors.half_in_place`, saturating). A tensor held in
  a dtype the host converts (another width, or float16 held as bfloat16) is read into a host buffer; a chunk's tensors
  are converted side by side into one slot, the chunk cut so their held bytes fit it, then uploaded. A tensor larger
  than the bound is cut at multiples of the bound (over the widening's ratio) from its own start. Nothing points into
  the ring once the load returns.
* a card that draws on the host's memory (unified memory: the device fact `host_shares_memory_with_device`, Metal): no
  ring and no staging. A tensor alone in its run and held as stored is read straight into its device bytes; the others
  are read into one host buffer, at most the bound (`convert_read_bound` for the converted ones) at a time, and copied
  or converted on the host into their device bytes.

The host conversions of one read run together (`safetensors._convert_together`): a small tensor is converted whole by
one thread, only a large one is cut.

The bfloat16 to float16 narrowing saturates on every path: a value past float16's range is held at +-65504, clamped
once converted, in float16, where the bound is exact; a NaN stays a NaN (`dtype.convert.bf16_bits_to_f16`, and the
device kernel's `SATURATE`).

GPUDirect Storage: `direct_storage_status(path)` says whether the platform could read `path` straight into device
memory by cuFile and, when not, the named reason. No cuFile read path is written: a staged load logs the status once
per file system type and reads by positioned reads into the ring.

Torch-free; numpy and the library's allocator only.
"""
from __future__ import annotations

import ctypes
import itertools
import json
import logging
import math
import contextlib
from concurrent.futures import ThreadPoolExecutor
import os
import struct
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, NamedTuple, Optional, Tuple, Union

import numpy as np

from nbxtensor.dtype.nbx_dtype import DType, dtype_size
from nbxtensor.errors import ReadRefused
from nbxtensor.shape import contiguous_strides
from nbxtensor.tensor import Tensor

__all__ = ["MERGE_GAP", "READ_ALIGN", "Entry", "ShardLayout", "Run", "coalesce", "read_bound",
           "convert_read_bound", "read_safetensors",
           "DirectStorageStatus", "direct_storage_status"]

_log = logging.getLogger(__name__)

#: two tensors of one read group this close in the file are read in one call; the bytes between them (tensors not
#: asked for, or tensors of the other group) are read too, and on the host a kept tensor's view holds its whole run
MERGE_GAP = 1 << 16
#: a load's bound is a multiple of this, which every dtype's width divides
READ_ALIGN = 4096

#: the (stored, held) pairs a card converts in the tensor's own bytes: same width, and a device kernel exists
_ON_DEVICE = {(DType.bfloat16, DType.float16)}


def _positive(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ReadRefused(f"ZERO FALLBACK: {what} of {value!r} (an integer >= 1, the caller's to decide)")
    return value


def read_bound(largest: int, chunk_bytes: int) -> int:
    """The bound of one load: `chunk_bytes` (an integer >= 1, refused by name otherwise), never above `largest` (the
    largest tensor the load reads), rounded up to a multiple of `READ_ALIGN`. It caps a run and a staging slot."""
    _positive(chunk_bytes, "a direct read size")
    n = max(1, min(chunk_bytes, largest))
    return -(-n // READ_ALIGN) * READ_ALIGN


#: The bytes read at a time for tensors converted into host memory. Under it a read of small tensors holds too little
#: work for the threads that convert. 3 MB bfloat16 weights to float16, 8 threads, Xeon Gold 80 cores, 3 / 12 / 24 /
#: 64 MiB read at a time: 0.85 / 1.77 / 2.08 / 1.95 GB/s for the whole load.
_CONVERT_READ = 24 << 20


def convert_read_bound(bound: int, chunk_bytes: int, converted: int) -> int:
    """The bytes a load reads at a time for the tensors it converts on the host into host-addressable memory: `bound`
    (`read_bound`), raised to `_CONVERT_READ` but never above `chunk_bytes` nor above `converted` (the stored bytes the
    load converts so), rounded up to a multiple of `READ_ALIGN`. It is the size of the one buffer they are read into:
    what a memory plan prices."""
    _positive(chunk_bytes, "a direct read size")
    n = max(bound, min(chunk_bytes, converted, _CONVERT_READ))
    return -(-n // READ_ALIGN) * READ_ALIGN


@dataclass(frozen=True)
class Entry:
    """One tensor of a file: its safetensors dtype code, its DType (None for a code the format table lacks), its shape
    and its absolute byte range [begin, end) in the file."""
    code: str
    dtype: Optional[DType]
    shape: Tuple[int, ...]
    begin: int
    end: int

    @property
    def nbytes(self) -> int:
        return self.end - self.begin


def _read_header(fd: int, path: str, size: int) -> Tuple[dict, int]:
    from nbxtensor.io.safetensors import _read_exact
    if size < 8:
        raise ReadRefused(f"ZERO FALLBACK: {path} is {size} bytes, shorter than a safetensors header's 8-byte length "
                          f"(file truncated?)")
    (hsize,) = struct.unpack("<Q", _read_exact(fd, 0, np.empty(8, np.uint8)).tobytes())
    if hsize > size - 8:
        raise ReadRefused(f"ZERO FALLBACK: {path} declares a {hsize}-byte header in a {size}-byte file (file "
                          f"truncated?)")
    text = _read_exact(fd, 8, np.empty(hsize, np.uint8)).tobytes()
    try:
        header = json.loads(text)
    except ValueError as e:
        raise ReadRefused(f"ZERO FALLBACK: {path}: its {hsize}-byte header is not JSON ({e})") from e
    if not isinstance(header, dict):
        raise ReadRefused(f"ZERO FALLBACK: {path}: its header is a {type(header).__name__}, not a JSON object")
    return header, 8 + hsize


class ShardLayout:
    """A safetensors file's tensors (`entries`: key -> `Entry`), from its header alone: read from `path` when `header`
    is None, else the header the caller already parsed (`data_start`: the byte its payload starts at). Every range is
    checked against the file's size and against every other range (see the module's text)."""

    def __init__(self, path, header: Optional[dict] = None, data_start: Optional[int] = None):
        from nbxtensor.io.safetensors import SF_DTYPE_INFO
        self.path = os.fspath(path)
        fd = os.open(self.path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
        try:
            self.size = os.fstat(fd).st_size
            if header is None:
                header, data_start = _read_header(fd, self.path, self.size)
        finally:
            os.close(fd)
        if data_start is None:
            raise ReadRefused(f"ZERO FALLBACK: {self.path}: a header given without the byte its payload starts at")
        self.data_start = int(data_start)
        self.entries: Dict[str, Entry] = {}
        for key, meta in header.items():
            if key == "__metadata__":
                continue
            code = meta.get("dtype")
            info = SF_DTYPE_INFO.get(code)
            shape = tuple(int(d) for d in meta["shape"])
            begin, end = (self.data_start + int(o) for o in meta["data_offsets"])
            if not self.data_start <= begin <= end <= self.size:
                raise ReadRefused(f"ZERO FALLBACK: {self.path} places {key!r} ({code} {list(shape)}) at bytes "
                                  f"[{begin}, {end}) of a {self.size}-byte file whose payload starts at "
                                  f"{self.data_start}: reversed, outside the payload, or past the end (file "
                                  f"truncated?)")
            if info is not None and end - begin != math.prod(shape) * info[2]:
                raise ReadRefused(f"ZERO FALLBACK: {self.path} gives {key!r} ({code} {list(shape)}) {end - begin} "
                                  f"bytes, not its shape's {math.prod(shape) * info[2]}")
            self.entries[key] = Entry(code, None if info is None else info[1], shape, begin, end)
        # In offset order the first overlap raises, so every tensor passed ends past the one before it: the last one
        # passed holds the furthest end (a tensor nested in a larger one is refused against it).
        last = None
        for k in sorted((k for k, e in self.entries.items() if e.nbytes), key=lambda k: self.entries[k].begin):
            if last is not None and self.entries[k].begin < self.entries[last].end:
                raise ReadRefused(f"ZERO FALLBACK: {self.path}: {k!r} overlaps {last!r}")
            last = k

    def dtype_of(self, key: str) -> DType:
        """The stored DType of `key`; a code the format table lacks is refused by name."""
        e = self.entries[key]
        if e.dtype is None:
            raise ReadRefused(f"ZERO FALLBACK: {self.path} stores {key!r} as {e.code!r}, a dtype code the safetensors "
                              f"table of the library lacks")
        return e.dtype


@dataclass
class Run:
    """A contiguous byte range of the file [begin, end) read together, and the tensors in it, in file order."""
    begin: int
    end: int
    keys: List[str] = field(default_factory=list)


def coalesce(layout: ShardLayout, keys: Iterable[str], max_run: int, gap: int = MERGE_GAP) -> List[Run]:
    """The runs that read the non-empty tensors `keys` of `layout`: in file order, a tensor joins the run before it
    when it starts at most `gap` bytes after that run's end and the run stays within `max_run` bytes (a tensor larger
    than `max_run` is a run of its own). Each run starts at its first tensor (`ShardLayout` refused overlaps)."""
    runs: List[Run] = []
    for k in sorted(keys, key=lambda k: layout.entries[k].begin):
        e = layout.entries[k]
        if e.nbytes == 0:
            continue
        if runs and e.begin - runs[-1].end <= gap and e.end - runs[-1].begin <= max_run:
            runs[-1].end = e.end
            runs[-1].keys.append(k)
        else:
            runs.append(Run(e.begin, e.end, [k]))
    return runs


class DirectStorageStatus(NamedTuple):
    """Whether the platform could read a file straight into device memory (GPUDirect Storage through cuFile), and
    why not when it cannot. `used` is whether this library's reader reads that way: it has no cuFile read path, so it
    is False whatever `available` says."""
    available: bool
    used: bool
    reason: str


#: the file systems cuFile reads in GPUDirect mode from a local device
_GDS_FILE_SYSTEMS = ("ext4", "xfs")


def _mount_type(path: str) -> Optional[str]:
    """The file system type of the mount holding `path` (/proc/mounts, the longest matching mount point)."""
    real = os.path.realpath(path)
    best, kind = "", None
    try:
        with open("/proc/mounts", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 3:
                    point = parts[1].replace("\\040", " ")
                    if (real == point or real.startswith(point.rstrip("/") + "/")) and len(point) > len(best):
                        best, kind = point, parts[2]
    except OSError:
        return None
    return kind


def direct_storage_status(path) -> DirectStorageStatus:
    """GPUDirect Storage for `path`, detected at run time and never required: Linux, the cuFile library loadable,
    the nvidia-fs driver loaded (/proc/driver/nvidia-fs), and `path` on a local file system cuFile reads in GPUDirect
    mode (ext4, xfs). The first condition that fails is the reason; when all hold, the reason says the reader has no
    cuFile read path. Opens no device runtime."""
    import ctypes.util
    if not sys.platform.startswith("linux"):
        return DirectStorageStatus(False, False, f"GPUDirect Storage is a Linux facility; this is {sys.platform}")
    name = ctypes.util.find_library("cufile")
    if name is None:
        return DirectStorageStatus(False, False, "no cuFile library (libcufile) on the library path")
    try:
        ctypes.CDLL(name)
    except OSError as e:
        return DirectStorageStatus(False, False, f"the cuFile library {name} does not load ({e})")
    if not os.path.exists("/proc/driver/nvidia-fs"):
        return DirectStorageStatus(False, False, "the nvidia-fs driver is not loaded (/proc/driver/nvidia-fs absent): "
                                                 "cuFile would only read through the host")
    kind = _mount_type(os.fspath(path))
    if kind not in _GDS_FILE_SYSTEMS:
        return DirectStorageStatus(False, False, f"{os.fspath(path)} is on a {kind or 'unknown'} file system; cuFile "
                                                 f"reads in GPUDirect mode from {', '.join(_GDS_FILE_SYSTEMS)}")
    return DirectStorageStatus(True, False, "GPUDirect Storage is available, and this reader reads by positioned reads "
                                            "into page-locked slots: it has no cuFile read path")


_GDS_SAID: Dict[Optional[str], DirectStorageStatus] = {}


def _say_direct_storage(path: str) -> None:
    """The GPUDirect Storage status logged once per file system type of a staged load's files."""
    kind = _mount_type(path)
    if kind not in _GDS_SAID:
        _GDS_SAID[kind] = direct_storage_status(path)
        _log.info("direct read of %s: GPUDirect Storage not used: %s", path, _GDS_SAID[kind].reason)


# ----------------------------------------------------------------------------------------------------------------
# the card side: one object, so a test stands in a recording device


class _Card:
    """The calls a direct load makes on one card: page-locked staging memory, non-blocking uploads on the default
    stream, an ordering event per slot, the in-place bfloat16 narrowing, device bytes of a tensor's own, and whether
    the card draws on host memory (then its addresses are host addresses the reader writes)."""

    def __init__(self, index: int):
        from nbxtensor.memory.allocator import DeviceAllocator
        self.index, self._da = index, DeviceAllocator

    def unified(self) -> bool:
        from nbxtensor.backend.device_facts import host_shares_memory_with_device
        return bool(host_shares_memory_with_device())

    def select(self) -> None:
        from nbxtensor import device as _device
        _device.select(self.index)

    def pinned(self, nbytes: int) -> int:
        return self._da.malloc_host_pinned(nbytes)

    def free_pinned(self, ptr: int) -> None:
        self._da.free_host_pinned(ptr)

    def upload(self, dst: int, src: int, nbytes: int) -> None:
        self._da.memcpy_async(dst, src, nbytes, kind=1, stream=0)

    def record(self) -> int:
        ev = self._da.create_event(timing=False)
        self._da.record_event(ev, 0)
        return ev

    def wait(self, event: int) -> None:
        self._da.event_synchronize(event)
        self._da.destroy_event(event)

    def half_in_place(self, ptr: int, count: int) -> None:
        from nbxtensor.io.safetensors import half_in_place
        half_in_place(ptr, count, self.index)

    def alloc(self, nbytes: int) -> Tuple[int, object]:
        from nbxtensor.tensor import empty
        owner = empty((max(nbytes, 1),), DType.uint8, device=f"cuda:{self.index}")
        return owner.data_ptr(), owner


def _host_array(ptr: int, nbytes: int) -> np.ndarray:
    """A writable uint8 array over `nbytes` of host memory at `ptr` (a staging slot, a unified card's bytes)."""
    if nbytes == 0:
        return np.empty(0, np.uint8)
    return np.ctypeslib.as_array((ctypes.c_uint8 * nbytes).from_address(ptr))


class _Ring:
    """`slots` page-locked staging buffers of `size` bytes, taken in turn; a slot is handed out again only once the
    event recorded after its last copies has completed. `close` waits for every slot and gives the memory back."""

    def __init__(self, card, slots: int, size: int):
        self.card, self.size = card, size
        self.ptrs: List[int] = []
        try:
            for _ in range(slots):
                self.ptrs.append(card.pinned(size))
        except BaseException:
            self.close()
            raise
        self.done: List[Optional[int]] = [None] * slots
        self._next = 0

    def take(self) -> int:
        i, self._next = self._next, (self._next + 1) % len(self.ptrs)
        if self.done[i] is not None:
            self.card.wait(self.done[i])
            self.done[i] = None
        return i

    def view(self, i: int, nbytes: int) -> np.ndarray:
        if nbytes > self.size:
            raise ReadRefused(f"ZERO FALLBACK: {nbytes} bytes into a {self.size}-byte staging slot")
        return _host_array(self.ptrs[i], nbytes)

    def release(self, i: int) -> None:
        self.done[i] = self.card.record()

    def close(self) -> None:
        for i, ev in enumerate(getattr(self, "done", [])):
            if ev is not None:
                self.card.wait(ev)
                self.done[i] = None
        while self.ptrs:
            self.card.free_pinned(self.ptrs.pop())


# ----------------------------------------------------------------------------------------------------------------
# one file's load


@dataclass
class _Load:
    """One file's load: its open descriptor and layout, the held dtype of each key, the bound, the reader and the
    caller's read size."""
    fd: int
    layout: ShardLayout
    held: Dict[str, DType]
    bound: int
    reader: object
    chunk_bytes: int

    def stored(self, k: str) -> DType:
        return self.layout.dtype_of(k)

    def read(self, begin: int, end: int, out: Optional[np.ndarray] = None) -> np.ndarray:
        return self.reader.read_bytes(self.fd, begin, end - begin, out)


def _held_offset(ld: _Load, k: str, a: int) -> int:
    """The offset in `k`'s held bytes of its stored byte `a` (absolute in the file)."""
    e, stored = ld.layout.entries[k], ld.stored(k)
    return (a - e.begin) // dtype_size(stored) * dtype_size(ld.held[k])


def _held_nbytes(ld: _Load, k: str) -> int:
    return math.prod(ld.layout.entries[k].shape) * dtype_size(ld.held[k])


def _step(ld: _Load, keys: List[str], bound: int) -> int:
    """The stored bytes read at a time for `keys` converted on the host: `bound` over the largest widening among
    them, so a chunk's held bytes fit one slot of it. The bound is a multiple of READ_ALIGN and a widening at
    most 8, so the step is a multiple of every dtype's width: a cut at it from a tensor's start holds whole elements."""
    widen = max((max(1, dtype_size(ld.held[k]) // dtype_size(ld.stored(k))) for k in keys), default=1)
    return bound // widen


def _reads(ld: _Load, keys: List[str], step: int):
    """`(run, lo, hi)` of each read of `keys`: their runs, a lone tensor larger than `step` cut at it."""
    for run in coalesce(ld.layout, keys, step):
        for lo in range(run.begin, run.end, step):
            yield run, lo, min(lo + step, run.end)


def _host_reads(ld: _Load, keys: List[str], step: int):
    """`(run, lo, hi, bytes)` of each read of `keys` into ONE host buffer of the largest: the bytes are the next read's
    once the caller asks for it. A new buffer per read is new pages from the system each time, which costs more than
    the conversion."""
    reads = list(_reads(ld, keys, step))
    buf = np.empty(max((hi - lo for _, lo, hi in reads), default=0), np.uint8)
    for run, lo, hi in reads:
        yield run, lo, hi, ld.read(lo, hi, buf[:hi - lo])


def _chunk(ld: _Load, keys: List[str], lo: int, hi: int) -> List[Tuple[str, int, int, int, int]]:
    """`(key, a, b, o, o_end)` of each of `keys` with bytes in the chunk [lo, hi) of the file: its stored bytes [a, b)
    there (absolute in the file) and the bytes [o, o_end) of the held tensor they become."""
    out = []
    for k in keys:
        e = ld.layout.entries[k]
        a, b = max(e.begin, lo), min(e.end, hi)
        if a < b:
            out.append((k, a, b, _held_offset(ld, k, a), _held_offset(ld, k, b)))
    return out


def _convert_workers() -> int:
    """The threads of a load's host conversions: the processors offered to this process, never more than the library
    measured to gain (`safetensors._CONVERT_THREADS`), and never the disk reader's I/O width."""
    from nbxtensor.io.safetensors import _CONVERT_THREADS
    offered = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    return max(1, min(offered, _CONVERT_THREADS))


@contextlib.contextmanager
def _convert_pool(needed: bool):
    """Scoped `(workers, executor)` for host weight conversions, or None when no conversion runs or 1 core."""
    workers = _convert_workers() if needed else 1
    if workers < 2:
        yield None
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="nbx-conv") as pool:
        yield (workers, pool)


def _into_host_memory(ld: _Load, keys: List[str], dest: Callable[[str], np.ndarray]) -> None:
    """Every key's held bytes written into `dest(key)` (a writable uint8 array of its held size, in host-addressable
    memory): a tensor alone in its run and held as stored is read straight into it; the others are read into one host
    buffer and copied or converted from it, one read's conversions together. The two groups are read in runs apart:
    the kept ones at most the bound at a time, the converted ones at most `convert_read_bound`."""
    from nbxtensor.io.safetensors import _conversion, _convert_together
    kept = [k for k in keys if ld.held[k] == ld.stored(k)]
    converted = [k for k in keys if ld.held[k] != ld.stored(k)]
    shared = []
    for run in coalesce(ld.layout, kept, ld.bound):
        if len(run.keys) == 1:
            ld.read(run.begin, run.end, dest(run.keys[0]))
        else:
            shared += run.keys
    total = sum(ld.layout.entries[k].nbytes for k in converted)
    step = _step(ld, converted, convert_read_bound(ld.bound, ld.chunk_bytes, total))
    with _convert_pool(bool(converted)) as conv_io:
        for group, size, io in ((shared, ld.bound, None), (converted, step, conv_io)):
            for run, lo, hi, buf in _host_reads(ld, group, size):
                _convert_together([_conversion(buf[a - lo:b - lo], ld.stored(k), ld.held[k], dest(k)[o:o_end])
                                   for k, a, b, o, o_end in _chunk(ld, run.keys, lo, hi)], io)


def _host_views(ld: _Load, keys: List[str]) -> Dict[str, Tensor]:
    """The host target: tensors held as stored are views of their run's buffer; the others converted into bytes of
    their own. The two groups are read in runs apart."""
    kept = [k for k in keys if ld.held[k] == ld.stored(k)]
    converted = [k for k in keys if ld.held[k] != ld.stored(k)]
    out: Dict[str, Tensor] = {}
    for run in coalesce(ld.layout, kept, ld.bound):
        buf = ld.read(run.begin, run.end)
        for k in run.keys:
            e = ld.layout.entries[k]
            part = buf[e.begin - run.begin:e.end - run.begin]
            if part.ctypes.data % dtype_size(e.dtype):        # a view must start on an element: copied first
                part = part.copy()
            out[k] = Tensor(part.ctypes.data, e.shape, contiguous_strides(e.shape), e.dtype, "cpu", owns_data=False,
                            device_idx=0, base=part)
    own: Dict[str, np.ndarray] = {}

    def dest(k):
        if k not in own:
            own[k] = np.empty(_held_nbytes(ld, k), np.uint8)
        return own[k]

    _into_host_memory(ld, converted, dest)
    for k, arr in own.items():
        shape = ld.layout.entries[k].shape
        out[k] = Tensor(arr.ctypes.data, shape, contiguous_strides(shape), ld.held[k], "cpu", owns_data=False,
                        device_idx=0, base=arr)
    return out


def _staged(ld: _Load, keys: List[str], card, slots: int, dest: Callable[[str], int]) -> None:
    """A card with memory of its own: every key's held bytes landed at device address `dest(key)` through the ring
    (see the module's text). The ring is closed (every copy completed) before this returns."""
    from nbxtensor.io.safetensors import _conversion, _convert_together
    as_stored = [k for k in keys if ld.held[k] == ld.stored(k) or (ld.stored(k), ld.held[k]) in _ON_DEVICE]
    on_host = [k for k in keys if k not in set(as_stored)]
    ring = _Ring(card, slots, ld.bound)
    try:
        for run, lo, hi in _reads(ld, as_stored, ld.bound):
            i = ring.take()
            try:                    # the event after the slot's copies is recorded even when a call raises
                ld.read(lo, hi, ring.view(i, hi - lo))
                for k in run.keys:
                    e = ld.layout.entries[k]
                    a, b = max(e.begin, lo), min(e.end, hi)
                    if a < b:
                        dst = dest(k) + (a - e.begin)
                        card.upload(dst, ring.ptrs[i] + (a - lo), b - a)
                        if ld.held[k] != e.dtype:
                            card.half_in_place(dst, (b - a) // dtype_size(e.dtype))
            finally:
                ring.release(i)
        with _convert_pool(bool(on_host)) as conv_io:
            for run, lo, hi, buf in _host_reads(ld, on_host, _step(ld, on_host, ld.bound)):
                # the widest held dtype first: every tensor then starts on an element of its own dtype in the slot
                chunk = sorted(_chunk(ld, run.keys, lo, hi), key=lambda c: -dtype_size(ld.held[c[0]]))
                ends = list(itertools.accumulate(o_end - o for *_, o, o_end in chunk))
                i = ring.take()
                try:
                    slot = ring.view(i, ends[-1])
                    _convert_together([_conversion(buf[a - lo:b - lo], ld.stored(k), ld.held[k],
                                                   slot[end - (o_end - o):end])
                                       for (k, a, b, o, o_end), end in zip(chunk, ends)], conv_io)
                    for (k, _, _, o, o_end), end in zip(chunk, ends):
                        card.upload(dest(k) + o, ring.ptrs[i] + end - (o_end - o), o_end - o)
                finally:
                    ring.release(i)
    finally:
        ring.close()


def _to_card(ld: _Load, keys: List[str], card, slots: int, dest: Callable[[str], int]) -> None:
    """`keys` landed on `card` at `dest(key)`: through the ring, or, on a card that draws on host memory, straight
    into its bytes."""
    if card.unified():
        _into_host_memory(ld, keys, lambda k: _host_array(dest(k), _held_nbytes(ld, k)))
        return
    _say_direct_storage(ld.layout.path)
    _staged(ld, keys, card, slots, dest)


def _held_map(layout: ShardLayout, keys: List[str], hold_as: Optional[Callable[[DType], DType]]) -> Dict[str, DType]:
    """{key: held DType} of `keys` under `hold_as` (None: as stored), checked before any byte is read: a held dtype
    that is not a DType, and a (stored, held) pair the library cannot convert (`safetensors.convert_into`; each pair
    checked once, an empty tensor's included), are refused by name."""
    from nbxtensor.io.safetensors import _converter
    held, checked = {}, set()
    for k in keys:
        stored = layout.dtype_of(k)
        held[k] = stored if hold_as is None else hold_as(stored)
        if not isinstance(held[k], DType):
            raise ReadRefused(f"ZERO FALLBACK: hold_as({stored!r}) for {k!r} gave {held[k]!r}, not a DType")
        if (stored, held[k]) not in checked:
            try:
                _converter(stored, held[k])
            except ValueError as e:
                raise ReadRefused(f"ZERO FALLBACK: {layout.path} stores {k!r} as {stored!r}, to be held as "
                                  f"{held[k]!r}: the library has no conversion of that pair") from e
            checked.add((stored, held[k]))
    return held


def _open(path: str) -> int:
    return os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))


def read_safetensors(path, keys: Optional[Iterable[str]] = None, device: Union[str, int, object] = "cpu", *,
                     reader, chunk_bytes: int, slots: int,
                     hold_as: Optional[Callable[[DType], DType]] = None,
                     _card=None) -> Dict[str, Tensor]:
    """{key: Tensor on `device`} for the tensors of the safetensors file `path` named in `keys` (every tensor when
    None; a key the file lacks is not returned, so one key set may be handed to every file of a model), in sorted key
    order, read without mapping the file (see the module's text for the three paths).

    `device`: "cpu", or a card ("cuda:N", "hip:N", "metal:N", a `Device`, an ordinal). `reader`: the process's weight
    reader (`io.reader.Reader`; host conversions have threads of their own, `_convert_workers`). `chunk_bytes`: the read
    size, which caps a run and a staging slot (`read_bound`); `slots`: the staging ring's depth; both integers >= 1, the
    caller's (the library holds no default), refused by name otherwise. `hold_as(stored DType)`: the DType a tensor
    is held in (None: as stored); a pair the library cannot convert is refused by name. A card tensor owns its
    device bytes; a host tensor held as stored is a view of its run's read buffer."""
    from nbxtensor.device import Device
    path = os.fspath(path)
    _positive(slots, "a staging ring")
    layout = ShardLayout(path)
    want = set(layout.entries) if keys is None else set(keys)
    wanted = sorted(k for k in layout.entries if k in want)
    held = _held_map(layout, wanted, hold_as)
    bound = read_bound(max((layout.entries[k].nbytes for k in wanted), default=1), chunk_bytes)
    dev = device if isinstance(device, Device) else (
        Device("cuda", device) if isinstance(device, int) and not isinstance(device, bool) else Device.parse(device))
    fd = _open(path)
    try:
        ld = _Load(fd, layout, held, bound, reader, chunk_bytes)
        if dev.kind == "cpu":
            out = _host_views(ld, wanted)
        else:
            card = _Card(dev.index) if _card is None else _card
            card.select()
            owners: Dict[str, Tuple[int, object]] = {}

            def dest(k):
                if k not in owners:
                    owners[k] = card.alloc(_held_nbytes(ld, k))
                return owners[k][0]

            _to_card(ld, wanted, card, slots, dest)
            out = {}
            for k in wanted:
                e = layout.entries[k]
                ptr, owner = (owners[k] if k in owners else card.alloc(0))
                out[k] = Tensor(ptr, e.shape, contiguous_strides(e.shape), held[k], "cuda", owns_data=False,
                                device_idx=dev.index, base=owner)
    finally:
        os.close(fd)
    for k in wanted:                                       # an empty tensor has no bytes to read
        if k not in out:
            e = layout.entries[k]
            out[k] = Tensor(0, e.shape, contiguous_strides(e.shape), held[k], "cpu", owns_data=False, device_idx=0)
    return {k: out[k] for k in wanted}
