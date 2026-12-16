"""Weight files mapped once each, the host views over spans inside them, and the pages a view's span gives back.

A server that keeps some weights in their files (routed experts on a unified device) maps each shard once and builds
host views over the stored bytes; nothing is read until a copy touches the pages. Once a view's bytes sit in a device
slot, its span's pages are given back to the kernel (`madvise(MADV_DONTNEED)` over the page-aligned range): a private,
never written mapping re-reads the file on the next touch, and the copy's pages no longer count against the machine
(the reference Apple Silicon host, 2026-10-14, a 30B mixture of experts with 55 GB of mapped experts: the process flat at 8.6 GB while free
memory fell and swap grew 7 GB, until the pages were given back).

A view is found by the address of its first byte: whoever copies it may hand back the same bytes through another
tensor object, never other bytes.
"""
from __future__ import annotations

import mmap
import os
import sys
from typing import Dict, Tuple, Union


_DARWIN_F_NOCACHE = 48  # <sys/fcntl.h> F_NOCACHE on macOS


def can_drop_pages() -> bool:
    """Whether this OS and Python mmap module can advise the kernel to reclaim mapped file pages
    (`mmap.mmap.madvise(mmap.MADV_DONTNEED)`)."""
    return hasattr(mmap.mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED")


def _msync_invalidate(fd: int, offset: int = 0, length: int = 0, *, strict: bool = False) -> bool:
    """Evict file-backed pages in `[offset, offset + length)` on macOS via `msync(MS_INVALIDATE)`."""
    import ctypes
    import ctypes.util

    libc_name = ctypes.util.find_library("c")
    if not libc_name:
        return False
    libc = ctypes.CDLL(libc_name, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_longlong]
    libc.msync.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

    file_size = os.fstat(fd).st_size
    if file_size <= 0:
        return True
    start = offset - offset % mmap.PAGESIZE
    end = file_size if length <= 0 else min(file_size, offset + length)
    span = end - start
    if span <= 0:
        return True
    addr = libc.mmap(None, span, 1, 1, fd, start)  # PROT_READ=1, MAP_SHARED=1
    if addr in (None, ctypes.c_void_p(-1).value):
        if strict:
            raise OSError(ctypes.get_errno(), f"mmap fd={fd}")
        return False
    try:
        if libc.msync(addr, span, 2) != 0:  # MS_INVALIDATE=2
            if strict:
                raise OSError(ctypes.get_errno(), f"msync(MS_INVALIDATE) fd={fd}")
            return False
        return True
    finally:
        libc.munmap(addr, span)


def _advise_fd_no_cache(fd: int, offset: int = 0, length: int = 0, *, strict: bool = False) -> bool:
    """Best-effort kernel cache-bypass hint on an open file descriptor (`F_NOCACHE` on macOS, `posix_fadvise` on POSIX)."""
    try:
        if sys.platform == "darwin":
            import fcntl
            fcntl.fcntl(fd, getattr(fcntl, "F_NOCACHE", _DARWIN_F_NOCACHE), 1)
            return True
        if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
            return True
    except (OSError, AttributeError):
        if strict:
            raise
        return False
    return False


def advise_no_cache(
    target: Union[int, str, os.PathLike[str], mmap.mmap, object],
    offset: int = 0,
    length: int = 0,
    *,
    strict: bool = False,
) -> bool:
    """Advise the kernel not to retain cached pages for `target`: a path evicts cached pages (`msync(MS_INVALIDATE)` on
    macOS, `posix_fadvise(POSIX_FADV_DONTNEED)` elsewhere); an fd or file-like sets `F_NOCACHE` on macOS (reads skip
    the cache) or `posix_fadvise` elsewhere; a read-only `mmap.mmap` runs `MADV_DONTNEED` (refuses writable/`ACCESS_COPY`)."""
    if isinstance(target, mmap.mmap):
        with memoryview(target) as mv:
            if not mv.readonly:
                raise ValueError(
                    "advise_no_cache refuses writable/ACCESS_COPY mmap mappings because MADV_DONTNEED silently "
                    "discards private writes"
                )
        if not can_drop_pages():
            return False
        try:
            if length > 0:
                start = offset - offset % mmap.PAGESIZE
                span = (offset + length) - start
                target.madvise(mmap.MADV_DONTNEED, start, span)
            else:
                target.madvise(mmap.MADV_DONTNEED)
            return True
        except OSError:
            if strict:
                raise
            return False
    if isinstance(target, (str, os.PathLike)):
        fd = os.open(os.fspath(target), os.O_RDONLY)
        try:
            if sys.platform == "darwin":
                return _msync_invalidate(fd, offset, length, strict=strict)
            return _advise_fd_no_cache(fd, offset, length, strict=strict)
        finally:
            os.close(fd)
    if isinstance(target, int) and not isinstance(target, bool):
        return _advise_fd_no_cache(target, offset, length, strict=strict)
    if hasattr(target, "fileno"):
        return _advise_fd_no_cache(int(target.fileno()), offset, length, strict=strict)
    raise TypeError(f"advise_no_cache expected fd, path, file-like, or mmap.mmap, got {type(target).__name__}")


def drop_pages(m: mmap.mmap, offset: int, nbytes: int) -> Tuple[int, int]:
    """The page-aligned range around `nbytes` at `offset` in the mapping given back to the kernel; returns (start,
    length). A platform whose mmap cannot advise is refused by name, never left to swap."""
    if not can_drop_pages():
        raise RuntimeError("ZERO FALLBACK: this platform's mmap carries no madvise/MADV_DONTNEED - a mapped weight's "
                           "pages cannot be given back after a copy")
    start = offset - offset % mmap.PAGESIZE
    length = (offset + nbytes) - start
    m.madvise(mmap.MADV_DONTNEED, start, length)
    return start, length


class ShardMaps:
    """Each shard mapped once for the views' lifetime, and the spans its views were built over."""

    def __init__(self, access: int = mmap.ACCESS_COPY, no_cache: bool = False):
        # ACCESS_COPY (private, copy-on-write, never written) where the views must be writable objects (a torch
        # tensor over the buffer); ACCESS_READ (shared, read-only) where the GPU reads the pages in place: a no-copy
        # Metal buffer over a PRIVATE mapping made copy-on-write copies of every page it bound (8 GB bound in 5.5 MB
        # pieces: the compressor 0.3 -> 11.7 GB; the same over a read-only mapping: flat, the reference Apple Silicon host 2026-10-20)
        self._maps: Dict[str, mmap.mmap] = {}
        self._access = access
        self._no_cache = bool(no_cache)
        self._spans: Dict[int, Tuple[mmap.mmap, int, int, str]] = {}

    @property
    def no_cache(self) -> bool:
        """Whether mapped shards drop cached file pages at map time and evict span pages from the page cache on `give_back`."""
        return self._no_cache

    def map(self, shard: str) -> mmap.mmap:
        m = self._maps.get(shard)
        if m is None:
            if self._no_cache:
                advise_no_cache(shard)
            with open(shard, "rb") as f:
                m = mmap.mmap(f.fileno(), 0, access=self._access)
            self._maps[shard] = m
        return m

    def __len__(self) -> int:
        return len(self._maps)

    def note(self, view, shard: str, offset: int, nbytes: int) -> None:
        """`view` (any tensor with `data_ptr()`) is over `nbytes` at `offset` in `shard`: its pages can be given back."""
        self._spans[int(view.data_ptr())] = (self.map(shard), int(offset), int(nbytes), shard)

    def forget(self, view) -> bool:
        """Remove the noted span record for `view`. Returns True if a span was removed, False otherwise."""
        return self._spans.pop(int(view.data_ptr()), None) is not None

    def give_back(self, view, *, forget: bool = False) -> Tuple[int, int]:
        """The pages of the span `view` was noted over, given back (`drop_pages`, plus `advise_no_cache` on the file
        when `no_cache=True`). When `forget=True`, the noted span record is also removed so one-shot streaming views
        do not accumulate entries. A tensor over no noted span is refused by name."""
        key = int(view.data_ptr())
        span = self._spans.get(key)
        if span is None:
            raise RuntimeError("ZERO FALLBACK: a copied host tensor is no view of a mapped weight file - nothing to "
                               "give back, and nothing should have been copied from it")
        m, offset, nbytes, shard = span
        try:
            start, length = drop_pages(m, offset, nbytes)
            if self._no_cache:
                advise_no_cache(shard, start, length)
            return start, length
        finally:
            if forget:
                self._spans.pop(key, None)


__all__ = ["ShardMaps", "advise_no_cache", "can_drop_pages", "drop_pages"]
