"""How this process's host memory is allocated: two process-wide switches, each set once.

A weight loader's large temporaries (read and cast buffers) are host arrays. Two allocator behaviours decide what they
cost:

* `set_mmap_threshold(nbytes)` — glibc serves a block at least this large by its own mmap, so it goes back to the OS
  the moment it is freed. With glibc's dynamic threshold a freed block raises the threshold and the next ones stay in
  the heap, held by the process long after the load.
* `set_huge_pages(enabled)` — whether numpy's large arrays may ask for transparent huge pages (madvise). On a
  fragmented host that request compacts memory synchronously, inside the allocation.

The values are the caller's (its configuration); this module only applies them. Each is set ONCE per process: a
second call with the same value returns it, a second call with another value is refused by name, because the first
already shaped every allocation made since.
"""
from __future__ import annotations

import platform
from typing import Optional

__all__ = ["set_mmap_threshold", "set_huge_pages", "HostSwitchAlreadySet"]

#: glibc <malloc.h>: the mallopt parameter of the mmap threshold.
_M_MMAP_THRESHOLD = -3

_set: dict = {}


class HostSwitchAlreadySet(RuntimeError):
    """A process-wide host switch was set once already, to another value."""


def _once(name: str, value):
    """True when `name` is still to be applied; the value it holds when it is the same; a refusal otherwise."""
    if name not in _set:
        return True
    if _set[name] != value:
        raise HostSwitchAlreadySet(
            f"{name} is set once per process: it holds {_set[name]!r} and {value!r} was asked; every host "
            f"allocation since the first call was shaped by the first value")
    return False


def set_mmap_threshold(nbytes: int) -> Optional[int]:
    """Pin glibc's mmap threshold to `nbytes` for this process. Returns `nbytes`, or None where the C library is not
    glibc (macOS, musl, Windows): there is no such threshold, and nothing is done. Refuses a value below 1 and a
    threshold glibc refuses."""
    if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 1:
        raise ValueError(f"set_mmap_threshold: a byte count >= 1 is needed, got {nbytes!r}")
    if not _once("mmap_threshold", nbytes):
        return _set["mmap_threshold"] if platform.libc_ver()[0] == "glibc" else None
    _set["mmap_threshold"] = nbytes
    if platform.libc_ver()[0] != "glibc":
        return None
    import ctypes
    import ctypes.util
    if ctypes.CDLL(ctypes.util.find_library("c")).mallopt(_M_MMAP_THRESHOLD, nbytes) != 1:
        raise RuntimeError(f"mallopt(M_MMAP_THRESHOLD, {nbytes}) refused by glibc")
    return nbytes


def set_huge_pages(enabled: bool) -> bool:
    """Whether numpy's large host arrays may ask for transparent huge pages, for this process (numpy's own switch, the
    in-process form of NUMPY_MADVISE_HUGEPAGE). Returns `enabled`. Where numpy never madvises (not Linux) it changes
    nothing."""
    if not isinstance(enabled, bool):
        raise ValueError(f"set_huge_pages: True or False is needed, got {enabled!r}")
    if not _once("huge_pages", enabled):
        return enabled
    _set["huge_pages"] = enabled
    import numpy as np
    # the same numpy function, in numpy 2's private package and numpy 1's
    _ma = np._core.multiarray if hasattr(np, "_core") else np.core.multiarray
    _ma._set_madvise_hugepage(enabled)
    return enabled
