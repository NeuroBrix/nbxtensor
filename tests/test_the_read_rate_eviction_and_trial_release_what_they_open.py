"""`io.read_rate`: the cache eviction checks its mapping and always unmaps it; a trial closes every descriptor it
opened, whatever fails, and stops on a read that returns nothing.

What each test would do if the code were wrong: a failed mmap (MAP_FAILED) goes on to msync the failure address and
reports msync, not mmap (red); a failing msync leaves the mapping mapped (red); a trial that fails while opening its
files leaks the descriptors opened before the failure (red); a file shorter than its pieces makes the trial loop
forever on zero-byte reads (red, cut short here by a counter)."""
import ctypes
import ctypes.util
import os

import pytest

import nbxtensor.io.safetensors as st
from nbxtensor.io import read_rate as rr

MAP_FAILED = ctypes.c_void_p(-1).value


class _FakeLibc:
    def __init__(self, mmap_ret, msync_ret):
        self.calls, self._mmap, self._msync = [], mmap_ret, msync_ret

        class _Fn:
            def __init__(fn, name, ret):
                fn.name, fn.ret, fn.restype, fn.argtypes = name, ret, None, None

            def __call__(fn, *args):
                self.calls.append(fn.name)
                return fn.ret
        self.mmap, self.msync, self.munmap = _Fn("mmap", mmap_ret), _Fn("msync", msync_ret), _Fn("munmap", 0)


@pytest.fixture
def darwin_libc(monkeypatch):
    def install(mmap_ret, msync_ret):
        libc = _FakeLibc(mmap_ret, msync_ret)
        monkeypatch.setattr(rr.sys, "platform", "darwin")
        monkeypatch.setattr(ctypes, "CDLL", lambda *a, **k: libc)
        monkeypatch.setattr(ctypes.util, "find_library", lambda name: "libc", raising=False)
        return libc
    return install


def test_a_failed_mapping_is_reported_as_mmap_and_never_synced(tmp_path, darwin_libc):
    p = tmp_path / "w.bin"
    p.write_bytes(b"x" * 4096)
    libc = darwin_libc(MAP_FAILED, 0)
    with pytest.raises(OSError, match="mmap"):
        rr._evict(str(p), 4096)
    assert libc.calls == ["mmap"]


def test_a_failing_msync_still_unmaps(tmp_path, darwin_libc):
    p = tmp_path / "w.bin"
    p.write_bytes(b"x" * 4096)
    libc = darwin_libc(0x10000, -1)
    with pytest.raises(OSError, match="msync"):
        rr._evict(str(p), 4096)
    assert libc.calls == ["mmap", "msync", "munmap"]


def test_a_trial_that_fails_while_opening_closes_what_it_opened(tmp_path, monkeypatch):
    files = []
    for i in range(3):
        f = tmp_path / f"s{i}.bin"
        f.write_bytes(b"x" * 1024)
        files.append(str(f))
    seen = []

    def no_cache(fd):
        seen.append(fd)
        if len(seen) == 2:
            raise OSError("refused")
    monkeypatch.setattr(rr, "_evict", lambda path, size: None)
    monkeypatch.setattr(rr, "_no_cache", no_cache)
    with pytest.raises(OSError, match="refused"):
        rr.trial([(p, 0, 1024) for p in files], 1)
    for fd in seen:
        with pytest.raises(OSError):
            os.fstat(fd)


def test_a_read_that_returns_nothing_ends_the_piece(tmp_path, monkeypatch):
    f = tmp_path / "short.bin"
    f.write_bytes(b"x" * 1024)
    calls = []

    def empty_read(fd, view, offset):
        calls.append(offset)
        if len(calls) > 50:
            raise RuntimeError("the trial loops on zero-byte reads")
        return 0
    monkeypatch.setattr(rr, "_evict", lambda path, size: None)
    monkeypatch.setattr(st, "_read_at", empty_read)
    assert rr.trial([(str(f), 0, 4096)], 1) == 0.0
