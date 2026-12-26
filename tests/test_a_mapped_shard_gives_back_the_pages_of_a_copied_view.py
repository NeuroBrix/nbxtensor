"""nbxtensor.io.mapped_shards: a shard is mapped once, a host view's span is noted, and after the copy the span's
page-aligned range is given back; a tensor over no noted span is refused by name.

What this test does if the code is wrong: the mapping cell fails when a shard is mapped twice; the give-back cell fails
when the range advised is not the page-aligned one around the span, or when the view is not found by its address
through another object over the same bytes; the refusal cell fails when a tensor over no noted span gives back
anything.
"""
from __future__ import annotations

import mmap
import subprocess
import sys

import numpy as np
import pytest

from nbxtensor.io import mapped_shards as MS


class _Host:
    """A host tensor stand-in: the address of its first byte, as every tensor of the library and of torch answers."""

    def __init__(self, address: int):
        self._address = address

    def data_ptr(self) -> int:
        return self._address


def _shard(tmp_path, head: int, nbytes: int) -> str:
    path = tmp_path / "shard.bin"
    path.write_bytes(b"\x00" * head + bytes(range(256)) * (nbytes // 256) + b"\x00" * 64)
    return str(path)


def test_a_shard_is_mapped_once_per_path(tmp_path):
    shard = _shard(tmp_path, 1000, 1024)
    maps = MS.ShardMaps(mmap.ACCESS_READ)
    assert maps.map(shard) is maps.map(shard) and len(maps) == 1


def test_the_span_s_page_aligned_range_is_given_back_through_any_object_over_its_bytes(tmp_path, monkeypatch):
    head, nbytes = 1000, 1024                                   # the span starts inside the first page
    shard = _shard(tmp_path, head, nbytes)
    maps = MS.ShardMaps(mmap.ACCESS_COPY)
    m = maps.map(shard)
    view = np.frombuffer(m, dtype=np.uint8, count=nbytes, offset=head)
    address = view.ctypes.data
    maps.note(_Host(address), shard, head, nbytes)
    advised = []
    real = MS.drop_pages
    monkeypatch.setattr(MS, "drop_pages", lambda mm, off, n: advised.append((mm is m, off, n)) or real(mm, off, n))
    start, length = maps.give_back(_Host(address))             # another object, the same first byte
    assert advised == [(True, head, nbytes)] and (start, length) == (0, head + nbytes)
    assert bytes(view[:4]) == bytes(range(4))                   # a private, never written mapping re-reads the file


def test_drop_pages_advises_the_page_aligned_range(tmp_path):
    shard = _shard(tmp_path, 2 * mmap.PAGESIZE, 1024)              # past the first page: the range starts at one
    with open(shard, "rb") as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
    page = mmap.PAGESIZE
    assert MS.drop_pages(m, page + 10, 100) == (page, 110)


def test_a_tensor_over_no_noted_span_is_refused_by_name():
    maps = MS.ShardMaps(mmap.ACCESS_READ)
    with pytest.raises(RuntimeError, match="no view of a mapped weight file"):
        maps.give_back(_Host(12345))


def test_can_drop_pages_reflects_mmap_madvise_and_madv_dontneed(monkeypatch):
    assert MS.can_drop_pages() is (hasattr(mmap.mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED"))
    monkeypatch.delattr(mmap, "MADV_DONTNEED", raising=False)
    assert MS.can_drop_pages() is False
    monkeypatch.undo()
    monkeypatch.setattr(mmap, "mmap", type("_NoMadviseMmap", (), {}))
    assert MS.can_drop_pages() is False


def test_drop_pages_delegates_to_can_drop_pages(tmp_path, monkeypatch):
    shard = _shard(tmp_path, 0, 256)
    with open(shard, "rb") as f:
        m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
    calls = []
    monkeypatch.setattr(MS, "can_drop_pages", lambda: calls.append(True) or False)
    with pytest.raises(RuntimeError, match="madvise/MADV_DONTNEED"):
        MS.drop_pages(m, 0, 16)
    assert calls == [True]


def test_shard_maps_no_cache_defaults_false_and_skips_advise(tmp_path, monkeypatch):
    shard = _shard(tmp_path, 0, 512)
    calls = []
    monkeypatch.setattr(MS, "advise_no_cache", lambda target, *a, **kw: calls.append(target) or True)
    maps = MS.ShardMaps(mmap.ACCESS_READ)
    assert maps.no_cache is False
    maps.map(shard)
    assert calls == []


def test_shard_maps_no_cache_true_advises_on_map_and_evicts_span_on_give_back(tmp_path, monkeypatch):
    shard = _shard(tmp_path, 0, 512)
    calls = []
    monkeypatch.setattr(MS, "advise_no_cache", lambda target, *a, **kw: calls.append((type(target), a)) or True)
    maps = MS.ShardMaps(mmap.ACCESS_READ, no_cache=True)
    assert maps.no_cache is True
    m1 = maps.map(shard)
    m2 = maps.map(shard)
    assert m1 is m2
    assert calls == [(str, ())]
    view = np.frombuffer(m1, dtype=np.uint8, count=256, offset=0)
    maps.note(_Host(view.ctypes.data), shard, 0, 256)
    start, length = maps.give_back(_Host(view.ctypes.data))
    assert calls == [(str, ()), (str, (start, length))]


def test_shard_maps_no_cache_true_evicts_real_page_cache_residency():
    import ctypes
    import ctypes.util
    import os
    import sys
    import tempfile

    if sys.platform not in ("linux", "darwin"):
        pytest.skip("POSIX mincore residency test (linux/darwin)")
    libc_name = ctypes.util.find_library("c")
    if not libc_name:
        pytest.skip("libc not found")
    libc = ctypes.CDLL(libc_name, use_errno=True)
    if not hasattr(libc, "mincore"):
        pytest.skip("libc.mincore unavailable")
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    libc.mincore.restype = ctypes.c_int

    nbytes = 1 << 20
    npages = (nbytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    if sys.platform == "darwin":
        backing_dir = "/tmp"
    elif os.path.isdir("/var/tmp") and os.access("/var/tmp", os.W_OK):
        backing_dir = "/var/tmp"
    else:
        pytest.skip("disk-backed /var/tmp unavailable on Linux")

    def make_synced_shard() -> tempfile.NamedTemporaryFile:
        tf = tempfile.NamedTemporaryFile(dir=backing_dir, prefix="nbxtensor_residency_", suffix=".bin")
        tf.write(os.urandom(nbytes))
        tf.flush()
        os.fsync(tf.fileno())
        return tf

    def resident_pages(shard_path: str) -> int:
        with open(shard_path, "rb") as rf:
            rm = mmap.mmap(rf.fileno(), 0, access=mmap.ACCESS_READ)
            rview = np.frombuffer(rm, dtype=np.uint8)
            vec = (ctypes.c_ubyte * npages)()
            rc = libc.mincore(rview.ctypes.data, nbytes, vec)
            assert rc == 0, f"mincore failed errno={ctypes.get_errno()}"
            count = sum(1 for b in vec if (b & 1))
            del rview
            rm.close()
            return count

    with make_synced_shard() as tf_cached, make_synced_shard() as tf_uncached:
        # Baseline: no_cache=False leaves touched pages in the page cache after give_back.
        maps_cached = MS.ShardMaps(mmap.ACCESS_READ, no_cache=False)
        m_cached = maps_cached.map(tf_cached.name)
        v_cached = np.frombuffer(m_cached, dtype=np.uint8, count=nbytes, offset=0)
        _ = int(v_cached[::mmap.PAGESIZE].sum())
        maps_cached.note(_Host(v_cached.ctypes.data), tf_cached.name, 0, nbytes)
        maps_cached.give_back(_Host(v_cached.ctypes.data))
        assert resident_pages(tf_cached.name) > 0

        # With no_cache=True: give_back evicts the span's pages from the kernel page cache.
        maps_uncached = MS.ShardMaps(mmap.ACCESS_READ, no_cache=True)
        m_uncached = maps_uncached.map(tf_uncached.name)
        v_uncached = np.frombuffer(m_uncached, dtype=np.uint8, count=nbytes, offset=0)
        _ = int(v_uncached[::mmap.PAGESIZE].sum())
        assert resident_pages(tf_uncached.name) > 0
        maps_uncached.note(_Host(v_uncached.ctypes.data), tf_uncached.name, 0, nbytes)
        maps_uncached.give_back(_Host(v_uncached.ctypes.data))
        assert resident_pages(tf_uncached.name) == 0


def test_advise_no_cache_uses_f_nocache_on_darwin_and_strict_raises_for_read_rate(monkeypatch):
    import sys
    import types
    from nbxtensor.io import read_rate as RR

    recorded = []
    fake_fcntl = types.SimpleNamespace(F_NOCACHE=48, fcntl=lambda fd, cmd, arg: recorded.append((fd, cmd, arg)))
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setitem(sys.modules, "fcntl", fake_fcntl)
    assert MS.advise_no_cache(7) is True
    assert recorded == [(7, 48, 1)]

    def _boom(*_a):
        raise OSError("unsupported")

    monkeypatch.setattr(fake_fcntl, "fcntl", _boom)
    assert MS.advise_no_cache(7) is False
    with pytest.raises(OSError, match="unsupported"):
        MS.advise_no_cache(7, strict=True)
    with pytest.raises(OSError, match="unsupported"):
        RR._no_cache(7)


def test_advise_no_cache_uses_posix_fadvise_on_linux_and_refuses_access_copy_mmap(tmp_path, monkeypatch):
    import os
    import sys

    fadvise_calls = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "posix_fadvise", lambda fd, off, ln, adv: fadvise_calls.append((fd, off, ln, adv)), raising=False)
    monkeypatch.setattr(os, "POSIX_FADV_DONTNEED", 4, raising=False)

    assert MS.advise_no_cache(9, 128, 256) is True
    assert fadvise_calls == [(9, 128, 256, 4)]

    shard = _shard(tmp_path, 0, 512)
    fadvise_calls.clear()
    assert MS.advise_no_cache(tmp_path / "shard.bin") is True
    assert len(fadvise_calls) == 1 and fadvise_calls[0][1:] == (0, 0, 4)

    with open(shard, "rb") as f:
        m_ro = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        assert MS.advise_no_cache(m_ro) is (hasattr(mmap.mmap, "madvise") and hasattr(mmap, "MADV_DONTNEED"))
        m_ro.close()

    with open(shard, "rb") as f:
        m_cow = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
        with pytest.raises(ValueError, match="ACCESS_COPY"):
            MS.advise_no_cache(m_cow)
        m_cow.close()


def test_advise_no_cache_is_exported_from_nbxtensor_io_without_torch():
    from nbxtensor.io import ShardMaps, advise_no_cache

    assert ShardMaps is MS.ShardMaps
    assert advise_no_cache is MS.advise_no_cache
    # What this import brings is read in a process of its own: in this one, any test may have imported torch before.
    seen = subprocess.run([sys.executable, "-c", "import sys; from nbxtensor.io import ShardMaps, advise_no_cache; "
                                                 "print('nbxtensor.io' in sys.modules, 'torch' in sys.modules)"],
                          capture_output=True, text=True)
    assert seen.stdout.split() == ["True", "False"], seen.stderr


def test_shard_maps_one_shot_give_back_forget_releases_spans_and_pops_on_error(tmp_path, monkeypatch):
    shard = _shard(tmp_path, 0, mmap.PAGESIZE * 2)
    maps = MS.ShardMaps(mmap.ACCESS_READ, no_cache=False)

    # Default give_back keeps the span so repeated give_back calls succeed
    v_keep = _Host(1001)
    maps.note(v_keep, shard, 0, mmap.PAGESIZE)
    maps.give_back(v_keep)
    maps.give_back(v_keep)

    # give_back(view, forget=True) drops each span record so a second give_back is refused by name
    for i in range(5):
        v = _Host(2000 + i)
        maps.note(v, shard, 0, mmap.PAGESIZE)
        maps.give_back(v, forget=True)
        with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
            maps.give_back(v)

    # Finally path: if drop_pages raises under forget=True, the span record is still removed
    v_err = _Host(3001)
    maps.note(v_err, shard, 0, mmap.PAGESIZE)
    monkeypatch.setattr(MS, "drop_pages", lambda *_a: (_ for _ in ()).throw(OSError("madvise failed")))
    with pytest.raises(OSError, match="madvise failed"):
        maps.give_back(v_err, forget=True)
    with pytest.raises(RuntimeError, match="ZERO FALLBACK"):
        maps.give_back(v_err)
