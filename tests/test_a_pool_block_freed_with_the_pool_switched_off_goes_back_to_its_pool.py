"""A block the pool handed out goes back to the pool when it is freed, whatever the pool switch says at that moment.

The free path chose by the switch in force: with `_pool_enabled` False, a pool block was handed to the driver alone.
The driver refuses a block that is not its segment's base (rc 3, "cudaFree rc=3 ... sticky async error", the pool's
bookkeeping keeping a block that no longer frees), and RELEASES THE WHOLE SEGMENT for the block that is its base, while
the segment's other blocks are still live and still listed. The next write to one of them reaches memory that is gone.
Mac M4 Pro, 2026-11-19: the library suite segfaulted 3 runs of 3 in `Tensor.from_numpy` (a memmove at
metal_device.py:588) right after a test fixture that empties the pool and switches it off (`_no_pool`); its 30 refused
frees were all blocks earlier tests had taken from the pool.

What this test would do if the code were wrong: the child process writes into a live block of a segment the driver
has already released (a segfault, or the bytes not read back), or logs "[NBX-CUDA-ERROR]" for the base or the block.

The fixture's first step, `release_cached()` with no device named, must empty the pool of every device it holds: with
the native pool (`shared_native`) the Python free index stays empty, and the flush walked that index alone, so it
returned nothing and left every parked segment parked (Mac M4 Pro, 2026-12-13). The second test pins it."""
import subprocess
import sys
import textwrap

import pytest


pytestmark = pytest.mark.usefixtures("needs_device")

CHILD = textwrap.dedent("""
    import numpy as np
    from nbxtensor.memory.allocator import DeviceAllocator as DA
    DA.set_device(0)
    DA._maybe_init_pool()
    DA._pool_enabled = True
    a, b = DA.alloc_device(4096), DA.alloc_device(4096)
    # the driver's segments, base -> bytes, whichever pool holds the blocks (the Python index or the native one)
    segments = DA._range_size
    base, other = (a, b) if a in segments else (b, a)
    assert base in segments and other not in segments and base < other < base + segments[base], \
        "the two blocks are not one segment's"
    # what a test fixture does to measure with the pool off: empty it, switch it off, then a live block is freed
    DA.release_cached()
    DA._pool_enabled = False
    DA.free_device(base)
    DA._pool_enabled = True
    host = np.arange(1024, dtype=np.float32)
    DA.memcpy(other, host.ctypes.data, host.nbytes, kind=1)
    back = np.empty_like(host)
    DA.memcpy(back.ctypes.data, other, host.nbytes, kind=2)
    assert (back == host).all(), "the live block of the segment did not keep its bytes"
    DA.free_device(other)
    print("child done")
""")


def test_a_pool_block_freed_with_the_pool_switched_off_goes_back_to_its_pool():
    r = subprocess.run([sys.executable, "-c", CHILD], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"rc {r.returncode}\n{r.stderr[-3000:]}"
    assert "child done" in r.stdout
    assert "[NBX-CUDA-ERROR]" not in r.stderr, r.stderr[-3000:]


RELEASE_CHILD = textwrap.dedent("""
    from nbxtensor.memory.allocator import DeviceAllocator as DA
    DA.set_device(0)
    DA._maybe_init_pool()
    DA._pool_enabled = True
    dev = DA.get_device()
    DA.free_device(DA.alloc_device(4096))        # one segment, wholly free, parked
    parked = DA._POOL.cached.get(dev, 0)
    assert parked > 0, "nothing parked: the pool did not keep the freed segment"
    freed = DA.release_cached()                  # no device named: every device the pool holds
    assert freed == parked, f"release_cached() gave back {freed} of {parked} parked bytes"
    assert DA._POOL.cached.get(dev, 0) == 0, "a segment stayed parked after release_cached()"
    print("child done")
""")


def test_release_cached_with_no_device_named_empties_every_device_the_pool_holds():
    r = subprocess.run([sys.executable, "-c", RELEASE_CHILD], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"rc {r.returncode}\n{r.stderr[-3000:]}"
    assert "child done" in r.stdout
