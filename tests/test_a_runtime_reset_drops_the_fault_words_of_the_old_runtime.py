"""On Metal, `reset_runtime_for_tests` drops the runtime and every fault word bound to it: an armed kernel launched
after the reset binds a fresh word, allocated by the new runtime, and an index out of range is still refused by name.

Before (the reference Apple Silicon host, 2026-11-24): the reset cleared the allocator pool, the shape/stride cache, the launcher's and the
driver's caches, but not `faults._FAULT_BUFFERS`. The one-word status buffer an armed kernel binds stayed the one the
old runtime's allocator handed out, so the first armed launch after the reset (an embedding, an index_select)
handed a dead runtime's address to the new one (refused: "lies in no allocation of this Metal runtime"). The
per-kernel status block of the device assert (`metal_dispatch._ASSERT_BLOCKS`) was kept the same way. The engine's suite cured it on its side, clearing the cache by hand
after each reset (its order-leak hand-in); the cache and the runtime have one lifetime, so the reset clears it.

What this test does if the code is wrong:
- the cache cell fails when a fault word armed before the reset is still in `_FAULT_BUFFERS` after it;
- the launch cell fails when an embedding after the reset binds the old word, returns a wrong row, or lets an
  out-of-range id through without a refusal by name (the device assert's status block, also of the dropped
  runtime before the fix, or the fault word).

Run: python -m pytest tests/test_a_runtime_reset_drops_the_fault_words_of_the_old_runtime.py
"""
import sys

import numpy as np
import pytest

if sys.platform != "darwin":
    pytest.skip("Metal only", allow_module_level=True)
pytest.importorskip("triton")

from nbxtensor.backend import faults  # noqa: E402
from nbxtensor.backend import metal_device  # noqa: E402
from nbxtensor.memory.allocator import DeviceAllocator as DA  # noqa: E402
from nbxtensor._impl.ops import index_wrappers as IW  # noqa: E402
from nbxtensor.tensor import Tensor  # noqa: E402


def _embedding(ids):
    weight = np.arange(4 * 8, dtype=np.float32).reshape(4, 8)
    out = IW.embedding(Tensor.from_numpy(weight), Tensor.from_numpy(np.asarray(ids, dtype=np.int64)))
    DA.stream_synchronize(0)
    return weight, out


def test_the_reset_leaves_no_fault_word_of_the_old_runtime():
    old = faults.device_fault_buffer(0)
    old_ptr = old.data_ptr()
    metal_device.reset_runtime_for_tests()
    left = {i: b.data_ptr() for i, b in faults._FAULT_BUFFERS.items()}
    assert not any(b is old for b in faults._FAULT_BUFFERS.values()), (
        f"the fault word 0x{old_ptr:x} of the dropped runtime is still cached after the reset: {left}")


def test_an_armed_launch_after_the_reset_binds_a_fresh_word_and_still_refuses():
    _embedding([0, 1])                                  # arms the channel under the first runtime
    old = faults._FAULT_BUFFERS.get(0)
    metal_device.reset_runtime_for_tests()

    weight, out = _embedding([3, 0, 2])
    fresh = faults._FAULT_BUFFERS.get(0)
    assert fresh is not None and fresh is not old, "the armed launch after the reset did not bind a fresh fault word"
    np.testing.assert_array_equal(out.numpy(), weight[[3, 0, 2]])

    with pytest.raises(RuntimeError, match="index out of range"):
        _, bad = _embedding([1, 9])
        bad.numpy()
        faults.check_device_faults()


def test_the_reset_leaves_no_attention_bias_of_the_old_runtime():
    """The attention bias caches hold device tensors keyed by shape: kept across the reset, the next attention at a
    cached shape bound an address of the dropped runtime and was refused by name."""
    from nbxtensor._impl.ops import elementwise_wrappers as EW
    from nbxtensor.dtype.nbx_dtype import DType
    EW._get_zero_bias(0, 4, 8, DType.float32)
    EW._get_causal_bias(0, 4, 8, DType.float32)
    assert EW._zero_bias_cache and EW._causal_bias_cache, "the attention bias caches were not filled"
    metal_device.reset_runtime_for_tests()
    assert not EW._zero_bias_cache and not EW._causal_bias_cache, (
        f"the reset left {len(EW._zero_bias_cache)} zero and {len(EW._causal_bias_cache)} causal biases of the "
        f"dropped runtime cached")


def test_the_native_fast_paths_encode_on_the_new_runtime_after_the_reset():
    """The native fast paths keep the Metal runtime whose encoder they write into (`launcher._METAL_RT`, and the
    dim-0 cat's `functional.creation._CAT_METAL_RT`): kept across the reset, an op after it was encoded on the dead
    runtime's encoder, never committed, and its output read as zeros or stale bytes."""
    import nbxtensor as nt
    from nbxtensor.backend import launcher
    from nbxtensor.functional import creation
    rng = np.random.default_rng(3)
    a_h, b_h = rng.standard_normal((16, 32)).astype(np.float32), rng.standard_normal((32, 8)).astype(np.float32)

    def up(h):
        return Tensor.from_numpy(h).to_device(0)
    nt.matmul(up(a_h), up(b_h)).numpy()
    nt.functional.cat([up(a_h), up(a_h)], 0).numpy()
    metal_device.reset_runtime_for_tests()
    assert launcher._METAL_RT is None and creation._CAT_METAL_RT is None, "the reset kept the dropped runtime"
    np.testing.assert_allclose(nt.matmul(up(a_h), up(b_h)).numpy(), a_h @ b_h, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(nt.functional.cat([up(a_h), up(b_h.T)], 0).numpy(), np.concatenate([a_h, b_h.T]))
