"""A KV page offloaded to the host tier and restored comes back bit-exact, every layer's K and V, into the same pool
addresses; the other pages are untouched. On the machine's accelerator (Metal or CUDA), pageable and pinned host pages."""
import nbxtensor.tensor as _nt
import numpy as np
import pytest

from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.memory.kv_host_pages import HostPages, offload, restore
from nbxtensor.tensor import Tensor

LAYERS, PAGES, HEADS, TOKENS, DK, DV = 3, 6, 2, 16, 64, 32


def _accelerator():
    try:
        DeviceAllocator.set_device(0)
        _nt.zeros((1,), dtype=DType.float16, device="cuda:0")
    except Exception as e:                                  # no accelerator: a card-less machine
        pytest.skip(f"no accelerator: {e}")


def _pools(rng, d):
    return [Tensor.from_numpy(rng.standard_normal((PAGES, HEADS, TOKENS, d)).astype(np.float16)) for _ in range(LAYERS)]


@pytest.mark.parametrize("pinned", [False, True])
def test_a_page_round_trips_bit_exact_into_the_same_addresses(pinned):
    _accelerator()
    rng = np.random.default_rng(7)
    k, v = _pools(rng, DK), _pools(rng, DV)
    before_k, before_v = [p.numpy().copy() for p in k], [p.numpy().copy() for p in v]
    addrs = [p.data_ptr() for p in (*k, *v)]
    host = HostPages.fixed(capacity=2, num_layers=LAYERS, k_page_bytes=HEADS * TOKENS * DK * 2,
                     v_page_bytes=HEADS * TOKENS * DV * 2, pinned=pinned)
    try:
        offload(k, v, [4, 1], host, [1, 0])
        for p in (*k, *v):                                   # the device pages overwritten (another conversation)
            p_np = np.zeros(p.shape, dtype=np.float16)
            DeviceAllocator.memcpy(p.data_ptr(), Tensor.from_numpy(p_np).data_ptr(), p_np.nbytes, 3)
        restore(k, v, host, [1, 0], [2, 5])                  # back into OTHER device pages
        DeviceAllocator.device_synchronize(0)
        for i in range(LAYERS):
            kn, vn = k[i].numpy(), v[i].numpy()
            assert np.array_equal(kn[2], before_k[i][4]) and np.array_equal(kn[5], before_k[i][1])
            assert np.array_equal(vn[2], before_v[i][4]) and np.array_equal(vn[5], before_v[i][1])
            assert not kn[[0, 1, 3, 4]].any()                # nothing written elsewhere
        assert [p.data_ptr() for p in (*k, *v)] == addrs     # the pools never moved
    finally:
        host.close()


def test_a_page_larger_than_its_host_page_is_refused_and_a_smaller_one_round_trips():
    """A host page is sized for the largest layer (a hybrid model's layers differ in K and V width): a pool's page may
    be smaller than it, never larger."""
    _accelerator()
    rng = np.random.default_rng(1)
    k, v = _pools(rng, DK), _pools(rng, DV)
    want = [p.numpy().copy() for p in (*k, *v)]
    short = HostPages.fixed(1, LAYERS, HEADS * TOKENS * DK * 2, HEADS * TOKENS * DV * 2 - 2, pinned=False)
    with pytest.raises(ValueError, match="v page"):
        offload(k, v, [0], short, [0])
    roomy = HostPages.fixed(1, LAYERS, HEADS * TOKENS * DK * 2, HEADS * TOKENS * DK * 2, pinned=False)   # V sized as K
    offload(k, v, [0], roomy, [0])
    restore(k, v, roomy, [0], [3])
    for pool, before in zip((*k, *v), want):
        assert np.array_equal(pool.numpy()[3], before[0])
        assert np.array_equal(np.delete(pool.numpy(), 3, 0), np.delete(before, 3, 0))


def test_consecutive_host_pages_in_two_slices_are_never_one_copy():
    """Host memory grows by slices (HostPages.grow): host pages 1 and 2 below live in two slices, so the gathered copy
    must not merge them into one block (it would write past the first slice)."""
    _accelerator()
    from nbxtensor.memory.kv_host_pages import offload_gathered, restore_scattered
    rng = np.random.default_rng(5)
    k, v = _pools(rng, DK), _pools(rng, DV)
    want_k = [p.numpy().copy() for p in k]
    host = HostPages(2, 4, LAYERS, HEADS * TOKENS * DK * 2, HEADS * TOKENS * DV * 2, pinned=False)
    assert host.grow() == 2 and host.grow() == 2 and not host.contiguous(1, 2) and host.contiguous(2, 3)
    ref = HostPages.fixed(2, LAYERS, HEADS * TOKENS * DK * 2, HEADS * TOKENS * DV * 2, pinned=False)
    try:
        offload_gathered(k, v, [3, 4], host, [1, 2])
        offload(k, v, [3, 4], ref, [0, 1])                     # the per-layer path: the host bytes each page must hold
        assert np.array_equal(host.page_view(1), ref.page_view(0)) and np.array_equal(host.page_view(2), ref.page_view(1))
        restore_scattered(k, v, host, [1, 2], [0, 5])
        DeviceAllocator.device_synchronize(0)
        for i in range(LAYERS):
            kn = k[i].numpy()
            assert np.array_equal(kn[0], want_k[i][3]) and np.array_equal(kn[5], want_k[i][4])
    finally:
        host.close()
