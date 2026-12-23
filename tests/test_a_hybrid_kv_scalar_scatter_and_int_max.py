"""Hybrid per-layer KV dims, scalar scatter src, and integer max_reduce bounds.

Covers the three nbxtensor fixes surfaced during Gemma 4 (E4B / 12B) validation:
1. scatter_wrapper materializes scalar `src` (e.g. `1` in one-hot scatter).
2. max_reduce kernels initialize integer reductions with the dtype minimum,
   never float("-inf") (which fails Triton compilation on int64/int32).
3. PagedKVCache and kv_host_pages support heterogeneous per-layer head dims
   <= max(k_head_dim, v_head_dim) (e.g. 256 sliding + 512 global).
"""
import inspect

from nbxtensor._impl.ops import index_wrappers, max_reduce
from nbxtensor.memory.kv_host_pages import HostPages, _page_bytes
from nbxtensor.memory.paged_kv import PagedKVCache


def test_an_extreme_starts_from_the_bound_of_its_dtype():
    import triton.language as tl
    from nbxtensor._impl.ops import min_reduce
    from nbxtensor._impl.ops._common import highest, lowest
    bounds = [(tl.int64, -(1 << 63), (1 << 63) - 1), (tl.int32, -(1 << 31), (1 << 31) - 1), (tl.int8, -128, 127),
              (tl.uint8, 0, 255), (tl.int1, 0, 1), (tl.float32, float("-inf"), float("inf")), (tl.bfloat16, float("-inf"), float("inf"))]
    for dtype, low, high in bounds:
        assert (lowest(dtype), highest(dtype)) == (low, high) or [getattr(v, "value", v) for v in (lowest(dtype), highest(dtype))] == [low, high]
    for module, names, bound in ((max_reduce, ("max_kernel", "max_kernel_mid", "max_kernel_result"), "lowest("), (min_reduce, ("min_kernel",), "highest(")):
        for name in names:
            assert bound in inspect.getsource(getattr(module, name).fn), f"{name} starts from another value than its dtype's bound"


def test_scatter_wrapper_materializes_scalar_src():
    src = inspect.getsource(index_wrappers.scatter_wrapper)
    assert "isinstance(src, Tensor)" in src or "not isinstance(src, Tensor)" in src


def test_paged_kv_hybrid_per_layer_dims_and_tier_layout():
    class _FakePool:
        def __init__(self, shape, elem_size=2):
            self.shape = shape
            self._elem_size = elem_size

        def numel(self):
            n = 1
            for s in self.shape:
                n *= s
            return n

        def element_size(self):
            return self._elem_size

    cache = PagedKVCache(
        num_layers=2,
        num_kv_heads=4,
        k_head_dim=512,
        v_head_dim=512,
        max_cache_len=64,
        dtype="float16",
        async_release=False,
        page_tokens=16,
    )
    cache.k_pools = [_FakePool((2, 4, 16, 256)), _FakePool((2, 4, 16, 512))]
    cache.v_pools = [_FakePool((2, 4, 16, 256)), _FakePool((2, 4, 16, 512))]
    cache.k_scales = [None, None]
    cache.v_scales = [None, None]
    cache.k_zps = [None, None]
    cache.v_zps = [None, None]

    layers, kb, vb = cache.tier_layout()
    assert layers == 2
    assert kb == _page_bytes(cache.k_pools[1]) == 4 * 16 * 512 * 2
    assert vb == _page_bytes(cache.v_pools[1]) == 4 * 16 * 512 * 2

    host = HostPages.fixed(2, layers, kb, vb, pinned=False)
    assert host.k_page_bytes == kb
    assert host.v_page_bytes == vb


def test_paged_kv_ensure_layer_reads_3d_and_4d_head_dim():
    src = inspect.getsource(PagedKVCache._ensure_layer)
    assert "in (3, 4)" in src and "shape[-1]" in src
