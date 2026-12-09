"""RMS norm with a weight rounds as the reference does: the normalised row is rounded to the WEIGHT's dtype, multiplied
by the weight, and the product rounded again to the output dtype (`x_normed.to(weight.dtype) * weight`, the reference
RMSNorm the PyTorch branch runs). One rounding of `x_normed * weight` in fp32 gave another value on about one element
in four of a bf16 Llama-family stream (1 bf16 ulp each, from the first layer's norm on), and the two branches' chats
parted.

The reference here is written in numpy on the kernel's OWN normalised row, read from the same kernel run with an fp32
weight of ones (a multiply by 1.0 is exact): the test isolates the rounding of the weight step from the order of the
row's sum. A half x half product is exact in fp32 (8+8 or 11+11 significant bits), so rounding it once to the output
dtype is what a half multiply does.

An fp32 weight is a no-op of the change: the output is the fp32 product `normalised * weight`, bit for bit, as before.
No weight: the row is rounded once, at the store, as before.

A card test: on a host with no device it skips by name."""
import nbxtensor.tensor as _nt
import numpy as np
import pytest
import triton

from _no_device import absence


@pytest.fixture(autouse=True)
def _device():
    why = absence()
    if why is not None:
        pytest.skip(why)


def _to_bf16_rne(a32):
    """fp32 -> bf16 with round-to-nearest-even, handed back as fp32 values (finite inputs)."""
    bits = np.ascontiguousarray(a32, dtype=np.float32).view(np.uint32).astype(np.uint64)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.astype(np.uint32).view(np.float32)


def _round_to(a32, name):
    if name == "bfloat16":
        return _to_bf16_rne(a32)
    if name == "float16":
        return np.asarray(a32, dtype=np.float32).astype(np.float16).astype(np.float32)
    return np.asarray(a32, dtype=np.float32)


def _dev(a, name):
    from nbxtensor.tensor import Tensor
    return Tensor.from_numpy_as(np.ascontiguousarray(a, dtype=np.float32), name)


def _run(x, w, out_name, scale_by_weight=True):
    """One launch of the kernel at the first candidate of its run-time list; the output read back as fp32 values."""
    from nbxtensor._impl.ops import rmsnorm as R
    from nbxtensor._impl.ops._configs import row_program_configs, prune_row_programs
    from nbxtensor.ops.launch_keys import bucket_of, softmax_feat_bucket
    from nbxtensor.ops.oracles.fp64 import host_values
    from nbxtensor.tensor import Tensor
    from nbxtensor.dtype.nbx_dtype import DType
    rows, feat = x.shape
    y = _nt.empty(x.shape, dtype=DType[out_name], device=x.device)
    c = prune_row_programs(row_program_configs(), {"feat_dim": feat, "batch_dim": rows})[0]
    b = c.kwargs["BLOCK_SIZE_BATCH"]
    R.rms_norm_forward_kernel.fn[(triton.cdiv(rows, b),)](
        x, w, y, rows, feat, bucket_of("M", rows), softmax_feat_bucket(feat),
        x.stride(0), x.stride(1), y.stride(0), y.stride(1), 1e-5,
        scale_by_weight=scale_by_weight, BLOCK_SIZE_BATCH=b, BLOCK_SIZE_FEAT=triton.next_power_of_2(feat),
        WEIGHT_ROUND=R.weight_round_code(w.nbx_dtype) if scale_by_weight else 0,  # declared = the weight's own here
        num_warps=c.num_warps)
    return np.asarray(host_values(y), dtype=np.float32)


def _case(rows, feat, seed):
    rng = np.random.default_rng(seed)
    a = (rng.standard_normal((rows, feat)) * 3.0).astype(np.float32)
    w = (rng.standard_normal(feat) * 0.5 + 1.0).astype(np.float32)
    return a, w


def _normalised(a, x_name):
    """The kernel's own normalised row in fp32: an fp32 weight of ones, an fp32 output."""
    ones = np.ones(a.shape[1], dtype=np.float32)
    return _run(_dev(a, x_name), _dev(ones, "float32"), "float32")


SHAPES = [(18, 2048), (7, 2880), (64, 4096), (3, 33)]
# (input dtype, weight dtype, output dtype): the reference's own (half in, half weight, half out), and the fp32-internal
# island's (fp32 in, half weight, half or fp32 out)
HALF_CASES = [("bfloat16", "bfloat16", "bfloat16"), ("float16", "float16", "float16"),
              ("float32", "bfloat16", "bfloat16"), ("float32", "float16", "float16"),
              ("float32", "bfloat16", "float32"), ("float32", "float16", "float32")]


@pytest.mark.parametrize("x_name,w_name,out_name", HALF_CASES, ids=["-".join(c) for c in HALF_CASES])
@pytest.mark.parametrize("rows,feat", SHAPES, ids=[f"{r}x{f}" for r, f in SHAPES])
def test_a_half_weight_rounds_the_normalised_row_to_its_dtype_then_the_product(rows, feat, x_name, w_name, out_name):
    a, w = _case(rows, feat, rows * 7 + feat)
    a_in, w_in = _round_to(a, x_name), _round_to(w, w_name)
    n = _normalised(a_in, x_name)
    # the reference: round to the weight's dtype, an exact half x half product, rounded once to the output dtype
    want = _round_to(_round_to(n, w_name) * w_in, out_name)
    got = _run(_dev(a_in, x_name), _dev(w_in, w_name), out_name)
    differ = int(np.count_nonzero(got.view(np.uint32) != want.view(np.uint32)))
    assert differ == 0, f"{differ} of {got.size} elements differ from the reference's two roundings"


@pytest.mark.parametrize("rows,feat", SHAPES, ids=[f"{r}x{f}" for r, f in SHAPES])
def test_an_fp32_weight_gives_the_fp32_product_bit_for_bit(rows, feat):
    a, w = _case(rows, feat, rows * 11 + feat)
    n = _normalised(a, "float32")
    got = _run(_dev(a, "float32"), _dev(w, "float32"), "float32")
    want = (n * w).astype(np.float32)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


@pytest.mark.parametrize("out_name", ["bfloat16", "float16"])
def test_no_weight_rounds_the_row_once_at_the_store(out_name):
    a, _w = _case(18, 2048, 5)
    n = _normalised(a, "float32")
    x = _dev(a, "float32")
    got = _run(x, x, out_name, scale_by_weight=False)
    want = _round_to(n, out_name)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


# The DECLARED weight dtype (`rms_norm(..., weight_dtype=)`): a caller that binds a half weight in fp32 once at load
# (the library's fp32-constant binding, a per-call cast saved) still declares the dtype the graph gives the weight. The
# rounding follows the declaration, not the pointer: an fp32 pointer holding bf16 or fp16 values declared half gives the
# reference's two roundings; declared fp32 (or not declared, with an fp32 pointer) it gives the fp32 product, as before.
# Through the public wrapper, the launch key of the call unchanged (the declaration is not in it).
DECLARED_CASES = [("bfloat16", "bfloat16"), ("bfloat16", "float32"), ("float16", "float16"), ("float16", "float32")]


def _wrapper(x, w, out_name, weight_dtype):
    from nbxtensor._impl.ops.norm_wrappers import rms_norm
    from nbxtensor.ops.oracles.fp64 import host_values
    from nbxtensor.dtype.nbx_dtype import DType
    wd = None if weight_dtype is None else DType[weight_dtype]
    y = rms_norm(x, w, eps=1e-5, out_dtype=DType[out_name], weight_dtype=wd)
    return np.asarray(host_values(y), dtype=np.float32)


@pytest.mark.parametrize("declared,out_name", DECLARED_CASES, ids=["-".join(c) for c in DECLARED_CASES])
@pytest.mark.parametrize("rows,feat", SHAPES, ids=[f"{r}x{f}" for r, f in SHAPES])
def test_an_fp32_weight_declared_half_rounds_as_the_half_weight_does(rows, feat, declared, out_name):
    a, w = _case(rows, feat, rows * 13 + feat)
    w_vals = _round_to(w, declared)               # the half weight's values, bound in fp32
    n = _normalised(a, "float32")
    want = _round_to(_round_to(n, declared) * w_vals, out_name)
    got = _wrapper(_dev(a, "float32"), _dev(w_vals, "float32"), out_name, declared)
    differ = int(np.count_nonzero(got.view(np.uint32) != want.view(np.uint32)))
    assert differ == 0, f"{differ} of {got.size} elements differ from the reference's two roundings"


@pytest.mark.parametrize("declared", [None, "float32"], ids=["undeclared", "declared-fp32"])
def test_an_fp32_weight_declared_fp32_or_undeclared_gives_the_fp32_product(declared):
    a, w = _case(18, 2048, 3)
    n = _normalised(a, "float32")
    got = _wrapper(_dev(a, "float32"), _dev(w, "float32"), "float32", declared)
    assert np.array_equal(got.view(np.uint32), (n * w).astype(np.float32).view(np.uint32))


@pytest.mark.parametrize("w_name", ["bfloat16", "float16"])
def test_an_undeclared_half_weight_rounds_to_its_own_dtype(w_name):
    a, w = _case(18, 2048, 9)
    w_in = _round_to(w, w_name)
    n = _normalised(a, "float32")
    want = _round_to(_round_to(n, w_name) * w_in, w_name)
    got = _wrapper(_dev(a, "float32"), _dev(w_in, w_name), w_name, None)
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))
