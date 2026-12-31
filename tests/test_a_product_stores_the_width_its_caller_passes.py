"""A product stores the width its CALLER passes (`contract_half`), never one a process-wide switch decides.

The fp16/fp32 store of a matrix product, a convolution and an attention's output product is the caller's decision
for THAT call: the engine's dtype engine, which measured the op's output, passes `contract_half=True`; a caller that
says nothing gets the conservative store (fp32 for fp16 operands on hardware without native bfloat16, prefill rows; for
a convolution, fp32 under an fp16 compute dtype in a graph traced wider). The library keeps no flag a caller could set
for the whole process (the former compute-record field and its set/get doors are gone).

The key the census forms (`launch_keys.*`) and the price the planner reads (`*_cost`) take the same argument with the
same default and name the same store as the wrapper (census == run), on both values.

Device-free: the operands are shape-only stand-ins and every launch is intercepted where the wrapper hands it the
output it allocated, so what is judged is the store the wrapper decided.

What it would do if the claim were wrong: a wrapper that ignores the argument stores fp32 when told True (red); a
default read from a policy instead of False stores half when not told (red, under a policy that would say so - none
can now); a key former that drops the argument keys fp32 where the run stores fp16 (red)."""
import dataclasses

import pytest

from nbxtensor.dtype import policy as P
from nbxtensor.dtype.nbx_dtype import DType, dtype_size
from nbxtensor.ops import launch_keys as LK

F16, F32 = DType.float16, DType.float32
M, K, N = 64, 32, 48            # prefill rows, above the decode rows the library ships


class _Stop(Exception):
    pass


class _Op:
    """A shape-only tensor: what the wrappers read before their launch (shape, dtype, strides, views)."""

    def __init__(self, shape, dt=F16):
        self.shape, self.nbx_dtype, self._dtype = tuple(shape), dt, dt
        self.device, self._device, self._device_idx = "cuda:0", "cuda", 0

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def dtype(self):
        return self.nbx_dtype

    def unsqueeze(self, d):
        return _Op(self.shape[:d] + (1,) + self.shape[d:], self.nbx_dtype)

    def stride(self, dim=None):
        st, acc = [], 1
        for d in reversed(self.shape):
            st.insert(0, acc)
            acc *= d
        return tuple(st) if dim is None else st[dim]

    def contiguous(self):
        return self

    def is_contiguous(self):
        return True

    def to(self, dt):
        return _Op(self.shape, dt)

    def t(self):
        return _Op(self.shape[::-1], self.nbx_dtype)

    def reshape(self, *shape):
        return _Op(shape, self.nbx_dtype)

    def merge_dims(self, a, b):
        s = self.shape
        return _Op(s[:a] + (s[a] * s[b],) + s[b + 1:], self.nbx_dtype)

    def transpose(self, a, b):
        s = list(self.shape)
        s[a], s[b] = s[b], s[a]
        return _Op(s, self.nbx_dtype)


@pytest.fixture
def no_native_bf16():
    before = P.compute()
    P.set_compute(native_bf16=False)
    yield
    P.set_compute(**{f.name: getattr(before, f.name) for f in dataclasses.fields(before)})


@pytest.fixture
def fp16_compute_in_a_wider_graph():
    before = P.compute()
    P.set_compute(native_bf16=False, dtype=F16, graph_dtype=F32)
    yield
    P.set_compute(**{f.name: getattr(before, f.name) for f in dataclasses.fields(before)})


@pytest.fixture
def gemm(monkeypatch):
    """The GEMM wrappers up to their launch: the store each one hands its kernel, recorded."""
    from nbxtensor._impl.ops import linalg_wrappers as W
    if LK.matrix_unit_takes(F16, F16, M) or LK.gemv_takes(F16, F16, M):
        pytest.skip("another route takes this product here")
    stored = []
    monkeypatch.setattr(W._core, "_ensure_cuda", lambda t: t)
    monkeypatch.setattr(W, "set_device", lambda t: None)
    monkeypatch.setattr(W._nt, "empty", lambda shape, device=None, dtype=None: _Op(shape, dtype))
    monkeypatch.setattr(W, "_gemm_unit_tile", lambda a, b, m, n: None)

    def route(kernel, args, kwargs, unit, rows, n, k, c_dtype, bias_dtype=None):
        stored.append(c_dtype)
        raise _Stop
    monkeypatch.setattr(W, "_gemm_route", route)

    def guard(launcher):
        def run(*args, **kwargs):
            stored.append(args[2].nbx_dtype)        # bmm's batched kernel: (a, b, c, ...)
            raise _Stop
        return run
    monkeypatch.setattr(W._core, "_autotune_headroom_guard", guard)
    return W, stored


def _call(fn, *args, **kwargs):
    with pytest.raises(_Stop):
        fn(*args, **kwargs)


PRODUCTS = {
    "mm": lambda W, **kw: W.mm(_Op((M, K)), _Op((K, N)), **kw),
    "addmm": lambda W, **kw: W.addmm(_Op((N,)), _Op((M, K)), _Op((K, N)), **kw),
    "bmm": lambda W, **kw: W.bmm(_Op((2, M, K)), _Op((2, K, N)), **kw),
    "matmul": lambda W, **kw: W.matmul_wrapper(_Op((M, K)), _Op((K, N)), **kw),
    "linear": lambda W, **kw: W.linear_wrapper(_Op((M, K)), _Op((N, K)), **kw),
    "mm_epilogue": lambda W, **kw: W.mm_epilogue_wrapper(_Op((M, K)), _Op((K, N)), **kw),
    "addmm_epilogue": lambda W, **kw: W.addmm_epilogue_wrapper(_Op((N,)), _Op((M, K)), _Op((K, N)), **kw),
    "bmm_epilogue": lambda W, **kw: W.bmm_epilogue_wrapper(_Op((2, M, K)), _Op((2, K, N)), **kw),
}


@pytest.mark.parametrize("name", sorted(PRODUCTS))
def test_a_product_not_told_stores_conservative_and_told_stores_half(name, gemm, no_native_bf16):
    W, stored = gemm
    _call(PRODUCTS[name], W)
    _call(PRODUCTS[name], W, contract_half=False)
    _call(PRODUCTS[name], W, contract_half=True)
    assert stored == [F32, F32, F16], (name, stored)


KEYS = {
    "mm": lambda c: LK.mm_launches(M, K, N, F16, F16, False, contract_half=c),
    "addmm": lambda c: LK.addmm_launches(M, K, N, F16, F16, F16, False, contract_half=c),
    "bmm": lambda c: LK.bmm_launches(M, K, N, F16, F16, False, contract_half=c),
    "matmul": lambda c: LK.matmul_launches((M, K), (K, N), F16, F16, False, contract_half=c),
}


@pytest.mark.parametrize("name", sorted(KEYS))
@pytest.mark.parametrize("told", [False, True])
def test_the_census_keys_the_store_the_run_launches(name, told, gemm, no_native_bf16):
    """census == run: the key `launch_keys` forms with the argument names the store the wrapper hands its kernel with
    the same argument; without it the key former's default is the wrapper's (both conservative)."""
    W, stored = gemm
    _call(PRODUCTS[name], W, contract_half=told)
    (launch,) = KEYS[name](told)
    assert launch[1][-1] == LK.key_dtype_name(stored[-1]), (name, launch, stored)
    if not told:
        (default,) = {"mm": LK.mm_launches(M, K, N, F16, F16, False),
                      "addmm": LK.addmm_launches(M, K, N, F16, F16, F16, False),
                      "bmm": LK.bmm_launches(M, K, N, F16, F16, False),
                      "matmul": LK.matmul_launches((M, K), (K, N), F16, F16, False)}[name]
        assert default == launch


@pytest.mark.parametrize("told", [False, True])
def test_the_cost_model_prices_the_store_the_run_makes(told, gemm, no_native_bf16):
    from nbxtensor._impl.ops import _cost as C
    W, stored = gemm
    a, b = C.Spec.contiguous((M, K), "float16"), C.Spec.contiguous((K, N), "float16")
    bias = C.Spec.contiguous((N,), "float16")
    costs = {"mm": W.mm_cost(a, b, native_bf16=False, force_accum=False, contract_half=told),
             "addmm": W.addmm_cost(bias, a, b, native_bf16=False, force_accum=False, contract_half=told),
             "bmm": W.bmm_cost(C.Spec.contiguous((2, M, K), "float16"), C.Spec.contiguous((2, K, N), "float16"),
                               native_bf16=False, force_accum=False, contract_half=told)}
    for name, cost in costs.items():
        stored.clear()
        _call(PRODUCTS[name], W, contract_half=told)
        (out,) = [x for x in cost.buffers if x.returned]
        rows = 2 * M if name == "bmm" else M
        assert out.nbytes == rows * N * dtype_size(stored[0]), (name, cost.buffers, stored)
    if not told:                                    # the default is the conservative price
        assert W.mm_cost(a, b, native_bf16=False, force_accum=False).peak_bytes == costs["mm"].peak_bytes


@pytest.fixture
def conv(monkeypatch):
    """`conv2d_wrapper` up to its route: the store it decided, recorded."""
    from nbxtensor._impl.ops import conv_wrappers as CW
    stored = []

    def route(N_, in_c, out_c, out_h, out_w, dh, dw, groups, out_dtype, *rest, **kw):
        stored.append(out_dtype)
        raise _Stop
    monkeypatch.setattr(CW._lk, "conv2d_route", route)
    monkeypatch.setattr(CW, "_conv_reads_strided", lambda x: True)
    return CW, stored


CONVS = {
    "conv2d": lambda CW, **kw: CW.conv2d_wrapper(_Op((1, 8, 16, 16)), _Op((8, 8, 3, 3)), None, 1, 1, **kw),
    "conv1d": lambda CW, **kw: CW.conv1d_wrapper(_Op((1, 8, 16)), _Op((8, 8, 3)), None, 1, 1, **kw),
    "convolution 1-D": lambda CW, **kw: CW.conv2d_wrapper(_Op((1, 8, 16)), _Op((8, 8, 3)), None, 1, 1, **kw),
}


@pytest.mark.parametrize("name", sorted(CONVS))
def test_a_convolution_not_told_stores_conservative_and_told_stores_half(name, conv, fp16_compute_in_a_wider_graph):
    CW, stored = conv
    from nbxtensor._impl.ops import conv_wrappers as _cw
    _call(CONVS[name], CW)
    _call(CONVS[name], CW, contract_half=True)
    assert stored == [F32, F16], (name, stored)
    assert _cw._conv_out_dtype(F16) == F32 and _cw._conv_out_dtype(F16, contract_half=True) == F16


@pytest.mark.parametrize("told", [False, True])
def test_the_convolution_key_and_cost_name_the_run_s_store(told, fp16_compute_in_a_wider_graph, request):
    from nbxtensor._impl.ops import _cost as C
    from nbxtensor._impl.ops import conv_wrappers as CW
    args = (1, 8, 16, 16, 8, 3, 3, 1, 1, 1, 1, 1, 1, 1, F16, F16, F16, 1 << 40)
    launches = LK.conv2d_launches(*args, graph=F32, contract_half=told)
    default = LK.conv2d_launches(*args, graph=F32)
    cost = CW.conv2d_cost(C.Spec.contiguous((1, 8, 16, 16), "float16"), C.Spec.contiguous((8, 8, 3, 3), "float16"),
                          1, 1, contract_half=told)
    _cw, stored = request.getfixturevalue("conv")         # the wrapper up to its route, from here on
    _call(CONVS["conv2d"], _cw, contract_half=told)
    if launches:                                    # the matrix unit takes it on some profiles: no key there
        assert launches[0][1][-1] == LK.key_dtype_name(stored[0])
    assert LK.conv_out_dtype(F16, F16, F32, told) == stored[0]
    (out,) = [x for x in cost.buffers if x.returned]
    assert out.nbytes == 8 * 16 * 16 * dtype_size(stored[0])
    if not told:                                    # the key former's default is the conservative store
        assert default == launches


def test_the_attention_s_output_product_takes_the_argument_and_its_scores_never(monkeypatch, no_native_bf16):
    """`_math_attention`: the raw scores' product is asked contract_half=False, keep_range=True whatever the
    caller passes; the p.v product, the attention's output, is asked what the caller passed (False when it says
    nothing) and never keep_range. Its weights go in wide where the device says so (`precision.attention_weights`)."""
    from nbxtensor._impl.ops import attention_wrappers as A
    asked, wide = [], []

    def bmm(a, b, allow_strided_b=False, _epilogue=0, contract_half=False, keep_range=False, wide_a=False):
        asked.append((contract_half, keep_range))
        wide.append(wide_a)
        if len(asked) % 2 == 0:
            raise _Stop
        return _Op((a.shape[0], a.shape[1], b.shape[2]), F32)
    monkeypatch.setattr(A._la, "bmm", bmm)
    monkeypatch.setattr(A._ew, "mul", lambda x, s: x)
    monkeypatch.setattr(A._ew, "nan_to_num_wrapper", lambda x, **kw: x)
    monkeypatch.setattr(A, "softmax", lambda x, dim=-1: x)
    q, k, v = _Op((1, 2, 5, 16)), _Op((1, 2, 7, 16)), _Op((1, 2, 7, 16))
    for said, wide_product in (("operand", False), ("single", True)):
        asked.clear(), wide.clear()
        monkeypatch.setattr(A._lk, "attention_weights_dtype",
                            lambda scores, v, weights=None, said=said: v if said == "operand" else F32)
        for kw in ({}, {"contract_half": False}, {"contract_half": True}):
            _call(A._math_attention, q, k, v, **kw)
        assert asked == [(False, True), (False, False)] * 2 + [(False, True), (True, False)]
        assert wide == [False, wide_product] * 3


@pytest.mark.parametrize("route", [("math", 0), ("chunked", 2)])
def test_the_attention_wrapper_hands_its_math_route_the_caller_s_word(route, monkeypatch):
    from nbxtensor._impl.ops import attention_wrappers as A
    asked = []

    def record(*args, contract_half=False, **kwargs):
        asked.append(contract_half)
        raise _Stop
    monkeypatch.setattr(A, "_math_attention", record)
    monkeypatch.setattr(A, "_math_attention_chunked", record)
    monkeypatch.setattr(A, "set_device", lambda t: None)
    monkeypatch.setattr(A._lk, "sdpa_route", lambda *a, **k: route)
    monkeypatch.setattr(A._lk, "unit_flash_takes", lambda *a, **k: False)
    monkeypatch.setattr(A, "_sdpa_math_scores_budget_bytes_for", lambda d: 0)
    q, k, v = _Op((1, 2, 5, 16)), _Op((1, 2, 7, 16)), _Op((1, 2, 7, 16))
    _call(A.scaled_dot_product_attention_wrapper, q, k, v, k_pre_transposed=False)
    _call(A.scaled_dot_product_attention_wrapper, q, k, v, k_pre_transposed=False, contract_half=True)
    assert asked == [False, True]


def test_the_public_doors_forward_the_argument(monkeypatch):
    """The public entries the engine calls pass `contract_half` to the op map's entry, False when not told."""
    import nbxtensor as nt
    from nbxtensor.functional import creation as FC, linear as FL
    from nbxtensor.nn import functional as NF
    seen = []

    def op(name):
        def run(*args, contract_half=False, **kwargs):
            seen.append((name, contract_half))
        return run
    for mod in (FL, FC, NF):
        monkeypatch.setattr(mod, "_op", op)
    a, b = _Op((M, K)), _Op((K, N))
    calls = [lambda **kw: nt.mm(a, b, **kw), lambda **kw: nt.bmm(a, b, **kw), lambda **kw: nt.addmm(a, a, b, **kw),
             lambda **kw: nt.mv(a, b, **kw), lambda **kw: nt.addmv(a, a, b, **kw),
             lambda **kw: FL.mm_epilogue(a, b, **kw), lambda **kw: FL.addmm_epilogue(a, a, b, **kw),
             lambda **kw: FL.bmm_epilogue(a, b, **kw), lambda **kw: FL.matmul_batched(a, b, **kw),
             lambda **kw: FL.matmul_add(a, a, b, **kw), lambda **kw: nt.conv1d(a, b, **kw),
             lambda **kw: nt.conv2d(a, b, **kw), lambda **kw: nt.conv_transpose1d(a, b, **kw),
             lambda **kw: nt.conv_transpose2d(a, b, **kw),
             lambda **kw: FC.conv3d(_Op((1, 2, 3, 4, 5)), _Op((1, 2, 1, 1, 1)), **kw),
             lambda **kw: NF.linear(a, b, **kw),
             lambda **kw: NF.tiled_conv2d(a, b, None, 1, 1, 0, 0, 1, 1, 1, 2, **kw),
             lambda **kw: NF.tiled_upsample_conv2d(a, b, None, 1, 0, 1, False, 0, 1, 2, **kw)]
    for c in calls:
        c()
        c(contract_half=True)
    assert [t for _, t in seen] == [False, True] * len(calls), seen
    seen.clear()
    FL.matmul(a, b, contract_half=True)                     # an op map stand-in: the plain path, told
    NF.scaled_dot_product_attention(a, a, a, contract_half=True)
    assert seen == [("matmul", True), ("scaled_dot_product_attention", True)]


def test_every_op_map_product_entry_takes_the_keyword():
    import inspect
    from nbxtensor.tuning import resolve_op
    for name in ("mm", "bmm", "addmm", "mm_epilogue", "addmm_epilogue", "bmm_epilogue", "matmul", "linear", "mv",
                 "addmv", "conv2d", "convolution", "conv1d", "conv_transpose1d", "conv_transpose2d",
                 "scaled_dot_product_attention", "_scaled_dot_product_attention",
                 "_scaled_dot_product_flash_attention", "_scaled_dot_product_efficient_attention",
                 "_scaled_dot_product_cudnn_attention", "_scaled_dot_product_flash_attention_for_cpu",
                 "tiled_conv2d", "tiled_upsample_conv2d"):
        p = inspect.signature(resolve_op(name)).parameters.get("contract_half")
        assert p is not None and p.default is False, name


def test_the_fused_attention_forwards_the_argument_beside_the_k_layout(monkeypatch):
    from nbxtensor._impl.ops import attention_wrappers as A, dispatch as D
    seen = []
    monkeypatch.setattr(A, "scaled_dot_product_attention_wrapper", lambda *a, **kw: seen.append(kw))
    D._sdpa_efficient("q", "k", "v", None, False, 0.0, True, k_pre_transposed=True, contract_half=True)
    D._sdpa_efficient("q", "k", "v")
    assert [(s["k_pre_transposed"], s["contract_half"]) for s in seen] == [(True, True), (None, False)]


def test_no_process_wide_switch_exists():
    """Nothing to set for the whole process: the record has no store field, the dtype module exports no setter."""
    import nbxtensor.dtype as DT
    assert {f.name for f in dataclasses.fields(P.compute())} == {
        "dtype", "native_bf16", "hardware_profile", "decode_rows_full_precision", "graph_dtype"}
    assert not [n for n in DT.__all__ if "fp16" in n or "safe" in n]
    with pytest.raises(TypeError):
        P.set_compute(**{"activations_" + "fp16_safe": True})


def test_the_certifier_call_takes_the_argument_per_key(monkeypatch):
    """`autotune_harness.synthesize`'s call takes `contract_half` and passes it to the product it launches."""
    import numpy as np
    from nbxtensor.ops import autotune_harness as H
    from nbxtensor._impl.ops import linalg_wrappers as W
    seen = []
    monkeypatch.setattr(H, "upload", lambda x: x)
    monkeypatch.setattr(W, "mm", lambda a, b, contract_half=False: seen.append(contract_half))
    (launch,) = LK.mm_launches(M, K, N, F16, F16, False, contract_half=True)
    call, _oracle, _out = H.synthesize(launch[0], None, launch[1], np.random.default_rng(0), values=True)
    call()
    call(contract_half=True)
    assert seen == [False, True]
    assert "matmul" in H.CONTRACT_HALF_FAMILIES
