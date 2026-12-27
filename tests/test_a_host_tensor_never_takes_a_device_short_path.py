"""The short paths of `cat`, `softmax`, `matmul`, `rms_norm`, `scaled_dot_product_attention` and `empty_like` open with
the process's memory pool, and serve device tensors alone. A host tensor took them too: on a host without a GPU runtime
a join that does not fit was refused for the missing runtime instead of its shapes, once anything in the process had
opened the pool; with a device, `empty_like` of a host tensor handed the pool's device memory out under the name "cpu".
The answer is now the same, the pool open or closed. `matmul`, `rms_norm` and attention handed a host operand's address
to a device kernel on both paths: their full path refuses by name a host operand, and operands on two devices."""
import itertools
import sys
from types import SimpleNamespace

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor.backend import launcher, runtime
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.functional import creation, linear
from nbxtensor.memory import allocator
from nbxtensor.nn import functional as F
from nbxtensor.shape import contiguous_strides
from nbxtensor.tensor import Tensor, empty_like

HELD = np.zeros(64, np.int64)
#: (operation, its public door, the shapes of its operands): the products a host operand once reached as an address
CALLS = [("matmul", nt.matmul, ((2, 3), (3, 2))),
         ("rms_norm", lambda x, w: F.rms_norm(x, (3,), w), ((2, 3), (3,))),
         ("scaled_dot_product_attention", F.scaled_dot_product_attention, ((1, 2, 3, 4),) * 3)]


def _host(*shape, device="cpu"):
    """A tensor over host memory. `device`: the name it answers to, for a rule that reads names and no memory."""
    return Tensor(HELD.ctypes.data, shape, contiguous_strides(shape), DType.float32, device, owns_data=False,
                  device_idx=int(device.partition(":")[2] or 0))


@pytest.fixture(params=[False, True], ids=["pool closed", "pool open"])
def pool(request, monkeypatch):
    """The process's memory pool, closed as in a new process or open as after any work, no other door in the way."""
    held = allocator.DeviceAllocator
    for owner, attribute, value in ((held, "_interceptor", None), (held, "_pool_enabled", request.param),
                                    (held, "_pool_enabled_init", request.param), (held._POOL, "ranges", {}),
                                    (allocator, "_MALLOC_TRACE_FILE", None), (launcher, "_BUILD", None),
                                    (launcher, "_RECORDER", None)):
        monkeypatch.setattr(owner, attribute, value)
    return request.param


@pytest.fixture
def no_runtime(pool, monkeypatch):
    """A host where no GPU runtime loads, as the short path sees it, whatever this one has: asking for the backend is
    refused, and counted. The runtime's own function stays: a module imported meanwhile would keep the stand-in."""
    asked = []

    def refused():
        asked.append(1)
        raise runtime.NoGpuRuntime("no GPU runtime found")

    for module in (creation, launcher):
        monkeypatch.setattr(module, "_rt", SimpleNamespace(gpu_backend=refused))
    for owner, attribute in ((creation, "_IS_METAL_CAT"), (creation, "_CAT_METAL_RT"), (launcher, "_IS_METAL_CACHE")):
        monkeypatch.setattr(owner, attribute, None)
    return asked


@pytest.fixture
def two_cards(no_runtime, monkeypatch):
    """The names of a machine of two cards, for the tensors that say they are on one; a launch is still refused."""
    monkeypatch.setattr(sys.modules[Tensor.__module__], "_rt", SimpleNamespace(gpu_backend=lambda: "cuda"))
    return no_runtime


@pytest.mark.cardless
@pytest.mark.parametrize("shapes, dim, error, said", [
    (((1, 3, 8), (2, 1, 8)), 1, ValueError, "does not fit"), (((2, 3), (2, 4)), 0, ValueError, "does not fit"),
    (((2, 3), (2, 3)), 2, IndexError, "dim 2 of a tensor of 2 dimensions"),
    (((2,), ()), 0, ValueError, "no dimension")])
def test_a_join_that_does_not_fit_is_refused_by_its_shapes_without_a_runtime(no_runtime, shapes, dim, error, said):
    with pytest.raises(error, match=said):
        nt.cat([_host(*shape) for shape in shapes], dim)
    assert not no_runtime, "the rule reads shapes alone: no backend is asked"


@pytest.mark.cardless
def test_a_tensor_of_no_element_is_joined_without_a_runtime(no_runtime):
    assert tuple(nt.cat([_host(0), _host(2, 3)], 1).shape) == (2, 3) and not no_runtime


@pytest.mark.cardless
def test_the_short_path_is_asked_for_device_tensors_alone(pool, monkeypatch):
    taken = lambda *a: pytest.fail("a host tensor took the short path")
    monkeypatch.setattr(launcher, "_fast_op_stream", taken)
    monkeypatch.setattr(creation, "_IS_METAL_CAT", False)
    monkeypatch.setattr(creation, "_CAT_BACKEND_CODE", -1)
    for module, original in ((creation, "_ORIG_OP"), (F, "_ORIG_NN_OP"), (linear, "_ORIG_LIN_OP")):
        ruled = lambda name: lambda *a, **k: name
        module._init_fast()
        monkeypatch.setattr(module, "_op", ruled)
        monkeypatch.setattr(module, original, ruled)
    for devices in (("cpu", "cpu"), ("cpu", "cuda:0"), ("cuda:0", "cpu"), ("cuda:0", "cuda:0", "cpu")):
        for dim in (0, 1):
            assert nt.cat([_host(2, 3, device=name) for name in devices], dim) == "cat", (devices, dim)
    assert F.softmax(_host(2, 3), -1) == "softmax"
    for name, call, shapes in CALLS:
        for devices in itertools.product(("cpu", "cuda:0"), repeat=len(shapes)):
            if "cpu" in devices:
                assert call(*(_host(*s, device=d) for s, d in zip(shapes, devices))) == name, (name, devices)


@pytest.mark.cardless
@pytest.mark.parametrize("name, call, shapes", CALLS, ids=[c[0] for c in CALLS])
def test_operands_apart_are_refused_by_name_before_any_launch(two_cards, name, call, shapes):
    for devices in itertools.product(("cpu", "cuda:0", "cuda:1"), repeat=len(shapes)):
        if len(set(devices)) == 1 and devices[0] != "cpu":
            continue
        apart = f"^{name}: .*the operands of one call are on one device"
        said = "got a tensor of the host, shape" if set(devices) == {"cpu"} else apart
        with pytest.raises(RuntimeError, match=said) as refusal:
            call(*(_host(*s, device=d) for s, d in zip(shapes, devices)))
        assert len(set(devices)) != 2 or all(d in str(refusal.value) for d in devices), (devices, refusal.value)
    assert not two_cards, "the rule reads device names alone: nothing is launched"


@pytest.mark.cardless
def test_a_host_mask_of_an_attention_on_a_device_is_refused_by_name(two_cards):
    q = _host(1, 2, 3, 4, device="cuda:0")
    with pytest.raises(RuntimeError, match="attn_mask is on cpu:0 and query on cuda:0"):
        F.scaled_dot_product_attention(q, q, q, attn_mask=_host(3, 3))


@pytest.mark.cardless
@pytest.mark.parametrize("shape", [(2, 3), (0, 3)])
def test_empty_like_a_host_tensor_is_on_the_host_as_it_says(no_runtime, shape):
    got = empty_like(_host(*shape))
    assert tuple(got.shape) == shape and got._dtype == DType.float32 and got.is_cpu and not no_runtime


# --- #4099: public doors on host, mixed devices, and 0-d / empty tensors ---

_F32, _I64, _BOOL = DType.float32, DType.int64, DType.bool_
_HELD_F = np.zeros(64, np.float32)
_HELD_I = np.zeros(64, np.int64)
_HELD_B = np.ones(64, np.bool_)


def _typed(*shape, device="cpu", dtype=_F32):
    """A tensor over host memory with an explicit dtype and device name, for rules that read metadata alone."""
    buf = _HELD_I if dtype == _I64 else (_HELD_B if dtype == _BOOL else _HELD_F)
    return Tensor(buf.ctypes.data, shape, contiguous_strides(shape), dtype, device, owns_data=False,
                  device_idx=int(device.partition(":")[2] or 0))


#: Multi-operand public doors whose kernels address device memory alone (name, callable, ((shape, dtype), ...))
PUBLIC_APART_CALLS = [
    ("mm", nt.mm, (((2, 3), _F32), ((3, 2), _F32))),
    ("bmm", nt.bmm, (((2, 3, 4), _F32), ((2, 4, 5), _F32))),
    ("linear", F.linear, (((2, 3), _F32), ((4, 3), _F32), ((4,), _F32))),
    ("addmm", nt.addmm, (((2, 2), _F32), ((2, 3), _F32), ((3, 2), _F32))),
    ("baddbmm", nt.baddbmm, (((2, 3, 5), _F32), ((2, 3, 4), _F32), ((2, 4, 5), _F32))),
    ("mv", nt.mv, (((2, 3), _F32), ((3,), _F32))),
    ("dot", nt.dot, (((3,), _F32), ((3,), _F32))),
    ("addmv", nt.addmv, (((2,), _F32), ((2, 3), _F32), ((3,), _F32))),
    ("index_add", lambda x, i, s: nt.index_add(x, 0, i, s), (((4, 3), _F32), ((2,), _I64), ((2, 3), _F32))),
    ("embedding", lambda w, i: F.embedding(i, w), (((4, 3), _F32), ((2,), _I64))),
    ("index_select", lambda x, i: nt.index_select(x, 0, i), (((4, 3), _F32), ((2,), _I64))),
    ("gather", lambda x, i: nt.gather(x, 1, i), (((2, 4), _F32), ((2, 2), _I64))),
    ("scatter", lambda x, i, s: nt.scatter(x, 1, i, s), (((2, 4), _F32), ((2, 2), _I64), ((2, 2), _F32))),
    ("scatter_add", lambda x, i, s: nt.scatter_add(x, 1, i, s), (((2, 4), _F32), ((2, 2), _I64), ((2, 2), _F32))),
    ("scatter_reduce", lambda x, i, s: nt.scatter_reduce(x, 1, i, s, "sum"),
     (((2, 4), _F32), ((2, 2), _I64), ((2, 2), _F32))),
    ("where", nt.where, (((2, 3), _BOOL), ((2, 3), _F32), ((2, 3), _F32))),
]


@pytest.mark.cardless
@pytest.mark.parametrize("name, call, specs", PUBLIC_APART_CALLS, ids=[c[0] for c in PUBLIC_APART_CALLS])
def test_public_doors_refuse_host_and_apart_operands_before_any_launch(two_cards, name, call, specs):
    for devices in itertools.product(("cpu", "cuda:0", "cuda:1"), repeat=len(specs)):
        if len(set(devices)) == 1 and devices[0] != "cpu":
            continue
        apart = f"^{name}: .*the operands of one call are on one device"
        said = "got a tensor of the host, shape" if set(devices) == {"cpu"} else apart
        with pytest.raises(RuntimeError, match=said) as refusal:
            call(*(_typed(*sh, device=d, dtype=dt) for (sh, dt), d in zip(specs, devices)))
        assert len(set(devices)) != 2 or all(d in str(refusal.value) for d in devices), (devices, refusal.value)
    assert not two_cards, "the rule reads device names alone: nothing is launched"


@pytest.mark.cardless
def test_cat_on_host_matches_torch_and_refuses_mixed_without_a_runtime(two_cards):
    torch = pytest.importorskip("torch")
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    b_np = np.arange(6, 12, dtype=np.float32).reshape(2, 3)
    a_h = Tensor.from_numpy(a_np, device="cpu")
    b_h = Tensor.from_numpy(b_np, device="cpu")
    for dim in (0, 1):
        want = torch.cat([torch.from_numpy(a_np), torch.from_numpy(b_np)], dim=dim).numpy()
        got = nt.cat([a_h, b_h], dim=dim)
        assert got.is_cpu and np.array_equal(got.numpy(), want)
        # non-contiguous host tensors
        want_t = torch.cat([torch.from_numpy(a_np).t(), torch.from_numpy(b_np).t()], dim=dim).numpy()
        got_t = nt.cat([a_h.transpose(0, 1), b_h.transpose(0, 1)], dim=dim)
        assert got_t.is_cpu and np.array_equal(got_t.numpy(), want_t)
    # mixed host + device (including non-contiguous device and empty host) refused before any copy or launch
    noncontig_gpu = _host(3, 2, device="cuda:0").transpose(0, 1)
    for pair in (
        [_host(2, 3, device="cpu"), _host(2, 3, device="cuda:0")],
        [_host(2, 3, device="cuda:0"), _host(2, 3, device="cpu")],
        [_host(2, 3, device="cpu"), noncontig_gpu],
        [_host(0, 3, device="cpu"), _host(2, 3, device="cuda:0")],
    ):
        with pytest.raises(RuntimeError, match="cat: every tensor is expected on one device"):
            nt.cat(pair, dim=0)
    assert not two_cards, "cat on host and mixed refusals never ask for a GPU runtime"


@pytest.mark.cardless
@pytest.mark.parametrize("door", [nt.softmax, F.softmax, F.log_softmax], ids=["nt.softmax", "F.softmax", "F.log_softmax"])
def test_softmax_and_log_softmax_refuse_host_and_match_torch_on_0d_and_empty(two_cards, door, monkeypatch):
    torch = pytest.importorskip("torch")
    # host contiguous and non-contiguous refused immediately without runtime
    for x in (_host(2, 3), _host(3, 2).transpose(0, 1), _host(), _host(2, 0)):
        with pytest.raises(RuntimeError, match="got a tensor of the host, shape"):
            door(x, dim=-1 if x.ndim else 0)
    # out-of-range dim refused with IndexError as torch does
    for shape, bad_dim in (((), 1), ((), -2), ((2, 3), 2), ((2, 3), -3)):
        with pytest.raises(IndexError):
            torch.softmax(torch.zeros(shape), dim=bad_dim)
        with pytest.raises(IndexError, match=f"dim {bad_dim} of a tensor of {len(shape)} dimensions"):
            door(_host(*shape), dim=bad_dim)
    assert not two_cards
    # integer tensors refused with NotImplementedError as torch does (0-d and 2-d)
    for shape, dim in (((), 0), ((2, 3), -1)):
        with pytest.raises(NotImplementedError):
            (torch.log_softmax if door is F.log_softmax else torch.softmax)(torch.ones(shape, dtype=torch.long), dim=dim)
        with pytest.raises(NotImplementedError, match="not implemented for int64"):
            door(_typed(*shape, device="cuda:0", dtype=_I64), dim=dim)
    # 0-d and empty on a device produce torch's scalar (1.0/0.0 for finite, nan for nan/+inf/-inf) without ZeroDivisionError
    from nbxtensor._impl.ops import attention_wrappers as AW
    monkeypatch.setattr(AW, "set_device", lambda t: None)
    vals = {}
    monkeypatch.setattr(AW._ew, "sub", lambda a, b: vals[id(a)] - vals[id(b)])
    monkeypatch.setattr(AW._ew, "add", lambda a, b: float(a) + float(b))
    monkeypatch.setattr(AW._nt, "empty_like", lambda t: _host(*t.shape, device=str(t.device)))
    torch_fn = torch.log_softmax if door is F.log_softmax else torch.softmax
    import math
    for val in (2.5, float("nan"), float("inf"), float("-inf")):
        t0 = _host(device="cuda:0")
        vals[id(t0)] = val
        for dim in (0, -1):
            got = door(t0, dim=dim)
            want = torch_fn(torch.tensor(val), dim=dim).item()
            if math.isnan(want):
                assert math.isnan(got), (val, dim, got, want)
            else:
                assert got == want
    empty_out = door(_host(2, 0, device="cuda:0"), dim=1)
    assert tuple(empty_out.shape) == tuple(torch_fn(torch.zeros(2, 0), dim=1).shape) == (2, 0)


@pytest.mark.cardless
def test_index_add_on_0d_matches_torch_and_never_raises_zero_division(two_cards, monkeypatch):
    torch = pytest.importorskip("torch")
    # Out-of-range dim on 0-d -> IndexError (matches torch)
    for bad_dim in (1, -2):
        with pytest.raises(IndexError):
            torch.tensor(2.0).index_add(bad_dim, torch.tensor([0]), torch.tensor(3.0))
        with pytest.raises(IndexError, match=f"dim {bad_dim} of a tensor of 0 dimensions"):
            nt.index_add(_typed(), bad_dim, _typed(1, dtype=_I64), _typed())
    # 2-D index -> IndexError (matches torch)
    with pytest.raises(IndexError):
        torch.tensor(2.0).index_add(0, torch.tensor([[0]]), torch.tensor(3.0))
    with pytest.raises(IndexError, match="index_add: the index is a vector"):
        nt.index_add(_typed(), 0, _typed(1, 1, dtype=_I64), _typed())
    # Non-0-d source -> RuntimeError (matches torch)
    with pytest.raises(RuntimeError):
        torch.tensor(2.0).index_add(0, torch.tensor([0]), torch.tensor([3.0]))
    with pytest.raises(RuntimeError, match="index_add along dim 0 of a tensor of shape"):
        nt.index_add(_typed(), 0, _typed(1, dtype=_I64), _typed(1))
    # Empty or length-2 index on 0-d -> IndexError (matches torch)
    for bad_n in (0, 2):
        with pytest.raises(IndexError):
            torch.tensor(2.0).index_add(0, torch.zeros(bad_n, dtype=torch.long), torch.tensor(3.0))
        with pytest.raises(IndexError, match="takes 1 index"):
            nt.index_add(_typed(), 0, _typed(bad_n, dtype=_I64), _typed())
    # Valid 0-d shapes on host or mixed devices -> refused by device rule, never ZeroDivisionError
    for idx_shape in ((), (1,)):
        for dim in (0, -1):
            assert torch.tensor(2.0).index_add(dim, torch.zeros(idx_shape, dtype=torch.long), torch.tensor(3.0)).item() == 5.0
            with pytest.raises(RuntimeError, match="got a tensor of the host, shape"):
                nt.index_add(_typed(), dim, _typed(*idx_shape, dtype=_I64), _typed())
            with pytest.raises(RuntimeError, match="^index_add: .*the operands of one call are on one device"):
                nt.index_add(_typed(device="cuda:0"), dim, _typed(*idx_shape, device="cpu", dtype=_I64),
                             _typed(device="cuda:0"))
    # Valid 0-d shapes on a device delegate to 1-D (1,) index_add and squeeze back to ()
    from nbxtensor._impl.ops import index_wrappers as IW
    real = IW.index_add_wrapper
    seen = []

    def spy(x, dim, index, source, alpha=1.0):
        if x.ndim == 1:
            seen.append((tuple(x.shape), dim, tuple(index.shape), tuple(source.shape), alpha))
            return x
        return real(x, dim, index, source, alpha)

    monkeypatch.setattr(IW, "index_add_wrapper", spy)
    for idx_shape in ((), (1,)):
        out = real(_typed(device="cuda:0"), -1, _typed(*idx_shape, device="cuda:0", dtype=_I64),
                   _typed(device="cuda:0"), 2.0)
        assert tuple(out.shape) == ()
    assert seen == [((1,), 0, (1,), (1,), 2.0), ((1,), 0, (1,), (1,), 2.0)]
    assert not two_cards


@pytest.mark.cardless
def test_bincount_roll_and_penalize_repeats_on_host_match_torch_without_a_runtime(two_cards):
    torch = pytest.importorskip("torch")
    # bincount on host (with and without weights)
    idx_np = np.array([0, 2, 2, 1, 2], dtype=np.int64)
    w_np = np.array([1.0, 2.5, 0.5, 4.0, 1.0], dtype=np.float32)
    got_bc = nt.bincount(Tensor.from_numpy(idx_np, device="cpu"), minlength=5)
    want_bc = torch.bincount(torch.from_numpy(idx_np), minlength=5).numpy()
    assert got_bc.is_cpu and np.array_equal(got_bc.numpy(), want_bc)
    got_bcw = nt.bincount(Tensor.from_numpy(idx_np, device="cpu"), weights=Tensor.from_numpy(w_np, device="cpu"))
    want_bcw = torch.bincount(torch.from_numpy(idx_np), weights=torch.from_numpy(w_np)).numpy()
    assert got_bcw.is_cpu and np.allclose(got_bcw.numpy(), want_bcw)
    with pytest.raises(RuntimeError, match="^bincount: .*the operands of one call are on one device"):
        nt.bincount(_typed(4, device="cpu", dtype=_I64), weights=_typed(4, device="cuda:0", dtype=_F32))
    # roll on host (single dim, multi-dim, dims=None)
    x_np = np.arange(12, dtype=np.float32).reshape(3, 4)
    x_h = Tensor.from_numpy(x_np, device="cpu")
    for shifts, dims in ((1, 0), (-1, 1), ((1, -2), (0, 1)), (3, None)):
        got_r = nt.roll(x_h, shifts, dims=dims)
        want_r = torch.roll(torch.from_numpy(x_np), shifts, dims=dims).numpy()
        assert got_r.is_cpu and np.array_equal(got_r.numpy(), want_r)
    # penalize_repeats on host
    logits_np = np.array([[2.0, -2.0, 4.0, 1.0]], dtype=np.float32)
    logits_h = Tensor.from_numpy(logits_np.copy(), device="cpu")
    got_p = nt.penalize_repeats(logits_h, Tensor.from_numpy(np.array([0, 1], dtype=np.int64), device="cpu"), 2.0)
    assert got_p.is_cpu and np.array_equal(got_p.numpy(), np.array([[1.0, -4.0, 4.0, 1.0]], dtype=np.float32))
    assert not two_cards


@pytest.mark.cardless
def test_multi_operand_public_doors_refuse_mixed_and_two_cards_and_keep_0d_host_scalar(two_cards, monkeypatch):
    """Sweep every multi-operand public door on (host, device), (device, host), (cuda:0, cuda:1) and all-host."""
    torch = pytest.importorskip("torch")
    s23 = ((2, 3), _F32)
    s23i = ((2, 3), _I64)
    s23b = ((2, 3), _BOOL)
    doors_refuse_all = {
        "add": (nt.add, [s23, s23]),
        "add_bias": (nt.add, [s23, ((3,), _F32)]),
        "sub": (nt.sub, [s23, s23]),
        "sub_from": (nt.sub_from, [s23, s23]),
        "mul": (nt.mul, [s23, s23]),
        "div": (nt.div, [s23, s23]),
        "floor_divide": (nt.floor_divide, [s23, s23]),
        "floor_divide_int": (nt.floor_divide, [s23i, s23i]),
        "remainder": (nt.remainder, [s23, s23]),
        "pow": (nt.pow, [s23, s23]),
        "maximum": (nt.maximum, [s23, s23]),
        "minimum": (nt.minimum, [s23, s23]),
        "eq": (nt.eq, [s23, s23]),
        "ne": (nt.ne, [s23, s23]),
        "gt": (nt.gt, [s23, s23]),
        "ge": (nt.ge, [s23, s23]),
        "lt": (nt.lt, [s23, s23]),
        "le": (nt.le, [s23, s23]),
        "equal": (nt.equal, [s23, s23]),
        "logical_and": (nt.logical_and, [s23b, s23b]),
        "logical_or": (nt.logical_or, [s23b, s23b]),
        "logical_xor": (nt.logical_xor, [s23b, s23b]),
        "bitwise_and": (nt.bitwise_and, [s23i, s23i]),
        "bitwise_or": (nt.bitwise_or, [s23i, s23i]),
        "bitwise_left_shift": (nt.bitwise_left_shift, [s23i, s23i]),
        "bitwise_right_shift": (nt.bitwise_right_shift, [s23i, s23i]),
        "complex": (nt.complex, [s23, s23]),
        "fill_where": (lambda x, m: nt.fill_where(x, m, 1.0), [s23, s23b]),
        "addcmul": (nt.addcmul, [s23, s23, s23]),
        "addcdiv": (nt.addcdiv, [s23, s23, s23]),
        "lerp": (nt.lerp, [s23, s23, s23]),
        "clamp": (nt.clamp, [s23, s23, s23]),
        "addr": (nt.addr, [s23, ((2,), _F32), ((3,), _F32)]),
        "bucketize": (nt.bucketize, [s23, ((4,), _F32)]),
        "layer_norm": (lambda x, w, b: F.layer_norm(x, (3,), w, b), [s23, ((3,), _F32), ((3,), _F32)]),
        "group_norm": (lambda x, w, b: F.group_norm(x, 1, w, b), [((2, 3, 4), _F32), ((3,), _F32), ((3,), _F32)]),
        "batch_norm": (lambda x, w, b: F.batch_norm(x, None, None, w, b, training=True), [((2, 3, 4), _F32), ((3,), _F32), ((3,), _F32)]),
        "prelu": (F.prelu, [((2, 3, 4), _F32), ((3,), _F32)]),
        "repeat_interleave": (lambda x, r: nt.repeat_interleave(x, r, 0), [s23, ((2,), _I64)]),
    }
    for name, (fn, specs) in doors_refuse_all.items():
        # all-host -> refused by set_device
        with pytest.raises(RuntimeError, match="got a tensor of the host, shape"):
            fn(*(_typed(*sh, device="cpu", dtype=dt) for sh, dt in specs))
        # mixed (cuda:0 with cpu in every non-first position, and cpu first with cuda:0) + 2-card (cuda:0, cuda:1)
        n_args = len(specs)
        combos = (
            [("cuda:0",) + tuple("cpu" if j == i else "cuda:0" for j in range(1, n_args)) for i in range(1, n_args)]
            + [("cpu",) + ("cuda:0",) * (n_args - 1)]
            + [("cuda:0",) + tuple("cuda:1" if j == i else "cuda:0" for j in range(1, n_args)) for i in range(1, n_args)]
        )
        for devs in combos:
            with pytest.raises(RuntimeError, match="the operands of one call are on one device"):
                fn(*(_typed(*sh, device=d, dtype=dt) for (sh, dt), d in zip(specs, devs)))

    # Host-capable multi-operand doors: work on all-host matching torch, refuse mixed and two-card
    host_doors = {
        "cat": (lambda x, y: nt.cat([x, y], dim=0), "every tensor is expected on one device"),
        "concat": (lambda x, y: nt.concat([x, y], dim=0), "every tensor is expected on one device"),
        "stack": (lambda x, y: nt.stack([x, y], dim=0), "every tensor is expected on one device"),
        "slice_scatter": (lambda x, y: nt.slice_scatter(x, y, 0, 0, 1), "the operands of one call are on one device"),
        "select_scatter": (lambda x, y: nt.select_scatter(x, y, 0, 0), "the operands of one call are on one device"),
        "isin": (nt.isin, "the operands of one call are on one device"),
    }
    for name, (fn, msg) in host_doors.items():
        y_shape = (1, 3) if name == "slice_scatter" else (3,) if name == "select_scatter" else (2, 3)
        for devs in (("cuda:0", "cpu"), ("cpu", "cuda:0"), ("cuda:0", "cuda:1")):
            with pytest.raises(RuntimeError, match=msg):
                fn(_typed(2, 3, device=devs[0]), _typed(*y_shape, device=devs[1]))
    # Verify host parity with torch for isin, slice_scatter, select_scatter
    a_np = np.arange(6, dtype=np.float32).reshape(2, 3)
    s_np = np.array([[10.0, 20.0, 30.0]], dtype=np.float32)
    got_ss = nt.slice_scatter(Tensor.from_numpy(a_np, device="cpu"), Tensor.from_numpy(s_np, device="cpu"), 0, 1, 2)
    want_ss = torch.slice_scatter(torch.from_numpy(a_np), torch.from_numpy(s_np), 0, 1, 2).numpy()
    assert got_ss.is_cpu and np.array_equal(got_ss.numpy(), want_ss)
    got_sel = nt.select_scatter(Tensor.from_numpy(a_np, device="cpu"), Tensor.from_numpy(s_np[0], device="cpu"), 0, 0)
    want_sel = torch.select_scatter(torch.from_numpy(a_np), torch.from_numpy(s_np[0]), 0, 0).numpy()
    assert got_sel.is_cpu and np.array_equal(got_sel.numpy(), want_sel)
    e_np = np.array([1, 2, 3, 4], dtype=np.int64)
    t_np = np.array([2, 4], dtype=np.int64)
    got_in = nt.isin(Tensor.from_numpy(e_np, device="cpu"), Tensor.from_numpy(t_np, device="cpu"))
    want_in = torch.isin(torch.from_numpy(e_np), torch.from_numpy(t_np)).numpy()
    assert got_in.is_cpu and np.array_equal(got_in.numpy(), want_in)

    # 0-d host scalar alongside a device tensor is accepted (never refused as apart)
    from nbxtensor._impl.ops import wrappers as W
    reached = []
    def stop_at_device(t):
        reached.append(t._device)
        raise StopIteration("reached device launch")
    monkeypatch.setattr(W, "set_device", stop_at_device)
    from nbxtensor._impl.ops import elementwise_wrappers as EW
    monkeypatch.setattr(EW, "set_device", stop_at_device)
    scalar0 = Tensor.from_numpy(np.array(2.0, dtype=np.float32), device="cpu")
    for fn in (
        lambda: nt.add(_typed(2, 3, device="cuda:0"), scalar0),
        lambda: nt.eq(_typed(2, 3, device="cuda:0"), scalar0),
        lambda: nt.pow(_typed(2, 3, device="cuda:0"), scalar0),
        lambda: nt.clamp(_typed(2, 3, device="cuda:0"), min=scalar0),
    ):
        reached.clear()
        with pytest.raises(StopIteration):
            fn()
        assert reached == ["cuda:0"]
    assert not two_cards


@pytest.mark.cardless
def test_copy_between_host_and_device_uses_h2d_and_d2h_never_d2d(two_cards, monkeypatch):
    """copy_(cuda <- cpu) uses kind=1 (H2D) and copy_(cpu <- cuda) uses to('cpu') (D2H), never kind=3."""
    calls = []
    monkeypatch.setattr(allocator.DeviceAllocator, "ensure_launch_device", staticmethod(lambda idx: None))
    monkeypatch.setattr(allocator.DeviceAllocator, "memcpy",
                        staticmethod(lambda dst, src, n, kind=3: calls.append((dst, src, n, kind))))
    dst_gpu = _typed(2, 3, device="cuda:0")
    src_cpu = Tensor.from_numpy(np.arange(6, dtype=np.float32).reshape(2, 3), device="cpu")
    dst_gpu.copy_(src_cpu)
    assert len(calls) == 1 and calls[0][3] == 1, calls
    # Broadcast cpu -> gpu stages on host then H2D kind=1
    calls.clear()
    src_row = Tensor.from_numpy(np.arange(3, dtype=np.float32), device="cpu")
    dst_gpu.copy_(src_row)
    assert len(calls) == 1 and calls[0][3] == 1 and calls[0][2] == dst_gpu._nbytes, calls
    # D2H: cpu <- gpu converts via to("cpu") and copies on host (no kind=3)
    calls.clear()
    dst_cpu = Tensor.from_numpy(np.zeros((2, 3), dtype=np.float32), device="cpu")
    src_gpu = _typed(2, 3, device="cuda:0")
    monkeypatch.setattr(Tensor, "to", lambda self, *a, **k: src_cpu if a == ("cpu",) else self)
    dst_cpu.copy_(src_gpu)
    assert np.array_equal(dst_cpu.numpy(), src_cpu.numpy()) and not calls
    assert not two_cards


@pytest.mark.cardless
def test_mm_quantized_and_out_dtype_refuse_before_cast_or_launch(two_cards, monkeypatch):
    """_mm_quantized refuses host/mixed/2-card operands; mm/bmm/addmm/baddbmm refuse before _in_out_dtype casts."""
    from nbxtensor._impl.ops import linalg_wrappers as LA
    from nbxtensor.quant.quantized_tensor import QuantizedTensor

    # Due 1: _mm_quantized direct and via nt.mm
    def _qt(dev):
        qw = _typed(3, 2, device=dev, dtype=DType.int32)
        sc = _typed(1, 2, device=dev, dtype=_F32)
        mn = _typed(1, 2, device=dev, dtype=_F32)
        qt = QuantizedTensor(qw, sc, mn, (2, 3), transposed=True)
        return qt

    with pytest.raises(RuntimeError, match="got a tensor of the host, shape"):
        LA._mm_quantized(_typed(2, 3, device="cpu"), _qt("cpu"))
    for d_a, d_q in (("cuda:0", "cpu"), ("cpu", "cuda:0"), ("cuda:0", "cuda:1")):
        with pytest.raises(RuntimeError, match="^mm: .*the operands of one call are on one device"):
            LA._mm_quantized(_typed(2, 3, device=d_a), _qt(d_q))

    # Due 2: out_dtype never casts before refuse_apart
    cast_called = []
    monkeypatch.setattr(LA, "_in_out_dtype", lambda *a, **k: (cast_called.append(a[0]), a[2:])[1])
    for fn in (
        lambda: LA.mm(_typed(2, 3, device="cuda:0"), _typed(3, 2, device="cpu"), out_dtype=DType.float16),
        lambda: LA.bmm(_typed(1, 2, 3, device="cuda:0"), _typed(1, 3, 2, device="cpu"), out_dtype=DType.float16),
        lambda: LA.addmm(_typed(2, 2, device="cuda:0"), _typed(2, 3, device="cpu"), _typed(3, 2, device="cuda:0"), out_dtype=DType.float16),
        lambda: LA.baddbmm_wrapper(_typed(1, 2, 2, device="cuda:0"), _typed(1, 2, 3, device="cpu"), _typed(1, 3, 2, device="cuda:0"), out_dtype=DType.float16),
    ):
        with pytest.raises(RuntimeError, match="the operands of one call are on one device"):
            fn()
    assert not cast_called, f"_in_out_dtype ran before refuse_apart: {cast_called}"
    assert not two_cards


@pytest.mark.cardless
def test_bincount_float_and_overlapping_host_copy_match_torch_refusals(two_cards):
    """bincount refuses float/2-d inputs as torch does; overlapping host copy_ refuses as torch does."""
    torch = pytest.importorskip("torch")
    # bincount float & 2-d
    with pytest.raises(NotImplementedError):
        torch.bincount(torch.tensor([1.0, 2.0]))
    with pytest.raises(NotImplementedError, match="bincount: not implemented for float32"):
        nt.bincount(Tensor.from_numpy(np.array([1.0, 2.0], dtype=np.float32), device="cpu"))
    with pytest.raises(RuntimeError):
        torch.bincount(torch.tensor([[1, 2]]))
    with pytest.raises(RuntimeError, match="1-d non-negative integral"):
        nt.bincount(Tensor.from_numpy(np.array([[1, 2]], dtype=np.int64), device="cpu"))
    # overlapping host copy_
    x = Tensor.from_numpy(np.arange(5, dtype=np.float32), device="cpu")
    tx = torch.arange(5)
    with pytest.raises(RuntimeError):
        tx[1:].copy_(tx[:-1])
    with pytest.raises(RuntimeError, match="refer to a single memory location"):
        x.narrow(0, 1, 4).copy_(x.narrow(0, 0, 4))
    # expanded (internal overlap) dst refused
    z = Tensor.from_numpy(np.zeros((1, 4), dtype=np.float32), device="cpu")
    ones = Tensor.from_numpy(np.ones((3, 4), dtype=np.float32), device="cpu")
    with pytest.raises(RuntimeError, match="more than one element of the written-to tensor"):
        z.expand(3, 4).copy_(ones)
    # exact self-copy and disjoint slices succeed as torch does
    x.copy_(x)
    assert np.array_equal(x.numpy(), np.arange(5, dtype=np.float32))
    x.narrow(0, 0, 2).copy_(x.narrow(0, 2, 2))
    assert np.array_equal(x.numpy(), np.array([2, 3, 2, 3, 4], dtype=np.float32))
    assert not two_cards


@pytest.mark.cardless
def test_ordered_comparisons_host_0d_never_recurse_and_mirror_only_device_b(monkeypatch):
    """gt/ge/lt/le on host 0-d x host 0-d raise named host refusal (never RecursionError);
    mirrors lt->gt and ge->le flip only when b is on a device."""
    from nbxtensor._impl.ops import elementwise_wrappers as EW
    h0 = Tensor.from_numpy(np.array(2.0, dtype=np.float32), device="cpu")
    h1 = Tensor.from_numpy(np.array([1.0, 3.0], dtype=np.float32), device="cpu")
    for op in (nt.gt, nt.ge, nt.lt, nt.le):
        for a, b in ((h0, h0), (h0, h1), (h1, h0), (2.0, h0), (h0, 2.0)):
            with pytest.raises(RuntimeError, match="got a tensor of the host, shape"):
                op(a, b)

    # Mirrors lt(host_0d, dev) -> gt_scalar_kernel and ge(host_0d, dev) -> le_scalar_kernel
    seen = []
    class _Stop(Exception):
        pass
    def _rec(name):
        class _K:
            def __getitem__(self, grid):
                def _call(*args, **kwargs):
                    seen.append(name)
                    raise _Stop(name)
                return _call
        return _K()
    from types import SimpleNamespace
    monkeypatch.setattr(sys.modules[Tensor.__module__], "_rt", SimpleNamespace(gpu_backend=lambda: "cuda", _cached_device_idx=lambda: 0))
    monkeypatch.setattr(EW, "gt_scalar_kernel", _rec("gt_scalar"))
    monkeypatch.setattr(EW, "le_scalar_kernel", _rec("le_scalar"))
    monkeypatch.setattr(EW, "lt_scalar_kernel", _rec("lt_scalar"))
    monkeypatch.setattr(EW, "ge_scalar_kernel", _rec("ge_scalar"))
    monkeypatch.setattr(EW, "set_device", lambda *a, **k: None)
    monkeypatch.setattr(EW._core, "set_device", lambda *a, **k: None)
    monkeypatch.setattr(EW, "_ew_meta", lambda n: {})
    monkeypatch.setattr(EW._nt, "empty", lambda shape, dtype, device=None: _typed(*shape, device=str(device or "cuda:0"), dtype=dtype))
    dev = _typed(2, 3, device="cuda:0")
    for fn, expected in ((nt.lt, "gt_scalar"), (nt.ge, "le_scalar")):
        seen.clear()
        with pytest.raises(_Stop):
            fn(h0, dev)
        assert seen == [expected], f"{fn.__name__}(host_0d, dev) called {seen}, expected [{expected}]"


@pytest.mark.cardless
def test_two_operand_doors_sweep_0d_nd_host_card_two_cards_both_orders(monkeypatch):
    """Sweep all two-operand public doors across 0-d/n-d and cpu/cuda:0/cuda:1 in both orders:
    valid (0-d host, device) pairs are accepted in both orders; all invalid pairs are refused by name;
    never RecursionError, AttributeError, or an unguarded launch."""
    import itertools
    from types import SimpleNamespace
    from nbxtensor.memory import allocator

    class _ReachedDevice(Exception):
        pass

    def _stop(tag):
        def _f(*a, **k):
            raise _ReachedDevice(tag)
        return _f
    D = allocator.DeviceAllocator
    monkeypatch.setattr(D, "ensure_launch_device", staticmethod(_stop("launch")))
    for meth in ("malloc", "malloc_device", "malloc_direct", "alloc_device", "allocate", "memcpy", "fill_device_bytes", "_driver_malloc"):
        if hasattr(D, meth):
            monkeypatch.setattr(D, meth, staticmethod(_stop(meth)))
    monkeypatch.setattr(sys.modules[Tensor.__module__], "_rt", SimpleNamespace(gpu_backend=lambda: "cuda", _cached_device_idx=lambda: 0))

    host_0d_accepting = (
        "add", "sub", "mul", "div", "floor_divide", "remainder", "pow",
        "maximum", "minimum", "eq", "ne", "ge", "gt", "le", "lt",
        "logical_and", "logical_or", "logical_xor", "sub_from",
        "bitwise_and", "bitwise_or", "bitwise_left_shift", "bitwise_right_shift",
    )
    strict_same_device = ("complex", "equal", "isin")
    all_ops = host_0d_accepting + strict_same_device

    for op_name in all_ops:
        op = getattr(nt, op_name)
        dt = DType.int64 if op_name.startswith("bitwise") else _F32
        for sa, sb in itertools.product(((), (2, 3)), repeat=2):
            for da, db in (("cpu", "cpu"), ("cpu", "cuda:0"), ("cuda:0", "cpu"), ("cuda:0", "cuda:1"), ("cuda:1", "cuda:0")):
                a = _typed(*sa, device=da, dtype=dt)
                b = _typed(*sb, device=db, dtype=dt)
                expect_accept = (
                    op_name in host_0d_accepting
                    and ((da == "cpu" and sa == () and db == "cuda:0") or (db == "cpu" and sb == () and da == "cuda:0"))
                )
                if expect_accept:
                    with pytest.raises(_ReachedDevice):
                        op(a, b)
                elif op_name == "isin" and da == "cpu" and db == "cpu":
                    out = op(a, b)
                    assert out._device == "cpu"
                else:
                    with pytest.raises(RuntimeError) as exc:
                        op(a, b)
                    msg = str(exc.value)
                    assert ("one device" in msg or "got a tensor of the host" in msg), f"{op_name}({sa}@{da},{sb}@{db}): {msg}"

    # Python numbers passed to equal / isin: named TypeError, never AttributeError
    h0 = Tensor.from_numpy(np.array(1, dtype=np.int64), device="cpu")
    for op, arg0, arg1 in ((nt.equal, "input", "other"), (nt.isin, "elements", "test_elements")):
        with pytest.raises(TypeError, match=arg0):
            op(2, h0)
        with pytest.raises(TypeError, match=arg1):
            op(h0, 2)


@pytest.mark.cardless
def test_zero_d_and_guard_mutants_killed(monkeypatch):
    """Targeted tests killing every surviving guard/0-d mutant:
    _spread_first_operand, _prepare_binary 0-d branches, _prepare_binary_strided,
    clamp max_val host 0-d, add_inplace, _int_operands b host 0-d, lerp weight host 0-d."""
    from types import SimpleNamespace
    from nbxtensor.memory import allocator
    from nbxtensor.nn import functional as F

    class _ReachedDevice(Exception):
        pass

    def _stop(tag):
        def _f(*a, **k):
            raise _ReachedDevice(tag)
        return _f
    D = allocator.DeviceAllocator
    monkeypatch.setattr(D, "ensure_launch_device", staticmethod(_stop("launch")))
    for meth in ("malloc", "malloc_device", "malloc_direct", "alloc_device", "allocate", "memcpy", "fill_device_bytes", "_driver_malloc"):
        if hasattr(D, meth):
            monkeypatch.setattr(D, meth, staticmethod(_stop(meth)))
    monkeypatch.setattr(sys.modules[Tensor.__module__], "_rt", SimpleNamespace(gpu_backend=lambda: "cuda", _cached_device_idx=lambda: 0))

    # 1. _spread_first_operand refuse_apart (non-commutative 0-d on cuda:1 vs n-d on cuda:0)
    with pytest.raises(RuntimeError, match="the operands of one call are on one device"):
        nt.sub(_typed(device="cuda:1"), _typed(2, 3, device="cuda:0"))
    # 2. _prepare_binary first 0-d device branch (n-d cuda:0 + 0-d cuda:1, n-d cpu + 0-d cuda:0)
    with pytest.raises(RuntimeError, match="the operands of one call are on one device"):
        nt.add(_typed(2, 3, device="cuda:0"), _typed(device="cuda:1"))
    with pytest.raises(RuntimeError, match="the operands of one call are on one device"):
        nt.add(_typed(2, 3, device="cpu"), _typed(device="cuda:0"))
    # 3. _prepare_binary second 0-d device branch (0-d cuda:1 + n-d cuda:0, 0-d cuda:0 + n-d cpu)
    with pytest.raises(RuntimeError, match="the operands of one call are on one device"):
        nt.add(_typed(device="cuda:1"), _typed(2, 3, device="cuda:0"))
    with pytest.raises(RuntimeError, match="the operands of one call are on one device"):
        nt.add(_typed(device="cuda:0"), _typed(2, 3, device="cpu"))
    # 4. _prepare_binary_strided refuse_apart (broadcasting non-same-shape tensors on two cards)
    with pytest.raises(RuntimeError, match="the operands of one call are on one device"):
        nt.add(_typed(2, 1, device="cuda:0"), _typed(1, 3, device="cuda:1"))
    # 5. clamp max_val host 0-d accepted (reaches device launch, not refused)
    with pytest.raises(_ReachedDevice):
        nt.clamp(_typed(2, 3, device="cuda:0"), max=Tensor.from_numpy(np.array(1.0, dtype=np.float32), device="cpu"))
    # 6. add_inplace (add_) guard refuses mixed & two-card operands
    for d0, d1 in (("cuda:0", "cpu"), ("cpu", "cuda:0"), ("cuda:0", "cuda:1")):
        with pytest.raises(RuntimeError, match="^add_: .*the operands of one call are on one device"):
            F.add_inplace(_typed(2, 3, device=d0), _typed(2, 3, device=d1))
    # 7. _int_operands b host 0-d accepted (reaches device launch, not refused by integer_op)
    with pytest.raises(_ReachedDevice):
        nt.floor_divide(_typed(2, 3, device="cuda:0", dtype=DType.int64), Tensor.from_numpy(np.array(2, dtype=np.int64), device="cpu"))
    # 9. lerp weight host 0-d accepted (reaches device alloc/launch, not refused by lerp)
    with pytest.raises(_ReachedDevice):
        nt.lerp(_typed(2, 3, device="cuda:0"), _typed(2, 3, device="cuda:0"), Tensor.from_numpy(np.array(0.5, dtype=np.float32), device="cpu"))
