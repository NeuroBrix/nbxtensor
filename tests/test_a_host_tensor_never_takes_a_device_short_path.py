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
def test_softmax_and_log_softmax_refuse_host_and_match_torch_on_0d_and_empty(no_runtime, door, monkeypatch):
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
    assert not no_runtime
    # 0-d and empty on a device produce torch's scalar (1.0 / 0.0) and empty shape without ZeroDivisionError
    from nbxtensor._impl.ops import attention_wrappers as AW
    monkeypatch.setattr(AW, "set_device", lambda t: None)
    created = []
    monkeypatch.setattr(AW._nt, "ones", lambda shape, dtype=None, device=None: (created.append(("ones", shape, dtype)), 1.0)[1])
    monkeypatch.setattr(AW._nt, "zeros", lambda shape, dtype=None, device=None: (created.append(("zeros", shape, dtype)), 0.0)[1])
    monkeypatch.setattr(AW._nt, "empty_like", lambda t: _host(*t.shape, device=str(t.device)))
    expected_val = 0.0 if door is F.log_softmax else 1.0
    torch_fn = torch.log_softmax if door is F.log_softmax else torch.softmax
    for dim in (0, -1):
        assert door(_host(device="cuda:0"), dim=dim) == torch_fn(torch.tensor(2.5), dim=dim).item() == expected_val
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
