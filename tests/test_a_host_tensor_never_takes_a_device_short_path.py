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
from nbxtensor import device as D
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
        said = "in host memory" if set(devices) == {"cpu"} else "the operands of one call are on one device"
        with pytest.raises(RuntimeError, match=f"^{name}: .*{said}") as refusal:
            call(*(_host(*s, device=d) for s, d in zip(shapes, devices)))
        assert all(d in str(refusal.value) for d in set(devices)) or len(set(devices)) == 3, (devices, refusal.value)
    assert not two_cards, "the rule reads device names alone: nothing is launched"


@pytest.mark.cardless
def test_a_host_mask_of_an_attention_on_a_device_is_refused_by_name(two_cards):
    q = _host(1, 2, 3, 4, device="cuda:0")
    with pytest.raises(RuntimeError, match="attn_mask is on cpu:0 and query on cuda:0"):
        F.scaled_dot_product_attention(q, q, q, attn_mask=_host(3, 3))


@pytest.mark.skipif(not D.available(), reason="a device gives the memory")
@pytest.mark.parametrize("shape", [(2, 3), (0, 3)])
def test_empty_like_a_host_tensor_is_on_the_device_it_says(pool, shape):
    got = empty_like(_host(*shape))
    assert tuple(got.shape) == shape and got._dtype == DType.float32 and not got.is_cpu
