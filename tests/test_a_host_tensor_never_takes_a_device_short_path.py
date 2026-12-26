"""The short paths of `cat`, `softmax` and `empty_like` open with the process's memory pool, and serve device tensors
alone. A host tensor took them too: on a host without a GPU runtime a join that does not fit was refused for the missing
runtime instead of its shapes, once anything in the process had opened the pool; with a device, `empty_like` of a host
tensor handed the pool's device memory out under the name "cpu". The answer is now the same, the pool open or closed."""
from types import SimpleNamespace

import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor import device as D
from nbxtensor.backend import launcher, runtime
from nbxtensor.dtype.nbx_dtype import DType
from nbxtensor.functional import creation
from nbxtensor.memory import allocator
from nbxtensor.nn import functional as F
from nbxtensor.shape import contiguous_strides
from nbxtensor.tensor import Tensor, empty_like

HELD = np.zeros(64, np.int64)


def _host(*shape, device="cpu"):
    """A tensor over host memory. `device`: the name it answers to, for a rule that reads names and no memory."""
    return Tensor(HELD.ctypes.data, shape, contiguous_strides(shape), DType.float32, device, owns_data=False)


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
    for module, original in ((creation, "_ORIG_OP"), (F, "_ORIG_NN_OP")):
        ruled = lambda name: lambda *a: name
        module._init_fast()
        monkeypatch.setattr(module, "_op", ruled)
        monkeypatch.setattr(module, original, ruled)
    for devices in (("cpu", "cpu"), ("cpu", "cuda:0"), ("cuda:0", "cpu"), ("cuda:0", "cuda:0", "cpu")):
        for dim in (0, 1):
            assert nt.cat([_host(2, 3, device=name) for name in devices], dim) == "cat", (devices, dim)
    assert F.softmax(_host(2, 3), -1) == "softmax"


@pytest.mark.skipif(not D.available(), reason="a device gives the memory")
@pytest.mark.parametrize("shape", [(2, 3), (0, 3)])
def test_empty_like_a_host_tensor_is_on_the_device_it_says(pool, shape):
    got = empty_like(_host(*shape))
    assert tuple(got.shape) == shape and got._dtype == DType.float32 and not got.is_cpu
