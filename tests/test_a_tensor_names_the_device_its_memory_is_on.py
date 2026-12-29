# Copyright NeuroBrix, Apache-2.0
"""A tensor's `device` is a `nbxtensor.Device`: the card its memory is on, by the backend in force and the
allocator's index, or the host. It used to return the tensor itself, whose `index` was 0 on every card. Each act has
one name: the old movers and readers are gone, and `to_device` refuses what is not a device of this backend."""
import numpy as np
import pytest

from nbxtensor.device import Device
from nbxtensor.tensor import Tensor
from nbxtensor.backend import runtime
from nbxtensor.device import DeviceNotNamed
from nbxtensor.dtype.nbx_dtype import DType


def _on(kind: str, index: int, monkeypatch) -> Tensor:
    monkeypatch.setattr(runtime, "gpu_backend", lambda: kind)
    return Tensor(0, (0,), (1,), DType.float32, "cuda", device_idx=index)     # nothing allocated: no card touched


@pytest.mark.cardless
def test_a_tensor_on_the_second_card_says_so(monkeypatch):
    t = _on("cuda", 1, monkeypatch)
    assert t.device == Device("cuda", 1) and (t.device.kind, t.device.index) == ("cuda", 1)


@pytest.mark.cardless
def test_a_host_tensor_is_on_the_host():
    t = Tensor(0, (0,), (1,), DType.float32, "cpu")
    assert t.device == Device("cpu", 0)


@pytest.mark.cardless
def test_the_old_names_are_gone():
    gone = ("to_cuda", "to_cuda_async", "to_cpu", "to_cpu_async", "empty_cpu", "pin_memory", "is_cuda",
            "device_idx", "raw_device", "type", "index",
            "empty", "zeros", "ones", "empty_like", "zeros_like", "ones_like", "cat", "stack")
    assert [n for n in gone if hasattr(Tensor, n)] == []
    assert hasattr(Tensor, "from_numpy")                 # the one constructor kept on the class


@pytest.mark.cardless
@pytest.mark.parametrize("where, says", [("cpu", "to_host copies to it"), ("metal:0", "the backend in force is 'cuda'"),
                                          (-1, "integer 0 or above")])
def test_to_device_refuses_what_is_not_a_device_of_this_backend(where, says, monkeypatch):
    t = _on("cuda", 0, monkeypatch)
    with pytest.raises(DeviceNotNamed, match=says):
        t.to_device(where)


def test_a_tensor_prints_the_device_it_is_on(needs_device):
    """Its text said `device=cuda` on every backend, and no index."""
    from nbxtensor.backend.runtime import gpu_backend
    t = Tensor.from_numpy(np.zeros(2, np.float32))
    assert f"device={t.device}," in repr(t) and str(t.device).startswith(gpu_backend())
