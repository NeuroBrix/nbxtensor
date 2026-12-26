"""A tensor asked on the host is made on the host, by every creation door, and no runtime or device is asked for it."""
import numpy as np
import pytest

import nbxtensor as nt
from nbxtensor import DType, Device
from nbxtensor.tensor import cat, empty, ones, zeros

from _no_device import forbid_the_device

pytestmark = pytest.mark.cardless


@pytest.fixture(autouse=True)
def no_device(monkeypatch):
    forbid_the_device(monkeypatch)


def _host(values, dtype=None):
    return nt.tensor(np.asarray(values), dtype=dtype, device="cpu")


@pytest.mark.parametrize("device", ["cpu", "cpu:0", Device("cpu", 0)])
@pytest.mark.parametrize("dtype", [DType.float32, DType.float16, DType.int64, DType.bool_, DType.float64])
def test_the_creation_doors_answer_on_the_host(device, dtype):
    for made, value in ((nt.zeros(2, 3, dtype=dtype, device=device), 0), (nt.ones(2, 3, dtype=dtype, device=device), 1),
                        (nt.full((2, 3), 1, dtype=dtype, device=device), 1),
                        (zeros((2, 3), dtype, device), 0), (ones((2, 3), dtype, device), 1)):
        assert made.device == Device("cpu", 0) and made.nbx_dtype == dtype
        assert made.numpy().tolist() == np.full((2, 3), value, dtype=dtype.name.rstrip("_")).tolist()
    for made in (nt.empty(2, 3, dtype=dtype, device=device), empty((2, 3), dtype, device)):
        assert made.device == Device("cpu", 0) and made.shape == (2, 3) and made.nbx_dtype == dtype


def test_a_bf16_tensor_of_the_host_holds_its_bits():
    assert nt.full((2,), 1.5, dtype="bfloat16", device="cpu").to(DType.float32).numpy().tolist() == [1.5, 1.5]


@pytest.mark.parametrize("size", [(), (0,), (2, 0, 3)])
def test_a_host_tensor_of_no_dimension_or_no_element(size):
    made = nt.zeros(size, device="cpu")
    assert made.shape == size and made.numpy().tolist() == np.zeros(size).tolist()


def test_the_like_doors_follow_the_host_tensor_or_the_host_named():
    x = _host([[1.0, 2.0]], DType.float32)
    for made, value in ((nt.zeros_like(x), 0), (nt.ones_like(x, device="cpu"), 1), (nt.full_like(x, 7), 7)):
        assert made.device == Device("cpu", 0) and made.numpy().tolist() == [[value, value]]
    assert nt.empty_like(x, device="cpu").device == Device("cpu", 0)


def test_a_host_tensor_owns_what_it_was_made_with():
    a, b = nt.zeros(4, device="cpu"), nt.zeros(4, device="cpu")
    a.fill_(3.0)
    assert a.numpy().tolist() == [3.0] * 4 and b.numpy().tolist() == [0.0] * 4


def test_a_clone_of_a_host_tensor_is_its_own_host_tensor():
    x = _host(np.arange(6, dtype=np.float32).reshape(2, 3))
    for source in (x, x.permute(1, 0), x[:, 1:]):
        expected = source.numpy().tolist()
        copy = source.clone()
        assert copy.device == Device("cpu", 0) and copy.numpy().tolist() == expected
        copy.fill_(9.0)
        assert source.numpy().tolist() == expected


def test_host_tensors_are_joined_on_the_host():
    x, y = _host(np.arange(6, dtype=np.float32).reshape(2, 3)), _host([[7], [8]], DType.int64)
    joined = cat([x, y, x[:, :0]], 1)
    assert joined.device == Device("cpu", 0) and joined.nbx_dtype == DType.float32
    assert joined.numpy().tolist() == [[0, 1, 2, 7], [3, 4, 5, 8]]
    assert cat([x, x], 0).numpy().tolist() == x.numpy().tolist() * 2


def test_a_whole_number_past_64_bits_is_refused_by_name_in_every_dtype():
    for dtype in (DType.bool_, DType.int32, DType.int64, DType.float32, DType.float16):
        x = nt.zeros(2, dtype=dtype, device="cpu")
        for value in (2 ** 64, 2 ** 70, -2 ** 63 - 1):
            for fill in (lambda: x.fill_(value), lambda: nt.full_like(x, value),
                         lambda: nt.full((2,), value, dtype=dtype, device="cpu")):
                with pytest.raises(OverflowError, match=str(value)):
                    fill()
        assert x.numpy().tolist() == [0, 0]
    for value in (2 ** 63, 2 ** 64 - 1, -2 ** 63):
        assert nt.zeros(2, dtype=DType.bool_, device="cpu").fill_(value).numpy().tolist() == [True, True]
        assert nt.full((1,), value, dtype=DType.float32, device="cpu").numpy().tolist() == [float(np.float32(value))]


def test_a_host_request_looks_for_no_card(monkeypatch):
    from nbxtensor.backend import runtime
    from nbxtensor.functional import creation

    def looked():
        raise AssertionError("a host tensor asked which card is present")

    monkeypatch.setattr(runtime, "gpu_backend", looked)
    monkeypatch.setattr(creation, "_GPU_KIND", None)
    for door in (nt.empty, nt.zeros, nt.ones):
        assert door(2, 3, device=Device("cpu", 0)).device == Device("cpu", 0)


@pytest.mark.parametrize("name, call", [
    ("add", lambda x: x + x), ("mul", lambda x: x * 2.0), ("div", lambda x: x / x), ("rdiv", lambda x: 1.0 / x),
    ("neg", lambda x: -x), ("exp", nt.exp), ("sum", nt.sum), ("matmul", lambda x: nt.matmul(x, x)),
    ("softmax", lambda x: nt.softmax(x, -1))])
def test_an_operation_computed_on_a_device_refuses_a_host_tensor_by_name(name, call):
    with pytest.raises(RuntimeError, match=r"got a tensor of the host, shape .*, fp32: move it with"):
        call(_host(np.ones((4, 4), dtype=np.float32)))


@pytest.mark.parametrize("left", [np.float32(6), np.int64(6), np.array([1.0, 2.0])])
def test_a_numpy_value_on_the_left_is_left_whole_to_the_tensor(monkeypatch, left):
    """NumPy hands its value over as it is; it neither spells it as a Python number nor walks the array's elements."""
    seen = []
    monkeypatch.setattr(nt.Tensor, "__rtruediv__", lambda self, other: seen.append(other) or self)
    x = nt.zeros((2,), device="cpu")
    assert left / x is x
    assert len(seen) == 1 and seen[0] is left
