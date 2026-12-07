"""The names of the package faces (`nbxtensor.dtype`, `memory`, `random`, `interop`, `quant`) that no test called
before SEP-c lot 4, called through their face and held to their docstring; and each face's `__all__` resolves."""
import importlib

import numpy as np
import pytest

import nbxtensor as nt

FACES = ["nbxtensor.dtype", "nbxtensor.memory", "nbxtensor.random", "nbxtensor.io", "nbxtensor.quant",
         "nbxtensor.interop", "nbxtensor.functional", "nbxtensor.nn.functional"]


@pytest.mark.parametrize("face", FACES)
def test_every_name_of_a_face_resolves(face):
    module = importlib.import_module(face)
    missing = [name for name in module.__all__ if getattr(module, name, None) is None]
    assert not missing, f"{face}: {missing}"
    assert len(set(module.__all__)) == len(module.__all__), f"{face}: a name is listed twice"


def test_dtype_names_its_dtypes():
    from nbxtensor import dtype
    assert dtype.canonical_name("float32") == "float32"
    assert "bfloat16" in dtype.known_dtypes()
    assert dtype.kind("int8") == "int" and dtype.dtype_size(dtype.NBXDtype.float16) == 2


def test_the_run_stream_repeats_for_one_seed():
    from nbxtensor import random
    try:
        random.set_run_seed(7)
        assert random.active()
        first = (random.next_normal((3,)), random.next_uniform((2, 2)), random.init_draw((4,)), random.next_seed())
        random.set_run_seed(7)
        again = (random.next_normal((3,)), random.next_uniform((2, 2)), random.init_draw((4,)), random.next_seed())
        for a, b in zip(first, again):
            assert np.array_equal(a, b)
        assert first[1].min() >= 0.0 and first[1].max() < 1.0
    finally:
        random.set_run_seed(None)
    assert not random.active()
    with pytest.raises(RuntimeError):
        random.init_draw((1,))


def test_copy_to_address_writes_into_a_buffer_of_the_same_device():
    from nbxtensor import interop
    src = nt.tensor(np.arange(6, dtype=np.float32))
    dst = nt.zeros(6)
    interop.copy_to_address(src, dst.data_ptr())
    assert np.array_equal(dst.numpy(), src.numpy())


def test_a_memory_window_reads_what_the_process_held():
    from nbxtensor import memory
    token = memory.open_window(0)
    start = memory.window_start(token)
    held = nt.zeros(1 << 16)
    peak = memory.close_window(0, token)
    assert start is None or peak is None or peak >= start
    assert memory.window_start(10 ** 9) is None
    del held
    assert memory.peak_device_bytes() is None or memory.peak_device_bytes() >= 0


def test_an_idle_reclaimer_is_registered_once(monkeypatch):
    from nbxtensor import memory
    from nbxtensor.memory.allocator import DeviceAllocator
    monkeypatch.setattr(DeviceAllocator, "_idle_reclaimers", [])

    def reclaim(dev):
        return 0
    memory.register_idle_reclaimer(reclaim)
    memory.register_idle_reclaimer(reclaim)
    assert DeviceAllocator._idle_reclaimers == [reclaim]


def test_assemble_quantized_leaves_a_table_without_triplets():
    from nbxtensor import quant
    table = {"w.weight": nt.zeros(2)}
    assert quant.assemble_quantized(table) == 0 and list(table) == ["w.weight"]
