"""The process's compute settings (compute dtype, fp16-safe verdict, native bfloat16, hardware profile) are ONE frozen
record in `nbxtensor.dtype.policy` (API.md rule 11), replaced whole; the kernel wrappers' doors are the same
functions, and no module keeps a writable global of its own."""
import dataclasses

import pytest

from nbxtensor.dtype import policy as P
from nbxtensor._impl.ops import wrappers as W


@pytest.fixture(autouse=True)
def restore():
    before = P.compute()
    yield
    P.set_compute(**{f.name: getattr(before, f.name) for f in dataclasses.fields(before)})


def test_the_record_is_frozen_and_replaced_whole():
    first = P.compute()
    with pytest.raises(dataclasses.FrozenInstanceError):
        first.dtype = "float16"
    previous = P.set_compute(dtype="float16", activations_fp16_safe=True)
    assert previous is first and P.compute() is not first
    assert (P.compute().dtype, P.compute().activations_fp16_safe) == ("float16", True)
    assert first.dtype is None                                      # the record replaced is untouched


def test_an_unknown_setting_is_refused():
    with pytest.raises(TypeError):
        P.set_compute(compute_dtype="float16")


def test_the_doors_read_and_write_the_record():
    P.set_compute_dtype("bfloat16")
    P.set_activations_fp16_safe(1)
    assert P.get_compute_dtype() == "bfloat16" == P.compute().dtype
    assert P.get_activations_fp16_safe() is True


def test_a_hardware_profile_binds_its_bfloat16_fact(monkeypatch):
    from nbxtensor.backend import capabilities, device_facts
    monkeypatch.setattr(device_facts, "kernels_carry_fp64", lambda: True)
    monkeypatch.setattr(capabilities, "set_backend_has_fp64", lambda v: None)

    class Profile:
        has_native_bf16 = False
        devices = ()
    prof = Profile()
    W.set_hardware_profile(prof)
    assert W.get_hardware_profile() is prof is P.compute().hardware_profile and P.has_native_bf16() is False
    W.set_hardware_profile(None)
    assert W.get_hardware_profile() is prof


@pytest.mark.parametrize("name", ["has_native_bf16", "set_compute_dtype", "get_compute_dtype", "set_activations_fp16_safe",
                                  "get_activations_fp16_safe"])
def test_the_wrappers_doors_are_the_policy_s_functions(name):
    assert getattr(W, name) is getattr(P, name)


def test_no_module_keeps_its_own_compute_global():
    for gone in ("_NBX_HAS_NATIVE_BF16", "_NBX_HW_PROFILE", "_NBX_COMPUTE_DTYPE", "_NBX_ACTIVATIONS_FP16_SAFE"):
        assert not hasattr(W, gone)
