"""`nbxtensor.finfo` and `nbxtensor.random.Generator` give torch's answers bit for bit. The goldens are torch
2.14.0's own, on the CPU (`torch.finfo`; `torch.randn` / `rand` / `randint` with
`torch.Generator().manual_seed(seed)`, float32 values as their bits), recorded once by
campagnes/2026-12-07_sep_a/lot2/goldens.py: the suite stays torch-free."""
import dataclasses
import sys
import subprocess

import numpy as np
import pytest

import nbxtensor

FINFO = {'bfloat16': {'bits': 16,
              'eps': 0.0078125,
              'max': 3.3895313892515355e+38,
              'min': -3.3895313892515355e+38,
              'resolution': 0.01,
              'tiny': 1.1754943508222875e-38},
 'float16': {'bits': 16,
             'eps': 0.0009765625,
             'max': 65504.0,
             'min': -65504.0,
             'resolution': 0.001,
             'tiny': 6.103515625e-05},
 'float32': {'bits': 32,
             'eps': 1.1920928955078125e-07,
             'max': 3.4028234663852886e+38,
             'min': -3.4028234663852886e+38,
             'resolution': 1e-06,
             'tiny': 1.1754943508222875e-38},
 'float64': {'bits': 64,
             'eps': 2.220446049250313e-16,
             'max': 1.7976931348623157e+308,
             'min': -1.7976931348623157e+308,
             'resolution': 1e-15,
             'tiny': 2.2250738585072014e-308},
 'float8_e4m3fn': {'bits': 8, 'eps': 0.125, 'max': 448.0, 'min': -448.0, 'resolution': 1.0, 'tiny': 0.015625},
 'float8_e5m2': {'bits': 8,
                 'eps': 0.25,
                 'max': 57344.0,
                 'min': -57344.0,
                 'resolution': 1.0,
                 'tiny': 6.103515625e-05}}

DRAWS = {'0': {'integers': [493, 224, 965, 773, 337, 704],
       'normal': [1069891420, 3197516880, 3221975369, 1058112694, 3213545889],
       'uniform': [1018619008, 1043130716, 1050048652, 1057275352]},
 '42': {'integers': [171, 976, 408, 154, 311, 190],
        'normal': [1051484846, 1040443037, 1047533287, 1047256172, 3213867458],
        'uniform': [1063162186, 1058100682, 1061009495, 1054595816]},
 '4294967303': {'integers': [199, 79, 309, 659, 961, 901],
                'normal': [3189133684, 1061765262, 1064461031, 3213796051, 1071147984],
                'uniform': [1049812112, 1045644644, 1055122140, 1052243028]}}


@pytest.mark.parametrize("name", sorted(FINFO))
def test_finfo_is_torch_s(name):
    f = nbxtensor.finfo(name)
    assert {k: v for k, v in dataclasses.asdict(f).items() if k != "dtype"} == FINFO[name]
    assert f.dtype == name and f.smallest_normal == f.tiny


@pytest.mark.parametrize("name", ["int32", "bool"])
def test_finfo_of_a_dtype_that_is_not_floating_is_refused(name):
    with pytest.raises(ValueError, match="not a floating dtype"):
        nbxtensor.finfo(name)


@pytest.mark.parametrize("seed", sorted(DRAWS))
def test_the_generator_draws_torch_s_stream_in_call_order(seed):
    g = nbxtensor.random.Generator(int(seed))
    want = DRAWS[seed]
    assert g.normal(5).view(np.uint32).tolist() == want["normal"]
    assert g.uniform(4).view(np.uint32).tolist() == want["uniform"]
    assert g.integers(-3, 1000, 6).tolist() == want["integers"]
    assert g.initial_seed == int(seed) and g.algorithm == "mt19937"


@pytest.mark.parametrize("low, high", [(0, 0), (5, 1), (0, 2 ** 32)])
def test_a_range_the_stream_cannot_draw_is_refused(low, high):
    with pytest.raises(ValueError, match="this stream draws"):
        nbxtensor.random.Generator(0).integers(low, high, 3)


def test_a_seed_that_is_not_an_int_is_refused():
    with pytest.raises(TypeError):
        nbxtensor.random.Generator(1.5)


def test_the_package_names_open_no_runtime():
    code = ("import sys, nbxtensor; nbxtensor.finfo('float16'); nbxtensor.random.Generator(1).normal(2); "
            "nbxtensor.zeros; nbxtensor.linalg.vector_norm; "
            "print(sorted(m for m in sys.modules if m.startswith(('nbxtensor.memory', 'nbxtensor.backend.runtime', "
            "'nbxtensor.ops', 'triton'))))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "[]", out


def test_every_functional_name_is_in_the_package():
    from nbxtensor import functional
    for name in functional.__all__ + ["finfo", "Device", "linalg", "random"]:
        assert name in nbxtensor.__all__ and getattr(nbxtensor, name) is not None


def test_the_tensor_name_is_the_callable_submodule_before_and_after_it_loads():
    code = ("import sys, nbxtensor; a = nbxtensor.tensor; import nbxtensor.tensor as T; from nbxtensor.tensor import "
            "NBXTensor; print(a is T is nbxtensor.tensor is sys.modules['nbxtensor.tensor'], callable(T))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert out == "True True", out
