"""softplus(x) = log(1 + exp(beta x)) / beta keeps its relative precision where beta x is negative: there exp(beta x) is
small, and the sum 1 + exp(beta x) drops its low bits before the logarithm reads them.

What this test does if the code were wrong: at beta x = -10 the former `log(1 + e)` is off by about 1e-3 of the value, 300
times the bound below; from -17 on it returned 0.
"""
import numpy as np
import pytest

import nbxtensor.nn.functional as NF
from nbxtensor import Tensor

BOUND = 2.0 ** -18                              # 32 ulp of fp32: the argument's own rounding costs |beta x| / 2 of them


@pytest.mark.usefixtures("needs_device")
@pytest.mark.parametrize("beta", [1.0, 2.0])
def test_softplus_of_a_negative_input_is_right_to_its_last_bits(beta):
    x = np.linspace(-40.0, 0.0, 4001, dtype=np.float32) / np.float32(beta)
    want = np.log1p(np.exp(x.astype(np.float64) * beta)) / beta
    got = NF.softplus(Tensor.from_numpy(x).to_device(0), beta=beta).numpy()
    worst = float(np.max(np.abs(got - want) / want))
    assert worst <= BOUND, f"softplus(beta={beta}) is off by {worst:.2e} of its value"
