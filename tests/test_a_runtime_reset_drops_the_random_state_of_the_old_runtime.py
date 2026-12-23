"""On Metal, `reset_runtime_for_tests` drops the random state with the runtime that allocated it: an unseeded draw after
the reset runs on a fresh state. Before, it bound the dropped runtime's address and was refused ("lies in no allocation
of this Metal runtime"), in whichever test drew next."""
import sys

import numpy as np
import pytest

if sys.platform != "darwin":
    pytest.skip("Metal only", allow_module_level=True)
pytest.importorskip("triton")

import nbxtensor as nt  # noqa: E402
from nbxtensor.backend import metal_device  # noqa: E402
from nbxtensor.random import device_rng  # noqa: E402


def _draw():
    return int(nt.multinomial(nt.tensor(np.array([[0.0, 0.0, 1.0, 0.0]], np.float32)), num_samples=1).item())


def test_a_draw_after_the_reset_runs_on_a_fresh_state():
    assert _draw() == 2
    former = set(map(id, device_rng._DEVICE_STATES.values()))
    kept = list(device_rng._DEVICE_STATES.values())         # alive, so that no new state takes its identity
    assert kept, "the draw read no device state: this cell holds nothing"
    metal_device.reset_runtime_for_tests()
    assert not device_rng._DEVICE_STATES
    assert _draw() == 2
    assert former.isdisjoint(map(id, device_rng._DEVICE_STATES.values()))
