"""On ROCm a child shown one card is narrowed on the variable the HIP runtime READS, never on one it ignores.

ROCm 7.2's rocclr (`rocclr/device/rocm/rocdevice.cpp`, tag rocm-7.2.0, lines 362-363) takes the device ordinals from
HIP_VISIBLE_DEVICES when it is set and non-empty, else from CUDA_VISIBLE_DEVICES: never both. ROCR_VISIBLE_DEVICES
filters before either. What each test would do if the code were wrong: with HIP=1,0 and CUDA=0,1 the child keeps
HIP=1,0 and CUDA is narrowed instead, so it sees both cards and the wrong one first (red); an empty HIP is read as the
variable to narrow and refused, though the runtime reads CUDA (red); the proof worker, which picks its variable the
same way, keeps both cards (red)."""
import pytest

from nbxtensor.backend import runtime as R
from nbxtensor.backend.install_help import one_device_env
from nbxtensor._impl.ops import ew_proof_child

HIP = R._GPU_BACKENDS["hip"]


@pytest.fixture
def rocm(monkeypatch):
    monkeypatch.setattr(R, "backend_table", lambda: HIP)
    monkeypatch.setattr(R, "gpu_backend", lambda: "hip")


def test_hip_set_beside_cuda_is_the_one_narrowed(rocm):
    env = one_device_env(1, {"HIP_VISIBLE_DEVICES": "1,0", "CUDA_VISIBLE_DEVICES": "0,1"})
    assert env["HIP_VISIBLE_DEVICES"] == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_an_empty_hip_leaves_cuda_the_one_read_and_narrowed(rocm):
    env = one_device_env(1, {"HIP_VISIBLE_DEVICES": "", "CUDA_VISIBLE_DEVICES": "2,3"})
    assert env["CUDA_VISIBLE_DEVICES"] == "3"


def test_rocr_stays_the_outer_filter_hip_indexes_into(rocm):
    env = one_device_env(0, {"ROCR_VISIBLE_DEVICES": "0,2,3", "HIP_VISIBLE_DEVICES": "2,1",
                             "CUDA_VISIBLE_DEVICES": "0"})
    assert env["ROCR_VISIBLE_DEVICES"] == "0,2,3" and env["HIP_VISIBLE_DEVICES"] == "2"
    assert env["CUDA_VISIBLE_DEVICES"] == "0"


def test_the_proof_worker_is_narrowed_on_the_same_variable(rocm):
    env = ew_proof_child.worker_env(1, {"HIP_VISIBLE_DEVICES": "1,0", "CUDA_VISIBLE_DEVICES": "0,1"})
    assert env["HIP_VISIBLE_DEVICES"] == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_the_rocm_table_names_hip_before_cuda_as_alternatives():
    assert tuple(HIP["visible_env_either"]) == ("HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
