"""A setting kept at a capped pipelining depth is read back by the next process, which sweeps nothing.

A tile is declared at one `num_stages` (3) and kept at another: the target's cap (`pipelining.max_num_stages`, 2 on
Apple) lowers it, and certification offers the tile at every depth the profile names (`autotune.certify_num_stages`,
1 and 2). `capture()` writes the depth that was kept. `seed_late` compared it with the depth the module DECLARED, so a
module imported before its device was known (declared at 3) dropped every one of its own settings in silence and the
machine measured the same keys again in every process.

The rule checked here, across real processes (one Python captures, a fresh one reads): a stored depth is accepted in
the space that writes it, a setting outside that space stays refused, and a depth above the cap is launched capped.
The launch itself is a fake: no device.

What this test would do if the code were wrong: the second process sweeping a key the first one kept -> red; a depth
nobody offers, or a tile nobody declares, accepted -> red; a depth above the target's cap launched as stored -> red."""
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"

# Imported BEFORE the profile is set: its tiles keep the depth they are written with.
KERNELS = '''
import triton
from nbxtensor._impl.kernel_identity import kernel_identity
from nbxtensor._impl.ops._configs import nbx_autotune


def _tile(block, stages):
    return triton.Config({"BLOCK": block}, num_warps=4, num_stages=stages)


@nbx_autotune(configs=[_tile(32, 3), _tile(64, 3)], key=["n"])
@kernel_identity("capped_depth_test.swept")
@triton.jit
def swept(x_ptr, n, BLOCK: triton.language.constexpr):
    pass


@nbx_autotune(configs=[_tile(32, 3)], key=["n"])
@kernel_identity("capped_depth_test.pinned")
@triton.jit
def pinned(x_ptr, n, BLOCK: triton.language.constexpr):
    pass
'''

PROCESS = '''
import json
import sys
from types import SimpleNamespace

import capped_kernels.tiles as K                              # before the device is known
import triton
from nbxtensor._impl.ops import _configs, wrappers
from nbxtensor.backend import capabilities, device_facts, device_files
from nbxtensor.ops import autotune_cache as A

DEPTHS = json.loads(sys.argv[2])
A.arch_fingerprint = lambda: "apple_m4_pro"                   # the host of this test may have no card
A._generator_tag = lambda: "test"
A.register_kernel_module_prefix("capped_kernels.")
device_facts.kernels_carry_fp64 = lambda: False
capabilities.set_backend_has_fp64 = lambda v: None
library_param = device_files.param


def param(vendor, name, section, key, default):               # the application's half names the depths it certifies
    if (section, key) == ("autotune", "certify_num_stages"):
        return DEPTHS
    return library_param(vendor, name, section, key, default)


device_files.param = param
wrappers.set_hardware_profile(SimpleNamespace(
    has_native_bf16=True, devices=(SimpleNamespace(brand="apple", architecture="apple_m4_pro"),)))
assert _configs._safe_num_stages(3) == 2, "the device file of this test no longer caps the depth at 2"


def keep(tuner, n, block, stages):
    tuner.cache[(n,)] = triton.Config({"BLOCK": block}, num_warps=4, num_stages=stages)


def launch(tuner, n):
    """(block, depth) the key is launched at, or "swept" when the launch measures it."""
    seen = []
    tuner.fn.run = lambda *a, **k: seen.append([k["BLOCK"], k["num_stages"]])
    sweep = _configs._sweep
    _configs._sweep = lambda *a, **k: seen.append("swept")
    try:
        tuner.run(None, n, grid=(1,))
    finally:
        _configs._sweep = sweep
    return seen
'''


def _process(where, body, depths=(1, 2)):
    """What `body` prints, as JSON, run by a fresh Python that shares only the replay directory."""
    package = where / "capped_kernels"
    package.mkdir(exist_ok=True)
    (package / "__init__.py").write_text("")
    (package / "tiles.py").write_text(KERNELS)
    script = where / "process.py"
    script.write_text(PROCESS + textwrap.dedent(body))
    env = dict(os.environ, NEUROBRIX_REPLAY_CACHE=str(where / "replay"),
               PYTHONPATH=os.pathsep.join([str(where), str(SRC), os.environ.get("PYTHONPATH", "")]))
    done = subprocess.run([sys.executable, str(script), "-", json.dumps(list(depths))], env=env, text=True,
                          capture_output=True, timeout=300)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.fixture
def where(tmp_path):
    (tmp_path / "replay").mkdir()
    return tmp_path


def test_what_one_process_kept_the_next_one_launches_without_a_sweep(where):
    written = _process(where, """
        keep(K.swept, 1, 32, 2)                               # the cap's depth
        keep(K.swept, 2, 64, 1)                               # a depth certification re-offers
        keep(K.pinned, 3, 32, 2)
        print(json.dumps(A.capture()))
    """)
    assert written == 3
    launched = _process(where, """
        print(json.dumps([launch(K.swept, 1), launch(K.swept, 2), launch(K.pinned, 3), launch(K.swept, 4)]))
    """)
    assert launched[:3] == [[[32, 2]], [[64, 1]], [[32, 2]]], "a setting the machine kept was measured again"
    assert launched[3] == ["swept"], "a key nobody kept must still be measured"


def test_a_setting_outside_the_space_is_still_refused(where):
    _process(where, """
        keep(K.swept, 1, 128, 2)                              # a tile the kernel does not declare
        keep(K.swept, 2, 32, 1)                               # a depth this profile does not re-offer
        keep(K.pinned, 3, 32, 1)
        print(json.dumps(A.capture()))
    """)
    refused = "print(json.dumps([launch(K.swept, 1), launch(K.swept, 2), launch(K.pinned, 3)]))"
    assert _process(where, refused, depths=()) == [["swept"]] * 3
    offered = _process(where, refused)
    assert offered == [["swept"], [[32, 1]], ["swept"]], "a pinned tile has one depth, whatever the profile names"


def test_a_depth_above_the_targets_cap_is_launched_capped(where):
    _process(where, "keep(K.swept, 1, 32, 3)\nprint(json.dumps(A.capture()))")
    assert _process(where, "print(json.dumps(launch(K.swept, 1)))") == [[32, 2]]
