"""A launch forms the key `launch_keys` announces, on the ladder of its family. The announcing side was tested alone: a
wrapper reading another ladder would have formed keys nobody certifies, and no test without a card would have gone red.

Each operation runs in the library's shadow (no device, no launch), on lengths where the ladders part."""
import json
import os
import subprocess
import sys

import pytest

SCRIPT = r"""
import json
from pathlib import Path
import nbxtensor as nt
from nbxtensor import tuning
from nbxtensor._impl import shadow
shadow.install_shadow()
from nbxtensor._impl.ops import attention_wrappers as AW, linalg_wrappers as LW, norm_wrappers as NW
from nbxtensor.dtype import DType
from nbxtensor.ops import launch_keys as LK, launch_observer
F, H, I, L = DType.float32, DType.float16, DType.int32, DType.int64
BF16 = LW._core._compute().native_bf16      # the process's own answer, as the launches read it
seen = []


class Observer:
    active = staticmethod(lambda: True)
    record = staticmethod(lambda tuned, key: seen.append(key))
    shadow_run = staticmethod(lambda *a, **k: None)


def e(dtype, *shape):
    return nt.empty(shape, dtype=dtype)


def decode():
    return AW.paged_decode_attention(e(H, 1, 8, 1, 64), e(H, 40, 2, 256, 64), e(H, 40, 2, 256, 64), e(I, 1, 40), e(I, 1),
                                     0.125, 33 * 256)


CASES = {
    "mm": (lambda: LW.mm(e(H, 2100, 256), e(H, 256, 128)), lambda: LK.mm_launches(2100, 256, 128, H, H, BF16)),
    "addmm": (lambda: LW.addmm(e(H, 128), e(H, 2100, 256), e(H, 256, 128)),
              lambda: LK.addmm_launches(2100, 256, 128, H, H, H, BF16)),
    "bmm": (lambda: LW.bmm(e(H, 2, 2100, 1300), e(H, 2, 1300, 1100)),
            lambda: LK.bmm_launches(2100, 1300, 1100, H, H, BF16)),
    "baddbmm": (lambda: LW.baddbmm_wrapper(e(H, 2, 2100, 1100), e(H, 2, 2100, 1300), e(H, 2, 1300, 1100)),
                lambda: LK.baddbmm_launches(2100, 1300, 1100, H, H, H)),
    "log softmax": (lambda: AW.log_softmax(e(F, 1100, 64), -1), lambda: LK.softmax_launches(1100, 64, True, F, F)),
    "softmax of a long row": (lambda: nt.softmax(e(F, 1100, 200000), -1),
                              lambda: LK.softmax_launches(1100, 200000, False, F, F)),
    "softmax": (lambda: nt.softmax(e(F, 1100, 64), -1), lambda: LK.softmax_launches(1100, 64, False, F, F)),
    "rms_norm": (lambda: NW.rms_norm(e(F, 1100, 64), e(F, 64)), lambda: LK.rms_norm_launches(1100, 64, True, F, F, F)),
    "layer_norm": (lambda: NW.layer_norm_wrapper(e(F, 1100, 64), (64,), e(F, 64), e(F, 64)),
                   lambda: LK.layer_norm_launches(1100, 64, True, True, F, F, F, F)),
    "sum": (lambda: nt.sum(e(F, 1100, 64), -1), lambda: LK.row_reduce_launches("sum", 1100, 64, F)),
    "sum of whole numbers": (lambda: nt.sum(e(I, 1100, 64), -1), lambda: LK.row_reduce_launches("sum", 1100, 64, I)),
    "mean": (lambda: nt.mean(e(F, 1100, 64), -1), lambda: LK.row_reduce_launches("mean", 1100, 64, F)),
    "amax": (lambda: nt.amax(e(F, 1100, 64), -1), lambda: LK.row_reduce_launches("amax", 1100, 64, F)),
    "one deep product": (lambda: LW.bmm(e(F, 2, 32, 1), e(F, 2, 1, 40000)),
                         lambda: LK.bmm_launches(32, 1, 40000, F, F, BF16)),
    "one deep product added": (lambda: LW.baddbmm_wrapper(e(F, 2, 32, 40000), e(F, 2, 32, 1), e(F, 2, 1, 40000)),
                               lambda: LK.baddbmm_launches(32, 1, 40000, F, F, F)),
    "one deep half product": (lambda: LW.baddbmm_wrapper(e(H, 2, 32, 40000), e(H, 2, 32, 1), e(H, 2, 1, 40000)),
                              lambda: LK.baddbmm_launches(32, 1, 40000, H, H, H)),
    "long attention": (lambda: AW.scaled_dot_product_attention_wrapper(e(H, 1, 8, 5000, 64), e(H, 1, 8, 9000, 64),
                                                                       e(H, 1, 8, 9000, 64)),
                       lambda: LK.unit_flash_launches(5000, 9000, 64, H, H, H)),
    "paged decode": (decode, lambda: LK.paged_decode_launches(8, 2, 33 * 256, 64, 64, H, H, 256)),
}
devices = Path(nt.__file__).parent / "backend" / "devices"
out = {}
launch_observer.set_launch_observer(Observer())
for name, (run, announce) in CASES.items():
    # a V100's matrix unit takes a batched product, which then forms no key: these are read on a chip without one
    with tuning.bind_hardware_file(devices / ("apple/apple_m4_pro.yml" if "bmm" in name else "nvidia/volta.yml")):
        seen.clear()
        run()
        out[name] = [[repr(tuple(k)) for k in seen], [repr(tuple(k)) for _kernel, k in announce()]]
print("KEYS " + json.dumps(out))
"""
#: The rows of each key. A batched product: its rows, columns and depth, at sizes where N, K, the batched columns and
#: the batched depth name four classes apart (1 100 columns: 1 152, 1 151 and 1 279; a depth of 1 300: 1 408, 1 407
#: and 1 535).
KEYS = {"mm": 2304, "addmm": 2304, "bmm": "2560, 1151, 1535", "baddbmm": "2560, 1151, 1535",
        "softmax": 1280, "log softmax": 1280, "softmax of a long row": 1280, "rms_norm": 1280, "layer_norm": 1536, "sum": 1280,
        "sum of whole numbers": 1280, "mean": 1280, "amax": 1280, "paged decode": 36,
        "one deep product": "32, 65536, 1", "one deep product added": "32, 65536, 1", "one deep half product": "32, 40448, 1",
        "long attention": "8192, 16384, 64"}


@pytest.fixture(scope="module")
def formed():
    env = dict(os.environ, NBX_CENSUS="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", SCRIPT], env=env, capture_output=True, text=True, timeout=300)
    line = [x for x in r.stdout.splitlines() if x.startswith("KEYS ")]
    assert r.returncode == 0 and line, r.stderr[-1500:]
    return json.loads(line[0][5:])


@pytest.mark.cardless
@pytest.mark.parametrize("name", KEYS)
def test_the_launch_forms_the_announced_key_on_its_own_ladder(formed, name):
    ran, announced = formed[name]
    assert ran and ran == announced and ran[0].startswith(f"({KEYS[name]}, "), (ran, announced)


@pytest.mark.cardless
def test_a_sum_of_whole_numbers_says_int64(formed):
    assert formed["sum of whole numbers"][0][0].endswith("'int32', 'int64')")
