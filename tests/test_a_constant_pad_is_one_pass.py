"""The Triton engine's constant_pad_nd pads any dims in ONE pass: the output buffer alone, nothing else allocated while
it runs. Its former general N-D path padded one dim at a time through `cat`, holding one output-sized copy per padded dim
beside an unused output buffer: Wan2.1's causal pad [1,1,1,1,2,0] on a (1,96,14,480,832) fp32 tensor held 6,182 MB beside
a 2,060 MB result (measured 2026-10-17), unpriced by any plan. Oracle: numpy's constant pad in float64 (the list is the
last dim first, as the op takes it); a pad copies and writes a constant, so the float32 result must equal it exactly.

What it would do if the code were wrong: a wrong index map gives a different tensor than the oracle (red); extra buffers
make the in-op allocation exceed the output's bytes (red)."""
from __future__ import annotations

import numpy as np
import pytest

from nbxtensor import Tensor
from nbxtensor.memory.allocator import DeviceAllocator as DA
from nbxtensor._impl.ops import shape_wrappers as _nbx_shape_wrappers  # the family the moved names live in (M2 split)

# the library's own device gate (CUDA, ROCm or Metal - the Triton tests' gate), never torch.cuda's: gated on CUDA the
# test skipped on Apple Metal, and a test that never runs on a backend proves nothing for it (Apple Metal, 2026-10-17 23:04)
if DA.device_count() <= 0:
    pytest.skip("the Triton pad runs on a device", allow_module_level=True)

CASES = [
    ((1, 4, 6, 8, 10), [1, 1, 1, 1, 2, 0], 0.0),      # a causal 5-D pad: W, H and the middle time dim
    ((1, 4, 6, 8, 10), [0, 0, 0, 0, 3, 1], 0.0),      # time only
    ((2, 3, 5, 7), [1, 2, 3, 0], 1.5),                # 4-D, the 2-D kernel's case, a value
    ((3, 5, 7), [0, 0, 2, 1], 0.0),                   # 3-D middle dim: the general path
    ((5, 7), [2, 3], -1.0),                           # 1-D kernel
]


@pytest.mark.parametrize("shape,pad,value", CASES, ids=[f"{s}:{p}" for s, p, _ in CASES])
def test_the_pad_is_the_oracle_s_and_allocates_its_output_only(shape, pad, value):
    x = np.random.default_rng(sum(shape)).standard_normal(shape).astype(np.float32)
    widths = [(0, 0)] * (len(shape) - len(pad) // 2) + [(pad[2 * i], pad[2 * i + 1]) for i in reversed(range(len(pad) // 2))]
    want = np.pad(x.astype(np.float64), widths, mode="constant", constant_values=value)
    nx = Tensor.from_numpy(x, device=0)
    DA.release_cached()
    DA.reset_bytes_peak(0)
    before = DA.bytes_in_use(0)
    got = _nbx_shape_wrappers.constant_pad_nd_wrapper(nx, pad, value)
    extra = DA.bytes_peak(0) - before
    out_bytes = int(got.numel()) * int(got.element_size())
    assert extra <= out_bytes, f"{extra} B allocated while padding, the output is {out_bytes} B"
    assert tuple(got.shape) == tuple(want.shape)
    np.testing.assert_array_equal(got.numpy().astype(np.float64), want)
