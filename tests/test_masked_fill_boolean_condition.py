"""Compiling masked_fill on a uint8 mask emits no non-boolean tl.where warning."""
from __future__ import annotations

import os
import subprocess
import sys

# a CUDA target is assembled by ptxas, which a Mac cannot run: there the kernel is compiled for the Mac's own target
TARGET = ("from nbxtensor.backend.compile_pool import compile_target\nTARGET = compile_target()\n"
          if sys.platform == "darwin" else "TARGET = ('cuda', 70, 32)\n")


def test_masked_fill_gives_triton_a_boolean_condition(tmp_path):
    code = TARGET + (
        "import warnings, triton\n"
        "from triton.compiler import ASTSource\n"
        "from triton.backends.compiler import GPUTarget\n"
        "from nbxtensor._impl.ops.masked_fill import masked_fill_forward_kernel as k\n"
        "with warnings.catch_warnings(record=True) as w:\n"
        "    warnings.simplefilter('always')\n"
        "    triton.compile(ASTSource(fn=k, signature={'input_ptr': '*fp16', 'mask_ptr': '*u8', 'output_ptr': '*fp16',"
        " 'n_elements': 'i32', 'fill_value': 'fp32', 'BLOCK_SIZE': 'constexpr'}, constexprs={'BLOCK_SIZE': 1024}),"
        " target=GPUTarget(*TARGET))\n"
        "print(sum('non-boolean' in str(x.message) for x in w))\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", TRITON_CACHE_DIR=str(tmp_path / "triton"))
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=600, env=env)
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.strip().endswith("0"), p.stdout
