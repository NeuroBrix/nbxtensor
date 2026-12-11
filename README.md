<p align="center"><img src="https://raw.githubusercontent.com/NeuroBrix/nbxtensor/main/assets/logo.png" alt="NeuroBrix" width="240"></p>

# nbxtensor — Torch-Free Tensor Library for AI Inference

Part of the **NeuroBrix AI ecosystem** — standalone tensors, Triton kernels, planned virtual memory, and hardware-certified tuning without PyTorch.

[![PyPI](https://img.shields.io/pypi/v/nbxtensor)](https://pypi.org/project/nbxtensor/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/NeuroBrix/nbxtensor/blob/main/LICENSE)
[![Python](https://img.shields.io/pypi/pyversions/nbxtensor)](https://pypi.org/project/nbxtensor/)
![torch-free](https://img.shields.io/badge/torch-free-success)
![Triton](https://img.shields.io/badge/kernels-Triton-orange)
[![Sponsor](https://img.shields.io/badge/Sponsor-%E2%9D%A4-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/NeuroBrix)

`nbxtensor` runs across NVIDIA CUDA, AMD ROCm (HIP), Intel Level Zero, Apple Metal, and CPU on Linux, macOS, and Windows. Found a bug on your hardware? [Open an issue](https://github.com/NeuroBrix/nbxtensor/issues).

---

## Installation

```bash
pip install nbxtensor
```

Prebuilt `abi3-py310` wheels ship with the `_nbxtensor_native` Rust PyO3 micro-core (`NativeTensorBase`, `NativeSegmentPool`, `OpFastPathCache`, and native CUDA, HIP, Level Zero, and Metal dispatch) for:
- **Linux:** `x86_64` and `aarch64` (`manylinux_2_28`)
- **macOS:** `arm64` (Apple Silicon) and `x86_64` (Intel)
- **Windows:** `AMD64`

Building from source or installing in editable mode (`pip install -e .`) requires a Rust toolchain (`cargo` / `rustc`) and `maturin`.

### Quick Examples

Device and dtype contracts work without opening a GPU runtime:

```python
import nbxtensor

dev = nbxtensor.Device.parse("metal:0")
assert dev.kind == "metal" and dev.index == 0
assert nbxtensor.DType.float16.name == "float16"
assert nbxtensor.shape.numel((2, 3, 4)) == 24
```

GPU kernel execution via `nbxtensor` with zero `torch` dependency:

<!-- needs-gpu -->
```python
import numpy as np
import nbxtensor
from nbxtensor.tensor import Tensor

rng = np.random.default_rng(0)
a = rng.standard_normal((256, 512)).astype(np.float16)
b = rng.standard_normal((512, 128)).astype(np.float16)
c = nbxtensor.matmul(Tensor.from_numpy(a), Tensor.from_numpy(b))
ref = a.astype(np.float32) @ b.astype(np.float32)
assert c.shape == (256, 128) and np.allclose(c.numpy().astype(np.float32), ref, rtol=2e-2, atol=2e-1)
```

---

## Public Tensor API & Zero-Torch Contract

- **Standalone public API:** Consumers interact exclusively with `nbxtensor`'s documented public surface:
  - Tensor creation & ops: `nbxtensor.tensor`, `zeros`, `ones`, `empty`, `cat`, `stack`, `matmul`, `conv3d`, `conv_transpose2d`, `fold`, `linalg.vector_norm`, and `random.Generator` (deterministic cross-platform draws).
  - Subsystem doors: `nbxtensor.memory.*`, `nbxtensor.device.*`, `nbxtensor.errors.*`, `nbxtensor.tuning.*`, `nbxtensor.dtype.*`, `nbxtensor.shape.*`, and `nbxtensor.io.*`.
- **Zero `torch` dependency:** `nbxtensor` never imports `torch`, not even optionally. Interoperability with PyTorch or any other array framework uses zero-copy **DLPack** (`__dlpack__`, `from_dlpack`).
- **Full API reference:** See [`docs/API.md`](https://github.com/NeuroBrix/nbxtensor/blob/main/docs/API.md) and [`CHANGELOG.md`](https://github.com/NeuroBrix/nbxtensor/blob/main/CHANGELOG.md).

---

## Planned Memory Management & VMM

- **Explicit memory planning:** `nbxtensor` exposes per-device allocators and static planning primitives so inference engines price every buffer before execution.
- **Virtual Memory & Slabs:**
  - `SegmentPool` virtual memory management (`SegmentPool.mapped_cached_bytes`) excludes unmapped virtual range chunks from cached and free device memory accounting.
  - `SlabAllocator` handles contiguous slab reservations cleanly without polluting high-water driver accounting.
  - `PagedKVCache` manages paged attention KV storage across decode steps.
  - `FrozenPlan` captures and replays repeated launch sequences bit-identically with pre-existing mapped cache and VMM chunk rounding accounted for in sizing.

---

## Native Micro-Core (`_nbxtensor_native`) & Backends

The Rust PyO3 `abi3-py310` micro-core eliminates Python wrapper overhead on hot paths across **CUDA**, **HIP**, **Level Zero**, **Metal**, and **CPU**:
- `NativeTensorBase` with deterministic Rust `Drop` back into `NativeSegmentPool`.
- `OpFastPathCache` for `softmax`, `cat`, `matmul`, `sdpa`, `contig_strided`, and `rms_norm` with view-of-owned and aliased-input support.
- Native kernel launchers and fast `cat(dim=0)` device-to-device copy/blit paths.

### Platform Setup Notes

- **Linux (NVIDIA CUDA):** `nvidia-cuda-runtime-cu12` and `triton>=3.5.0` install automatically from PyPI alongside `nbxtensor`.
- **Linux (AMD ROCm / HIP):** Install the ROCm runtime (`rocm`) and `nbxtensor`; Triton targets CDNA (`gfx908`, `gfx90a`, `gfx942`, `gfx950`) and RDNA 3/4 (`gfx11xx`, `gfx120x`).
- **Linux (Intel Level Zero / XPU):** Install the Intel GPU runtime (`libze-intel-gpu1`, `libze1`, `intel-opencl-icd`) and `triton-xpu`, then `pip install nbxtensor`.
- **macOS (Apple Silicon Metal):** Install `nbxtensor` and run `python -m nbxtensor install-metal` (installs [NeuroBrix/triton-ext](https://github.com/NeuroBrix/triton-ext) with sha256 verification for CPython 3.10–3.15 on macOS 14+).
- **Diagnostics:** Run `python -m nbxtensor doctor` on any host to inspect active backends, runtime libraries, and missing components.

---

## Zero-Sweep Hardware-Certified Kernel Tuning

Kernel launch configurations are certified per launch key and GPU architecture against a float64 oracle so production runs execute with **zero runtime autotune sweeps**:

1. Run inference to record uncertified keys in `~/.neurobrix/replay_cache/`.
2. Certify keys with [`neurobrix`](https://github.com/NeuroBrix/neurobrix) (`neurobrix autotune certify --profile <profile> --keys <keys.json> --out ./my-certificates`).
3. Verify zero-sweep execution with `--certified-only` (and inspect/merge element-wise proofs via `nbxtensor.tuning`).

---

## Links & Support

- **API Reference:** [`docs/API.md`](https://github.com/NeuroBrix/nbxtensor/blob/main/docs/API.md)
- **Release Notes:** [`CHANGELOG.md`](https://github.com/NeuroBrix/nbxtensor/blob/main/CHANGELOG.md)
- **Contributing:** [`CONTRIBUTING.md`](https://github.com/NeuroBrix/nbxtensor/blob/main/CONTRIBUTING.md)
- **Sponsor:** Support the NeuroBrix AI ecosystem via [GitHub Sponsors](https://github.com/sponsors/NeuroBrix).
