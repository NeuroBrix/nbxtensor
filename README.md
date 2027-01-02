<p align="center"><img src="https://raw.githubusercontent.com/NeuroBrix/nbxtensor/main/assets/logo.png" alt="NeuroBrix" width="240"></p>

# nbxtensor - the torch-free tensor library for inference

Part of the **NeuroBrix AI ecosystem** - standalone tensors, Triton kernels, planned virtual memory, and hardware-certified tuning without PyTorch.

Runs on NVIDIA, AMD, Intel and Mac GPUs through the same Triton kernels, on Linux, Windows and macOS, built for
inference. Found a bug on your hardware? [Open an issue](https://github.com/NeuroBrix/nbxtensor/issues) - we fix fast.

[![PyPI](https://img.shields.io/pypi/v/nbxtensor)](https://pypi.org/project/nbxtensor/)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue)](https://github.com/NeuroBrix/nbxtensor/blob/main/LICENSE)
[![Python](https://img.shields.io/pypi/pyversions/nbxtensor)](https://pypi.org/project/nbxtensor/)
![torch-free](https://img.shields.io/badge/torch-free-success)
![Triton](https://img.shields.io/badge/kernels-Triton-orange)
[![Sponsor](https://img.shields.io/badge/Sponsor-%E2%9D%A4-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/NeuroBrix)

```
pip install nbxtensor
```

Prebuilt wheels ship with the `_nbxtensor_native` Rust `abi3` micro-core (`NativeTensorBase`, `NativeSegmentPool`, `OpFastPathCache`, and native CUDA/HIP/Level Zero/Metal dispatch). Building from source or installing in editable mode (`pip install -e .`) requires a Rust toolchain (`cargo` / `rustc`) and `maturin` (`pyproject.toml` build backend). A module compiled from an older native source is refused at load, with the command that recompiles it.

<!-- needs-gpu -->
```python
import numpy as np
from nbxtensor.tensor import Tensor
from nbxtensor import mm

rng = np.random.default_rng(0)
a = rng.standard_normal((256, 512)).astype(np.float16)
b = rng.standard_normal((512, 128)).astype(np.float16)
c = mm(Tensor.from_numpy(a), Tensor.from_numpy(b))      # a Triton kernel on the GPU, no torch
ref = a.astype(np.float32) @ b.astype(np.float32)
assert c.shape == (256, 128) and np.allclose(c.numpy().astype(np.float32), ref, rtol=2e-2, atol=2e-1)
```

## Why nbxtensor

- **No PyTorch.** nbxtensor never imports torch, not even optionally; its tests, kernels and NeuroBrix's models run in
  an environment where torch is not installed. DLPack import is available via `nbxtensor.interop.from_dlpack`
  (`nbxtensor.interop.dlpack.from_dlpack`), copying host memory onto the device (with strides and bfloat16 bit patterns
  preserved) and wrapping CUDA/HIP device memory in place without importing torch.
- **Runs wherever Triton runs.** The kernels are Triton; a device is described by a file of facts (tiles, shared
  memory, the matrix unit, the autotune ladders), never by code.
- **Fast.** Faster than NeuroBrix's own PyTorch branch on measured workloads, powered by hardware-certified Triton
  kernels and tuned launch tables. Still running V100s? Triton leaves their tensor cores idle (`tl.dot` compiles to FMA
  on sm_70); nbxtensor turns them back on with its own `mma.m8n8k4` kernels (matrix products, convolutions, flash
  attention, the fused mixture-of-experts GEMM), chosen by the certificate only where they measured faster - an
  80 x 4096 x 4096 fp16 product 0.404 -> 0.191 ms, the fused MoE prefill 2.49 -> 0.96 ms (DeepSeek, 20 tokens) and
  7.24 -> 1.40 ms (Qwen3, 512 tokens), fp32 1 x 1 convolutions 1.26-1.95 times faster (V100, measured and recorded in
  [the 0.0.1 changelog](https://github.com/NeuroBrix/nbxtensor/blob/main/CHANGELOG.md#001---2026-11-05)).
- **Lightweight.** nbxtensor itself is 1 MB; the whole install, Triton included, is about 1 GB - PyTorch's is 5.6 GB.
- **Certified tuning.** Kernel settings are measured once per GPU class against a float64 oracle and shipped - no
  autotuning at run time for the shapes we cover. We are certifying every model we can, so you never have to autotune.
  Certified your GPU? [Share your certificates](#certify-your-own-hardware).
- **Memory is planned, not discovered.** Allocators per device behind one interface, a static planner that assigns every
  buffer before the first run, and every kernel declares its cost (outputs, workspace, scratch, bytes moved, flops) so a
  planner prices a model before running it. `SegmentPool.mapped_cached_bytes`, `SlabAllocator`, `PagedKVCache`, and `FrozenPlan` replay manage virtual memory ranges, contiguous slabs, and paged KV storage cleanly without over-counting unmapped chunks. Prebuilt `abi3-py310` wheels ship `_nbxtensor_native` (Rust PyO3 micro-core) for Linux (`x86_64`, `aarch64` `manylinux_2_28`), macOS (`arm64`, `x86_64`), and Windows (`AMD64`).

## The home of every tensor mechanism

**nbxtensor is the ecosystem's torch** (owner rule, 2026-11-12). Everything that touches tensors or follows torch's
logic (tensors, devices, memory, arenas, copies, compute kernels, replay, the tensor side of the experts store) lives in
nbxtensor, never in the engine. nbxtensor is a library with its own role: it replaces torch, and the engine is one of
its users, like any other. The engine keeps policy: Prism, model families, flows, the CLI, serving, which expert sits in
which slot and how many slots Prism grants. Every project of the ecosystem is separate (NeuroBrix Engine, nbxtensor,
nbxgrammar, NBX Code, NeuroBrix Studio, Model Hub), and a function is filed in the project it belongs to. Engine code
that does tensor work is a defect as severe as a wrong answer: its fix ships at once, never held back to be grouped into
a release. The PyTorch engine computes with torch, its own library; that is not a breach.

For a contributor: a tensor helper is never added to the engine "for now"; the library is improved instead. A tensor
operation, a copy, a memory fact or a kernel the engine needs and nbxtensor lacks is added to nbxtensor, with its test,
and the engine calls it. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Certify your own hardware

A kernel setting is certified per launch key (the kernel, its shape class and dtypes) and per GPU class. The keys a GPU
class has no certificate for are swept at run time and kept on your machine; certifying them makes them permanent and
shareable. Certification runs through [NeuroBrix](https://github.com/NeuroBrix/neurobrix), the engine whose models form
the keys (`pip install neurobrix`), with these commands (run as written on a clean machine, 2026-11-06):

1. Run the models you use. Every key no certificate covers is swept and kept in `~/.neurobrix/replay_cache/`:

   ```
   neurobrix run --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --triton --prompt "Hello" --max-tokens 32
   ```

2. Certify the keys your card formed - every candidate setting is run against a float64 oracle and timed; the proofs are
   written into `--out`, one file per kernel and dtype under `<vendor>/<profile>/` (the profile is your GPU's device
   file, e.g. `volta`; a plain-text file of `<autotuner short name>::<key repr>` lines such as `baddbmm::(...)` also works):

   ```
   neurobrix autotune certify --profile volta \
       --keys ~/.neurobrix/replay_cache/autotune_configs_cuda-70-triton_3.8.0-e1.json --out ./my-certificates
   ```

3. Check that they are served: a certified-only run uses only certificates and fails, naming the key, if one is missing:

   ```
   NEUROBRIX_AUTOTUNE_CERTIFIED_DIR=./my-certificates neurobrix run --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 --triton \
       --prompt "Hello" --max-tokens 32 --certified-only
   ```

   Its `[autotune] certified directory:` line says `0 swept at runtime`, and its output is the same as step 1's.

4. Share them: fork [NeuroBrix](https://github.com/NeuroBrix/neurobrix), add the files of `./my-certificates/<vendor>/<profile>/`
   under `src/neurobrix/config/autotune/<vendor>/<profile>/`, and open a pull request with the `certificate` template:
   your GPU model, driver, the commands above and the output of step 3. Certified your GPU? Share your certificates -
   every class certified is a class nobody autotunes again.


**Links:** [API reference](https://github.com/NeuroBrix/nbxtensor/blob/main/docs/API.md) ·
[release notes](https://github.com/NeuroBrix/nbxtensor/blob/main/CHANGELOG.md) ·
[Website](https://neurobrix.org) ·
[Model Hub (65 models)](https://neurobrix.org/models) ·
[Documentation](https://docs.neurobrix.org) ·
[`docs/guide/embedding.md`](https://github.com/NeuroBrix/neurobrix/blob/main/docs/guide/embedding.md) ·
[`docs/reference/flags.md`](https://github.com/NeuroBrix/neurobrix/blob/main/docs/reference/flags.md) ·
[NeuroBrix Engine](https://github.com/NeuroBrix/neurobrix) ·
[nbxgrammar](https://github.com/NeuroBrix/nbxgrammar) ·
[NBX Code](https://github.com/NeuroBrix/nbx-code) ·
[NeuroBrix Studio](https://github.com/NeuroBrix/neurobrix-studio)

`nbxtensor` is a standalone repository (`NeuroBrix/nbxtensor`). Its primary client is
[NeuroBrix Engine](https://github.com/NeuroBrix/neurobrix), whose Triton branch runs all 65 certified `.nbx` `v0.2`
model containers through `nbxtensor`'s public API with zero PyTorch dependency.

## Status

Every area below is in the library, and every public name is documented in [`docs/API.md`](https://github.com/NeuroBrix/nbxtensor/blob/main/docs/API.md) (the list of
undocumented names is empty and a test keeps it so). This README documents what is in the library TODAY; every example below is executed by
`tests/test_readme.py`, so an example that stops working fails a test. The target API is
`docs/API.md`.

| area | in the library | what it holds |
|---|---|---|
| `nbxtensor.dtype` | yes | the dtype table (`dtypes.yml`) and its reader, the enum's tables derived from it, host bfloat16 conversions, the promotion rules |
| `nbxtensor.shape` | yes | numel, strides, contiguity, the view rule, broadcasting, slice bounds |
| `nbxtensor.random` | yes | seeded random streams and draws |
| `nbxtensor.tensor`, `zeros`, `ones`, `empty`, `cat`, `stack`, `matmul`, `conv3d`, `conv_transpose2d`, `nn.functional.fold`, `linalg.vector_norm` | yes | standalone tensor class, creation, shape, linear, convolution, and norm doors |
| `nbxtensor.memory`, `device`, `errors`, `tuning`, `backend`, `ops`, `quant`, `io` | yes | VMM/slab allocators (`SegmentPool.mapped_cached_bytes`, `SlabAllocator`, `PagedKVCache`, `FrozenPlan`), device/error/tuning doors, backends, and certified Triton kernels |
| `nbxtensor.host` | yes | the services still passed by an application while the boundary is cleaned (below; API.md section 11) |

What changed from one version to the next - added, changed, fixed, removed - is in [`CHANGELOG.md`](https://github.com/NeuroBrix/nbxtensor/blob/main/CHANGELOG.md).

## Installation

nbxtensor never needs torch: it is not a dependency, not even an optional one, and the library and its kernels run in
an environment where torch is not installed (proven on Metal, 2026-10-29: `tools/torch_free_proof.py` records every
attempt to import torch, caught ones included, and recorded none). Python 3.10 or later; its dependencies are numpy,
pyyaml and Triton 3.5.0 or later (on a Mac, `pyobjc-framework-Metal` and the Triton `install-metal` brings).

```
pip install nbxtensor
```

Prebuilt wheels ship with the `_nbxtensor_native` Rust `abi3` micro-core (`NativeTensorBase`, `NativeSegmentPool`, `OpFastPathCache`, and native CUDA/HIP/Level Zero/Metal dispatch). Building from source or installing in editable mode (`pip install -e .`) requires a Rust toolchain (`cargo` / `rustc`) and `maturin` (`pyproject.toml` build backend). A module compiled from an older native source is refused at load, with the command that recompiles it.

**Linux, NVIDIA (CUDA).** Triton and the CUDA runtime library come from PyPI with the install above; the NVIDIA driver
is the only other requirement.

**Linux, AMD (ROCm) and Intel (Level Zero).** The system's GPU runtime and a Triton that compiles for the card are
needed: see [Install on AMD / Intel GPUs](#install-on-amd--intel-gpus).

**Which GPU, and what is missing.** `python -m nbxtensor doctor` names the backend in force and, for every NVIDIA, AMD
or Intel GPU on the PCI bus, whether its runtime library and its Triton backend are installed - with the vendor's
install commands when one is not.

**From a clone of this repository** (contributors): `pip install -e .` from the repository's root.

**macOS (Metal).** PyPI publishes no Triton for macOS. `install-metal` installs NeuroBrix's Triton
build for Apple GPUs, [NeuroBrix/triton-ext](https://github.com/NeuroBrix/triton-ext) (Triton built with
`TRITON_EXT_ENABLED=1` and the `nbx-triton-apple` backend; upstream:
[triton-lang/triton-ext#126](https://github.com/triton-lang/triton-ext/pull/126)); each wheel is checked against the
sha256 written in the library (CPython 3.10 to 3.15, macOS 14 or later):

```
pip install nbxtensor
python -m nbxtensor install-metal
```

Xcode's Metal toolchain is the other requirement (`xcrun metal` must find the real compiler, not Xcode's placeholder:
`TOOLCHAINS=Metal`); `python -m nbxtensor doctor` says what is missing. To build Triton and its Metal backend yourself
instead: Triton (github.com/triton-lang/triton) built with `TRITON_EXT_ENABLED=1`, then triton-ext's `backend/AppleGPU`
installed into the same environment.

`nbxtensor.dtype` and `nbxtensor.shape` need neither a device nor Triton.

## Install on AMD / Intel GPUs

The library speaks to the card through the vendor's own runtime library, loaded at run time, and compiles its kernels
with the Triton backend for that card. When a card is present and either is missing, the library refuses with the
steps below (the same text `python -m nbxtensor doctor` prints). The commands are the vendors' (Ubuntu 24.04).

**AMD (ROCm, HIP).** The ROCm runtime, from AMD's
[quick start](https://rocm.docs.amd.com/projects/install-on-linux/en/latest/install/quick-start.html):

```
wget https://repo.radeon.com/amdgpu-install/6.4.3/ubuntu/noble/amdgpu-install_6.4.60403-1_all.deb
sudo apt install ./amdgpu-install_6.4.60403-1_all.deb
sudo apt update && sudo apt install rocm
sudo usermod -a -G render,video $LOGNAME     # then log out and in (or reboot)
pip install nbxtensor                        # the Triton wheel on PyPI carries the AMD backend
```

Targets: CDNA (gfx908, gfx90a, gfx942, gfx950) and RDNA 3 / 4 (gfx11xx, gfx120x); the hardware profile states the
card's gfx arch. Triton 3.8 compiles the library's kernels for these targets on a machine without the card (the
library's tests do it).

**Intel (Level Zero).** Intel's GPU driver, from Intel's
[package guide](https://dgpu-docs.intel.com/installation-guides/installing-packages-from-the-intel-ppa.html), then
Intel's Triton build (the PyPI Triton has no Intel backend):

```
sudo add-apt-repository -y ppa:kobuk-team/intel-graphics
sudo apt-get install -y libze-intel-gpu1 libze1 intel-opencl-icd clinfo intel-gsc
sudo usermod -a -G render $LOGNAME           # then log out and in
pip install triton-xpu --index-url https://download.pytorch.org/whl/xpu
pip install nbxtensor
```

Devices: Data Center GPU Max (Ponte Vecchio), Arc A-series and Data Center GPU Flex (Alchemist), Arc B-series
(Battlemage), Core Ultra 200V graphics (Lunar Lake); the card's PCI id selects its device file.

The AMD and Intel drivers are written to the level of the NVIDIA and Apple ones. [Open an
issue](https://github.com/NeuroBrix/nbxtensor/issues) with what your card does - we fix fast.

## Concepts

**Plain data at the edges.** A dtype is named by its table name (`"float16"`, `"bfloat16"` …), a shape is a tuple of
ints, strides are a tuple of ints counted in ELEMENTS (never bytes), a device is a kind and an index. Nothing in the
API takes a duck-typed object or keeps state in a module global, keeping the boundary clean for the native Rust
micro-core (`_nbxtensor_native`).

**One table.** Every width, safetensors code, launch-key spelling and kind of a dtype is one entry of `dtypes.yml`.
A name the table does not carry is refused by name; no width is ever guessed.

**Zero fallback.** A missing fact is an error that names it, never a default.

## Examples

### Dtype widths and kinds

```python
from nbxtensor.dtype import itemsize as I

assert I.itemsize("bfloat16") == 2
assert I.itemsize("complex64") == 8
assert I.kind("bfloat16") == "float" and I.kind("uint8") == "uint"
assert I.from_safetensors("BF16") == "bfloat16"
assert I.from_autotune_key("fp16") == "float16"
# a store without float64 holds float32 in its place
assert I.storage_dtype("float64", stores_fp64=False) == "float32"
# a packed int4 weight with float16 scales and minima per group of 128
assert I.representation_bytes("int4-g128-asym", 256) == 128 + 2 * (2 + 2)
try:
    I.itemsize("fp8_unknown")
except ValueError as e:
    assert "unknown dtype" in str(e)
```

### bfloat16 on the host

numpy has no bfloat16: a bfloat16 array on the host is its 16-bit patterns (`uint16`).

```python
import numpy as np
from nbxtensor.dtype import convert

x = np.array([1.0, 3.14159, -2.5e-3, np.nan], dtype=np.float32)
bits = convert.f32_to_bf16_bits(x)              # round to nearest, ties to even
assert bits.dtype == np.uint16 and bits[3] == 0x7FC0     # every NaN becomes the quiet NaN, as torch does
back = convert.bf16_bits_to_f32(bits)           # exact widening
assert back[0] == 1.0 and abs(back[1] - 3.14159) < 0.02
half = convert.bf16_bits_to_f16(bits)           # bfloat16 -> float16, through float32
assert half.dtype == np.float16

# a caller splitting a large array across workers writes each span into one output
out = np.empty(x.size, dtype=np.float16)
convert.bf16_bits_to_f16(bits[:2], out=out[:2])
convert.bf16_bits_to_f16(bits[2:], out=out[2:])
assert np.array_equal(out[:3], half[:3])
```

### Type promotion

```python
from nbxtensor.dtype.promotion import promoted, float_math_input

assert promoted(["float16", "float32"]) == "float32"      # the widest float, past two bytes
assert promoted(["float16", "bfloat16"]) is None          # two half dtypes: the caller's precision policy decides
assert float_math_input("int64") == "float32"             # rsqrt of an integer reads it as float32

from nbxtensor.dtype.promotion import binary_result
assert binary_result("int8", "uint8") == "int16"          # the Array API standard: wide enough for both
assert binary_result("complex64", "float64") == "complex128"   # a complex keeps the wider float's precision
assert binary_result("int64", "float16") == "float16"     # across kinds (left open by the standard): PyTorch's rule
assert binary_result("bfloat16", "float16") == "float32"  # two half formats meet in float32, whatever the order
```

### Precision by policy

The dtype an op computes in is decided by a `Policy`: plain, immutable data handed to the calls that use it (no
context manager, no global switch). Its op classes are PyTorch's autocast tables (`nbxtensor/dtype/policy.yml`):
some ops compute in float32 whatever the policy, some in its compute dtype, some in the widest of their inputs; an op
in no class keeps its inputs' dtypes.

```python
from nbxtensor.dtype.policy import get_policy

p = get_policy("params=float32,compute=float16,output=float32")      # the spelling of JAX's jmp
assert p.compute_dtype("mm", ["float32", "float32"]) == "float16"     # a matrix product: the compute dtype
assert p.compute_dtype("softmax", ["float16"]) == "float32"           # a softmax: float32, whatever the policy
assert p.compute_dtype("addcmul", ["float16", "float32", "float16"]) == "float32"   # the widest input
assert p.fill_value("masked_fill", -3.39e38, "float16") == -65504.0   # a bfloat16 mask sentinel fits float16
assert p.replace(compute="bfloat16").compute == "bfloat16"            # a policy never changes: a new one is made
```

An op's output dtype under a half compute dtype, when it computes in float32 inside (`nbxtensor.dtype.outputs`):

```python
from nbxtensor.dtype.outputs import amp_fp32_output_dtype, built_output_is_complex

assert amp_fp32_output_dtype("bfloat16", "bfloat16", safe=False, narrowed=False) == "bfloat16"  # follows the graph
assert amp_fp32_output_dtype("float16", "float16", safe=False, narrowed=False) == "float32"      # no contract: float32
assert built_output_is_complex({"output_dtypes": ["complex64"]})   # read from the graph's recorded output, never the op's name
```

### Array API: type promotion and Python scalars

Type promotion follows the [Array API standard](https://data-apis.org/array-api/draft/API_specification/type_promotion.html),
and a Python scalar is weak (it takes the array's dtype), as the standard and NumPy's NEP 50 say. Measured by
`tests/test_array_api_promotion.py`: the standard's promotion tables, 120 of 120 pairs of the dtypes the
library holds, in both operand orders, and the order-independence of the result over three operands; its scalar rules.

What the standard leaves open, decided once:

| case | nbxtensor | note |
|---|---|---|
| arrays of two kinds (bool, unsigned, signed, float, complex) | the higher kind, its own width | as PyTorch |
| float16 with bfloat16 (the standard defines neither) | float32, whatever the order | as PyTorch |
| a signed integer with uint64 | refused by name | no signed integer holds it |
| a Python float with an integer or bool array | float32 (the default float), on every backend | as PyTorch; NEP 50 would give float64 |
| an array with dimensions and a 0-d array | the 0-d one widens nothing within its kind (bool, integer, float, complex) | as PyTorch; the standard promotes it as any array |
| a Python complex with an integer array; with a half float array | complex128; complex64 | NEP 50; the table has no complex32 |
| a Python int outside an integer array's range | refused by name | never a silent wrap |

The gap: nbxtensor exposes no array namespace (`__array_namespace__`) yet, so the standard's own test suite
(`array-api-tests`) cannot run against it; the conformance above is measured on the standard's tables.

```python
from nbxtensor.dtype.promotion import binary_result, scalar_result

assert binary_result("uint8", "int8") == "int16"                # wide enough for both
assert scalar_result("float16", 0.5) == "float16"               # a Python scalar is weak
assert scalar_result("int32", 1.5) == "float32"                 # left open by the standard: the default float
```

### Shapes, strides and views

```python
from nbxtensor import shape as S

assert S.numel((2, 3, 4)) == 24
assert S.contiguous_strides((2, 3, 4)) == (12, 4, 1)

# the view rule (ATen's computeStride): merging contiguous dims is a view ...
assert S.view_strides((2, 3, 4), (12, 4, 1), (6, 4)) == [4, 1]
# ... flattening a transposed layout is not: None means "copy first"
assert S.view_strides((4, 3), (1, 4), (12,)) is None

# a dim of extent 1 may carry any stride: this decode-step head block is contiguous
assert S.is_contiguous((1, 32, 64, 1), (2048, 64, 1, 64))

assert S.broadcast_shapes((5, 3, 1), (4,)) == (5, 3, 4)
assert S.broadcast_strides((3, 1), (1, 1), (2, 3, 4)) == ((2, 3, 4), (0, 1, 0))   # expand without a copy
assert S.slice_bounds(50, 80, 60) == (50, 60)                                       # clamped, as numpy does
```

### The dtype enum and its tables

```python
from nbxtensor.dtype.nbx_dtype import DType, dtype_size, parse_dtype

assert DType.bfloat16.value == 1                        # values are frozen: new members are appended
assert dtype_size(DType.complex64) == 8                 # read from the one table, never written twice
assert parse_dtype("torch.float16") is DType.float16    # a torch spelling, read as text
assert parse_dtype("half") is DType.float16             # an alias the table carries
assert parse_dtype("BF16") is DType.bfloat16            # a safetensors header code
```

Host tensors (read from an SSD, held in RAM, page-locked or not) go on a card with no host copy: the library reads
each tensor's own memory in place and places the bytes a disk load of them places, at the dtype asked for.

<!-- needs-gpu -->
```python
import numpy as np
from nbxtensor import Tensor
from nbxtensor.io import place_host_tensors

host = {"w": Tensor.from_numpy(np.arange(32, dtype=np.float16).reshape(4, 8), device="cpu")}
placed = place_host_tensors(host, 0, {"w": "F32"})      # {key: device tensor, '_arenas': the arenas to keep alive}
assert (placed["w"].numpy() == np.arange(32, dtype=np.float32).reshape(4, 8)).all()
```

A host tensor is read at its library dtype (`Tensor.nbx_dtype`), and a dtype the stored format has no code for is
refused by name before any card is touched:

```python
import numpy as np
from nbxtensor import Tensor
from nbxtensor.io import place_host_tensors

z = {"z": Tensor.from_numpy(np.ones(4, np.complex64), device="cpu")}
try:
    place_host_tensors(z, 0, {"z": "F32"})
    raise AssertionError("a complex64 host tensor was placed")
except ValueError as refusal:
    assert "'z'" in str(refusal) and "complex64" in str(refusal)
```

## What the library reads by itself, and what you may set

The library measures the facts of the machine it runs on and has a default for every setting, so `import nbxtensor`
works with no application around it:

- **device descriptions**: what the kernels are tiled by - shared memory, registers, warp size, tiles, the matrix
  unit, dispatch limits - and how a device is recognised, one file per device in the package
  (`nbxtensor/backend/devices/<vendor>/<name>.yml`, read by `nbxtensor.backend.device_files`);
- **measured facts**: the host's free memory (`nbxtensor.backend.host_memory.memory_state`), whether the device
  shares the host's memory, whether its kernels compute float64 (`nbxtensor.backend.device_facts`);
- **settings with a default**, set with plain data: the tiling table the memory splits are cut by
  (`nbxtensor.ops.tiling_policy.set_tiling`, default: the library's `ops/tiling.yml`), the directory of proven kernel
  settings (`nbxtensor.ops.autotune_settings.set_store`, a path or a callable returning one, default: your cache, `~/.cache/nbxtensor/certified/`,
  filled by the autotune at first use), the memory limit a process holds to (`nbxtensor.memory.set_limit`, default:
  the physical card) and the bound on what its allocator holds (`nbxtensor.memory.set_allocator_limit`, default: none). `None` restores a default.

```python
from pathlib import Path
from nbxtensor.backend.device_names import arch_string
from nbxtensor.backend.host_memory import memory_state
from nbxtensor.ops import autotune_settings, tiling_policy
from nbxtensor.backend import device_files

m4 = device_files.read("apple", "apple_m4_pro")             # one device's description, from the package itself
assert m4["compute_capability"] == "apple-m4-pro" and m4["memory"]["max_shared_memory_per_block"] == 32768

assert arch_string("Apple M4 Pro") == "apple-m4-pro"        # a device's key: the library's own rule
assert memory_state().source                                # the host reading names where it came from

autotune_settings.set_store("/tmp/my-proven-settings")      # your own store of proven kernel settings
assert autotune_settings.directory() == Path("/tmp/my-proven-settings")
autotune_settings.set_store(None)                           # back to the default in your cache

table = tiling_policy.tiling_table()                        # the split sizes in force (a copy)
tiling_policy.set_tiling(table)                             # a whole table, as tiling.yml writes it
tiling_policy.set_tiling(None)                              # back to the library's file
```

A memory limit is a setting, not a service: `nbxtensor.memory.set_limit` holds the process to a card of that many
bytes (the allocator refuses what such a card refuses, and its pool parks a fraction of the limit); absent, the
physical card is the limit. The runtime's own context counts in that card. `nbxtensor.memory.set_allocator_limit` bounds
the allocator alone, the context outside: what it holds from the driver, live and pooled, stays within the bytes given.
With both set, the tighter governs; `None` lifts the one it is passed to.

```python
from nbxtensor import memory

memory.set_limit(8 << 30)        # behave as a card of 8 GiB on every device
memory.set_limit(None)           # the physical card again
memory.set_allocator_limit(6 << 30, device=0)   # the allocator holds at most 6 GiB of device 0, context not counted
memory.set_allocator_limit(None, device=0)      # no bound of its own again
```

Between two requests, `release_operation_caches` gives the driver what the operations keep for their next call (the
attention masks of a long prompt, the rotary and expert tables, the scratch of a bench) with the pool's free blocks. The
caller's tensors, the frozen plans and the random state stay, and the next call builds its mask again, with the same bytes:

```python
from nbxtensor import memory

freed = memory.release_operation_caches(0)      # bytes given back; no argument: every card in use
```

A device's memory can be given back whole and the device used again in the same process:
`nbxtensor.memory.device_context.release_device_context(0)` resets the device's context and forgets what the library kept
there between launches (status words, shape tables, the random state, attention masks, pointer tables), the other
devices' left alone; a frozen plan recorded before it refuses to replay. Where no context can be given back (Metal), the
pool's free blocks go back and everything alive stays. An application that resets a context by its own means calls the
one-device doors instead, among them `nbxtensor.backend.faults.drop_device_fault_buffer(0)` and
`nbxtensor.random.device_rng.drop_device_state(0)`:

```python
from nbxtensor.backend import faults
from nbxtensor.random import device_rng

faults.drop_device_fault_buffer(0)      # the next bounded kernel there allocates a fresh status word
device_rng.drop_device_state(0)         # the next draw there starts from a new state
```

Some services are still passed through `nbxtensor.host` while the boundary is cleaned (the device
description, the operand decisions of the matrix unit and attention, and where a backend build may live).
`docs/API.md` section 11 lists each one, its fate (generic in the library, or back in the application) and
its state.

An application may also watch every kernel launch without running it - a dry run, to list the kernel keys a model
forms without a device: `nbxtensor.ops.launch_observer.set_launch_observer` installs an observer (`active()`,
`record(tuned, key)`, `shadow_run(...)`); with none installed, every launch runs.

```python
from nbxtensor.ops import launch_observer

assert launch_observer.launch_observer().active() is False     # no observer: nothing runs dry
```

## The CPU: every core

Host work over a large array runs on a thread pool, one contiguous piece per thread, each piece a numpy call (numpy
releases the GIL in its loops). The pool's size is measured on the machine (Apple silicon: its performance cores) and
can be set; under a threshold measured for each kind of work, the work runs inline. The BLAS numpy calls is held to
the same cores: as many threads as the pool outside it, one per piece inside `parallel_for`, so the two never
oversubscribe the machine (`nbxtensor.backend.cpu.blas`: Apple's Accelerate per thread, OpenBLAS for the process).

```python
import numpy as np
from nbxtensor.backend.cpu import pool

assert pool.threads() == pool.measured_threads() >= 1        # this machine's compute cores, measured
x = np.linspace(-3, 3, 1 << 20, dtype=np.float32)
out = np.empty_like(x)
probe = lambda n: (lambda a, b: np.exp(x[a:b], out=out[a:b]))   # how the threshold for "exp" is measured
pool.parallel_for(x.size, lambda a, b: np.exp(x[a:b], out=out[a:b]), "exp", probe)
assert out.tobytes() == np.exp(x).tobytes()                   # the same bytes as one numpy call
pool.set_threads(2)                                           # an application's own size
assert pool.threads() == 2
pool.set_threads(None)                                        # back to the measurement
```

The host conversions of a weight at load are split the same way, across the loader's workers
(`nbxtensor.io.safetensors.to_bf16_bits`: float32 or float16 rounded to bfloat16, the bytes of one call).

## Hardware

| vendor | backend | devices |
|---|---|---|
| NVIDIA | `cuda` (the CUDA driver and runtime) | Volta to Hopper (sm_70 to sm_90) |
| Apple | `metal` (Metal through triton-ext) | M1 to M5 |
| AMD | `hip` (ROCm's HIP runtime) | CDNA 1 to 4, RDNA 3 and 4 |
| Intel | `xpu` (Level Zero) | Data Center GPU Max, Arc A and B, Lunar Lake |

All four hardware backends (NVIDIA CUDA, Apple Metal, AMD HIP, and Intel Level Zero) run the same code, driven by hardware profiles: each device's facts are read from its profile. Found a bug on your card? [Open an issue](https://github.com/NeuroBrix/nbxtensor/issues).

Each device has a device file (`nbxtensor/backend/devices/<vendor>/*.yml`): its shared memory, warp size, tiles and
tuning screens, every value with its source.

## Backends

CUDA (NVIDIA), HIP (AMD), Level Zero (Intel) and Apple Metal through triton-ext; what a new backend provides is [`docs/BACKENDS.md`](https://github.com/NeuroBrix/nbxtensor/blob/main/docs/BACKENDS.md), and
`tests/nbxtensor_backend_conformance` is what it must pass. The backend in force is public API:
`nbxtensor.backend.runtime.gpu_backend()` names it ("cuda", "hip", "xpu", "metal"), `gpu_runtime()` is its runtime,
`backend_table()` its entry points, `device_memory()` its memory primitives, and `set_device(tensor)` binds the
driver to a tensor's device before a launch.

## Kernels

Whose kernels these are, file by file, is written in [`docs/kernels_provenance.md`](docs/kernels_provenance.md); the
licence texts are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

- **NeuroBrix's own** (Copyright NeuroBrix, Apache-2.0): the m8n8k4 family (`mma_m8n8k4`, `flash_attention_m8n8k4`,
  `conv2d_m8n8k4`, `matmul_m8n8k4`, `fused_moe_m8n8k4`) and the card measurement tool. No upstream source exists for them.
- **Rewritten by NeuroBrix** from [FlagGems](https://github.com/FlagOpen/FlagGems) (Apache-2.0),
  [attorch](https://github.com/BobMcDear/attorch) (MIT), [Liger-Kernel](https://github.com/linkedin/Liger-Kernel)
  (BSD-2-Clause) and [flash-attention](https://github.com/Dao-AILab/flash-attention) (BSD-3-Clause): each such file says
  so in its header, states what was rewritten, and keeps the original provenance statement. The chunked gated delta rule
  is rewritten from [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (MIT) and is classed
  once its rewrite lands.
- **Copied unchanged**: none; a file copied unchanged would carry the original notice alone.
- A file the audit could not class with evidence is listed `UNSURE` in the table and its header is left as it is.

Original notices are kept everywhere; none is removed or shortened.

## Exchange with other libraries: DLPack

`nbxtensor.interop.from_dlpack` (`nbxtensor.interop.dlpack.from_dlpack`) imports any object exposing `__dlpack__()`
without importing torch or the producer: host memory (`kDLCPU`, `kDLCUDAHost`) is copied onto the target device with
its strides and bfloat16 bit patterns preserved, and the backend's own device memory (`kDLCUDA` on CUDA, `kDLROCM` on
HIP) is wrapped in place (zero-copy when C-contiguous, or made contiguous on the device when strided), keeping the
producer's memory alive for the lifetime of the tensor.

## Scope

- Built for inference: tensors carry no autograd.
- Slices take step 1 (`narrow`); a strided slice is refused by name.
- The dtypes are those of `dtypes.yml`, each with its source; a new one is added there.

## Versions

Published versions are consecutive, with no alpha or beta label: a publication increments the number, and the fixes
landed between two publications are grouped under the next one ([`CHANGELOG.md`](https://github.com/NeuroBrix/nbxtensor/blob/main/CHANGELOG.md)
says what each version changed). `nbxtensor.__version__` is the installed version.

## Acknowledgments

The public API and ergonomics of `nbxtensor` are inspired by [PyTorch](https://pytorch.org/). We thank the PyTorch developers and contributors for their open-source work, which inspired us to build our own standalone, torch-free inference library with no dependency on `torch`.

## License

Apache 2.0.

© 2025–2026 Hocine Benkelaya. NeuroBrix open-source components released under the Apache License 2.0; NeuroBrix Studio under the NeuroBrix Studio Source-Available License 1.0.

Developed by Hocine Benkelaya · Supported and funded by [Neural Network Holding Ltd](https://neuralnetworkholding.com) · Commercial distribution by [WizWorks OÜ](https://wizworks.io).
