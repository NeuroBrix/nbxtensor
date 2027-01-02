"""NeuroBrix kernel launcher - the dispatch layer launches, Triton compiles.

Contract: internal design notes. the maintainer's universal R33
(2026-09-05) counts upstream Triton's launch path (`kernel[grid]` →
`triton.runtime.driver.active`, whose CUDA backend imports torch for the
device, the stream and its benchmark buffers) as a violation on every
backend. This module keeps Triton as the COMPILER - its binder specialises
the arguments and its compiler produces the binary, both torch-free - and
hands the launch to a vendor driver of its own: the compiled binary, the
entry name, the grid, the block, the shared-memory size, the stream, and the
arguments as integer pointers and typed scalars.

    launch(kernel, grid, *args, **constexprs_and_options)

is the one entry point; `install()` routes every `kernel[grid](...)` of the
house library through it (the seam for the whole-zoo bit-identity gate,
`NBX_LAUNCHER=triton` restores upstream for the differential).

CUDA is the first client (`CudaDriver`, ctypes on libcuda); ROCm and Metal
implement the same four calls behind the same `Driver` interface.
"""
from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import json
import math
import os
import sys
import threading
from types import SimpleNamespace
import weakref

from nbxtensor.backend import cuda_launch as _CL
from nbxtensor.backend import cuda_profile as _profile
from nbxtensor.backend import metal_profile as _metal_profile
from nbxtensor.backend import c_compiler as _c_compiler
from nbxtensor.backend import runtime as _rt
from nbxtensor.backend import triton_floor as _triton_floor
from nbxtensor.backend.launch_grid import AXIS_LIMIT
from nbxtensor._impl.ops.ew_tile import EwTile, stated_stages

__all__ = [
    "prewarm_compiler", "max_shared_memory_per_block", "multiprocessor_count", "bind_target", "target",
    "arch_name", "arch", "Driver", "ModuleDriver", "CudaDriver", "HipDriver", "register_driver", "grid_refusal",
    "refuse_a_wide_grid", "active_driver", "ctypes_slot", "specialize_arg", "nbx_binder", "option_default",
    "drop_device_buffers", "drop_op_plans", "reset_caches", "compile_only", "prepare", "record_op_plan",
    "set_launch_recorder", "launch",
    "ScreenedOut", "Unscreened", "screened_out", "adjudicated", "unscreened", "clear_screened", "SCREEN_WINDOWS",
    "screen_windows_of", "configs_agreeing_with_oracle", "set_screen_oracle", "BENCH_FLUSH_CACHE_MULTIPLE",
    "BenchFlushUndeclared", "bench_flush_bytes", "bench_flush_to_allocate", "bench_would_swap",
    "autotune_shape_key", "native_replay_allowed", "screen_configs", "install", "do_bench", "timer", "drop_bench_flush",
    "CandidateOverTimeBudget",
    "CudaCompiledKernel", "driver", "driver_identity",
]

_DEVICE_ALLOCATOR = None

import numpy as np
import struct
from typing import Any, Dict, List, NamedTuple, Optional, Tuple
import logging
from nbxtensor import errors as _errors
from nbxtensor._impl.fp64 import refuse_narrowing as _refuse_narrowing, refuse_without_fp64 as _refuse_without_fp64
from nbxtensor._impl.kernel_identity import name_of as _name_of
_log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# The target: from the engine's hardware profile, never from a driver probe
# ---------------------------------------------------------------------------

_TARGET = None          # triton.backends.compiler.GPUTarget, resolved once


def prewarm_compiler() -> None:
    """Start, in a daemon thread, what the first compile of a process pays before it can read Triton's disk cache:
    `triton_key()`, the sha256 of libtriton and of Triton's sources (1.3 s on the V100 rack, 2026-11-06, the largest fixed
    cost of a small model's Triton run). An application calls it at start, while it loads weights; the first compile then
    finds the key computed (`functools.lru_cache`). Nothing is computed differently."""
    from triton.runtime.cache import triton_key
    threading.Thread(target=triton_key, name="nbxtensor-triton-key", daemon=True).start()


def _compute_capability() -> int:
    """Compute capability as an int (70 for sm_70): the hardware profile the
    process was given (`kernels.wrappers.set_hardware_profile`), else one
    driver attribute query at first use (cached, never per launch)."""
    try:
        import sys as _sys
        _w = _sys.modules.get("nbxtensor._impl.ops.wrappers")   # never imported from here: the
        prof = getattr(_w, "_HARDWARE_PROFILE", None)          # wrapper module is heavy and above us
        devs = getattr(prof, "devices", None) if prof is not None else None
        if devs:
            cc = str(getattr(devs[0], "compute_capability", "") or "")
            if cc and "." in cc:
                major, minor = cc.split(".")[:2]
                return int(major) * 10 + int(minor)
    except Exception:
        pass
    return CudaDriver.instance().compute_capability()


_SMEM_LIMIT: Optional[int] = None


def max_shared_memory_per_block() -> Optional[int]:
    """The executing device's shared-memory ceiling per block, or None.

    The hard limit comes from the device and never from a table of names -
    sm_86 declares 99 KB where sm_80 declares 163, and a table keyed on the
    capability MAJOR gives the first the second's answer. That is what stopped
    every language model on an A40: the flash tile was sized for sm_80 and
    asked 164 352 bytes of a card that holds 101 376.

    None when the driver cannot be asked (no CUDA, a backend without the
    query). The caller must then leave its proposal alone rather than invent a
    budget - pruning on a guessed number deletes configurations that work.

    Cached for the life of the process: a driver query in a hot path is an
    anti-pattern this engine has already paid for once.
    """
    global _SMEM_LIMIT
    if _SMEM_LIMIT is None:
        try:
            _SMEM_LIMIT = int(active_driver().max_shared_memory_per_block())
        except Exception:
            return None
    return _SMEM_LIMIT


_UNREAD = object()
_SM_COUNT = _UNREAD


def multiprocessor_count() -> Optional[int]:
    """The executing device's multiprocessor count (SMs on CUDA, compute units on HIP, GPU cores on Metal), or None.

    Asked of the driver once and cached for the process. None means the backend has no such query
    (`Driver.multiprocessor_count` raises NotImplementedError): the caller keeps its pinned choice rather than invent
    a count. A driver that has the query and fails raises its own named error."""
    global _SM_COUNT
    if _SM_COUNT is _UNREAD:
        try:
            _SM_COUNT = int(active_driver().multiprocessor_count())
        except NotImplementedError:
            _SM_COUNT = None
    return _SM_COUNT


def bind_target(compile_target) -> None:
    """Bind this process's compile target without asking a driver: a derivation that compiles and launches nothing
    (a key census) states the target its hardware description declares. `target()` answers it from then on."""
    global _TARGET
    _TARGET = compile_target


def target():
    """The compile target of this process: vendor, capability, warp size -
    from the engine's data, never from `triton.runtime.driver.active` (whose
    backend probes import torch). The one source for every module that
    used to ask Triton's driver (matmul / config spaces, the autotune cache).

    The vendor is the DRIVER's answer, not a literal here: on Apple the
    vendor is `metal`, the arch is a device name string rather than a
    compute capability, and both come from the hardware profile like
    everything else. `CudaDriver.target()` returns exactly what this used to
    return, so the CUDA path is unchanged."""
    global _TARGET
    if _TARGET is None:
        _TARGET = active_driver().target()
    return _TARGET


def arch_name(compile_target=None) -> str:
    """The name a target's device files and certified settings are keyed on: the capability (70) or arch string
    ("gfx90a", "apple-m4-pro") as it is, and for Intel - whose target carries a dict of device properties (Intel's
    driver.py `get_current_target`) - that dict's `arch` ("pvc", "bmg")."""
    a = (compile_target if compile_target is not None else target()).arch
    return a["arch"] if isinstance(a, dict) else a


def arch() -> int:
    """Compute capability as an int (70 for sm_70) - `target().arch`."""
    return int(target().arch)


# ---------------------------------------------------------------------------
# The vendor driver interface
# ---------------------------------------------------------------------------

def _cubin_param_count(cubin: bytes, name: str) -> Optional[int]:
    """The number of kernel parameters recorded in a cubin - the count of
    EIATTR_KPARAM_INFO entries in its `.nv.info.<kernel>` section.

    Read from the binary because the driver on this box (535, CUDA 12.2) has
    no `cuFuncGetParamInfo`, and the driver-level `launch` must still refuse
    an argument list of the wrong length instead of launching it: a missing
    trailing parameter is read as garbage by the kernel and faults, or worse
    does not. ELF64 walk: section headers, the string table, then the
    `.nv.info.<name>` attribute stream (format byte, attribute byte, a
    2-byte size for the SVAL format). Returns None when the section is
    absent, and the launch then cannot check the count."""
    try:
        if cubin[:4] != b"\x7fELF":
            return None
        e_shoff = struct.unpack_from("<Q", cubin, 0x28)[0]
        e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", cubin, 0x3A)

        def section(i):
            off = e_shoff + i * e_shentsize
            sh_name, _t, _f, _a, sh_offset, sh_size = struct.unpack_from("<IIQQQQ", cubin, off)
            return sh_name, sh_offset, sh_size

        _, str_off, str_size = section(e_shstrndx)
        strtab = cubin[str_off:str_off + str_size]
        wanted = f".nv.info.{name}".encode()
        for i in range(e_shnum):
            sh_name, off, size = section(i)
            end = strtab.index(b"\0", sh_name)
            if strtab[sh_name:end] != wanted:
                continue
            data = cubin[off:off + size]
            p, n = 0, 0
            while p + 2 <= len(data):
                fmt, attr = data[p], data[p + 1]
                p += 2
                if fmt == 0x01:            # EIFMT_NVAL
                    pass
                elif fmt in (0x02, 0x03):  # EIFMT_BVAL / EIFMT_HVAL: a 16-bit value
                    p += 2
                elif fmt == 0x04:          # EIFMT_SVAL: 16-bit size, then the payload
                    (sz,) = struct.unpack_from("<H", data, p)
                    p += 2 + sz
                else:
                    return None
                if attr == 0x17:           # EIATTR_KPARAM_INFO
                    n += 1
            return n
        return None
    except Exception:
        return None


def _msgpack(data: bytes, p: int = 0):
    """(value, next offset) of the MessagePack value at `p` - the subset the AMDGPU code-object metadata uses (maps,
    arrays, strings, binaries, integers, floats, booleans, nil; msgpack.org spec). Raises on any other byte."""
    b = data[p]
    if b <= 0x7F:
        return b, p + 1
    if b >= 0xE0:
        return b - 0x100, p + 1
    if 0x80 <= b <= 0x9F:                                   # fixmap / fixarray
        n, p, is_map = b & 0x0F, p + 1, b <= 0x8F
    elif 0xA0 <= b <= 0xBF:                                 # fixstr
        n = b & 0x1F
        return data[p + 1:p + 1 + n].decode(), p + 1 + n
    elif b in (0xC0, 0xC2, 0xC3):
        return {0xC0: None, 0xC2: False, 0xC3: True}[b], p + 1
    elif b in (0xC4, 0xC5, 0xC6, 0xD9, 0xDA, 0xDB):         # bin 8/16/32, str 8/16/32
        w = {0xC4: 1, 0xC5: 2, 0xC6: 4, 0xD9: 1, 0xDA: 2, 0xDB: 4}[b]
        n = int.from_bytes(data[p + 1:p + 1 + w], "big")
        raw = data[p + 1 + w:p + 1 + w + n]
        return (raw.decode() if b >= 0xD9 else bytes(raw)), p + 1 + w + n
    elif b in (0xCA, 0xCB):
        w = 4 if b == 0xCA else 8
        return struct.unpack(">f" if w == 4 else ">d", data[p + 1:p + 1 + w])[0], p + 1 + w
    elif 0xCC <= b <= 0xD3:                                 # uint / int 8..64
        w = 1 << ((b - 0xCC) % 4)
        return int.from_bytes(data[p + 1:p + 1 + w], "big", signed=b >= 0xD0), p + 1 + w
    elif b in (0xDC, 0xDD, 0xDE, 0xDF):                     # array / map 16/32
        w = 2 if b in (0xDC, 0xDE) else 4
        n, p, is_map = int.from_bytes(data[p + 1:p + 1 + w], "big"), p + 1 + w, b >= 0xDE
    else:
        raise ValueError(f"msgpack byte {b:#x} at {p} is outside the code-object metadata's subset")
    out_map, out_list = {}, []
    for _ in range(n):
        if is_map:
            k, p = _msgpack(data, p)
            out_map[k], p = _msgpack(data, p)
        else:
            v, p = _msgpack(data, p)
            out_list.append(v)
    return (out_map if is_map else out_list), p


def _hsaco_param_count(hsaco: bytes, name: str) -> Optional[int]:
    """The number of kernel arguments an AMD code object declares for `name` - the `.args` of its kernel in the
    NT_AMDGPU_METADATA note (type 32, owner "AMDGPU", a MessagePack map, code-object v3+: llvm.org/docs/AMDGPUUsage.html
    "Code Object V3 Metadata"). Triton 3.8's own kernels declare their arguments then the two scratch pointers (an
    `add` of three pointers and a size: six, read 2026-11-06). The HIP counterpart of `_cubin_param_count`: the launch
    refuses an argument list of another length. None when the binary carries no such note."""
    try:
        if hsaco[:4] != b"\x7fELF":
            return None
        e_shoff = struct.unpack_from("<Q", hsaco, 0x28)[0]
        e_shentsize, e_shnum = struct.unpack_from("<HH", hsaco, 0x3A)
        for i in range(e_shnum):
            _n, sh_type, _f, _a, off, size = struct.unpack_from("<IIQQQQ", hsaco, e_shoff + i * e_shentsize)
            if sh_type != 7:                                # SHT_NOTE
                continue
            p, end = off, off + size
            while p + 12 <= end:
                namesz, descsz, ntype = struct.unpack_from("<III", hsaco, p)
                owner = hsaco[p + 12:p + 12 + namesz].rstrip(b"\0")
                desc = p + 12 + ((namesz + 3) & ~3)
                if owner == b"AMDGPU" and ntype == 32:
                    meta, _ = _msgpack(hsaco[desc:desc + descsz])
                    for k in meta.get("amdhsa.kernels", []):
                        if k.get(".name") == name:      # the runtime's own hidden_* arguments are not the caller's
                            return sum(1 for a in k.get(".args", [])
                                       if not str(a.get(".value_kind", "")).startswith("hidden_"))
                p = desc + ((descsz + 3) & ~3)
        return None
    except Exception:
        return None


class Driver:
    """What a backend implements: load a binary, launch it, and name the
    compile target it wants.

    Three class attributes carry the facts the launcher used to assume were
    CUDA's. Each was a CUDA literal in the launch path until the Metal port
    pressed on it, and each default is the CUDA answer, so a driver that says
    nothing behaves exactly as before.
    """

    #: The key of the compiled artifact in `CompiledKernel.asm`. CUDA emits
    #: "cubin"; Metal emits "msl"; ROCm emits "hsaco".
    artifact_kind = "cubin"

    #: Triton's ABI (>= 3.6) passes a global-scratch and a profile-scratch
    #: pointer after the kernel's own arguments. A backend whose launch ABI
    #: has no such slots says so rather than receiving two stray zeros.
    wants_scratch_params = True

    #: A driver that binds a pointer by WRAPPING memory (Metal: a no-copy buffer per launch) needs to know how far
    #: the tensor behind it reaches; it says so and receives `extents=` - the byte extent each pointer's tensor can
    #: address, aligned with `params`, None where it is not a tensor. A driver that binds a raw address (CUDA) does
    #: not ask and its launch is unchanged.
    wants_extents = False

    #: The width in bits of the group count the dispatch carries per grid axis, or None when it is wider than any
    #: grid: `cuLaunchKernel` takes `unsigned int gridDimX` (CUDA Driver API), and the ctypes `c_uint` this binding
    #: packs it in masks a larger Python int without a word (`grid_refusal`).
    grid_count_bits: Optional[int] = 32

    #: The width in bits of the work-item position along one grid axis (groups x threads a group), or None when the
    #: dispatch counts groups only and a kernel derives its own index: CUDA's `blockIdx`/`threadIdx` never form it.
    grid_item_bits: Optional[int] = None

    #: The most groups the backend's documentation allows along each grid axis (x, y, z), or None when it states no
    #: ceiling below the counters above.
    grid_axis_limits: Optional[Tuple[int, int, int]] = None

    def load(self, binary: bytes, name: str, shared: int):  # pragma: no cover - interface
        raise NotImplementedError

    def version(self) -> str:
        """The driver's own version, as the driver reports it: what a fact proven on this device (a guard seen) was
        proven under. Refused by name where the backend has no reading."""
        raise NotImplementedError(f"{type(self).__name__}: this driver reports no version")

    def launch(self, function, grid, block, shared: int, stream: int, params,
               names=None, types=None, trailing=None) -> None:  # pragma: no cover
        raise NotImplementedError

    def trailing_buffers(self, metadata):
        """Buffers the COMPILED kernel declares after the caller's arguments,
        which only this backend knows how to build and read.

        A backend whose emitter appends parameters of its own - a device-print
        record area, a device-assert status area - declares them in the compile
        metadata, and a driver that binds only the caller's arguments leaves
        those slots unbound. Metal does not complain: `packArguments` binds the
        tuple it is given at indices 0..n-1 and nothing checks the count, so a
        `tl.device_assert` the author explicitly kept writes into a slot nobody
        bound and the failure is LOST (measured 2026-09-17, triton-ext,
        `probe_ki19_driver_protections.py`: a failing assert ran to completion
        and raised nothing). CUDA has had the matching protection since this
        launcher existed - `CudaDriver.launch` refuses when the parameter count
        is not exactly what the cubin declares.

        This is the seam for that: `prepare` asks the driver ONCE per
        compilation what the kernel declares beyond the call, and `launch`
        hands the answer back. The value is opaque to the launcher - naming
        what is in it would put a backend's ABI in a file that must not know
        one. CUDA declares nothing and returns None.
        """
        return None

    def block_for(self, metadata):
        """Threads per block, from the compiled metadata.

        `num_warps * warp_size` on CUDA. Not universal: triton-msl documents
        that its C++ path can overwrite `metadata.block_size` with a value
        meant for a different launch shape, so the Metal driver reads the
        emitted kernel's own size instead of computing one.
        """
        return (32 * int(metadata.num_warps), 1, 1)

    def target(self):  # pragma: no cover - interface
        raise NotImplementedError

    def load_options(self, metadata) -> dict:
        """What `load` needs of the compile metadata beyond the binary, name and shared memory: nothing on CUDA, HIP
        and Metal; the module build flags Intel's compiler records (`build_flags`) on Level Zero."""
        return {}

    def multiprocessor_count(self) -> int:
        """The device's multiprocessor count, asked of the vendor runtime. A backend without the query raises
        NotImplementedError, which `multiprocessor_count()` reads as "no count"."""
        raise NotImplementedError(f"{type(self).__name__} has no multiprocessor-count query")

    def max_shared_memory_per_block(self):  # pragma: no cover - interface
        """The device's per-block shared-memory ceiling, in bytes.

        A backend that cannot ask raises, and the module-level helper turns
        that into None - which every caller reads as "do not prune"."""
        raise NotImplementedError


class ModuleDriver(Driver):
    """The launcher contract's surface (`backend/launcher_contract.py`) shared by the drivers that load a vendor binary
    as a module and launch it by function handle - CUDA (cubin) and HIP (hsaco): compile once, launch many times;
    streams and events are the allocator's. The same checker that gates the Metal driver gates both."""

    # -- the contract surface (`triton/launcher_contract.py`): compile once,
    # launch many times; streams and events are the allocator's. The same
    # checker that gates the Metal driver gates this object, unchanged.
    def compile(self, jit_fn, signature, constexprs, num_warps: int = 4,
                specialization=None, num_stages=None):
        from triton.compiler import compile as triton_compile
        from nbxtensor.backend.launcher_contract import ArgSlot
        specialization = dict(specialization or {})
        params = list(jit_fn.params)
        names = [kp.name for kp in params]
        unknown = set(signature) - set(names)
        if unknown:
            raise ValueError(f"NeuroBrix launcher: signature names {sorted(unknown)} are not parameters of {jit_fn.__name__}")
        spec = []
        bound = {}
        for kp in params:
            kind = signature.get(kp.name)
            if kp.is_constexpr or kind == "constexpr":
                if kp.name not in constexprs:
                    raise ValueError(f"NeuroBrix launcher: constexpr {kp.name!r} has no value")
                bound[kp.name] = constexprs[kp.name]
                spec.append(("constexpr", constexprs[kp.name]))
                continue
            if kind is None:
                raise ValueError(f"NeuroBrix launcher: parameter {kp.name!r} is missing from the signature")
            bound[kp.name] = 0
            spec.append((kind, specialization.get(kp.name)))   # None: no marker; "" / "D": Triton's own spellings
        _, _, backend = _binder(jit_fn)
        options = {"num_warps": int(num_warps)}
        if num_stages is not None:
            options["num_stages"] = int(num_stages)
        _forward_debug(jit_fn, options)
        # `_pack_args` builds the compile options from its KWARGS argument (the
        # `options` one only feeds the cache key), so the same dict goes in both.
        options, sig, cexprs, attrs = jit_fn._pack_args(backend, options, bound, spec, options)
        src = _source(jit_fn, sig, cexprs, attrs)
        # A backend that cannot emit for the device may WARN and compute on the
        # CPU instead. Numbers come back, nothing raises, and the caller has an
        # answer from hardware it did not ask for. Correct-or-refuse applies to
        # the compile as much as to the launch.
        import warnings as _warnings
        with _warnings.catch_warnings(record=True) as _w:
            _warnings.simplefilter("always")
            compiled = triton_compile(src, target=target(), options=options.__dict__)
        try:
            from nbxtensor.backend.metal_backend import backend_fallback_markers
            _markers = backend_fallback_markers()
        except Exception:                              # noqa: BLE001
            _markers = ()
        if _markers:
            for _warn in _w:
                _msg = str(_warn.message)
                if any(_m in _msg for _m in _markers):
                    raise RuntimeError(
                        f"the Metal backend could not emit {jit_fn.__name__} for "
                        f"this device and fell back to the CPU. Refusing the "
                        f"result: it would be an answer from hardware the caller "
                        f"did not ask for, and it is indistinguishable from a "
                        f"correct one. The backend said: {_msg.strip()[:400]}")
        for _warn in _w:                               # keep every other warning visible
            _warnings.warn_explicit(_warn.message, _warn.category,
                                    _warn.filename, _warn.lineno)
        md = compiled.metadata
        if getattr(md, "num_ctas", 1) != 1 or getattr(md, "global_scratch_size", 0) or getattr(md, "profile_scratch_size", 0):
            raise RuntimeError(f"NeuroBrix launcher: {jit_fn.__name__} needs clusters or scratch memory the "
                               f"{self.backend.upper()} client does not provide yet")
        cubin = compiled.asm[self.artifact_kind]
        function = self.load(cubin, md.name, md.shared, **self.load_options(md))
        binding = []
        ordered = {}
        for kp in params:
            kind = signature.get(kp.name)
            if kp.is_constexpr or kind == "constexpr":
                continue
            ordered[kp.name] = kind
            binding.append(ArgSlot(index=len(binding), name=kp.name, is_pointer=kind.startswith("*"),
                                   dtype=kind if not kind.startswith("*") else kind[1:]))
        return CudaCompiledKernel(md.name, bytes(cubin), self.block_for(md)[0], int(md.shared), constexprs,
                                  specialization, binding, ordered, function, driver=self)

    @staticmethod
    def _allocator():
        from nbxtensor.memory.allocator import DeviceAllocator
        return DeviceAllocator

    def forget_device(self, device: int) -> None:
        """Drop the modules this driver loaded on `device` and the argument buffers of every function: the device's
        context is being given back (`memory.device_context`), and a handle of it would dangle."""
        for key in [k for k in self._modules if k[0] == int(device)]:
            del self._modules[key]
        self._arg_buffers.clear()

    def create_stream(self) -> int:
        return self._allocator().create_stream()

    def destroy_stream(self, stream: int) -> None:
        self._allocator().destroy_stream(stream)

    def synchronize_stream(self, stream: int) -> None:
        self._allocator().stream_synchronize(stream)

    def create_event(self, timing: bool = False) -> int:
        return self._allocator().create_event(timing=timing)

    def destroy_event(self, event: int) -> None:
        self._allocator().destroy_event(event)

    def record_event(self, event: int, stream: int = 0) -> None:
        self._allocator().record_event(event, stream)

    def synchronize_event(self, event: int) -> None:
        self._allocator().event_synchronize(event)

    def wait_event(self, stream: int, event: int) -> None:
        self._allocator().stream_wait_event(stream, event)

    def elapsed_ms(self, start: int, end: int) -> float:
        return self._allocator().event_elapsed_ms(start, end)


class CudaDriver(ModuleDriver):
    """libcuda through ctypes. The context is the primary context of the
    allocator's current device, already alive through the runtime API."""

    _inst: Optional["CudaDriver"] = None
    backend = "cuda"
    # The most blocks of a grid along x, y and z (CUDA Programming Guide, "Compute Capabilities", technical
    # specification table): the driver answers a wider one CUDA_ERROR_INVALID_VALUE, without a name.
    grid_axis_limits = (2**31 - 1, AXIS_LIMIT, AXIS_LIMIT)
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75
    CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76
    # The OPT-IN maximum, not the 48 KB default: a kernel that asks for more
    # than 48 KB must opt in per function, and this is the ceiling on that ask.
    # It is the number an over-large tile is refused against.
    CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN = 97
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16
    CU_DEVICE_ATTRIBUTE_INTEGRATED = 18        # the device draws on the host's memory (CUdevice_attribute)
    CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38     # the L2 in bytes (CUdevice_attribute, cuda.h)
    CU_LIMIT_STACK_SIZE = 0                    # the stack of one GPU thread, in bytes (CUlimit, cuda.h)

    @classmethod
    def instance(cls) -> "CudaDriver":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def target(self):
        """`GPUTarget("cuda", <capability>, 32)` - what `target()` returned
        as a literal before the driver registry existed."""
        from triton.backends.compiler import GPUTarget
        return GPUTarget("cuda", _compute_capability(), 32)

    def __init__(self) -> None:
        lib = None
        from nbxtensor.backend.libnames import CUDA_DRIVER
        for name in CUDA_DRIVER:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError(f"NeuroBrix launcher: the CUDA driver library not found (tried {CUDA_DRIVER})")
        self.lib = lib
        self._check(lib.cuInit(0), "cuInit")
        # ctypes infers the type of every argument at every call unless the signature is
        # declared. The launch is called six hundred times per decoded token, so its signature
        # is declared once here and the call passes plain integers (2026-09-08).
        lib.cuLaunchKernel.restype = ctypes.c_int
        lib.cuLaunchKernel.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                       ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                       ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self._modules: Dict[Tuple[int, bytes], ctypes.c_void_p] = {}
        self._param_counts: Dict[int, Optional[int]] = {}     # function handle -> parameters the cubin declares
        # (function handle, argument kinds) -> the C cells and the pointer array reused at every
        # launch of that function: the buffer is written in place, never rebuilt (2026-09-08).
        self._arg_buffers: Dict[Tuple[int, tuple], tuple] = {}
        # device -> its context's stack limit before this driver loaded anything there (`release_stack` goes back to it)
        self._base_stack: Dict[int, int] = {}

    def forget_device(self, device: int) -> None:
        super().forget_device(device)
        self._base_stack.pop(int(device), None)          # the next context states its own

    def _stack_limit(self) -> int:
        """The current context's stack limit, in bytes per GPU thread (`cuCtxGetLimit`)."""
        out = ctypes.c_size_t()
        self._check(self.lib.cuCtxGetLimit(ctypes.byref(out), ctypes.c_int(self.CU_LIMIT_STACK_SIZE)), "cuCtxGetLimit")
        return int(out.value)

    def release_stack(self, device: int) -> None:
        """Lower `device`'s stack limit back to what its context had before the first kernel. A kernel that spills
        raises it at its launch, and the driver keeps the memory (the limit times every thread the device can hold) for
        the life of the context: 1024 to 4832 bytes is 596 MiB on a V100, given back at once by this call. The next
        kernel that needs more raises it again. Called with the device's work waited for; nothing is launched from
        here, and a device this driver loaded nothing on is left alone."""
        device = int(device)
        base = self._base_stack.get(device)
        if base is None:
            return
        from nbxtensor.memory.allocator import DeviceAllocator
        previous = DeviceAllocator.get_device()
        DeviceAllocator.set_device(device)               # the limit is the current context's
        try:
            if self._stack_limit() > base:
                self._check(self.lib.cuCtxSetLimit(ctypes.c_int(self.CU_LIMIT_STACK_SIZE), ctypes.c_size_t(base)),
                            "cuCtxSetLimit")
        finally:
            DeviceAllocator.restore_device(previous)

    def version(self) -> str:
        """The driver's release as NVML names it (`process_memory.driver_release`, e.g. 535.309.01) and its CUDA API
        level (`cuDriverGetVersion`, 1000 * major + 10 * minor). The API level alone is shared by every release of a
        branch, so a release NVML cannot name is refused by name."""
        from nbxtensor.backend.process_memory import driver_release
        release = driver_release()
        if release is None:
            raise NotImplementedError("CudaDriver: NVML names no driver release (nvmlSystemGetDriverVersion)")
        v = ctypes.c_int()
        self._check(self.lib.cuDriverGetVersion(ctypes.byref(v)), "cuDriverGetVersion")
        return f"{release} api {v.value}"

    def _check(self, ret: int, what: str, of: str = "") -> None:
        """Raise a driver call's non-zero status by name, as a `faults.DeviceStatusError` carrying the call and the
        status; `of` says what the call was made for (a launch: its kernel, grid and block)."""
        if ret != 0:
            from nbxtensor.backend.faults import DeviceStatusError
            msg = ctypes.c_char_p()
            self.lib.cuGetErrorString(ret, ctypes.byref(msg))
            raise DeviceStatusError(f"NeuroBrix launcher: {what} failed ({ret}: "
                                    f"{(msg.value or b'?').decode()}){of and ': ' + of}", what, ret)

    def _ensure_context(self) -> None:
        ctx = ctypes.c_void_p()
        self._check(self.lib.cuCtxGetCurrent(ctypes.byref(ctx)), "cuCtxGetCurrent")
        if ctx.value:
            return
        from nbxtensor.memory.allocator import DeviceAllocator
        dev = ctypes.c_int(int(DeviceAllocator.get_device()))
        self._check(self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), dev), "cuDevicePrimaryCtxRetain")
        self._check(self.lib.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")

    def compute_capability(self) -> int:
        from nbxtensor.memory.allocator import DeviceAllocator
        return self.capability_of(int(DeviceAllocator.get_device()))

    def capability_of(self, ordinal: int) -> int:
        """Compute capability (70 for sm_70) of the visible device `ordinal`, asked of the driver by its ordinal: a
        device attribute, read without selecting the device and without a context on it."""
        return (self._attribute(self.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, ordinal) * 10
                + self._attribute(self.CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, ordinal))

    def pci_bus_id_of(self, ordinal: int) -> str:
        """The PCI bus id ("0000:3B:00.0") of the visible device `ordinal`, asked of the driver
        (`cuDeviceGet`, `cuDeviceGetPCIBusId`): a device query, no context opened and none made current.
        The bridge from this process's numbering (CUDA_VISIBLE_DEVICES applies) to NVML's (the boards)."""
        dev = ctypes.c_int()
        self._check(self.lib.cuDeviceGet(ctypes.byref(dev), ctypes.c_int(int(ordinal))), "cuDeviceGet")
        bus = ctypes.create_string_buffer(64)
        self._check(self.lib.cuDeviceGetPCIBusId(bus, ctypes.c_int(64), dev), "cuDeviceGetPCIBusId")
        return bus.value.decode()

    def _attribute(self, attr: int, ordinal: Optional[int] = None) -> int:
        """Device attribute `attr` (cuDeviceGetAttribute) of the visible device `ordinal` (None: the current one), read
        without a context on it."""
        if ordinal is None:
            from nbxtensor.memory.allocator import DeviceAllocator
            ordinal = DeviceAllocator.get_device()
        out = ctypes.c_int()
        self._check(self.lib.cuDeviceGetAttribute(ctypes.byref(out), attr, ctypes.c_int(int(ordinal))),
                    "cuDeviceGetAttribute")
        return int(out.value)

    def max_shared_memory_per_block(self, ordinal: Optional[int] = None) -> int:
        """The device's opt-in shared-memory ceiling per block, in bytes (`ordinal`: a visible device, None the current
        one).

        Asked of the DRIVER, not of a table of names. A table is right until
        the next card ships; a driver query is right forever. A device file
        that states it was measured on a card of that family; elsewhere the
        driver's answer is the fact (ops/_configs.arch_smem_budget).

        Read once per process and cached by the caller, never per launch.
        """
        return self._attribute(self.CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN, ordinal)

    def multiprocessor_count(self, ordinal: Optional[int] = None) -> int:
        """The device's streaming multiprocessors (CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT; `ordinal` None: the
        current device)."""
        return self._attribute(self.CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, ordinal)

    def l2_cache_size(self, ordinal: Optional[int] = None) -> int:
        """The device's L2 in bytes (CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE; `ordinal` None: the current device)."""
        return self._attribute(self.CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, ordinal)

    def load(self, binary: bytes, name: str, shared: int):
        self._ensure_context()
        from nbxtensor.memory.allocator import DeviceAllocator
        dev = int(DeviceAllocator.get_device())
        key = (dev, binary)
        module = self._modules.get(key)
        if module is None:
            if dev not in self._base_stack:              # before this driver's first launch there can raise it
                self._base_stack[dev] = self._stack_limit()
            module = ctypes.c_void_p()
            buf = ctypes.create_string_buffer(binary, len(binary))
            self._check(self.lib.cuModuleLoadData(ctypes.byref(module), buf), "cuModuleLoadData")
            self._modules[key] = module
        function = ctypes.c_void_p()
        self._check(self.lib.cuModuleGetFunction(ctypes.byref(function), module, name.encode()), f"cuModuleGetFunction({name})")
        self._param_counts[int(function.value)] = _cubin_param_count(binary, name)
        _profile.NAMES[int(function.value)] = name          # the launch's row in a kernel-time session
        if shared > 48 * 1024:
            # A compiled kernel asking more shared memory than the device grants a block is a config this device
            # cannot run: Triton's own CUDA launcher raises OutOfResources here, which the autotuner scores `inf`
            # and passes. Asked of the driver as is, it failed `cuFuncSetAttribute (1: invalid argument)` and ended
            # the sweep: the matrix-unit flash at head dim 256 on a V100 (96 KB), 2026-10-22.
            limit = max_shared_memory_per_block()
            if limit is not None and shared > limit:
                from triton.runtime.errors import OutOfResources
                raise OutOfResources(shared, limit, "shared memory")
            self._check(self.lib.cuFuncSetAttribute(function, self.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, ctypes.c_int(shared)), "cuFuncSetAttribute")
        return function

    def launch(self, function, grid, block, shared: int, stream: int, params,
               names=None, types=None, trailing=None) -> None:
        # `types` is for a backend that packs its scalars into one buffer and needs the field offsets; CUDA binds each
        # parameter to its own slot and has no use for it. Refused by name before anything reaches the device
        # (`cuda_launch.refuse`). The argument buffer is built ONCE per (function, argument kinds) and written in place
        # afterwards: a decode step launches six hundred kernels, and allocating one ctypes object per parameter plus a
        # pointer array per launch was a fifth of the launcher's cost (2026-09-08); a launch is synchronous from
        # Python's side (cuLaunchKernel reads the values before it returns), so one buffer is enough.
        try:
            pc_fn = self._param_counts_fn
        except AttributeError:
            pc_fn = self._param_counts_fn = lambda: self._param_counts
        _CL.refuse(pc_fn, function, params, names, trailing)
        launch_dims = _CL.dims(grid, block, function)
        if launch_dims is None:
            return
        cache_key = (int(function.value), tuple(k for k, _ in params))
        if cache_key not in self._arg_buffers:
            self._arg_buffers[cache_key] = _CL.cells(cache_key[1])
        storage, arr = self._arg_buffers[cache_key]
        for cell, (_kind, v) in zip(storage, params):
            cell.value = v
        # inside a kernel-time session the launch sits between two timing events on its stream (`cuda_profile`)
        mark = None if _profile.SESSION is None else _profile.SESSION.begin(stream)
        rc = self.lib.cuLaunchKernel(function, *launch_dims, shared, stream, arr, None)
        if mark is not None:
            mark[0].end(mark, _profile.NAMES[int(function.value)])
        if rc != 0:
            self._check(rc, "cuLaunchKernel",
                        _CL.described(_CL.name_of(function), launch_dims))

    def prepare_launch(self, function, grid, block, shared: int, params, names=None, types=None, trailing=None,
                       **_extra):
        """The launch resolved once for a frozen plan's replay (`cuda_launch.prepare`): one cuLaunchKernel at replay;
        None where `launch` would refuse or launch nothing."""
        from nbxtensor.backend import cuda_launch as CL
        return CL.prepare(self.lib.cuLaunchKernel, self._check, lambda: self._param_counts, function, grid, block,
                          shared, params, trailing)


def _profile_arch() -> str:
    """The gfx arch the hardware profile states for device 0 (`compute_capability: "gfx90a"` in the AMD device files),
    or "" when it states none."""
    import sys as _sys
    prof = getattr(_sys.modules.get("nbxtensor._impl.ops.wrappers"), "_HARDWARE_PROFILE", None)
    devs = getattr(prof, "devices", None) if prof is not None else None
    return str(getattr(devs[0], "compute_capability", "") or "") if devs else ""


def _amd_device_file(arch: str) -> dict:
    """The AMD device file stating `arch`: its `compute_capability`, else one of its `compute_capability_matches`
    prefixes (a family's other gfx targets); {} when none does."""
    from nbxtensor.backend import device_files
    found = {}
    for vendor, name, _path in device_files.names():
        if vendor != "amd":
            continue
        desc = device_files.describe(vendor, name)
        if str(desc.get("compute_capability", "")).lower() == arch:
            return desc
        if any(arch.startswith(str(m).lower()) for m in desc.get("compute_capability_matches") or []):
            found = desc
    return found


#: hipMemAllocationProp as hip_runtime_api.h lays it out (the header Triton ships in backends/amd/include):
#: hipMemAllocationTypePinned 1, hipMemLocationTypeDevice 1 (driver_types.h), hipMemAllocationGranularityMinimum 0
_HIP_ALLOC_PINNED, _HIP_LOC_DEVICE, _HIP_GRAN_MINIMUM = 1, 1, 0


class _HipLoc(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


class _HipAllocFlags(ctypes.Structure):
    _fields_ = [("compressionType", ctypes.c_ubyte), ("gpuDirectRDMACapable", ctypes.c_ubyte),
                ("usage", ctypes.c_ushort)]


class _HipAllocProp(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("requestedHandleType", ctypes.c_int), ("location", _HipLoc),
                ("win32HandleMetaData", ctypes.c_void_p), ("allocFlags", _HipAllocFlags)]


class HipDriver(ModuleDriver):
    """The HIP runtime's module API through ctypes, modelled on `CudaDriver` and driven by hardware profiles.

    Read from Triton 3.8's own AMD backend (site-packages/triton/backends/amd/): the binary is `hsaco` (compiler.py,
    `make_hsaco`); the target `GPUTarget("hip", <gfx arch>, <wavefront>)` (driver.py, `get_current_target`); the launch
    `hipModuleLaunchKernel(function, gridX, gridY, gridZ, warp_size * num_warps, 1, 1, shared_memory, stream, params, 0)`
    with the kernel's arguments then the global- and profile-scratch pointers (driver.c, `_launch` and the argument
    extraction). hipDeviceAttributeMaxSharedMemoryPerBlock is 74 in hip_runtime_api.h (the copy Triton ships in
    backends/amd/include). The arch and the wavefront are the hardware profile's and the device file's
    (`compute_capability`, `memory.warp_size`), each refused by name when absent."""

    _inst: Optional["HipDriver"] = None
    artifact_kind = "hsaco"
    #: The kernel dispatch packet the runtime enqueues counts WORK-ITEMS per axis in 32 bits (HSA
    #: `hsa_kernel_dispatch_packet_t.grid_size_x`, `uint32_t`, = gridDimX x blockDimX), so groups x threads of an axis
    #: is bounded as well as the group count.
    grid_item_bits = 32
    backend = "hip"
    ATTR_MAX_SHARED_PER_BLOCK = 74
    ATTR_MULTIPROCESSOR_COUNT = 63    # hipDeviceAttributeMultiprocessorCount, the same header
    ATTR_INTEGRATED = 16              # hipDeviceAttributeIntegrated, the same header
    ATTR_L2_CACHE_SIZE = 19           # hipDeviceAttributeL2CacheSize, the same header (0: the device has no L2)
    ATTR_VMM_SUPPORTED = 89           # hipDeviceAttributeVirtualMemoryManagementSupported, the same header
    ATTR_PCI_BUS, ATTR_PCI_DEVICE, ATTR_PCI_DOMAIN = 67, 68, 69   # hipDeviceAttributePci{BusId,DeviceId,DomainID}
    _SYMBOLS = ("hipModuleLoadData", "hipModuleGetFunction", "hipModuleLaunchKernel", "hipDeviceGetAttribute",
                "hipGetErrorString")

    @classmethod
    def instance(cls) -> "HipDriver":
        if cls._inst is None:
            cls._inst = cls()
        return cls._inst

    def __init__(self, lib=None) -> None:
        if lib is None:
            # The module API lives in the HIP runtime library itself: the one the runtime seam loaded for the
            # allocator (`backend.runtime.gpu_runtime`), never a second load by name here.
            from nbxtensor.backend.runtime import gpu_runtime
            lib = gpu_runtime()
        missing = [s for s in self._SYMBOLS if getattr(lib, s, None) is None]
        if missing:
            raise RuntimeError(f"NeuroBrix launcher: the HIP library lacks {missing} - refused, not launched")
        if isinstance(lib, ctypes.CDLL):   # the C library's signatures, declared once (a test's stand-in has its own)
            lib.hipGetErrorString.restype = ctypes.c_char_p
            lib.hipModuleLaunchKernel.restype = ctypes.c_int
            lib.hipModuleLaunchKernel.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                                  ctypes.c_uint, ctypes.c_uint, ctypes.c_uint, ctypes.c_uint,
                                                  ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]
        self.lib = lib
        self._modules: Dict[Tuple[int, bytes], ctypes.c_void_p] = {}   # (device, binary) -> module, loaded once
        self._param_counts: Dict[int, Optional[int]] = {}
        self._arg_buffers: Dict[Tuple[int, tuple], tuple] = {}

    def _check(self, ret: int, what: str, of: str = "") -> None:
        """Raise a driver call's non-zero status by name; `of` says what the call was made for (a launch: its kernel,
        grid and block)."""
        if ret != 0:
            msg = self.lib.hipGetErrorString(ret)
            raise RuntimeError(f"NeuroBrix launcher: {what} failed ({ret}: "
                               f"{(msg or b'?').decode() if isinstance(msg, bytes) else msg}){of and ': ' + of}")

    def _attribute(self, attr: int, ordinal: Optional[int] = None) -> int:
        """Device attribute `attr` (hipDeviceGetAttribute) of the visible device `ordinal` (None: the current one)."""
        if ordinal is None:
            from nbxtensor.memory.allocator import DeviceAllocator
            ordinal = DeviceAllocator.get_device()
        out = ctypes.c_int()
        self._check(self.lib.hipDeviceGetAttribute(ctypes.byref(out), attr, ctypes.c_int(int(ordinal))),
                    "hipDeviceGetAttribute")
        return int(out.value)

    def target(self):
        from triton.backends.compiler import GPUTarget
        arch = _profile_arch()
        if not arch.startswith("gfx"):
            raise RuntimeError("NeuroBrix launcher: the hardware profile states no gfx arch for this AMD device "
                               "(compute_capability, e.g. \"gfx90a\") - a HIP target is not guessed")
        # the wavefront is the device file's fact (`memory.warp_size`, rule 1: the profile's facts, not the machine's)
        warp = (_amd_device_file(arch.split(":")[0]).get("memory") or {}).get("warp_size")
        if not warp:
            raise RuntimeError(f"NeuroBrix launcher: no AMD device file states memory.warp_size for {arch!r} "
                               f"(backend/devices/amd) - a wavefront is not guessed")
        return GPUTarget("hip", arch.split(":")[0], int(warp))

    def block_for(self, metadata):
        """The wavefront size the code object was compiled for (`metadata.warp_size`: 64 on CDNA, 32 on RDNA) times
        its warps - read, never defaulted: a wave32 kernel launched as wave64 runs twice its threads."""
        return (int(metadata.warp_size) * int(metadata.num_warps), 1, 1)

    def max_shared_memory_per_block(self, ordinal: Optional[int] = None) -> int:
        return self._attribute(self.ATTR_MAX_SHARED_PER_BLOCK, ordinal)

    def multiprocessor_count(self, ordinal: Optional[int] = None) -> int:
        return self._attribute(self.ATTR_MULTIPROCESSOR_COUNT, ordinal)

    def integrated(self, ordinal: Optional[int] = None) -> int:
        """1 when the device draws on the host's memory (hipDeviceAttributeIntegrated)."""
        return self._attribute(self.ATTR_INTEGRATED, ordinal)

    def l2_cache_size(self, ordinal: Optional[int] = None) -> int:
        """The device's L2 in bytes, 0 when it has none (hipDeviceAttributeL2CacheSize)."""
        return self._attribute(self.ATTR_L2_CACHE_SIZE, ordinal)

    def pci_location(self, ordinal: Optional[int] = None) -> Tuple[int, int, int]:
        """(PCI domain, bus, device) of the visible device `ordinal` (None: the current one): what matches it to its
        HSA agent (`backend.hsa`), whatever devices the process is shown."""
        return (self._attribute(self.ATTR_PCI_DOMAIN, ordinal), self._attribute(self.ATTR_PCI_BUS, ordinal),
                self._attribute(self.ATTR_PCI_DEVICE, ordinal))

    def vmm_granularity(self, ordinal: Optional[int] = None) -> Optional[int]:
        """The minimum granularity of a virtual-memory allocation on the visible device `ordinal` (None: the current
        one), hipMemGetAllocationGranularity(hipMemAllocationGranularityMinimum) for a pinned allocation on the device;
        None when the device has no virtual memory management (hipDeviceAttributeVirtualMemoryManagementSupported 0).
        A failed call is refused by name."""
        if ordinal is None:
            from nbxtensor.memory.allocator import DeviceAllocator
            ordinal = DeviceAllocator.get_device()
        if not self._attribute(self.ATTR_VMM_SUPPORTED, ordinal):
            return None
        prop = _HipAllocProp(type=_HIP_ALLOC_PINNED, location=_HipLoc(_HIP_LOC_DEVICE, int(ordinal)))
        out = ctypes.c_size_t(0)
        self._check(self.lib.hipMemGetAllocationGranularity(ctypes.byref(out), ctypes.byref(prop),
                                                            _HIP_GRAN_MINIMUM), "hipMemGetAllocationGranularity")
        return int(out.value)

    def version(self) -> str:
        """`hipDriverGetVersion`: the HIP driver's version number."""
        v = ctypes.c_int()
        ret = self.lib.hipDriverGetVersion(ctypes.byref(v))
        if ret != 0:
            raise RuntimeError(f"NeuroBrix launcher: hipDriverGetVersion returned {ret}")
        return str(v.value)

    def load(self, binary: bytes, name: str, shared: int):
        from nbxtensor.memory.allocator import DeviceAllocator
        key = (int(DeviceAllocator.get_device()), binary)
        module = self._modules.get(key)
        if module is None:                 # one module per device and binary, as CUDA's: a reload per compile leaked
            module = ctypes.c_void_p()
            buf = ctypes.create_string_buffer(binary, len(binary))
            self._check(self.lib.hipModuleLoadData(ctypes.byref(module), buf), "hipModuleLoadData")
            self._modules[key] = module
        function = ctypes.c_void_p()
        self._check(self.lib.hipModuleGetFunction(ctypes.byref(function), module, name.encode()),
                    f"hipModuleGetFunction({name})")
        self._param_counts[int(function.value)] = _hsaco_param_count(binary, name)
        _profile.NAMES[int(function.value)] = name          # said by a launch's failure
        # A module function takes its dynamic LDS at launch up to the device's per-block maximum; there is no opt-in
        # above it (hipFuncSetAttribute takes a host stub, not a module function, and Triton's AMD launcher calls none):
        # past it the config cannot run here, as Triton's own launcher says (OutOfResources, scored inf by an autotune).
        limit = self._attribute(self.ATTR_MAX_SHARED_PER_BLOCK)
        if shared > limit:
            from triton.runtime.errors import OutOfResources
            raise OutOfResources(shared, limit, "shared memory")
        return function

    def launch(self, function, grid, block, shared: int, stream: int, params,
               names=None, types=None, trailing=None) -> None:
        if trailing is not None:
            raise RuntimeError(f"NeuroBrix launcher: trailing buffers ({trailing!r}) were computed for a kernel the "
                               f"HIP driver cannot bind them for - a driver/metadata mismatch, not launched")
        expected = self._param_counts.get(int(function.value))
        if expected is not None and len(params) != expected:
            raise TypeError(f"NeuroBrix launcher: the kernel declares {expected} parameters, "
                            f"{len(params)} given - refused, not launched")
        from nbxtensor.memory.allocator import DeviceAllocator
        for i, (kind, value) in enumerate(params):
            if kind == "ptr" and value and not DeviceAllocator.holds(int(value)):
                what = f"parameter '{names[i]}'" if names and i < len(names) else f"parameter #{i}"
                raise ValueError(f"NeuroBrix launcher: device address {int(value):#x} ({what}) was not "
                                 f"handed out by the allocator - refused, not launched")
        gx, gy, gz = (tuple(int(g) for g in grid) + (1, 1, 1))[:3]
        bx, by, bz = (tuple(int(b) for b in block) + (1, 1, 1))[:3]
        if gx * gy * gz <= 0:
            return
        kinds = tuple(k for k, _ in params)
        cache_key = (int(function.value), kinds)
        slot = self._arg_buffers.get(cache_key)
        if slot is None:
            storage = [ctypes_slot(kind) for kind in kinds]
            arr = (ctypes.c_void_p * len(storage))(*[ctypes.addressof(c) for c in storage])
            slot = self._arg_buffers[cache_key] = (storage, arr)
        storage, arr = slot
        for cell, (_kind, v) in zip(storage, params):
            cell.value = v
        rc = self.lib.hipModuleLaunchKernel(function, gx, gy, gz, bx, by, bz, shared, stream, arr, None)
        if rc != 0:
            self._check(rc, "hipModuleLaunchKernel",
                        _CL.described(_CL.name_of(function), (gx, gy, gz, bx, by, bz)))


# ---------------------------------------------------------------------------
# Which driver this process launches through - the one place a backend is named
# ---------------------------------------------------------------------------
#
# `launch()` used to end in `CudaDriver.instance()`. The `Driver` base class
# was already there, so the second backend was anticipated; there was just no
# way to install one. This is that way, and it is a table rather than a
# branch: adding ROCm is a row.
#
# The backend NAME is not decided here either. It comes from the seam that
# already resolves it for the allocator, so the engine has one detection
# rather than two opinions.

_DRIVER: Optional[Driver] = None



def register_driver(driver: Optional[Driver]) -> None:
    """Install the driver this process launches through. `None` clears it."""
    global _DRIVER, _TARGET
    _DRIVER = driver
    _TARGET = None          # the target is the driver's answer


def grid_refusal(name: str, grid, block, count_bits: Optional[int], item_bits: Optional[int],
                 axis_limits: Optional[Tuple[int, int, int]] = None) -> Optional[str]:
    """None when `grid` groups of `block` threads fit the dispatch's counters on every axis; else the refusal naming
    the kernel, the axis and the numbers. `count_bits` bounds the group count of an axis and `item_bits` its groups x
    threads (the driver's `grid_count_bits`, `grid_item_bits`). Past either, the dispatch wraps: on Metal a launch of
    2**24 groups of 256 threads ran 0 work-items, and the autotuner timed it fastest and kept it (sum over 16 777 216
    rows of 8, fp16, 16.3 million rows wrong, M4 Pro 2026-12-22). `axis_limits` (the driver's `grid_axis_limits`) is the
    ceiling its documentation gives each axis: narrower than the counter, it is compared in its place."""
    for axis in range(3):
        groups, threads = int(grid[axis]), int(block[axis])
        if axis_limits is not None:
            if groups > axis_limits[axis]:
                return (f"kernel {name!r}: grid axis {axis} has {groups} groups (grid {tuple(grid)}, block "
                        f"{tuple(block)}); this backend allows {axis_limits[axis]} along it")
        elif count_bits is not None and groups >= 1 << count_bits:
            return (f"kernel {name!r}: grid axis {axis} has {groups} groups; this backend's dispatch counts them in "
                    f"{count_bits} bits")
        if item_bits is not None and groups * threads >= 1 << item_bits:
            return (f"kernel {name!r}: grid axis {axis} has {groups} groups of {threads} threads, "
                    f"{groups * threads} work-items; this backend's dispatch indexes them in {item_bits} bits")
    return None


def refuse_a_wide_grid(kernel, grid, block, drv: "Driver") -> None:
    """Raise `LaunchTooWide` when `grid_refusal` refuses the launch of `kernel` (or of the kernel of that name) on the
    driver in force (the seam's one check)."""
    name = kernel if isinstance(kernel, str) else getattr(kernel, "__name__", None) or getattr(kernel, "name", "?")
    why = grid_refusal(name, grid, block, drv.grid_count_bits, drv.grid_item_bits,
                       getattr(drv, "grid_axis_limits", None))
    if why is not None:
        from nbxtensor.errors import LaunchTooWide
        raise LaunchTooWide(f"ZERO FALLBACK: {why}; the launch is refused, never wrapped")


def active_driver() -> Driver:
    """The driver in force, resolved once from the detected backend."""
    global _DRIVER
    if _DRIVER is None:
        _DRIVER = _resolve_driver()
    return _DRIVER


def _resolve_driver() -> Driver:
    from nbxtensor.backend.runtime import gpu_backend
    name = gpu_backend()            # a backend it cannot read raises its own error: never answered with CUDA
    if name == "metal":
        # WHICH Metal backend is a profile selection, and a driver implements ONE
        # backend's launch ABI (ours reads the fork's MSL conventions for scalar
        # binding). So the SEAM answers which module launches, or refuses by
        # name. A static {"metal": <the fork's driver>} table was the previous
        # answer, and it is what launched triton-ext-compiled kernels through the
        # fork's ABI: scalars after the first arrived as 0, every mask went
        # false, and the kernel returned exact zeros without failing.
        from nbxtensor.backend.metal_backend import nbx_driver_module
        from importlib import import_module
        return import_module(nbx_driver_module()).driver()
    if name == "cuda":
        return CudaDriver.instance()
    if name == "hip":
        return HipDriver.instance()
    if name == "xpu":
        from nbxtensor.backend.level_zero_driver import LevelZeroDriver
        return LevelZeroDriver.instance()
    # Any other backend has no launch driver here yet: refused by name, never handed the CUDA one (an AMD card failed
    # inside libcuda at its first launch, 2026-10-30). A new backend implements the driver interface (BACKENDS.md).
    raise RuntimeError(f"nbxtensor launcher: no launch driver for the {name!r} backend - the library launches on cuda, "
                       f"hip, xpu and metal; a backend implements the launcher's Driver interface (nbxtensor/docs/BACKENDS.md)")


def _unsupported(kind):
    raise RuntimeError(f"NeuroBrix launcher: unsupported scalar kind {kind!r}")


# ---------------------------------------------------------------------------
# Argument packing: the signature dictates the kind of every parameter
# ---------------------------------------------------------------------------

_INT_KINDS = {"i1": "i8", "i8": "i8", "i16": "i16", "i32": "i32", "i64": "i64",
              "u1": "u8", "u8": "u8", "u16": "u16", "u32": "u32", "u64": "u64"}


_CTYPES_SLOT = {"ptr": ctypes.c_uint64, "u64": ctypes.c_uint64, "bits64": ctypes.c_uint64,
                "i64": ctypes.c_int64, "u32": ctypes.c_uint32, "bits32": ctypes.c_uint32,
                "i32": ctypes.c_int32, "u16": ctypes.c_uint16, "bits16": ctypes.c_uint16,
                "i16": ctypes.c_int16, "u8": ctypes.c_uint8, "i8": ctypes.c_int8,
                "f64": ctypes.c_double}


def ctypes_slot(kind: str):
    """The C cell one launch parameter of this kind lives in - the same widths the packing
    produced when it built a fresh object per launch."""
    cell = _CTYPES_SLOT.get(kind)
    if cell is None:
        _unsupported(kind)
    return cell()


def _pack_param(ty: str, value: Any) -> Tuple[str, Any]:
    """One launch parameter as (kind, integer-or-float) - a pointer as its
    address, a float scalar as the bit pattern of its storage type (what
    Triton's C launcher does with pack_fp16/pack_fp32/pack_fp64)."""
    if ty.startswith("*"):
        return "ptr", int(value.data_ptr()) if hasattr(value, "data_ptr") else int(value)
    if ty in _INT_KINDS:
        return _INT_KINDS[ty], int(value)
    if ty in ("fp32", "f32"):
        return "bits32", struct.unpack("<I", struct.pack("<f", float(value)))[0]
    if ty == "fp64":
        return "bits64", struct.unpack("<Q", struct.pack("<d", float(value)))[0]
    if ty == "fp16":
        import numpy as np
        return "bits16", int(np.array(float(value), dtype=np.float16).view(np.uint16))
    if ty == "bf16":
        from nbxtensor.dtype.convert import f32_to_bf16_bits
        import numpy as np
        return "bits16", int(f32_to_bf16_bits(np.array([float(value)], dtype=np.float32))[0])
    raise RuntimeError(f"NeuroBrix launcher: cannot pack a parameter of type {ty!r}")


# ---------------------------------------------------------------------------
# The launch: Triton's binder + compiler, our driver
# ---------------------------------------------------------------------------

def _packer_for(ty: str):
    """Return a fast single-parameter packer for Triton signature type `ty`."""
    if ty.startswith("*"):
        return lambda v: ("ptr", int(v.data_ptr()) if hasattr(v, "data_ptr") else int(v))
    if ty in _INT_KINDS:
        k = _INT_KINDS[ty]
        return lambda v, _k=k: (_k, int(v))
    if ty in ("fp32", "f32"):
        return lambda v: ("bits32", struct.unpack("<I", struct.pack("<f", float(v)))[0])
    if ty == "fp64":
        return lambda v: ("bits64", struct.unpack("<Q", struct.pack("<d", float(v)))[0])
    if ty == "fp16":
        return lambda v: ("bits16", int(np.array(float(v), dtype=np.float16).view(np.uint16)))
    if ty == "bf16":
        from nbxtensor.dtype.convert import f32_to_bf16_bits
        return lambda v: ("bits16", int(f32_to_bf16_bits(np.array([float(v)], dtype=np.float32))[0]))
    raise RuntimeError(f"NeuroBrix launcher: cannot pack a parameter of type {ty!r}")


class _Prepared:
    __slots__ = ("function", "signature", "shared", "num_warps", "block", "name",
                 "trailing", "runtime", "names", "types", "is_ptr", "packers")

    def __init__(self, function, signature, shared, num_warps, name, block=None,
                 trailing=None):
        self.function = function
        self.signature = signature
        self.shared = shared
        self.num_warps = num_warps
        self.block = block if block is not None else (32 * num_warps, 1, 1)
        self.name = name
        #: What the compiled kernel declares AFTER the caller's arguments, as
        #: only its own driver can describe it (`Driver.trailing_buffers`).
        #: Computed once per compilation, because it is a property of the
        #: compilation and reading it per launch would cost a metadata walk on
        #: the hot path.
        self.trailing = trailing
        self.runtime = tuple((k, ty) for k, ty in signature.items() if ty != "constexpr")
        self.names = [k for k, _ in self.runtime]
        self.types = [ty for _, ty in self.runtime]
        self.is_ptr = tuple(str(ty).startswith("*") for _, ty in self.runtime)
        self.packers = tuple(_packer_for(ty) for _, ty in self.runtime)


# ---------------------------------------------------------------------------
# Specialisation: Triton's binder rules, written once in Python and measured
# against the C++ specialiser (tests/unit/kernels/test_launcher.py) - the C++
# one imports torch the moment it meets a tensor-like argument (the addendum's
# hypothesis, confirmed by the import stack on 2026-09-05).
# ---------------------------------------------------------------------------

# Triton's short element names for a pointer's dtype (torch / tl spellings in).
_POINTEE = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32", "float64": "fp64",
            "int8": "i8", "int16": "i16", "int32": "i32", "int64": "i64",
            "uint8": "u8", "uint16": "u16", "uint32": "u32", "uint64": "u64", "bool": "i1",
            "float8_e4m3fn": "fp8e4nv", "float8_e5m2": "fp8e5", "float8_e4m3fnuz": "fp8e4b8", "float8_e5m2fnuz": "fp8e5b16",
            "fp16": "fp16", "bf16": "bf16", "fp32": "fp32", "fp64": "fp64"}
_INT32_MIN, _INT32_MAX = -(2 ** 31), 2 ** 31
_INT64_MIN, _INT64_MAX = -(2 ** 63), 2 ** 63


_PTR_TY: Dict[Any, str] = {}      # a tensor dtype -> the pointee spelling Triton's binder gives it


def specialize_arg(arg, specialize: bool = True, align: bool = True):
    """(type, attr) of one runtime argument, exactly as Triton's binder:
    a pointer is `*<dtype>` with 'D' when 16-byte aligned; an int is i32 /
    i64 / u64 by range, 'D' when divisible by 16, the constant 1 when
    specialised (an integer that declares itself 64-bit, `nbx_int64`, is i64 at any value); a float is fp32 (fp64
    in a launch over fp64 elements, `nbx_binder`); a
    bool is u1; None is a constexpr. The attr
    is None when the parameter is not specialised at all."""
    if arg is None:
        return ("constexpr", None)
    t_arg = type(arg)
    if t_arg is int:
        if specialize and arg == 1:
            return ("constexpr", 1)
        if _INT32_MIN <= arg < _INT32_MAX:
            ty = "i32"
        elif _INT64_MIN <= arg < _INT64_MAX:
            ty = "i64"
        elif 0 <= arg < 2 ** 64:
            ty = "u64"
        else:
            raise RuntimeError(f"NeuroBrix launcher: integer argument out of range: {arg}")
        if not specialize:
            return (ty, None)
        return (ty, "D" if (align and (arg & 15) == 0) else "")
    if t_arg is float:
        return ("fp32", None)
    if t_arg is bool:
        return ("u1", None)
    if hasattr(arg, "data_ptr") and hasattr(arg, "dtype"):
        dt = arg.dtype
        ty = _PTR_TY.get(dt)
        if ty is None:
            name = getattr(dt, "name", None) or str(dt).split(".")[-1]
            ty = _PTR_TY[dt] = "*" + _POINTEE.get(str(name), str(name))
        if not specialize:
            return (ty, None)
        return (ty, "D" if (align and (int(arg.data_ptr()) & 15) == 0) else "")
    if isinstance(arg, bool):
        return ("u1", None)
    if isinstance(arg, int):
        if specialize and arg == 1:
            return ("constexpr", 1)
        if getattr(arg, "nbx_int64", False):
            ty = "i64"          # an integer its maker declares 64-bit (`ops/ew_synthetic.Int64`): a small value of a wide binary
        elif _INT32_MIN <= arg < _INT32_MAX:
            ty = "i32"
        elif _INT64_MIN <= arg < _INT64_MAX:
            ty = "i64"
        elif 0 <= arg < 2 ** 64:
            ty = "u64"
        else:
            raise RuntimeError(f"NeuroBrix launcher: integer argument out of range: {arg}")
        if not specialize:
            return (ty, None)
        return (ty, "D" if (align and (arg & 15) == 0) else "")
    if isinstance(arg, float):
        return ("fp32", None)
    try:
        import triton.language as tl
        if isinstance(arg, tl.dtype):
            return ("constexpr", arg)
    except Exception:
        pass
    raise TypeError(f"NeuroBrix launcher: cannot specialise an argument of type {type(arg).__name__}")


def _param_table(kernel):
    """The kernel's parameter list as plain tuples, read once: a launch reads five attributes per
    parameter, and there are fifteen to twenty of them on the kernels a decode step calls. Kept on the kernel
    itself, so it dies with it: keyed by `id(kernel)`, a kernel built at run time inherited the table of a freed
    one Python had given the same id."""
    held = kernel.__dict__
    table = held.get("_nbx_param_table")
    if table is None:
        table = held["_nbx_param_table"] = tuple(
            (kp.name, kp.is_constexpr, kp.has_default, kp.default,
             not kp.do_not_specialize, not kp.do_not_specialize_on_alignment,
             getattr(kp, "annotation_type", None))
            for kp in kernel.params)
        modes = []
        for _n, is_constexpr, _hd, _df, specialize_p, align_p, ann in table:
            if is_constexpr:
                modes.append(0)
            elif (ann and isinstance(ann, str) and (ann == "u1" or ann[:2] in ("fp", "bf"))) or not specialize_p:
                modes.append(1)
            elif align_p:
                modes.append(2)
            else:
                modes.append(3)
        held["_nbx_param_modes"] = bytes(modes)
    return table


def nbx_binder(kernel, args, kwargs):
    """(bound_args, specialization, options) - the same triple Triton's
    generated binder returns, from the kernel's parameter list."""
    ptable = _param_table(kernel)
    n_pos = len(args)
    if n_pos > len(ptable):
        raise TypeError(f"NeuroBrix launcher: {kernel.__name__}() takes {len(kernel.params)} arguments, {n_pos} given")
    bound = {}
    spec = []
    options = dict(kwargs)
    for i, (name, is_constexpr, has_default, default, specialize_p, align_p, ann) in enumerate(ptable):
        if i < n_pos:
            value = args[i]
        elif name in options:
            value = options.pop(name)
        elif has_default:
            value = default
        else:
            raise TypeError(f"NeuroBrix launcher: {kernel.__name__}() missing argument {name!r}")
        bound[name] = value
        if is_constexpr:
            spec.append(("constexpr", value))
            continue
        if ann:
            if isinstance(ann, str) and (ann == "u1" or ann[:2] in ("fp", "bf")):
                spec.append((ann, None))
            elif specialize_p:
                spec.append((ann,) + tuple(specialize_arg(value, True, align_p)[1:]))
            else:
                spec.append((ann, None))
            continue
        spec.append(specialize_arg(value, specialize_p, align_p))
    if any(entry[0] == "*fp64" for entry in spec):
        _refuse_narrowing(kernel)
        # A kernel over fp64 elements takes its numbers in fp64: a Python float is one, and handed as fp32 it was
        # rounded before the first operation (10000 ** (i / 56) of a rotary table).
        spec = [("fp64", None) if entry == ("fp32", None) and not ptable[i][6] else entry
                for i, entry in enumerate(spec)]
    return bound, spec, options


# id(kernel) -> (weak reference to the kernel, kernel_cache, key_cache, backend). The entry is the kernel's only while
# that reference still names it: Python gives a freed kernel's id to the next object, and an entry inherited that way
# would launch the freed kernel's compiled binary for the same specialization. It leaves with its kernel.
_binders: Dict[int, tuple] = {}

# option name -> the value the backend compiles when a launch names none: the backend's own, the same for every
# kernel, so kept by name (never by `id(kernel)`, which a freed kernel hands on); it goes with the runtime.
_OPTION_DEFAULTS: Dict[str, int] = {}


def option_default(kernel, name: str) -> int:
    """The warps or stages the backend compiles when the launch names none (its own option defaults)."""
    if name not in _OPTION_DEFAULTS:
        _OPTION_DEFAULTS[name] = int(getattr(_binder(kernel)[2].parse_options({}), name))
    return _OPTION_DEFAULTS[name]


def drop_op_plans() -> None:
    """Drop every native op plan with what goes with them: the buffers they keep alive and the memo of calls that gave no
    plan. The three share one lifetime (a plan names a kept buffer; a memo says no plan could be made), so they go together;
    no compiled kernel is touched."""
    _NATIVE.clear_op_cache()
    _OP_PLAN_KEEPALIVE.clear()
    _OP_NO_PLAN.clear()
    _OP_NO_PLAN_TRIES.clear()


def drop_bench_flush(device_idx: Optional[int] = None) -> None:
    """Forget the bench's flush scratch of one device (None: of every device); the next bench there makes it again. The
    compiled kernels and the op plans stay."""
    with _BENCH_FLUSH_LOCK:
        for device in [d for d in _BENCH_FLUSH if device_idx is None or d == int(device_idx)]:
            del _BENCH_FLUSH[device]


def drop_device_buffers(device_idx: Optional[int] = None) -> None:
    """Forget what the launcher keeps in the memory of one device (None: of every device) when its context is gone: the
    bench flush scratch, and the op plans, whose arguments are addresses (every device's: a plan names no device, and
    the next call makes it again). No compiled kernel is touched (`reset_caches`)."""
    drop_bench_flush(device_idx)
    drop_op_plans()


def _release_stack(device: int) -> None:
    """Give back the per-thread stack the driver grew on `device` for a kernel it launched and keeps for the next one
    (`CudaDriver.release_stack`). Nothing when this process launched nothing, or on a driver that states no such limit
    (the one installed may be a backend's own, outside this module: Metal's)."""
    give = getattr(_DRIVER, "release_stack", None)
    if give is not None:
        give(int(device))


def reset_caches() -> None:
    """Drop every compiled kernel this launcher is holding.

    A `_Prepared` holds a handle the DRIVER produced - a CUDA module, a Metal
    pipeline - which is bound to the device and the runtime that produced it.
    Anything that replaces the runtime underneath must drop these too, or the
    next launch drives a handle from a runtime that no longer exists and
    refuses a perfectly good tensor.

    Called by `metal_device.reset_runtime_for_tests`, which is the only thing
    that replaces a runtime today, and by `device_context` when a context is
    released. The caches and the runtime have one lifetime; clearing a subset
    is worse than clearing none: the bench flush scratch (`_BENCH_FLUSH`) is a
    pointer of the dead context too, and a bench that reused it would write
    through it.
    """
    global _TARGET, _METAL_RT
    _binders.clear()
    drop_bench_flush()
    _OPTION_DEFAULTS.clear()
    _PTR_TY.clear()
    _TARGET = None
    _METAL_RT = None             # the native fast paths' runtime: its encoder is the dead runtime's, never committed
    from nbxtensor.functional import creation as _creation
    _creation._forget_runtime()
    drop_op_plans()


def _source(kernel, signature, constexprs, attrs):
    """The kernel's AST source in its own language: Triton's `create_binder`
    picks `GluonASTSource` for a `@gluon.jit` kernel (the module carries
    `ttg.num-warps` and its layouts before they are verified), and this
    launcher, which binds without `create_binder`, must make the same choice."""
    if kernel.is_gluon():
        from triton.experimental.gluon._runtime import GluonASTSource
        return GluonASTSource(kernel, signature, constexprs, attrs)
    from triton.compiler import ASTSource
    return ASTSource(kernel, signature, constexprs, attrs)


def _binder(kernel):
    """(kernel_cache, key_cache, backend) of this kernel: its compiled binaries by specialization."""
    key = id(kernel)
    entry = _binders.get(key)
    if entry is None or entry[0]() is not kernel:
        from triton.compiler import make_backend
        ref = weakref.ref(kernel, lambda dead, key=key: _binders.pop(key, None) if _binders.get(key, (None,))[0] is dead
                          else None)
        entry = _binders[key] = (ref, {}, {}, make_backend(target()), {})
    return entry[1:4]


from nbxtensor._native_loader import load_native

_NATIVE = load_native()

_NATIVE_TAG_MAP = {"i32": 2, "i64": 3, "fp32": 4, "f32": 4, "u1": 5, "i1": 5, "u64": 6}
_NATIVE_BACKEND_CODE = {"cuda": 0, "hip": 1, "xpu": 2}
_NATIVE_DRV_CLASSES = ("CudaDriver", "HipDriver", "LevelZeroDriver")


def _native_backend_ready(backend: str) -> bool:
    if backend == "cuda":
        return _NATIVE.cuda_available()
    if backend == "hip":
        return _NATIVE.hip_available()
    if backend == "xpu":
        return _NATIVE.ze_available()
    return False


def _ze_cmd_list(stream: int = 0) -> int:
    """Resolve non-null Level Zero immediate command list handle for `stream` (0 -> device default)."""
    if stream:
        return int(stream)
    from nbxtensor.backend import level_zero as _lz
    lst = int(_lz.runtime().command_list(0).value or 0)
    if lst == 0:
        raise RuntimeError("ZERO FALLBACK: Level Zero default command list is null")
    return lst


def _build_native_spec(prep, packed_sources, args, drv):
    """Precompute native FastLauncher descriptor for CUDA/HIP/LevelZero, or None to use Python driver."""
    backend = getattr(drv, "backend", None)
    if (
        type(drv).__name__ not in _NATIVE_DRV_CLASSES
        or backend not in _NATIVE_BACKEND_CODE
        or getattr(drv, "wants_extents", False)
        or not hasattr(prep.function, "value")
    ):
        return None
    if not _native_backend_ready(backend):
        raise RuntimeError(
            f"ZERO FALLBACK: native driver library for {backend!r} is not available"
        )
    tags = []
    sources = []
    const_vals = []
    for (_fn, idx, val), (_name, ty), is_ptr in zip(packed_sources, prep.runtime, prep.is_ptr):
        if is_ptr:
            if idx < 0 and not isinstance(val, int):
                return None                  # a pointer that is no argument is an address, never a kept object
            tags.append(0 if (idx >= 0 and hasattr(args[idx], "_data_ptr")) else 1)
        else:
            tag = _NATIVE_TAG_MAP.get(ty)
            if tag is None:
                return None
            tags.append(tag)
        sources.append(idx)
        const_vals.append(val)
    if getattr(drv, "wants_scratch_params", False):
        # Triton >= 3.6 ABI appends (global_scratch=0, profile_scratch=0) pointers.
        tags.extend((1, 1))
        sources.extend((-1, -1))
        const_vals.extend((0, 0))
    if backend == "xpu":
        info = getattr(drv, "_kernels", {}).get(int(prep.function.value))
        if info is not None:
            expected = info["args"] - (1 if int(prep.shared) > 0 else 0)
            if len(tags) != expected:
                return None
    bx, by, bz = prep.block
    return (_NATIVE_BACKEND_CODE[backend], int(prep.function.value), bx, by, bz, prep.shared,
            tuple(tags), tuple(sources), tuple(const_vals))


def _fast_cache(kernel):
    """Fast compiled-launch cache for this kernel, cleared alongside `_binders`."""
    key = id(kernel)
    entry = _binders.get(key)
    if entry is not None and entry[0]() is kernel:
        return entry[4]
    return None


def _fast_arg_sig(args, ptable):
    """Exact specialization signature for positional `args` matching `nbx_binder` + `specialize_arg`,
    or None to fall back to `prepare()`."""
    n_pos = len(args)
    if n_pos > len(ptable):
        return None
    sig = []
    for i in range(n_pos):
        arg = args[i]
        _name, is_constexpr, _hd, _df, specialize_p, align_p, ann = ptable[i]
        if is_constexpr:
            sig.append(("C", arg))
            continue
        if ann:
            if isinstance(ann, str) and (ann == "u1" or ann[:2] in ("fp", "bf")):
                sig.append(ann)
                continue
            if not specialize_p:
                sig.append(ann)
                continue
        t_arg = type(arg)
        if t_arg is int:
            if specialize_p and arg == 1:
                sig.append(1)
            elif _INT32_MIN <= arg < _INT32_MAX:
                sig.append(("i32", (align_p and (arg & 15) == 0) if specialize_p else None))
            elif _INT64_MIN <= arg < _INT64_MAX:
                sig.append(("i64", (align_p and (arg & 15) == 0) if specialize_p else None))
            elif 0 <= arg < (1 << 64):
                sig.append(("u64", (align_p and (arg & 15) == 0) if specialize_p else None))
            else:
                return None
        elif t_arg is float:
            sig.append("f")
        elif t_arg is bool:
            sig.append("b")
        elif arg is None:
            sig.append(None)
        elif hasattr(arg, "data_ptr") and hasattr(arg, "dtype"):
            sig.append((arg.dtype, (align_p and (int(arg.data_ptr()) & 15) == 0) if specialize_p else None))
        else:
            return None
    return tuple(sig)


def _forward_debug(kernel, options: Dict[str, Any]) -> None:
    """Carry the kernel's `debug` flag into the compile options, as Triton's
    own `JITFunction.run` does (`kwargs.get("debug", self.debug) or
    knobs.runtime.debug`). `@triton.jit(debug=True)` is what keeps a
    `tl.device_assert` in the binary - the gather/scatter kernels rely on it
    to trap an out-of-range index - so a launcher that dropped it would
    compile the traps out silently."""
    if "debug" not in options:
        global _DEBUG_KNOB
        if _DEBUG_KNOB is None:
            _DEBUG_KNOB = False
            with contextlib.suppress(Exception):
                from triton import knobs
                _DEBUG_KNOB = bool(knobs.runtime.debug)
        options["debug"] = bool(getattr(kernel, "debug", False)) or _DEBUG_KNOB


_DEBUG_KNOB = None      # the process's Triton debug knob, read once (a launch may not import)


def _bind(kernel, args, kwargs) -> tuple:
    """(compile kwargs, bound arguments, specialisation, options) of one launch: the kernel's debug flag and an
    element-wise tile's stated stages carried into the kwargs, then our binder. Shared by `prepare` and
    `compile_only`, so both compile the same binary."""
    kwargs = dict(kwargs)
    _forward_debug(kernel, kwargs)      # into kwargs: `_pack_args` parses the compile options from THEM
    if "num_stages" not in kwargs and type(kwargs.get("num_warps")) is EwTile and kwargs["num_warps"].stages is not None:
        # an element-wise class's warps carry the stages its tile is proven at: the launch compiles at them, never at
        # the backend's own default (`ops/ew_tile.stated_stages`, the same answer the proof keys the tile by)
        kwargs["num_stages"] = stated_stages(kwargs)
    bound_args, specialization, options = nbx_binder(kernel, args, kwargs)
    _refuse_without_fp64(kernel, specialization)
    return kwargs, bound_args, specialization, options


_DISK_CACHE_PROBE_WARNED: set = set()


def _is_triton_disk_cache_hit(kernel, backend, kwargs, bound_args, specialization, options):
    """Return `(True, (src, signature, compile_options))` when Triton's on-disk cache already holds this
    specialization, else `(False, (src, signature, compile_options))` (or `(False, None)` on error /
    `always_compile`)."""
    try:
        import hashlib
        from triton import knobs
        if knobs.compilation.always_compile:
            return False, None
        from triton.compiler.compiler import get_cache_key, get_cache_invalidating_env_vars
        from triton.runtime.cache import get_cache_manager, _base32
        packed_options, signature, constexprs, attrs = kernel._pack_args(
            backend, kwargs, bound_args, specialization, options
        )
        src = _source(kernel, signature, constexprs, attrs)
        extra_options = src.parse_options()
        parsed_options = backend.parse_options(dict(packed_options.__dict__ or {}, **extra_options))
        key = get_cache_key(src, backend, parsed_options, env_vars=get_cache_invalidating_env_vars())
        if knobs.runtime.add_stages_inspection_hook is not None:
            inspect_stages_key, _ = knobs.runtime.add_stages_inspection_hook()
            key += inspect_stages_key
        h = hashlib.sha256(key.encode("utf-8")).hexdigest()
        metadata_filename = f"{src.name[:150]}.json"
        if knobs.cache.manager_class is None:
            cache_root = knobs.cache.dir
            if not cache_root or not os.path.exists(os.path.join(cache_root, _base32(h), f"__grp__{metadata_filename}")):
                return False, (src, signature, packed_options.__dict__)
        fn_cache_manager = get_cache_manager(h)
        group = fn_cache_manager.get_group(metadata_filename)
        return bool(group and metadata_filename in group), (src, signature, packed_options.__dict__)
    except (ImportError, AttributeError) as exc:
        name = getattr(kernel, "__name__", None) or repr(kernel)
        if name not in _DISK_CACHE_PROBE_WARNED:
            _DISK_CACHE_PROBE_WARNED.add(name)
            _log.warning("triton disk-cache probe failed for %s: %s", name, exc)
        return False, None


_WARM_INDEX_FILENAME = "nbx_warm_index.v1.json"
_WARM_INDEX_BY_ROOT: Dict[str, Dict[str, Any]] = {}
_WARM_INDEX_ATEXIT_REGISTERED = False


def _warm_index_cache_root() -> Optional[str]:
    """Return the active Triton disk-cache directory when the binary fast-load index is enabled."""
    if os.environ.get("NBX_WARM_CACHE_INDEX", "1") == "0":
        return None
    try:
        from triton import knobs
        if (
            knobs.compilation.always_compile
            or knobs.runtime.add_stages_inspection_hook is not None
            or knobs.cache.manager_class is not None
        ):
            return None
        cache_root = knobs.cache.dir
        return str(cache_root) if cache_root else None
    except (ImportError, AttributeError) as exc:
        if "_warm_index_root" not in _DISK_CACHE_PROBE_WARNED:
            _DISK_CACHE_PROBE_WARNED.add("_warm_index_root")
            _log.warning("nbxtensor warm index disabled (%s); falling back to Triton compile", exc)
        return None


def _check_launchable_metadata(md: Any, kernel_name: str) -> None:
    """Refuse compiled metadata that asks for cluster launches or scratch memory the launcher lacks."""
    if getattr(md, "num_ctas", 1) != 1:
        raise RuntimeError("NeuroBrix launcher: cluster launches (num_ctas > 1) are not implemented")
    if getattr(md, "global_scratch_size", 0) or getattr(md, "profile_scratch_size", 0):
        raise RuntimeError(
            f"NeuroBrix launcher: {kernel_name} asks for scratch memory "
            f"the launcher does not provide yet"
        )


def _warm_index_key(kernel, backend: Any, kernel_cache_key: Any, drv: Driver) -> Optional[str]:
    """Composite persistent-index key for one compiled specialization."""
    try:
        k_cache_key = kernel.cache_key
        import triton
        from triton.compiler.compiler import get_cache_invalidating_env_vars
        tgt = _TARGET if _TARGET is not None else (drv.target() if hasattr(drv, "target") else target())
        tgt_key = f"{tgt.backend}:{tgt.arch}:{tgt.warp_size}"
        env_vars = get_cache_invalidating_env_vars()
        env_hash = hashlib.sha256(repr(sorted(env_vars.items())).encode("utf-8")).hexdigest()[:16]
        qual = f"{getattr(kernel, '__module__', '')}.{getattr(kernel, '__qualname__', getattr(kernel, '__name__', ''))}"
        art_kind = getattr(drv, "artifact_kind", "cubin")
        return "|".join((
            str(getattr(triton, "__version__", "")),
            tgt_key,
            str(backend.hash()),
            env_hash,
            qual,
            str(k_cache_key),
            str(art_kind),
            str(kernel_cache_key),
        ))
    except (ImportError, AttributeError, NotImplementedError) as exc:
        if "_warm_index_key" not in _DISK_CACHE_PROBE_WARNED:
            _DISK_CACHE_PROBE_WARNED.add("_warm_index_key")
            _log.warning("nbxtensor warm index key skipped (%s); falling back to Triton compile", exc)
        return None


def _load_warm_index(cache_root: str) -> Dict[str, Any]:
    """Load (and cache in memory) the persistent warm-cache binary index for `cache_root`."""
    state = _WARM_INDEX_BY_ROOT.get(cache_root)
    if state is not None:
        return state
    entries: Dict[str, Any] = {}
    path = os.path.join(cache_root, _WARM_INDEX_FILENAME)
    try:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict) and raw.get("version") == 1 and isinstance(raw.get("entries"), dict):
            entries = raw["entries"]
    except FileNotFoundError:
        entries = {}
    except (OSError, ValueError, TypeError) as exc:
        entries = {}
        warn_key = f"_load_warm_index:{path}"
        if warn_key not in _DISK_CACHE_PROBE_WARNED:
            _DISK_CACHE_PROBE_WARNED.add(warn_key)
            _log.warning("nbxtensor warm index load failed for %s (%s); starting empty", path, exc)
    state = {"entries": entries, "dirty": False, "dirty_count": 0, "deleted": set()}
    _WARM_INDEX_BY_ROOT[cache_root] = state
    return state


def _flush_warm_index() -> None:
    """Atomically persist any dirty warm-cache index state back to `TRITON_CACHE_DIR`."""
    for cache_root, state in list(_WARM_INDEX_BY_ROOT.items()):
        if not state.get("dirty"):
            continue
        path = os.path.join(cache_root, _WARM_INDEX_FILENAME)
        tmp_path = f"{path}.tmp.{os.getpid()}"
        try:
            merged: Dict[str, Any] = {}
            try:
                with open(path, "r", encoding="utf-8") as f:
                    raw = json.load(f)
                if isinstance(raw, dict) and raw.get("version") == 1 and isinstance(raw.get("entries"), dict):
                    merged = raw["entries"]
            except (OSError, ValueError, TypeError):
                merged = {}
            for k in state["deleted"]:
                merged.pop(k, None)
            merged.update(state["entries"])
            os.makedirs(cache_root, exist_ok=True)
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump({"version": 1, "entries": merged}, f, separators=(",", ":"))
            os.replace(tmp_path, path)
            state["dirty"] = False
            state["dirty_count"] = 0
            state["deleted"].clear()
        except OSError as exc:
            warn_key = f"_flush_warm_index:{path}"
            if warn_key not in _DISK_CACHE_PROBE_WARNED:
                _DISK_CACHE_PROBE_WARNED.add(warn_key)
                _log.warning("nbxtensor warm index flush failed for %s (%s)", path, exc)
            with contextlib.suppress(OSError):
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)


def _try_warm_index_load(kernel, backend: Any, kernel_cache_key: Any, drv: Driver) -> Optional[_Prepared]:
    """Bypass `ASTSource` and `triton.compiler.compile` on a warm index hit by reading metadata JSON and
    artifact bytes directly from `TRITON_CACHE_DIR`.

    Assumes stored `signature` values are JSON-round-trippable (string keys, no tuple-typed parameters)."""
    cache_root = _warm_index_cache_root()
    if cache_root is None:
        return None
    idx_key = _warm_index_key(kernel, backend, kernel_cache_key, drv)
    if idx_key is None:
        return None
    state = _load_warm_index(cache_root)
    entry = state["entries"].get(idx_key)
    if not isinstance(entry, dict):
        return None
    try:
        cdir = os.path.join(cache_root, entry["h"])
        md_path = os.path.join(cdir, entry["md"])
        art_path = os.path.join(cdir, entry["art"])
        with open(md_path, "r", encoding="utf-8") as f:
            md_dict = json.load(f)
        if not isinstance(md_dict, dict):
            raise ValueError("invalid metadata json")
        md = SimpleNamespace(**md_dict)
        _check_launchable_metadata(md, kernel.__name__)
        with open(art_path, "rb") as f:
            artifact = f.read()
        sig_raw = entry["sig"]
        if not isinstance(sig_raw, dict):
            raise ValueError("invalid signature")
        signature = dict(sig_raw)
    except (OSError, KeyError, TypeError, ValueError, AttributeError):
        state["entries"].pop(idx_key, None)
        state["deleted"].add(idx_key)
        state["dirty"] = True
        return None

    function = drv.load(artifact, md.name, md.shared, **drv.load_options(md))
    return _Prepared(
        function,
        signature,
        md.shared,
        md.num_warps,
        md.name,
        drv.block_for(md),
        trailing=drv.trailing_buffers(md),
    )


def _record_warm_index_entry(kernel, backend: Any, kernel_cache_key: Any, drv: Driver, compiled: Any, signature: Dict[str, Any]) -> None:
    """Record a compiled kernel specialization in the persistent warm-cache index.

    Requires `signature` to be JSON-round-trippable (string keys, no tuple-typed parameters)."""
    global _WARM_INDEX_ATEXIT_REGISTERED
    cache_root = _warm_index_cache_root()
    if cache_root is None:
        return
    compiled_hash = getattr(compiled, "hash", None)
    if not compiled_hash:
        return
    md = getattr(compiled, "metadata", None)
    c_name = getattr(compiled, "name", None) or getattr(md, "name", None)
    if not c_name or not isinstance(signature, dict) or not all(isinstance(k, str) for k in signature):
        return
    try:
        from triton.runtime.cache import _base32
        h_dir = _base32(compiled_hash)
    except (ImportError, AttributeError, TypeError):
        return
    stem = str(c_name)[:150]
    md_filename = f"{stem}.json"
    art_filename = f"{stem}.{getattr(drv, 'artifact_kind', 'cubin')}"
    cdir = os.path.join(cache_root, h_dir)
    if not (os.path.exists(os.path.join(cdir, md_filename)) and os.path.exists(os.path.join(cdir, art_filename))):
        return
    idx_key = _warm_index_key(kernel, backend, kernel_cache_key, drv)
    if idx_key is None:
        return
    state = _load_warm_index(cache_root)
    state["entries"][idx_key] = {
        "h": h_dir,
        "md": md_filename,
        "art": art_filename,
        "sig": dict(signature),
    }
    state["deleted"].discard(idx_key)
    state["dirty"] = True
    state["dirty_count"] += 1
    if not _WARM_INDEX_ATEXIT_REGISTERED:
        atexit.register(_flush_warm_index)
        _WARM_INDEX_ATEXIT_REGISTERED = True
    if state["dirty_count"] >= 64:
        _flush_warm_index()


def _compile(kernel, backend, kwargs, bound_args, specialization, options, prebuilt=None) -> tuple:
    """(Triton's compiled kernel, its signature): Triton's compiler run for the engine's target, which writes every
    artefact into Triton's on-disk cache before it returns. Nothing is loaded and no device context is needed: the
    target is a device ATTRIBUTE (`_compute_capability`), read without one. Refused by name for what the launcher
    cannot launch (cluster launches, scratch memory)."""
    from triton.compiler import compile as triton_compile
    if prebuilt is not None:
        src, signature, compile_options = prebuilt
    else:
        packed_options, signature, constexprs, attrs = kernel._pack_args(backend, kwargs, bound_args, specialization, options)
        src = _source(kernel, signature, constexprs, attrs)
        compile_options = packed_options.__dict__
    compiled = triton_compile(src, target=target(), options=compile_options)
    md = compiled.metadata
    _check_launchable_metadata(md, kernel.__name__)
    return compiled, signature


def compile_only(kernel, args, kwargs) -> None:
    """Compile `kernel` for this launch as `prepare` would, and stop there: Triton's on-disk cache is filled, nothing
    is loaded, no device context is opened. The sweep's compile worker (`compile_bound.compile_in_worker`) exists
    only so the parent's own compile is a cache hit; a worker that loaded the module needed a context of its own,
    which a nearly full card refuses (`cuDevicePrimaryCtxRetain` out of memory, the V100-32GB certify run of
    2026-12-04)."""
    _triton_floor.ensure()
    _kernel_cache, _key_cache, backend = _binder(kernel)
    kwargs, bound_args, specialization, options = _bind(kernel, args, kwargs)
    _compile(kernel, backend, kwargs, bound_args, specialization, options)


def prepare(kernel, args, kwargs) -> Tuple[_Prepared, Dict[str, Any]]:
    """Specialise (our binder), compile (Triton's compiler with the engine's
    target), load (our driver) - once per specialisation and device.

    A decode step launches six hundred kernels and every one of them comes back
    here: what a repeat launch pays must be a dict lookup, nothing more. The
    specialisation IS the identity of the compilation, so it keys the cache
    directly; Triton's `compute_cache_key` (which builds and hashes a string)
    runs on a miss only, where a compile is about to happen anyway. The device
    comes from the allocator's own cache - `get_device` asks the runtime, and a
    runtime round trip per launch is what a launcher must not do (2026-09-08:
    the launcher held ten times the decode rate of the engine).

    Every miss (the first compile of a specialisation, any kernel: a sweep candidate, a probe's candidate, a setting
    already chosen, a kernel with one setting) is compiled first in the run's compile child under the profile's bound
    (`compile_bound.precompile`): one that does not end is refused by name, never a hang of the main process, and this
    compile is then a hit of Triton's disk cache. A hit costs nothing more.
    """
    global _DEVICE_ALLOCATOR
    _triton_floor.ensure()              # the installed Triton against the declared floor, once; refused by name
    kernel_cache, key_cache, backend = _binder(kernel)
    asked_args, asked_kwargs = args, kwargs
    kwargs, bound_args, specialization, options = _bind(kernel, args, kwargs)
    dev = _rt._cached_device_idx()
    if dev is None:
        if _DEVICE_ALLOCATOR is None:
            from nbxtensor.memory.allocator import DeviceAllocator as _DA
            _DEVICE_ALLOCATOR = _DA
        dev = int(_DEVICE_ALLOCATOR.get_device())
    fast_key = (tuple(specialization), tuple(options.items()) if options else (), dev)
    prep = kernel_cache.get(fast_key)
    if prep is not None:
        return prep, bound_args
    asked = dict(options)                 # the launch's own options: `_pack_args` below replaces `options`
    # read at the miss, never kept: a function kept from the process's first launch outlives whatever stood in for it,
    # and one answer for two specialisations launches the binary of the first for the second
    from triton.runtime.jit import compute_cache_key
    key = (compute_cache_key(key_cache, specialization, options), dev)
    prep = kernel_cache.get(key)
    if prep is None:
        drv = active_driver()
        prep = _try_warm_index_load(kernel, backend, key[0], drv)
        if prep is None:
            disk_hit, prebuilt = _is_triton_disk_cache_hit(
                kernel, backend, kwargs, bound_args, specialization, options
            )
            if not disk_hit:
                from nbxtensor.backend.compile_bound import precompile
                precompile(kernel, asked_args, asked_kwargs)
            compiled, signature = (
                _compile(kernel, backend, kwargs, bound_args, specialization, options, prebuilt=prebuilt)
                if prebuilt is not None
                else _compile(kernel, backend, kwargs, bound_args, specialization, options)
            )
            md = compiled.metadata
            artifact = compiled.asm.get(drv.artifact_kind)
            if artifact is None:
                raise RuntimeError(
                    f"NeuroBrix launcher: {kernel.__name__} compiled to "
                    f"{sorted(compiled.asm)} but {drv.__class__.__name__} takes "
                    f"{drv.artifact_kind!r}")
            function = drv.load(artifact, md.name, md.shared, **drv.load_options(md))
            prep = _Prepared(function, signature, md.shared, md.num_warps, md.name,
                             drv.block_for(md), trailing=drv.trailing_buffers(md))
            _record_warm_index_entry(kernel, backend, key[0], drv, compiled, signature)
        kernel_cache[key] = prep
    tiles = _class_tiles(bound_args, asked)
    if tiles:
        # an element-wise class tile: the binary is proven on it before it runs, once (`ops/ew_proof.settle`, from
        # `launch`), and the fast entry is made only then - a launch refused here is refused again, not served
        global _EW_PENDING
        _EW_PENDING = (kernel_cache, fast_key, prep, specialization, asked, tiles)
        return prep, bound_args
    kernel_cache[fast_key] = prep
    return prep, bound_args


_EW_PENDING = None      # the variant `prepare` just resolved on an element-wise class tile, for `launch` to settle


def _settle(kernel, grid, bound_args):
    """The pending element-wise variant settled (`ops/ew_proof.settle`): None to launch as asked - its fast entry is
    made now - else (grid, keyword arguments) of the same launch at the class's moved setting."""
    global _EW_PENDING
    cache, fast_key, prep, specialization, asked, tiles = _EW_PENDING
    _EW_PENDING = None
    from nbxtensor._impl.ops.ew_proof import settle
    moved = settle(kernel, grid, bound_args, specialization, asked, tiles)
    if moved is None:
        cache[fast_key] = prep
    return moved


def _class_tiles(bound_args, options) -> dict:
    """{role: EwTile} of a launch resolving its binary (`ops/ew_tile.py`); read once per compiled variant."""
    from nbxtensor._impl.ops.ew_tile import class_tiles
    return class_tiles(list(bound_args.values()) + list(options.values()))


_BUILD = os.environ.get("NBX_LAUNCH_TRACE")     # a file: one line per launch, "<kernel>\t<grid>"


# The decode replay (`neurobrix.triton.replay`) records one step's FINAL launches and
# replays them without the Python band above - the engine's fast decode path, worth 8x
# on a text row. It used to record by wrapping Triton's `CompiledKernel.run`; nothing on
# the Triton branch calls that any more (R33, third peel 2026-09-05), so the recorder
# needs a seam HERE or it records a step with no kernel in it. Armed for the window of
# one recorded step and cleared after: the hot path pays one global read and a None test.
_RECORDER = None
_OP_PLAN_RECORDER = None
_AUTOTUNE_SWEEP_EPOCH = 0


def _note_autotune_sweep() -> None:
    """Record that an autotuner sweep or benchmark ran so an active `record_op_plan` retries on the next call."""
    global _AUTOTUNE_SWEEP_EPOCH
    _AUTOTUNE_SWEEP_EPOCH += 1


def native_replay_allowed() -> bool:
    """Whether an op may replay its launches from the native core, unseen by Python. Not while something reads each
    launch by name: a launch trace, a step recorder, or a kernel-time session of either driver (the native core
    launches without naming the row, which the table would then miss or call "compute")."""
    return (_BUILD is None and _RECORDER is None and _profile.SESSION is None
            and _metal_profile.SESSION is None)


_IS_METAL_CACHE = None
_METAL_RT = None


def _fast_op_stream():
    """Return `(stream_or_encoder_ptr, metal_runtime_or_none)` for native op fast paths."""
    global _IS_METAL_CACHE, _METAL_RT
    is_metal = _IS_METAL_CACHE
    if is_metal is None:
        is_metal = (_rt.gpu_backend() == "metal")
        _IS_METAL_CACHE = is_metal
    if is_metal:
        rt = _METAL_RT
        if rt is None:
            from nbxtensor.backend.metal_device import runtime as _metal_rt
            rt = _metal_rt()
            _METAL_RT = rt
        return rt.fast_encoder_ptr("compute"), rt
    if _rt.gpu_backend() == "xpu":
        return _ze_cmd_list(_stream()), None
    return _stream(), None


#: Tensors a registered plan points into without owning them (a kernel's cached bias): held here so their buffers outlive
#: the plan; cleared with the native plans (`clear_op_cache` above, the runtime's reset).
_OP_PLAN_KEEPALIVE: list = []
#: Calls that took a path no single-launch plan can replay (several kernels, a detour): the op, device, dtype and shape
#: of each, so the next call of the same kind runs plainly instead of paying the recording again.
_OP_NO_PLAN: set = set()
_OP_NO_PLAN_TRIES: dict = {}


def _note_no_plan(key) -> None:
    """A call that gave no plan. The first miss may be the cold one (the call built a cached bias with kernels of its own),
    so a call is declared planless only at its second miss."""
    n = _OP_NO_PLAN_TRIES.get(key, 0) + 1
    _OP_NO_PLAN_TRIES[key] = n
    if n >= 2:
        _OP_NO_PLAN.add(key)


def _persistent_tensors() -> list:
    """Every tensor a launch can read that no caller passes and that a cache may drop while a recording still holds its
    address: the attention biases and the experts' address tables. (The fault words, the generators' states and the
    int64 arrays live as long as the runtime.)"""
    from nbxtensor._impl.ops.elementwise_wrappers import cached_biases
    from nbxtensor.memory.pointer_tables import _cached_table_tensors
    return cached_biases() + _cached_table_tensors()


def _persistent_aux_tensors() -> dict:
    """{effective device pointer: tensor} of the buffers a kernel reads that outlive its call: the cached zero and causal
    biases of the flash path. A plan keeps such a pointer as it is and the tensor alive. Not the experts' tables: an op
    plan is found by shape, and two layers of one shape have two tables."""
    from nbxtensor._impl.ops.elementwise_wrappers import cached_biases
    return {int(t._data_ptr) + int(t._offset) * int(t._elem_size): t for t in cached_biases()}


class _ScratchRecorder:
    """An allocator interceptor that only watches: the buffers a call allocates and frees inside itself (a kernel's
    scratch) and the ones it fills by copy or set (a plan cannot reproduce those, it hands out unwritten memory)."""

    def __init__(self):
        self.allocated = {}       # ptr -> nbytes, in order
        self.freed = set()
        self.written = set()

    def malloc(self, direct, nbytes, dev_idx, pooled):
        ptr = direct(nbytes, dev_idx, pooled)
        self.allocated[int(ptr)] = int(nbytes)
        return ptr

    def free(self, direct, ptr):
        self.freed.add(int(ptr))
        return direct(ptr)

    def memcpy(self, direct, dst, src, nbytes, kind):
        self.written.add(int(dst))
        return direct(dst, src, nbytes, kind)

    def memset(self, direct, ptr, value, nbytes):
        self.written.add(int(ptr))
        return direct(ptr, value, nbytes)

    def sync(self, direct):
        return direct()


def _input_alias_mask(ptrs) -> int:
    """Bit k set when the k-th pair (i, j), i < j in row-major order, of `ptrs` is one address (the buffers the inputs
    share); the native fast ops compute the same value (`compute_alias_mask`, native/src/op_cache.rs)."""
    mask = 0
    k = 0
    n = len(ptrs)
    for i in range(n):
        for j in range(i + 1, n):
            if ptrs[i] == ptrs[j]:
                mask |= 1 << k
            k += 1
    return mask


def record_op_plan(op_id: int, dev_idx: int, dt_id: int, shape_extra: tuple, in_tensors: list, fn):
    """Run `fn()` once; if it issues a single native-capable kernel launch, register it in _NATIVE OP_CACHE."""
    global _OP_PLAN_RECORDER
    if _OP_PLAN_RECORDER is not None:
        return fn()
    if len(in_tensors) >= 2:
        # The plan is keyed on which inputs share a buffer, so a call on shared buffers and one on distinct buffers each
        # bind their own inputs on replay (the native fast ops key the same way).
        shape_extra = (*shape_extra, _input_alias_mask(
            [int(t._data_ptr) + int(t._offset) * int(t._elem_size) for t in in_tensors]))
    no_plan_key = (op_id, dev_idx, dt_id, shape_extra)
    if no_plan_key in _OP_NO_PLAN:
        return fn()
    from nbxtensor.memory.allocator import DeviceAllocator as _DA
    watch = _ScratchRecorder() if _DA._interceptor is None else None
    if watch is not None:
        _DA.install_interceptor(watch)
    captured = []
    sweep_before = _AUTOTUNE_SWEEP_EPOCH
    _OP_PLAN_RECORDER = captured
    try:
        out = fn()
        _OP_PLAN_RECORDER = None
        if _AUTOTUNE_SWEEP_EPOCH != sweep_before:
            return out
        return _register_recorded_plan(op_id, dev_idx, dt_id, shape_extra, in_tensors, no_plan_key, captured, out, watch)
    finally:
        _OP_PLAN_RECORDER = None
        if watch is not None:
            _DA.remove_interceptor(watch)


def _classify_extra_pointer(pi, slot_i, watch, persistent, taken, scratch_slots, scratch_bytes, keep) -> bool:
    """One kernel pointer that is neither an input nor the output: a cached bias (kept alive, same pointer every replay),
    a scratch buffer (allocated and freed inside the call, never filled there, one slot per buffer), or neither, in
    which case no plan can reproduce the call. True when the pointer is accounted for."""
    if pi in persistent:
        keep.append(persistent[pi])
        return True
    if watch is not None and pi in watch.allocated and pi in watch.freed and pi not in watch.written and pi not in taken:
        taken.add(pi)
        scratch_slots.append(slot_i)
        scratch_bytes.append(watch.allocated[pi])
        return True
    return False


def _register_recorded_plan(op_id, dev_idx, dt_id, shape_extra, in_tensors, no_plan_key, captured, out, watch):
    """Turn the one launch `record_op_plan` captured into a native plan, or remember the call as planless."""
    if len(captured) != 1:
        _note_no_plan(no_plan_key)
        return out
    if (
        isinstance(out, _NATIVE.NativeTensorBase)
        and out._data_ptr != 0
        and (
            out._owns_data
            or (
                out._base is not None
                and isinstance(out._base, _NATIVE.NativeTensorBase)
                and out._base._owns_data
                and out._base._data_ptr == out._data_ptr
                and out._base._nbytes == out._nbytes
            )
        )
    ):
        if captured[0][0] == "metal":
            _, pso_obj, pso_ptr, sh, ptrs, sc_bytes, grid, block = captured[0]
            in_ptrs = [int(t._data_ptr) + int(t._offset) * int(t._elem_size) for t in in_tensors]
            align_mask = sum((1 << k) for k, p in enumerate(in_ptrs[:8]) if (p & 15) == 0)
            in_ptr_slots = [-1] * len(in_tensors)
            out_ptr_slot = -1
            out_p = int(out._data_ptr) + int(out._offset) * int(out._elem_size)
            has_extra_ptr = False
            scratch_slots, scratch_bytes, keep = [], [], []
            persistent = _persistent_aux_tensors() if watch is not None else {}
            taken = set()
            if out_p not in in_ptrs:
                for slot_i, p in enumerate(ptrs):
                    pi = int(p)
                    if pi == out_p and out_ptr_slot < 0:
                        out_ptr_slot = slot_i
                    else:
                        matched = False
                        for k, ip in enumerate(in_ptrs):
                            if in_ptr_slots[k] < 0 and pi == ip:
                                in_ptr_slots[k] = slot_i
                                matched = True
                                break
                        if matched or pi == 0:
                            continue
                        if not _classify_extra_pointer(pi, slot_i, watch, persistent, taken, scratch_slots,
                                                       scratch_bytes, keep):
                            has_extra_ptr = True
                if not has_extra_ptr and out_ptr_slot >= 0 and all(s >= 0 for s in in_ptr_slots):
                    _OP_PLAN_KEEPALIVE.extend(keep)
                    _NATIVE.register_metal_op_plan(
                        op_id, dev_idx, dt_id, align_mask, list(shape_extra),
                        list(out._shape), list(out._strides), int(out._numel), int(out._elem_size),
                        int(out._nbytes), out._dtype, str(out._device),
                        pso_obj, int(pso_ptr),
                        int(grid[0]), int(grid[1]), int(grid[2]),
                        int(block[0]), int(block[1]), int(block[2]), int(sh),
                        [int(p) for p in ptrs], sc_bytes, in_ptr_slots, out_ptr_slot,
                        scratch_slots, scratch_bytes,
                    )
                else:
                    _note_no_plan(no_plan_key)
            return out
        prep, grid, args, packed_sources, native_spec = captured[0]
        if native_spec is not None:
            backend_code, fn_h, bx, by, bz, sh, tags, srcs, cvals = native_spec
            in_eff_ptrs = [int(t._data_ptr) + int(t._offset) * int(t._elem_size) for t in in_tensors]
            align_mask = sum((1 << k) for k, p in enumerate(in_eff_ptrs[:8]) if (p & 15) == 0)
            in_ptr_slots = [-1] * len(in_tensors)
            out_ptr_slot = -1
            out_p = int(out._data_ptr) + int(out._offset) * int(out._elem_size)
            has_extra_ptr = False
            storage = []
            extras = []                      # (slot, pointer) of the pointer arguments that are no input and not the output
            for slot_i, (tag, src_idx, cval) in enumerate(zip(tags, srcs, cvals)):
                val = args[src_idx] if src_idx >= 0 else cval
                if tag == 0:
                    vp = int(val._data_ptr) + int(getattr(val, "_offset", 0)) * int(getattr(val, "_elem_size", 0))
                    if (val is out or vp == out_p) and out_ptr_slot < 0:
                        out_ptr_slot = slot_i
                    else:
                        matched = False
                        for k, t in enumerate(in_tensors):
                            if in_ptr_slots[k] < 0 and (val is t or vp == in_eff_ptrs[k]):
                                in_ptr_slots[k] = slot_i
                                matched = True
                                break
                        if not matched and vp != 0:
                            extras.append((slot_i, vp))
                    storage.append(vp)
                elif tag in (1, 6):
                    storage.append(int(val))
                elif tag == 2:
                    storage.append(int(val) & 0xffffffff)
                elif tag == 3:
                    storage.append(int(val) & 0xffffffffffffffff)
                elif tag == 4:
                    import struct
                    storage.append(struct.unpack("<I", struct.pack("<f", float(val)))[0])
                elif tag == 5:
                    storage.append(1 if val else 0)
            # The launch holds the scratch tensors until it is let go; a scratch buffer is known by being freed once
            # nothing but the launch refers to it, so the launch is let go before the extra pointers are classed.
            val = args = prep = packed_sources = native_spec = None
            captured.clear()
            scratch_slots, scratch_bytes, keep, taken = [], [], [], set()
            persistent = _persistent_aux_tensors() if watch is not None else {}
            for slot_i, vp in extras:
                if not _classify_extra_pointer(vp, slot_i, watch, persistent, taken, scratch_slots, scratch_bytes, keep):
                    has_extra_ptr = True
            if not has_extra_ptr and out_ptr_slot >= 0 and all(s >= 0 for s in in_ptr_slots):
                _OP_PLAN_KEEPALIVE.extend(keep)
                _NATIVE.register_op_plan(
                    op_id, dev_idx, dt_id, align_mask, list(shape_extra),
                    list(out._shape), list(out._strides), int(out._numel), int(out._elem_size),
                    int(out._nbytes), out._dtype, str(out._device),
                    backend_code, fn_h,
                    int(grid[0]), int(grid[1]), int(grid[2]),
                    int(bx), int(by), int(bz), int(sh),
                    storage, list(tags), in_ptr_slots, out_ptr_slot,
                    scratch_slots, scratch_bytes,
                )
            else:
                _note_no_plan(no_plan_key)
    return out


def set_launch_recorder(fn) -> None:
    """Record every launch this launcher issues: `fn(prepared, grid, params, extents)`, with the
    launch as the DRIVER will take it - the resolved kernel, three grid extents, the
    parameters already packed, and the byte extent of each pointer's tensor when the driver
    binds by extent (`wants_extents`, else None): a replay that drops them makes the Metal
    driver wrap every interior pointer to the end of its allocation (the reference Apple Silicon host's RUN 40). `None`
    stops recording."""
    global _RECORDER
    _RECORDER = fn


def launch(kernel, grid, *args, **kwargs):
    """The one entry point: `launch(kernel, grid, *args, **constexprs_and_options)`.

    A grid with no program launches nothing, as Triton's own launchers do (`gridX * gridY * gridZ > 0`): an
    element-wise op on an empty tensor (numel 0 -> cdiv(0, BLOCK) = 0 programs) computes nothing, and its tensors may
    hold no buffer at all - a backend whose driver refuses a null pointer (triton-ext on Metal) refused the whole run
    for it (Qwen3-VL-30B-A3B-Thinking triton, an add over a (0, 2048) tensor, Mac 2026-10-23)."""
    grid_callable = callable(grid)
    if not grid_callable:
        grid = tuple(int(g) for g in grid)
        if 0 in grid:
            return None
        if len(grid) < 3:
            grid = grid + (1,) * (3 - len(grid))

    fast_cache = None
    fast_key = None
    if _BUILD is None and _RECORDER is None:
        global _DEVICE_ALLOCATOR
        dev = _rt._cached_device_idx()
        if dev is None:
            if _DEVICE_ALLOCATOR is None:
                from nbxtensor.memory.allocator import DeviceAllocator as _DA
                _DEVICE_ALLOCATOR = _DA
            dev = int(_DEVICE_ALLOCATOR.get_device())
        try:
            if not kwargs:
                kw_key = ()
            elif any(hasattr(v, "_data_ptr") for v in kwargs.values()):
                kw_key = None                # an entry would keep the tensor: this launch is prepared at every call
            elif len(kwargs) == 1:
                kw_key = (next(iter(kwargs.items())),)
            else:
                kw_key = tuple(sorted(kwargs.items()))
            ptable = _param_table(kernel)
            sig = _NATIVE.fast_arg_sig_u128(args, kernel.__dict__["_nbx_param_modes"])
            if sig is None:
                sig = _fast_arg_sig(args, ptable)
        except TypeError:
            sig = None
            kw_key = None
        if sig is not None and kw_key is not None:
            fast_cache = _fast_cache(kernel)
            fast_key = (dev, len(args), kw_key, sig)
            if fast_cache is not None:
                hit = fast_cache.get(fast_key)
                if hit is not None:
                    prep, packed_sources, native_spec, arg_names = hit
                    if grid_callable:
                        g_env = dict(zip(arg_names, args))
                        if kwargs:
                            g_env.update(kwargs)
                        grid = grid(g_env)
                        grid = tuple(int(g) for g in grid)
                        if 0 in grid:
                            return None
                        if len(grid) < 3:
                            grid = grid + (1,) * (3 - len(grid))
                    refuse_a_wide_grid(kernel, grid, prep.block, active_driver())
                    if _OP_PLAN_RECORDER is not None and native_spec is not None:
                        _OP_PLAN_RECORDER.append((prep, grid, args, packed_sources, native_spec))
                    if native_spec is not None and _profile.SESSION is None:
                        backend_code, fn_h, bx, by, bz, sh, tags, srcs, cvals = native_spec
                        try:
                            if backend_code == 0:
                                _NATIVE.cuda_launch(fn_h, grid[0], grid[1], grid[2], bx, by, bz, sh, _stream(), tags, srcs, cvals, args)
                            elif backend_code == 1:
                                _NATIVE.hip_launch(fn_h, grid[0], grid[1], grid[2], bx, by, bz, sh, _stream(), tags, srcs, cvals, args)
                            else:
                                _NATIVE.ze_launch(_ze_cmd_list(_stream()), fn_h, grid[0], grid[1], grid[2], bx, by, bz, sh, tags, srcs, cvals, args)
                        except RuntimeError as failed:
                            raise RuntimeError(f"NeuroBrix launcher: {failed}: "
                                               f"{_CL.described(prep.name, (*grid, *prep.block))}") from failed
                        return None
                    params = [fn(args[idx] if idx >= 0 else val) for fn, idx, val in packed_sources]
                    drv = active_driver()
                    if drv.wants_scratch_params:
                        params.append(("ptr", 0))
                        params.append(("ptr", 0))
                    if getattr(drv, "wants_extents", False):
                        extents = [
                            _addressable_extent(args[idx] if idx >= 0 else val) if is_ptr else None
                            for (_fn, idx, val), is_ptr in zip(packed_sources, prep.is_ptr)
                        ]
                        extents.extend([None] * (len(params) - len(extents)))
                        drv.launch(prep.function, grid, prep.block, prep.shared, _stream(), params,
                                   names=prep.names, types=prep.types,
                                   trailing=prep.trailing, extents=extents)
                    else:
                        drv.launch(prep.function, grid, prep.block, prep.shared, _stream(), params,
                                   names=prep.names, types=prep.types,
                                   trailing=prep.trailing)
                    return None

    prep, bound_args = prepare(kernel, args, kwargs)
    if _EW_PENDING is not None:
        moved = _settle(kernel, grid, bound_args)
        if moved is not None:
            # The kernel's parameters go back positional, in their own order: a tensor given by name would be a
            # constant of the fast entry, kept alive by it and never the next call's.
            options = dict(moved[1])
            moved_args = [options.pop(p[0]) for p in _param_table(kernel)]
            return launch(kernel, moved[0], *moved_args, **options)
    if fast_key is not None:
        fc = fast_cache if fast_cache is not None else _fast_cache(kernel)
        if fc is not None:
            ptable = _param_table(kernel)
            pos_by_name = {ptable[i][0]: i for i in range(len(args))}
            packed_sources = tuple(
                (fn, pos_by_name[name], None) if name in pos_by_name else (fn, -1, bound_args[name])
                for fn, (name, _ty) in zip(prep.packers, prep.runtime)
            )
            native_spec = _build_native_spec(prep, packed_sources, args, active_driver())
            arg_names = tuple(p[0] for p in ptable)
            fc[fast_key] = (prep, packed_sources, native_spec, arg_names)
    if _BUILD:
        with open(_BUILD, "a", encoding="utf-8") as fh:
            fh.write(f"{kernel.__name__}\t{grid if not grid_callable else 'callable'}\n")
    if grid_callable:
        grid = grid(bound_args)
        grid = tuple(int(g) for g in grid) + (1,) * (3 - len(grid))
        if 0 in grid:
            return None
    refuse_a_wide_grid(kernel, grid, prep.block, active_driver())
    if _OP_PLAN_RECORDER is not None and fast_key is not None:
        fc_entry = fc.get(fast_key)
        if fc_entry is not None and fc_entry[2] is not None:
            _OP_PLAN_RECORDER.append((prep, grid, args, fc_entry[1], fc_entry[2]))
    params = [fn(bound_args[name]) for fn, (name, _ty) in zip(prep.packers, prep.runtime)]
    names = prep.names
    drv = active_driver()
    if drv.wants_scratch_params:
        params.append(("ptr", 0))    # global scratch (Triton ≥ 3.6 ABI)
        params.append(("ptr", 0))    # profile scratch
    extra = {}
    if getattr(drv, "wants_extents", False):
        # One extent per runtime parameter (the scratch slots, if any, after them have none).
        extents = [_addressable_extent(bound_args[name]) if is_ptr else None
                   for (name, _ty), is_ptr in zip(prep.runtime, prep.is_ptr)]
        extra["extents"] = extents + [None] * (len(params) - len(extents))
    if _RECORDER is not None:
        _RECORDER(prep, grid, params, extra.get("extents"))
    drv.launch(prep.function, grid, prep.block, prep.shared, _stream(), params,
               names=names, types=prep.types,
               trailing=prep.trailing, **extra)


def _addressable_extent(value) -> Optional[int]:
    """The bytes a kernel can address from a tensor argument's data pointer: the last element its shape and strides
    reach, plus one, times the element size. None for a value that is not a tensor (a raw address, a scalar). A
    negative stride reaches below the pointer and is not described by a forward extent: None, so the driver keeps
    its whole-allocation binding. A zero-element tensor addresses nothing: 0."""
    if not (hasattr(value, "data_ptr") and hasattr(value, "stride") and hasattr(value, "element_size")):
        return None
    shape = tuple(int(d) for d in value.shape)
    if any(d == 0 for d in shape):
        return 0
    strides = tuple(int(s) for s in value.stride())
    if any(s < 0 for s in strides):
        return None
    last = sum((d - 1) * s for d, s in zip(shape, strides))
    return (last + 1) * int(value.element_size())


def _stream() -> int:
    """The legacy default stream (0): every house kernel launches on it today,
    and the allocator's copies order against it."""
    return 0



# ---------------------------------------------------------------------------
# The autotune correctness screen: every candidate is checked before any is timed
# ---------------------------------------------------------------------------
#
# An autotuner ranks configs by speed. That is safe only while every config
# computes the same thing, and on a backend where one does not, speed is
# exactly the wrong tiebreak: a kernel that writes half its output does half
# the stores, so it is genuinely faster, so it wins. Measured 2026-09-07 on
# Apple - fp16 mm [64,32]@[32,64] selected a config that left 32 of 64
# columns zero, deterministically, with no error raised anywhere.
#
# Nothing here names a backend, and the tolerance is read from the hardware
# profile rather than written down: what separates "a different summation
# order" from "a different answer" is a property of the device's arithmetic,
# and the profile is where the engine keeps those.
#
# A config that diverges is excluded from the timing and recorded with its
# shape and its deviation. It is never dropped silently, because a config
# quietly missing from a sweep looks like a config that lost on speed.

class ScreenedOut(NamedTuple):
    """One config the screen refused, and why."""
    kernel: str
    key: tuple
    config: str
    dtype: str
    deviation: float
    tolerance: float


class Unscreened(NamedTuple):
    """One key where a configuration was seated WITHOUT an oracle.

    Not a failure and not a refusal: the engine must run. It is a PROVENANCE.
    "This configuration was validated" and "this configuration was the fastest
    among candidates nobody verified" are different statements, and until this
    record existed they were written the same way and read the same way.
    """
    kernel: str
    key: tuple
    candidates: int
    reason: str


_SCREENED: List[ScreenedOut] = []
_UNSCREENED: List[Unscreened] = []
_SCREEN_ROUND: List[object] = [object()]     # a tuner's `_nbx_screened_keys` count for this round (`clear_screened`)


def screened_out() -> List[ScreenedOut]:
    """Every config the correctness screen excluded, in order."""
    return list(_SCREENED)


#: Keys the screen adjudicated, with what adjudicated them - the converse of
#: `_UNSCREENED`: a record that says only what was NOT verified lets a silent
#: entry read as verified. `capture()` stamps these `screened: True` with the
#: adjudicator's name.
_ADJUDICATED: dict = {}


def adjudicated() -> dict:
    """{(kernel name, key): what judged its seated configuration, "fp64 oracle"} for this process (a copy)."""
    return dict(_ADJUDICATED)


def unscreened() -> List[Unscreened]:
    """Every key whose seated configuration no oracle adjudicated.

    Read this wherever a chosen configuration is RECORDED, so the record
    carries what it is. The certified directory is filled only by
    `neurobrix autotune certify`, which runs its own fp64 oracle over every
    candidate; nothing on this path may ever reach it.
    """
    return list(_UNSCREENED)


def clear_screened() -> None:
    """Forget what was screened: every key is judged again at its next sweep."""
    _SCREENED.clear()
    _UNSCREENED.clear()
    _SCREEN_ROUND[0] = object()


def _screened_keys(tuner) -> set:
    """The keys of `tuner` screened since the last `clear_screened()`. Kept on the tuner, so they die with it: keyed
    by `id(tuner)`, a tuner built at a freed one's address took its keys for screened and skipped the screen."""
    held = getattr(tuner, "_nbx_screened_keys", None)
    if held is None or held[0] is not _SCREEN_ROUND[0]:
        held = tuner._nbx_screened_keys = (_SCREEN_ROUND[0], set())
    return held[1]


def _no_oracle_reason(oracle) -> str:
    """Why no oracle adjudicated this key - the provider, or its answer."""
    if _SCREEN_ORACLE is None:
        return "no oracle provider is installed"
    if oracle is None:
        return ("the oracle provider covers no oracle for this kernel "
                "(the GEMM class and, since 2026-09-13, the convolution family "
                "are covered; anything else is decided by the bare vote)")
    try:
        from nbxtensor._impl.ops.screen_oracle import last_refusal
        why = last_refusal()
    except Exception:                                  # noqa: BLE001
        why = None
    return why or "the oracle produced no reference"



def _needs_windowing(buffers, budget: int) -> Optional[str]:
    """Why the FULL screen must not run on these buffers - None when it may.

    The budget is a rule about COST, and the full screen's cost is not the buffers' device
    bytes: it snapshots every buffer to the host and computes the reference in float64 -
    every element at 8 bytes. A convolution whose OUTPUT is small and whose INPUT is not
    (128 -> 3 channels at 2048x1024: 12 MB out, 537 MB in) passed the device-byte test and
    then held 2.1 GB of float64 input on the host before the first tap; on a 24 GB Apple
    machine that was a 27.5 GB footprint and a kill (the reference Apple Silicon host, 2026-09-25). So the full screen
    is taken only when its float64 footprint fits the budget too; otherwise the windowed
    screen, whose cost is set by the windows and not by the shape. On a 32 MiB budget this
    moves nearly every convolution whose input exceeds 4 MiB to the windowed screen."""
    from nbxtensor._impl.ops import screen_oracle as _so_
    total = sum(nbytes for _a, nbytes, _d in buffers)
    if total > budget:
        return f"the arguments total {total} bytes, over the screening budget {budget}"
    footprint = _so_.fp64_footprint(buffers)
    if footprint > budget:
        return (f"the reference's float64 footprint is {footprint} bytes for {total} bytes of "
                f"arguments, over the screening budget {budget}")
    return None


def _screen_on_windows(tuner, kernel_name, _rk, configs, args, meta, buffers, budget, total):
    """Screen an over-budget shape on bounded row windows of its output. None if impossible.

    The candidates' own bytes are sliced to the same rows as the oracle, so both sides are the
    same rows of the same tensor. Only the OUTPUT is windowed and compared; the inputs are not
    re-read, which is the one thing this screen checks less than the full one - said in the
    seat line rather than left to be discovered."""
    from nbxtensor._impl.ops import screen_oracle as _so
    out_name = None
    entry = _so.ORACLES.get(_name_of(tuner))
    if entry is not None:
        out_name = entry[1]
    named = {**dict(getattr(tuner, "nargs", None) or {}), **dict(meta or {})}
    out_tensor = named.get(out_name) if out_name else None
    if out_tensor is None:
        return None
    try:
        row_cost = _so.oracle_row_bytes(tuner, meta)
    except ValueError as exc:
        return _seat_unscreened(kernel_name, _rk, configs, len(configs),
                                f"over the screening budget ({total} bytes), and {exc}")
    wins = _row_windows_for(out_tensor, budget, row_cost)
    if not wins:
        return None
    flat = _flat_rows(out_tensor)
    if flat is None:
        return None
    try:
        M, N, itemsize = flat
        row_bytes = N * itemsize
        out_addr = int(out_tensor.data_ptr())
    except Exception:                                   # noqa: BLE001
        return None
    ranges = _rows_to_bytes(wins, row_bytes)
    where = _describe_windows(wins, M)

    # A kernel that writes over an input it reads (the tuner's `restore_value`: the chunked delta rule's state kernel
    # writes V' over U) is given that input back before every candidate and before the oracle reads the operands, as
    # Triton's own sweep does: a device copy of those arguments alone, never the whole call (the budget forbids it).
    # Before, every candidate after the first read its predecessor's output as its input, and so did the oracle.
    inputs_written = {n: named[n].clone() for n in (getattr(tuner, "restore_value", None) or [])
                      if named.get(n) is not None}

    def _given_back():
        for n, copy in inputs_written.items():
            named[n].copy_(copy)

    shots = []
    for config in configs:
        try:
            _given_back()
            tuner.fn.run(*args, **{**dict(meta or {}), **config.all_kwargs()})
            shots.append((config, _snapshot_ranges(out_addr, ranges)))
        except Exception:                               # noqa: BLE001
            pass
    _given_back()
    if len(shots) < 2:
        return _seat_unscreened(kernel_name, _rk, configs, len(shots),
                                f"over the screening budget ({total} bytes) and fewer than "
                                f"two candidates ran on the windows {where}")

    dtype_name = None
    for _a, _n, dt in buffers:
        if _a == out_addr:
            dtype_name = dt
            break

    # ONE ORACLE PER WINDOW, never over their span. Passing (first_start, last_end) asks for
    # every row between the first and last window - the whole product, which is the 18 GB
    # computation the windowing exists to avoid, and it fails silently into the consensus
    # path. Measured 2026-09-23: matmul_kernel fell through to consensus for exactly this
    # reason while sitting in ROW_WINDOWABLE.
    kept = None
    _so.set_last_refusal(None)
    try:
        import numpy as _np
        parts, held = [], {}                            # held: what the windows of this key all read whole
        for r0, r1 in wins:
            piece = _so.windowed_reference(tuner, meta, (r0, r1), held)
            if piece is None:
                parts = None
                break
            # CAST TO THE OUTPUT'S DTYPE before comparing, exactly as the full-screen
            # provider does. The reference is computed in float64; a candidate's bytes are
            # fp16. Comparing them raw fails with a 4x shape mismatch - which is what the
            # swallowed exception was hiding until it was made to speak.
            if dtype_name in ("bf16", "bfloat16"):
                from nbxtensor.dtype.convert import f32_to_bf16_bits
                want = _np.ascontiguousarray(
                    f32_to_bf16_bits(_np.ascontiguousarray(piece, dtype=_np.float32)))
            else:
                want = _np.ascontiguousarray(piece.astype(_so._NP.get(dtype_name, _np.float32)))
            parts.append(want.tobytes())
        if parts is not None:
            ref_bytes = b"".join(parts)
            kept = [(c, blob) for c, blob in shots
                    if configs_agreeing_with_oracle([(c, blob)], ref_bytes, dtype_name)]
        else:
            _log.warning("%s", f"[AUTOTUNE_SCREEN_WINDOWED] {kernel_name}: the windowed oracle returned "
                               f"nothing for a window of this key"
                               + (f" ({_so.last_refusal()})" if _so.last_refusal() else "")
                               + "; falling back to consensus on the same windows.")
    except Exception as exc:                            # noqa: BLE001
        # SAY why. An `except: pass` here is the exact shape this session spent a day
        # removing elsewhere: it turns "the oracle could not be computed" into "no oracle
        # covers this kernel", which is a different and false statement.
        _log.warning(f"[AUTOTUNE_SCREEN_WINDOWED] {kernel_name}: the windowed oracle raised "
                     f"({type(exc).__name__}: {str(exc)[:160]}); falling back to consensus on the "
                     f"same windows.")
        kept = None
    if kept is not None:
        if not kept:
            raise RuntimeError(
                f"NeuroBrix autotune screen: {kernel_name} at key {_rk} - the fp64 oracle "
                f"contradicts EVERY candidate on {where}. Screened on windows because the "
                f"arguments ({total} bytes) exceed the screening budget; a window that "
                f"disagrees is a disagreement. Refusing to seat any of them.")
        _log.debug(f"[AUTOTUNE_SCREEN_WINDOWED] {kernel_name} at key {_rk}: arguments total "
                   f"{total} bytes, over the screening budget {budget}. Screened against the fp64 "
                   f"oracle on {where} - {len(kept)} of {len(shots)} candidates kept. VERIFIED ON "
                   f"THOSE WINDOWS ONLY; the rest of the output and the input buffers were not "
                   f"compared.")
        _record_screen_windows(_rk, where, "fp64 oracle", len(kept), len(shots))
        return [c for c, _ in kept]

    # No windowed oracle for this kernel: cluster the candidates by agreement on the windows.
    # Strictly less than an oracle and strictly more than nothing, and it says which it is.
    groups = {}
    for c, blob in shots:
        groups.setdefault(blob, []).append(c)
    best = max(groups.values(), key=len)
    refused = _so.last_refusal()
    why = (f"the row-windowed oracle REFUSED this key ({refused})" if refused
           else "no row-windowed oracle covers this kernel")
    _log.debug(f"[AUTOTUNE_SCREEN_WINDOWED] {kernel_name} at key {_rk}: arguments total {total} "
               f"bytes, over the screening budget {budget}, and {why}. Screened by CONSENSUS on "
               f"{where} - {len(best)} of {len(shots)} agree. No oracle adjudicated this key.")
    _record_screen_windows(_rk, where,
                           f"consensus (windowed oracle refused: {refused})" if refused
                           else "consensus (no windowed oracle)", len(best), len(shots))
    return best


#: What each windowed screen verified, so a proof can name it.
SCREEN_WINDOWS: dict = {}


def _record_screen_windows(key, where: str, by: str, kept: int, candidates: int) -> None:
    SCREEN_WINDOWS[str(key)] = {"windows": where, "adjudicated_by": by,
                                "kept": kept, "candidates": candidates}


def screen_windows_of(key):
    """The windows a key was screened on, for the proof. None when it was screened whole."""
    return SCREEN_WINDOWS.get(str(key))


def _seat_unscreened(kernel: str, key, configs, candidates: int, reason: str):
    """Return the configs, having said plainly that nothing verified them.

    The bare screen may still rank by speed - the engine never refuses to run.
    What it may no longer do is produce a line that reads as a validation.
    """
    _UNSCREENED.append(Unscreened(kernel, key, candidates, reason))
    _log.debug(f"[AUTOTUNE_UNSCREENED] {kernel} at key {key}: {reason}. The "
               f"configuration seated here is the FASTEST AMONG {candidates} "
               f"CANDIDATES THAT NOTHING VERIFIED - it is not a validated setting "
               f"and it is never written to the certified directory.")
    return configs


def _screen_rtol(dtype_name: str):
    """The tolerance for one dtype, from the hardware profile. None = exact."""
    from nbxtensor._impl.ops._configs import active_vendor_profile

    table = active_vendor_profile().get("autotune_screen_rtol")
    if table is None:
        raise RuntimeError(
            "the hardware profile declares no `autotune_screen_rtol`: the "
            "autotune correctness screen will not invent a tolerance, and "
            "without one it cannot tell a reordered sum from a wrong answer")
    return table.get(dtype_name)


def _writable_buffers(values):
    """Every device buffer among these arguments, with its byte length.

    Returns None when any of them is a view WITH GAPS, and the caller
    then skips screening rather than guessing. A permutation of a dense
    buffer (a KRSC conv weight read as K, C, R, S since 9c2ab78e) has none:
    its span from `data_ptr()` is exactly its bytes, so it is kept.

    The snapshot and restore below copy a CONTIGUOUS span from `data_ptr()`.
    For a strided view that span is not the tensor: it covers the gaps
    between the view's elements, which belong to other tensors in the same
    allocation. Restoring it writes stale bytes over live data somewhere
    else entirely - which is exactly what happened, and it showed up as eight
    unrelated tests failing in the full suite while passing alone.
    """
    out = []
    for value in values:
        if not (hasattr(value, "data_ptr") and hasattr(value, "_nbytes")):
            continue
        contiguous = getattr(value, "is_contiguous", None)
        nbytes = int(value._nbytes)
        if callable(contiguous) and not contiguous() and not _dense(value):
            if not _dense_broadcast(value):
                return None
            # a BROADCAST of a dense buffer (stride 0 on the repeated axes: the attention wrapper's zero / causal bias
            # read as [B, H, Sq, Sk]) is the bytes it reaches, not its element count's - the span snapshotted and
            # restored is exactly its buffer (the matrix-unit flash's certification refused it, 2026-10-21)
            nbytes = (sum((int(n) - 1) * int(st) for n, st in zip(value.shape, value.stride())) + 1) * \
                int(value.element_size())
        out.append((int(value.data_ptr()), nbytes, getattr(getattr(value, "dtype", None), "name", "?")))
    return out


def _dense_broadcast(value):
    """A view that repeats a dense buffer along stride-0 axes: its other axes form a gap-free layout (`_dense`)."""
    kept = [(sh, st) for sh, st in zip(value.shape, value.stride()) if st != 0 and sh != 1]
    expected = 1
    for st, sh in sorted((st, sh) for sh, st in kept):
        if st != expected:
            return False
        expected *= sh
    return any(st == 0 and sh != 1 for sh, st in zip(value.shape, value.stride()))


def _dense(value):
    """Whether a view's elements fill a span with no gap and no overlap: its
    strides, smallest first (size-1 axes aside), are 1 then the running
    product of the sizes - a permutation of a contiguous layout."""
    expected = 1
    for st, sh in sorted((st, sh) for sh, st in zip(value.shape, value.stride()) if sh != 1):
        if st != expected:
            return False
        expected *= sh
    return True



#: How many row windows an over-budget screen takes, and where. The LAST window is anchored
#: at the final row deliberately: the failure class that motivates screening a large shape is
#: index overflow, and it shows at the largest linear index or nowhere (the rack, 2026-09-23).
_SCREEN_WINDOWS = 3


def _screen_windows() -> int:
    """How many row windows an over-budget screen takes. `NBX_SCREEN_WINDOWS` is the door.

    A tunable with no door cannot be tuned, and the instruction was to set this FROM a
    measurement. Read WHEN USED, never frozen at import - a value frozen from the environment
    at import is the same defect as a literal standing in for a runtime value, and this package
    has been bitten by exactly that (`autotune_cache._dir` says so in its own docstring).

    WHAT THE COUNT DOES, AND DOES NOT, measured 2026-09-23. `per` is
    `budget // (n_win * oracle_row_bytes)`, so more windows means proportionally smaller ones
    and the oracle's TOTAL work does not move (M=100 000, N=64, 4 MiB budget):

        windows   rows each   total rows   places
              1        8192         8192        1
              3        2730         8190        3
              8        1024         8192        8

    **So this is not a cost knob.** It changes WHERE the screen looks, not what it costs; the
    cost is set by the screening budget. A cell asserting the opposite went red on its first
    run, which is how the property was found.

    WHAT THE ORACLE COSTS, chatterbox on a 16 GB V100 where its 32g-certified keys do not serve
    so all 65 keys sweep:

        oracle OFF   379.9, 378.9 s    spread   1.0 s
        oracle ON    500.3, 395.5 s    spread 104.8 s

    Every ON run is slower than every OFF run - 1.04x at the closest bound, 1.32x at the widest,
    1.18x on the means - but the ON arm's own spread is 105 s against the OFF arm's 1 s, so the
    variance lives in the oracle path and a point factor from two reps is not a number. The
    Apple side measured 31.4x for ONE selection on a 4.6 GB shape, so the factor scales with
    what is windowed and there is no constant to adopt.
    """
    import os as _os
    raw = _os.environ.get("NBX_SCREEN_WINDOWS")
    if raw is None:
        return _SCREEN_WINDOWS
    try:
        n = int(raw)
    except ValueError:
        raise ValueError(f"NBX_SCREEN_WINDOWS={raw!r} is not an integer") from None
    if n < 1:
        raise ValueError(f"NBX_SCREEN_WINDOWS={n} would screen nothing; 1 is the minimum")
    return n


def _flat_rows(out_tensor):
    """A contiguous output read as `[M, N]` rows: `(M, N, itemsize)`, or None. A 2-D output is
    the matrix; an N-D one (the convolution family's `[N, Cout, Ho, Wo]`) is
    `[prod(leading), last]` - rows of the same contiguous memory, so the candidates' bytes and
    the reference slice identically. Until 2026-09-26 only 2-D outputs qualified and every conv
    key over the budget was seated without a screen."""
    try:
        shape = tuple(int(x) for x in out_tensor.shape)
        itemsize = int(out_tensor._nbytes) // max(1, int(np.prod(shape)))
    except Exception:                                   # noqa: BLE001
        return None
    if len(shape) < 2 or itemsize <= 0:
        return None
    M, N = int(np.prod(shape[:-1])), shape[-1]
    if M <= 0 or N <= 0:
        return None
    return M, N, itemsize


def _row_windows_for(out_tensor, budget_bytes: int, oracle_row_cost: Optional[int] = None):
    """Row ranges of an output whose total bytes fit the budget, or None.

    None means the shape cannot be windowed by rows - the caller then says so rather than
    pretending it screened something. `oracle_row_cost` is what ONE row costs the reference on
    the host when the kernel knows better than "the row in float64" (the convolution family:
    its receptive field, not its output row)."""
    flat = _flat_rows(out_tensor)
    if flat is None:
        return None
    M, N, itemsize = flat
    row_bytes = N * itemsize
    if row_bytes <= 0 or M <= 0:
        return None
    # Size the window by what the ORACLE costs, not by what the output costs. The reference
    # is computed in float64 - 8 bytes a element against 2 for an fp16 output - so a window
    # sized to the budget in output bytes needs four times the budget to adjudicate, and the
    # oracle then raises and the screen silently degrades to consensus (measured 2026-09-23,
    # matmul_kernel falling through while sitting in ROW_WINDOWABLE). The reference row is
    # what it will actually occupy.
    oracle_row_bytes = max(N * 8, int(oracle_row_cost or 0))
    n_win = _screen_windows()
    per = max(1, int(budget_bytes) // (n_win * max(oracle_row_bytes, 1)))
    if per >= M:
        return [(0, M)]
    # `n_win` windows spread across the rows, the LAST always anchored at the final row:
    # the failure class that motivates screening a large shape is index overflow, and it shows
    # at the largest linear index or nowhere.
    if n_win == 1:
        wins = [(M - per, M)]
    else:
        step = (M - per) / (n_win - 1)
        wins = [(int(round(i * step)), int(round(i * step)) + per) for i in range(n_win - 1)]
        wins.append((M - per, M))
    # de-duplicate and order; overlapping windows on a short M collapse to fewer
    out, seen = [], set()
    for r0, r1 in wins:
        r0, r1 = max(0, r0), min(M, r1)
        if r1 > r0 and (r0, r1) not in seen:
            seen.add((r0, r1)); out.append((r0, r1))
    return out or None


def _describe_windows(wins, M):
    return "rows " + "; ".join(f"{r0}-{r1}" for r0, r1 in wins) + f" of {M}"


def _rows_to_bytes(wins, row_bytes):
    return [(r0 * row_bytes, (r1 - r0) * row_bytes) for r0, r1 in wins]


def _snapshot_ranges(address, ranges):
    """Copy only the given byte ranges of one device buffer to the host."""
    import ctypes

    from nbxtensor.memory.allocator import DeviceAllocator
    blobs = []
    for off, length in ranges:
        host = (ctypes.c_char * length)()
        DeviceAllocator.memcpy(ctypes.addressof(host), address + off, length, kind=2)
        blobs.append(bytes(host))
    return b"".join(blobs)


def _snapshot(buffers):
    import ctypes

    from nbxtensor.memory.allocator import DeviceAllocator

    shots = []
    for address, nbytes, _name in buffers:
        host = (ctypes.c_char * nbytes)()
        DeviceAllocator.memcpy(ctypes.addressof(host), address, nbytes, kind=2)
        shots.append(bytes(host))
    return shots


def _restore(buffers, shots):
    import ctypes

    from nbxtensor.memory.allocator import DeviceAllocator

    for (address, nbytes, _name), blob in zip(buffers, shots):
        host = (ctypes.c_char * nbytes).from_buffer_copy(blob)
        DeviceAllocator.memcpy(address, ctypes.addressof(host), nbytes, kind=1)


#: The engine spells a dtype "fp16"; the hardware profiles and numpy spell it
#: "float16". One table, so the screen cannot silently fail to find a
#: tolerance and fall back to comparing floats bit-for-bit - which it did on
#: first run, excluding seven correct configs.
_DTYPE_CANON = {
    "fp16": "float16", "float16": "float16", "half": "float16",
    "bf16": "bfloat16", "bfloat16": "bfloat16",
    "fp32": "float32", "float32": "float32", "f32": "float32",
    "fp64": "float64", "float64": "float64", "f64": "float64",
    "i8": "int8", "int8": "int8", "i16": "int16", "int16": "int16",
    "i32": "int32", "int32": "int32", "i64": "int64", "int64": "int64",
    "u8": "uint8", "uint8": "uint8", "i1": "bool_", "bool": "bool_",
    "bool_": "bool_",
}


def _as_float64(blob: bytes, canon: str):
    """One buffer's contents as float64, whatever the engine calls its type.

    bfloat16 is not a numpy dtype: it is read as its 16 bits and widened by
    placing them in the high half of a float32, which is exactly what the
    format is.
    """
    import numpy as np

    if canon == "bfloat16":
        from nbxtensor.dtype.convert import bf16_bits_to_f32
        return bf16_bits_to_f32(np.frombuffer(blob, dtype=np.uint16)).astype(np.float64)
    return np.frombuffer(blob, dtype=np.dtype(canon)).astype(np.float64)


def _deviation(a: bytes, b: bytes, dtype_name: str):
    """(deviation, tolerance) between two results of the same buffer.

    Integers and booleans are compared bit-identically: no valid reordering
    changes an integer. Floats are compared relative to the reference's own
    magnitude, against the profile's tolerance.
    """
    import numpy as np

    canon = _DTYPE_CANON.get(str(dtype_name).lower())
    if canon is None:
        # An unknown spelling is not licence to guess a tolerance.
        return (0.0 if a == b else float("inf")), 0.0
    rtol = _screen_rtol(canon)
    if rtol is None:
        return (0.0 if a == b else float("inf")), 0.0
    x = _as_float64(a, canon)
    y = _as_float64(b, canon)
    finite = np.isfinite(x) & np.isfinite(y)
    if not np.array_equal(np.isfinite(x), np.isfinite(y)):
        return float("inf"), float(rtol)      # one produced NaN/Inf, one did not
    scale = float(np.abs(y[finite]).max()) if finite.any() else 0.0
    if scale == 0.0:
        return (0.0 if np.array_equal(x, y) else float("inf")), float(rtol)
    return float(np.abs(x[finite] - y[finite]).max() / scale), float(rtol)


def configs_agreeing_with_oracle(results, oracle, dtype_name):
    """The configurations an oracle does not contradict, or None if there is none.

    `screen_configs` decides by CONSENSUS among the candidates, which was the
    right answer to the 2026-09-07 incident: anchoring on a nominated reference
    inverts the moment that reference is the broken one. But consensus is a
    VOTE, and a vote has two failure modes it cannot see -

      * the majority cluster is wrong in the same way, so the minority that is
        right gets excluded;
      * every candidate agrees and all are wrong, in which case the screen
        returns the whole space and says nothing.

    Neither is hypothetical on hardware nobody has looked at. The certified
    directory covers `nvidia/volta` and nothing else, so on any other card the
    runtime sweeps and this screen is the only thing between the user and a
    wrong kernel - over a space that DIFFERS by target: the same flash tile
    needs 98 304 bytes on sm_70 and 164 352 on sm_86.

    So when an oracle exists, it overrules the vote. When it does not, this
    returns None rather than pretending: the caller keeps the consensus it had
    and knows that is what it has. Refusing on an oracle nobody computed would
    be the same silence in the other direction.

    `results` are `(config, output_bytes)` pairs; the comparison and its
    tolerance are the profile's own, the very ones the screen already applies
    between candidates.
    """
    if oracle is None:
        return None
    kept = []
    for entry in results:
        produced = entry[1]
        if produced == oracle:
            kept.append(entry)
            continue
        deviation, tolerance = _deviation(produced, oracle, dtype_name)
        if deviation <= tolerance:
            kept.append(entry)
    return kept


#: A callable `(tuner, key, buffers) -> list[bytes] | None` returning the
#: CORRECT contents of the screened buffers, or None where none can be had.
#: Default None: the screen keeps the consensus it has always kept, and this
#: whole path costs one `is None`.
#:
#: `configs_agreeing_with_oracle` is the primitive and it takes ONE buffer; a
#: screened result is a SNAPSHOT, a list of buffers with a dtype each. The
#: primitive was correct and tested from the day it was written and still could
#: not be called from here, because nothing carried a snapshot to it. That
#: adapter is `_oracle_keeps` below, and its absence is why the overrule sat
#: unwired: a helper whose every test passes can still have no seam.
_SCREEN_ORACLE = None


def set_screen_oracle(provider) -> None:
    """Install (or clear, with None) the oracle provider for the screen."""
    global _SCREEN_ORACLE
    _SCREEN_ORACLE = provider


def _oracle_keeps(results, oracle, buffers):
    """The candidates that agree with the oracle on EVERY screened buffer."""
    kept = []
    for entry in results:
        agrees = True
        for (_a, _n, dtype_name), produced, reference in zip(buffers, entry[1], oracle):
            if not configs_agreeing_with_oracle([(entry[0], produced)],
                                                reference, dtype_name):
                agrees = False
                break
        if agrees:
            kept.append(entry)
    return kept


def _make_agree(buffers):
    """The screen's agreement predicate for one set of screened buffers."""
    def agree(one, other):
        worst, tol, name = 0.0, 0.0, "?"
        for (_a, _n, dtype_name), x, y in zip(buffers, one, other):
            if x == y:
                continue
            deviation, tolerance = _deviation(x, y, dtype_name)
            if deviation > worst:
                worst, tol, name = deviation, tolerance, dtype_name
        return worst <= tol, worst, tol, name
    return agree


def _cluster(results, agree):
    """Candidates grouped by mutual agreement, first-fit against each group."""
    clusters: List[list] = []
    for entry in results:
        for cluster in clusters:
            ok, _w, _t, _d = agree(entry[1], cluster[0][1])
            if ok:
                cluster.append(entry)
                break
        else:
            clusters.append([entry])
    return clusters


def _largest_agreement(results, buffers):
    """What the VOTE would have seated - asked only to say whether it was
    about to be wrong. Never used to decide anything once an oracle exists."""
    clusters = _cluster(results, _make_agree(buffers))
    if not clusters:
        return []
    return max(clusters, key=len)


#: The bench flush is this many times the device's last-level cache (`memory.last_level_cache_bytes`, a fact of the
#: device file). One cache-sized write evicts every line only under a true LRU over a linear index; the caches timed
#: here hash their set index and replace by an adaptive or pseudo-random policy, so a single pass can leave lines of
#: the candidate's operands resident. Writing twice the capacity is the common practice that makes the eviction hold
#: whatever the policy, at a cost still far below upstream Triton's fixed 256 MiB on every card but the largest.
BENCH_FLUSH_CACHE_MULTIPLE = 2

#: device ordinal -> the one flush scratch `do_bench` fills there, allocated at the device's first bench and reused
#: by every one after it (it was allocated and zero-filled anew on every call): from key to key in a certification, which
#: benches one key after another; to the end of the sweep in a run that tunes a key it meets (`_configs._sweep`), where
#: it is not the caller's memory. A pointer of the context that allocated it: `drop_device_buffers` (a device retired)
#: drops its entry, `reset_caches` (a runtime replaced) every one.
_BENCH_FLUSH: dict = {}
#: held while a device's scratch is created, so two threads at its first bench allocate it once
_BENCH_FLUSH_LOCK = threading.Lock()


class BenchFlushUndeclared(RuntimeError):
    """The bench flush cannot be sized: the device file in force states no `memory.last_level_cache_bytes`, or the
    device's driver reports a cache larger than the file states. Corrected at its source, the device file."""


def bench_flush_bytes() -> int:
    """The bench flush's size in bytes: `BENCH_FLUSH_CACHE_MULTIPLE` times the last-level cache the device file in
    force states (with no device file in force, the library's generic entry `device_files.unbound`). A file that
    states none is refused by name, never given a size in code."""
    from nbxtensor._impl.ops._configs import active_vendor_profile
    from nbxtensor.backend import device_files
    profile = active_vendor_profile() or {}
    where = (f"the device file {profile.get('_vendor')}/{profile.get('_profile')}" if profile
             else f"the library's generic device entry {device_files.UNBOUND}")
    llc = ((profile or device_files.unbound()).get("memory") or {}).get("last_level_cache_bytes")
    if isinstance(llc, bool) or not isinstance(llc, int) or llc <= 0:
        raise BenchFlushUndeclared(
            f"ZERO FALLBACK: {where} states no memory.last_level_cache_bytes (a positive byte count; read {llc!r}): "
            f"the bench flush is sized from it, added at its source (backend/devices/<vendor>/<class>.yml)")
    return BENCH_FLUSH_CACHE_MULTIPLE * llc


def bench_flush_to_allocate() -> int:
    """What the next `do_bench` on the current device allocates for its flush: 0 once the device holds its scratch
    at the size in force, else `bench_flush_bytes()`. The memory gates count THIS, so they cannot drift from it.
    Before any device holds a scratch the answer is the file's size whichever device runs next, so the device is asked
    only once one is held: a host without a device (the card-free suites) decides from the file alone."""
    from nbxtensor.memory.allocator import DeviceAllocator
    nbytes = bench_flush_bytes()
    if not _BENCH_FLUSH:
        return nbytes
    held = _BENCH_FLUSH.get(int(DeviceAllocator.get_device()))
    return 0 if held is not None and held._nbytes == nbytes else nbytes


def _bench_flush_scratch():
    """The current device's flush scratch, allocated at its first bench (or when the size in force changes) and kept.
    At that allocation the device's driver is asked once for its own cache size (`device_facts.driver_cache_bytes`;
    nothing on a backend whose driver does not report it): the file's value is the one used, and a driver reading
    LARGER than it is refused with both numbers, since a flush sized below the card's cache would leave the
    candidate's operands resident. A smaller reading is a card of the file's class with less cache than the class's
    largest, which the file's value covers."""
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor.backend import device_facts
    import nbxtensor.tensor as _nt
    from nbxtensor.dtype.nbx_dtype import DType
    device = int(DeviceAllocator.get_device())
    nbytes = bench_flush_bytes()
    held = _BENCH_FLUSH.get(device)
    if held is not None and held._nbytes == nbytes:
        return held
    with _BENCH_FLUSH_LOCK:                              # one creation per device, whatever thread arrives second
        held = _BENCH_FLUSH.get(device)
        if held is not None and held._nbytes == nbytes:
            return held
        stated = nbytes // BENCH_FLUSH_CACHE_MULTIPLE
        read = device_facts.driver_cache_bytes(device)
        if read is not None and read > stated:
            raise BenchFlushUndeclared(
                f"the device file in force states memory.last_level_cache_bytes {stated} for device {device}, and its "
                f"driver reports a cache of {read} bytes: a flush sized from the file would not evict the card's "
                f"cache; the file is corrected at its source")
        _BENCH_FLUSH[device] = _nt.empty((-(-nbytes // 4),), dtype=DType.float32, device="cuda")
        return _BENCH_FLUSH[device]


def bench_would_swap(total_bytes: int):
    """(True, available_mb) when timing candidates would measure the swap.

    The comparison carries NO TUNING MARGIN. What is added to the arguments is
    not a cushion: it is the flush scratch `do_bench` REALLY ALLOCATES next
    (`bench_flush_to_allocate`: the device file's size until the device holds
    it, then nothing), read from the same function `do_bench` sizes it with, so
    the two cannot drift (2026-09-17: hat-s-x4 reached SIGKILL with the door
    open while the door counted the arguments alone). Nothing here is free to tune.

    `available_mb` comes from `nbxtensor.backend.host_memory` -- our own authority for this
    quantity, never `Pages free` -- and is read live, never cached: pressure is
    a state of the moment, not of the process.

    An unreadable platform (available_mb None) gates nothing and says nothing
    here: `memory_state` already names why it could not read.
    """
    try:
        from nbxtensor.backend import device_facts as _facts, host_memory as _hm   # the library's own readings
        host_shares_memory_with_device, memory_state = _facts.host_shares_memory_with_device, _hm.memory_state
        if not host_shares_memory_with_device():
            return False, None                         # discrete memory: the host is not the bench
    except Exception:                                  # noqa: BLE001
        return False, None
    # Outside the guard: a device file that cannot size the flush is refused by name (`BenchFlushUndeclared`),
    # never answered "no swap" (ZERO FALLBACK).
    flush = bench_flush_to_allocate()
    try:
        avail_mb = memory_state().available_mb
    except Exception:                                  # noqa: BLE001
        return False, None
    if avail_mb is None:
        return False, None
    # The sweep does not only hold the arguments: `do_bench` allocates its flush
    # scratch at the device's first bench. Comparing the arguments alone
    # UNDERSTATES what the sweep needs, which is how hat-s-x4 reached SIGKILL
    # with the door open (2026-09-17: a baddbmm key carrying 5.92 GB of
    # arguments, the door answering False, and the machine dying).
    need = total_bytes + flush
    import os as _os_bws
    if _os_bws.environ.get("NBX_BENCH_DOOR_DIAG"):
        _acct = ""
        try:
            from nbxtensor.memory.allocator import DeviceAllocator as _DA
            _live = _DA.bytes_in_use() / 1e6
            _cached = _DA.pool_cached_bytes() / 1e6
            _n = len(_DA.blocks_in_use())
            _acct = (f" | allocator: live {_live:.0f} MB, pooled {_cached:.0f} MB, "
                     f"{_n} live pointers")
        except Exception as _e:
            _acct = f" | allocator accounting unavailable: {type(_e).__name__}"
        _log.debug(f"[BENCH_DOOR] args {total_bytes} + flush {flush} "
                   f"= {need} bytes vs {avail_mb} MB available -> "
                   f"{'REFUSE' if need > avail_mb * 2 ** 20 else 'allow'}{_acct}")
    return need > avail_mb * 2 ** 20, avail_mb


def autotune_shape_key(tuner, kwargs):
    """The key Triton's Autotuner will store this call's choice under.

    Built exactly as `Autotuner.run` builds it - the `keys` arguments' values
    followed by every argument's dtype - from `tuner.nargs`, which holds the
    real arguments by the time `prune_configs` runs. Triton computes this key
    before calling `prune_configs` and does not pass it, so the screen rebuilt
    a DIFFERENT key (the constexpr kwargs) and recorded its unscreened seats
    under that one. The replay cache is written under Triton's key, so the
    `screened: false` mention never landed on any entry - seen on 2026-09-13
    by the production demonstration: 3 announcements, 0 stamped records. A
    key in one space, a record in another - the same family as the weight
    dict's two key spaces.
    """
    nargs = getattr(tuner, "nargs", None) or {}
    all_args = {**nargs, **(kwargs or {})}
    arg_names = getattr(tuner, "arg_names", None) or list(all_args)
    _args = {k: v for (k, v) in all_args.items() if k in arg_names}
    key = [_args[k] for k in (getattr(tuner, "keys", None) or []) if k in _args]
    for _, arg in _args.items():
        if hasattr(arg, "dtype"):
            key.append(str(arg.dtype))
    return tuple(key)


def _call_screen_oracle(provider, tuner, key, buffers, meta):
    """Call the provider with the launch kwargs when its signature takes them."""
    import inspect
    try:
        n = len(inspect.signature(provider).parameters)
    except (TypeError, ValueError):
        n = 3
    if n >= 4:
        return provider(tuner, key, buffers, meta)
    return provider(tuner, key, buffers)


def screen_configs(tuner, configs, key, meta=None, record_key=None):
    """Screen a key's candidates, then RELEASE what the sweep cached.

    A sweep allocates the candidates' own buffers (the bench flush scratch is
    the whole sweep's, `drop_bench_flush`). The allocator pool retains freed blocks by
    design, and its release path is flush-on-OOM - which never runs on unified
    memory, because the OS KILLS the process instead of returning an allocation
    failure. So one key's sweep leaves its blocks resident and the next key
    starts poorer.

    Measured on hat-s-x4 (M4 Pro, triton-ext, 2026-09-17), sampling available
    memory once a second while the run proceeded:

        18133 MB -> 15557 -> 15882 -> 9340 -> 3478 -> ... -> 210 MB, then SIGKILL

    and the per-key door was RIGHT at each decision, because it looks at one key
    at a time:

        args 5.92 GB + flush 0.27 GB vs 12695 MB available -> allow
        args 3.27 GB + flush 0.27 GB vs  8080 MB available -> allow

    The door is not wrong; it is blind to accumulation. Releasing the pool when
    a key's sweep finishes is what makes each door's view of "available" true.
    """
    try:
        kept = _screen_configs(tuner, configs, key, meta=meta, record_key=record_key)
        # the set handed to the timer, sorted so two runs compare line for line (the compile pool's proof: the same
        # set at one compile child as at N)
        _log.debug(f"[AUTOTUNE_SCREEN_SET] {_name_of(tuner)} at key {key}: to the timer "
                   f"{sorted(str(c) for c in kept)}")
        return kept
    finally:
        with contextlib.suppress(Exception):                # a sweep must not fail on cleanup
            from nbxtensor.memory.allocator import DeviceAllocator
            DeviceAllocator.release_cached()


def _screen_max_bytes() -> int:
    """The bytes of buffer above which the screen compares on row windows: the hardware profile in force, resolved in
    the library's one order (`device_files.merged`): stated in its device file, else the library's policy."""
    from nbxtensor.backend import device_files
    from nbxtensor._impl.ops._configs import active_vendor_profile

    key = "autotune_screen_max_bytes"
    profile = device_files.merged(active_vendor_profile(), where="the hardware profile in force", required=(key,))
    return int(profile[key])


def _screen_configs(tuner, configs, key, meta=None, record_key=None):
    """Run every candidate once and keep the ones that agree with each other.

    `record_key` is the key the choice will be stored under (Triton's cache
    key, see `autotune_shape_key`); `key` is the screen's own de-duplication
    key. An unscreened seat is recorded under `record_key` so the replay cache
    can carry the mention.

    Agreement is decided by CONSENSUS, not against a nominated reference.
    Anchoring on one config inverts the moment that config is the broken one:
    measured 2026-09-07, `matmul_kernel`'s first config was one of the three
    that wrote half the output, so screening against it excluded the seven
    correct ones. There is no way to know in advance which config is right -
    that is the whole problem - so the screen asks which answer the configs
    agree on, and treats the rest as the outliers they are.

    A kernel writes into buffers the caller owns, so the screen snapshots
    them first and restores that snapshot before each run; otherwise an
    accumulating kernel would be compared against its own previous output.

    Returns the configs in the consensus. Raises when there is no consensus -
    when the candidates split evenly - because then nothing here can tell
    which half is right, and choosing on speed would be choosing at random.
    """
    if len(configs) < 2:
        return configs

    # De-duplicated by the SHAPE key, not the constexpr key: ten distinct
    # conv shapes share one constexpr tuple, and keyed by it the screen ran
    # on the first and silently skipped the other nine (2026-09-13, live).
    _rk = record_key if record_key is not None else key
    seen = _screened_keys(tuner)
    if _rk in seen:
        return configs
    seen.add(_rk)

    kernel_name = _name_of(tuner)
    named = dict(tuner.nargs or {})
    if not named:
        return _seat_unscreened(kernel_name, _rk, configs, len(configs),
                                "the tuner carries no named arguments, so the "
                                "screen has nothing to compare")
    args = [named[name] for name in tuner.arg_names if name in named]
    buffers = _writable_buffers(args)
    if buffers is None:
        return _seat_unscreened(kernel_name, _rk, configs, len(configs),
                                "a strided view among the arguments, which the "
                                "screen cannot snapshot")
    if not buffers:
        return _seat_unscreened(kernel_name, _rk, configs, len(configs),
                                "no writable buffer to compare")

    budget = _screen_max_bytes()
    total = sum(nbytes for _a, nbytes, _d in buffers)
    if _needs_windowing(buffers, budget) is not None:
        # Two doors meet here and both stay. Beyond the SCREEN budget the compare
        # is skipped (the reference GPU host's ruling of 2026-09-12: the seat is announced as
        # UNSCREENED, never written to the certified directory). And Triton
        # would still time every candidate on these arguments; when they alone
        # exceed the machine's available memory the sweep measures the swap
        # (the reference Apple Silicon host, 2026-09-13: a baddbmm key carrying 5.9 GB of arguments
        # against 4.5 GB available), so the sweep is cut to the single
        # first-declared config, the cut is SAID, and the choice is marked
        # unmeasured so capture() never persists it - recorded, it would
        # outlive the pressure that forced it.
        _swaps, _avail_mb = bench_would_swap(total)
        if _swaps:
            _log.debug(f"[AUTOTUNE_BENCH] "
                       f"{getattr(tuner.base_fn, '__name__', tuner)}: arguments "
                       f"total {total} bytes against {_avail_mb} MB available -- "
                       f"timing candidates would measure the swap, not the "
                       f"kernels. Taking the first declared config WITHOUT "
                       f"measurement; the choice will not be persisted.")
            from nbxtensor.ops import autotune_cache as _atc
            _atc.mark_unmeasured(tuner, key)
            return _seat_unscreened(
                kernel_name, _rk, configs[:1], 1,
                f"arguments total {total} bytes, over the profile's screening "
                f"budget {budget} and over the {_avail_mb} MB available: "
                f"the sweep was cut to the first declared config, unmeasured")
        # OVER THE SCREENING BUDGET - screen on NAMED ROW WINDOWS rather than not at all.
        #
        # A fixed budget made the LARGEST shapes the LEAST verified ones, which is backwards:
        # the failure class that motivates screening a large shape is index overflow, and it
        # lives exactly where the budget stopped looking (the 2^31 addmm, 2026-09-23). The
        # budget is a rule about COST and the question is CORRECTNESS, so the cost is bounded
        # instead - a few row windows of the output, compared to the rack's row-windowed fp64
        # oracle, at a price set by the window and not by the shape (owner, 2026-09-23).
        #
        # The last window is anchored at the final row on purpose: an index that wraps shows
        # at the largest linear index or nowhere.
        windowed = _screen_on_windows(tuner, kernel_name, _rk, configs, args, meta,
                                      buffers, budget, total)
        if windowed is not None:
            return windowed
        return _seat_unscreened(
            kernel_name, _rk, configs, len(configs),
            f"arguments total {total} bytes, over the profile's screening "
            f"budget {budget}, and the output could not be row-windowed")

    before = _snapshot(buffers)
    meta = dict(meta or {})

    # -- run each candidate once, from the same starting state --------------
    results, unrun, excluded = [], [], []
    from nbxtensor.backend.compile_bound import CompileTargetUnknown, CompileUnbounded, CompileWorkerDied, precompile
    from nbxtensor.ops import autotune_cache as _ac
    stamp = _compile_stamp()
    from nbxtensor.backend import compile_pool
    n_at_once = compile_pool.settle(tuner.fn, args, [{**meta, **c.all_kwargs()} for c in configs if stamp is None or
                                                     not _ac.compile_timed_out(kernel_name, key, str(c), stamp)])
    _log.debug(f"[AUTOTUNE_SCREEN] {kernel_name} at key {key}: {len(configs)} candidates, compiled {n_at_once} at a time")
    for config in configs:
        if stamp is not None and _ac.compile_timed_out(kernel_name, key, str(config), stamp):
            print(f"[AUTOTUNE_SCREEN] {kernel_name} {config}: skipped - its compile was recorded as not ending within "
                  f"the bound under this compiler and card class", file=sys.stderr)
            excluded.append(config)
            continue
        try:
            precompile(tuner.fn, args, {**meta, **config.all_kwargs()})     # under the profile's bound, in the worker
            _restore(buffers, before)
            tuner.fn.run(*args, **{**meta, **config.all_kwargs()})
            results.append((config, _snapshot(buffers)))
        except CompileUnbounded as exc:
            # excluded for good: it goes neither to the vote nor to the timer, which would compile it again; kept
            # under the stamp so a later sweep in this home does not pay the bound again
            print(f"[AUTOTUNE_SCREEN] {kernel_name}: {exc}", file=sys.stderr)
            excluded.append(config)
            if stamp is not None:
                _ac.record_compile_timeout(kernel_name, key, str(config), stamp)
        except CompileWorkerDied:
            raise                       # a fault of this library: an error with its text, never a lost candidate
        except CompileTargetUnknown:
            raise                       # the same: what was handed holds no kernel
        except Exception:
            # A config the backend refuses is not a screen failure - the
            # autotuner already handles one that will not compile. Counted,
            # never swallowed: a screen that silently keeps what it could not
            # run is a screen that checked nothing.
            unrun.append(config)
    _restore(buffers, before)
    # each candidate's compile verdict, sorted (the compile pool's proof compares them at one child and at N)
    verdict = {**{str(c): "ran" for c, _ in results}, **{str(c): "excluded by the bound" for c in excluded},
               **{str(c): "refused" for c in unrun}}
    _log.debug(f"[AUTOTUNE_SCREEN_VERDICTS] {kernel_name} at key {key}: {sorted(verdict.items())}")

    if unrun:
        _log.debug(f"[AUTOTUNE_SCREEN] {kernel_name}: {len(unrun)} of "
                   f"{len(configs)} configs could not be run for screening at key "
                   f"{key}; they go to the timer unchecked")
    # A candidate excluded above (its compile did not end within the bound, now or by its stamp) never reaches the
    # timer, on ANY return: handed back with the rest, the timer compiled it in-process with no bound, inside the
    # compiler where no alarm reaches (a sweep hung on the routing kernel's candidate, 2026-12-08).
    survivors = [c for c in configs if c not in excluded]
    if not survivors:
        raise CompileUnbounded(f"{kernel_name} at key {key}: no candidate's compile ends within the bound "
                               f"(autotune.compile_bound_s): every one of the {len(configs)} was excluded")
    if len(results) < 2:
        return _seat_unscreened(kernel_name, _rk, survivors, len(results),
                                "fewer than two candidates ran, so there is "
                                "nothing to compare them against")

    # -- an oracle, where one exists, OVERRULES the vote --------------------
    #
    # This is the whole point of the 2026-09-10 finding. Consensus has two
    # failure modes it cannot see: a majority wrong in the same way, and a
    # unanimous space that is wrong. Both are silent, and both are widest
    # exactly where we have never looked - outside `nvidia/volta`, where the
    # configuration space itself differs by target.
    oracle = None
    if _SCREEN_ORACLE is None:
        # A mechanism that is complete and switched off is the most expensive
        # form of a vacuous guard: it costs the price of writing it and returns
        # nothing. The only thing worse is one that is silent about being off.
        from nbxtensor._impl.ops.screen_oracle import announce_no_oracle
        announce_no_oracle(kernel_name, key,
                           why="no oracle provider is installed at all")
    if _SCREEN_ORACLE is not None:
        try:
            # The kernel's constexpr arguments (kernel_height, stride_*, padding_*,
            # groups, fp16 …) travel as launch KWARGS, not in `tuner.nargs`; a
            # provider that reads `nargs` alone never sees them. The GEMM oracles
            # need none and worked; the convolution oracle needs all of them and
            # returned None on every live key (2026-09-13, real-esrgan-x4 on
            # card 0) while its own suite was green. So the launch kwargs go to
            # the provider too, when it accepts them.
            # A refusal recorded for a PREVIOUS key is never read as this key's: the record is
            # per call, cleared before the provider speaks (a stale one surfaced as the reason
            # of an unrelated key, 2026-09-26 - a pre-existing pollution).
            from nbxtensor._impl.ops.screen_oracle import set_last_refusal as _clear_refusal
            _clear_refusal(None)
            oracle = _call_screen_oracle(_SCREEN_ORACLE, tuner, key, buffers, meta)
        except Exception as exc:      # an oracle that fails is not a launch failure
            _log.warning(f"[AUTOTUNE_ORACLE] {kernel_name}: the oracle provider raised "
                         f"({type(exc).__name__}: {exc}); falling back to the consensus "
                         f"at key {key}")
    if oracle is not None:
        kept = _oracle_keeps(results, oracle, buffers)
        refused = [c for c, _ in results if c not in [k for k, _ in kept]]
        if not kept:
            raise RuntimeError(
                f"NeuroBrix autotune screen: {kernel_name} at key {key} - the "
                f"fp64 oracle contradicts EVERY candidate ({len(results)} of "
                f"{len(results)}). A consensus would have returned the whole "
                f"space and said nothing. Refusing to seat any of them.")
        if len(kept) < len(results):
            _log.debug(f"[AUTOTUNE_ORACLE] {kernel_name}: the oracle refused "
                       f"{len(refused)} of {len(results)} configs at key {key}; "
                       f"{len(kept)} kept. The vote is NOT consulted for this key.")
            # Was the vote about to seat one of them? That is the finding.
            majority = _largest_agreement(results, buffers)
            wrong_majority = [c for c, _ in majority if c in refused]
            if wrong_majority:
                _log.debug(f"[AUTOTUNE_ORACLE] FINDING - {kernel_name} at key {key}: "
                           f"{len(wrong_majority)} config(s) the CONSENSUS would have "
                           f"seated are contradicted by the oracle. The majority was "
                           f"wrong in the same way. This is the failure mode the "
                           f"screen cannot see on its own.")
        # The oracle adjudicated this key: the record says so, with the name of
        # what adjudicated it - the converse of the unscreened mention.
        _ADJUDICATED[(kernel_name, repr(_rk))] = "fp64 oracle"
        return [c for c, _ in kept] + unrun

    # -- cluster by agreement ----------------------------------------------
    agree = _make_agree(buffers)
    clusters = _cluster(results, agree)

    if len(clusters) == 1:
        return _seat_unscreened(
            kernel_name, _rk, [c for c, _ in results] + unrun, len(results),
            _no_oracle_reason(oracle)
            + ", and the candidates were unanimous - which is one of the two "
              "failure modes consensus cannot see")

    clusters.sort(key=len, reverse=True)
    if len(clusters[0]) == len(clusters[1]):
        raise RuntimeError(
            f"NeuroBrix autotune screen: {kernel_name} at key {key} splits "
            f"into {len(clusters)} groups of configs that disagree with each "
            f"other, with no majority ("
            + ", ".join(str(len(c)) for c in clusters)
            + "). Refusing to choose one on speed.")

    dropped = []
    for cluster in clusters[1:]:
        for config, result in cluster:
            _ok, worst, tol, name = agree(result, clusters[0][0][1])
            dropped.append(ScreenedOut(kernel_name, key, str(config), name,
                                       worst, tol))

    _SCREENED.extend(dropped)
    # A runtime exclusion that contradicts a CERTIFIED setting is a finding,
    # reported here and persisted - never a silence.
    try:
        from nbxtensor.ops.autotune_certified import report_contradictions
        report_contradictions(tuner, dropped)
    except Exception as exc:                        # the report must not turn into a launch failure
        _log.debug(f"[AUTOTUNE_SCREEN] could not check the certified directory: {exc}")
    for entry in dropped:
        _log.debug(f"[AUTOTUNE_SCREEN] {entry.kernel}: config excluded before "
                   f"timing - it disagrees with the {len(clusters[0])}-config "
                   f"consensus by {entry.deviation:.3e} ({entry.dtype}, tolerance "
                   f"{entry.tolerance:.1e}) at key {entry.key}: {entry.config}")
    _record_screen_exclusions(dropped)

    return _seat_unscreened(
        kernel_name, _rk, [c for c, _ in clusters[0]] + unrun, len(results),
        _no_oracle_reason(oracle)
        + f", and the winner is a {len(clusters[0])}-config majority - which "
          f"is the other failure mode consensus cannot see, a majority wrong "
          f"in the same way")


def _compile_stamp():
    """The proofs' stamp key (device class, compiler identity, assembler build) a compile timeout is kept under, or
    None when no vendor profile is in force (nothing is kept then, nothing skipped)."""
    from nbxtensor._impl.ops import ew_proof
    try:
        return ew_proof.stamp_key(ew_proof.stamp())
    except _errors.TileUnproven:
        return None


def _record_screen_exclusions(dropped) -> None:
    """Hand the exclusions to the persisted sweep, so its readers see them."""
    try:
        from nbxtensor.ops import autotune_cache
    except Exception:                                   # pragma: no cover
        return
    record = getattr(autotune_cache, "record_screen_exclusions", None)
    if record is None:
        return
    try:
        record([e._asdict() for e in dropped])
    except Exception as exc:                            # pragma: no cover
        _log.debug(f"[AUTOTUNE_SCREEN] could not persist exclusions: {exc}")

# ---------------------------------------------------------------------------
# The seam: route every `kernel[grid](...)` of the process through `launch`
# ---------------------------------------------------------------------------

_installed = False


#: The package whose kernels this launcher owns. A kernel defined anywhere else -
#: torch's in-tree Triton ops, a third-party library's - is launched by Triton's own
#: path: this engine's allocator never handed out its memory and has no claim on it.
#: the packages whose kernels this launcher runs: the engine's, and the tensor library's (nbxtensor, where the kernels move)
_OWN_PACKAGES = ("neurobrix", "nbxtensor")


def _is_ours(jit_fn) -> bool:
    """True when this JITFunction was defined inside the engine or its tensor library.

    Read from the function's own module, which is the authority: a kernel's home is
    where it was written, not a name we maintain a list of. An unreadable module is
    treated as foreign - the conservative direction, since refusing a foreign launch
    breaks a working library while passing one through only forgoes a check that was
    never ours to make.
    """
    try:
        cached = jit_fn.__dict__.get("_nbx_is_ours")
        if cached is not None:
            return cached
    except AttributeError:
        pass
    fn = getattr(jit_fn, "fn", None)
    module = getattr(fn, "__module__", None) or getattr(jit_fn, "__module__", None)
    if not isinstance(module, str):
        ours = False
    else:
        ours = any(module == p or module.startswith(p + ".") for p in _OWN_PACKAGES)
    try:
        jit_fn.__dict__["_nbx_is_ours"] = ours
    except AttributeError:
        pass
    return ours


class _GridLauncher:
    """Callable returned by `JITFunction.__getitem__` that routes `kernel[grid](...)` through `launch`."""

    __slots__ = ("_kernel", "_grid")

    def __init__(self, kernel, grid):
        self._kernel = kernel
        self._grid = grid

    def __call__(self, *args, **kwargs):
        return launch(self._kernel, self._grid, *args, **kwargs)


def install(force: Optional[bool] = None) -> bool:
    """Route `JITFunction.__getitem__` through the NeuroBrix launcher.
    `NBX_LAUNCHER=triton` keeps upstream's (the differential arm)."""
    global _installed
    if _installed:
        return True
    if force is None and os.environ.get("NBX_LAUNCHER", "nbx").lower() == "triton":
        return False
    try:
        from triton.runtime.jit import JITFunction
    except Exception:
        # A compiled-only install (no Triton wheel: a Mac without it, a CPU
        # box) has no kernel launcher to route; the package import that
        # installs the seam must not be the import that ends the engine.
        # `tests/unit/cli/test_compiled_mode_needs_no_triton.py` was red on
        # this line from c8ed017 to 2026-09-16.
        return False

    # The seam is process-wide: `JITFunction` is Triton's, so patching it routes
    # EVERY Triton kernel in the process - including ones this engine does not own.
    # torch 2.14 ships in-tree Triton implementations under `torch/_native/ops/`
    # (bmm_outer_product, foreach_mm, norm, polar, scatter_add, sum, topk) and
    # dispatches eager aten calls to them when a shape condition matches. Those
    # kernels are torch's, launched on torch's memory, and this launcher refused
    # them at its ownership rule - `aten.bmm::0`, parameter 'A_ptr', on the warm
    # compiled path of GLM-4.1V, Janus-Pro-7B and Sana-1600M (2026-09-17).
    #
    # The ownership rule is right and stays: a NeuroBrix kernel may not read memory
    # this engine did not hand out. It says nothing about a foreign library's kernel
    # on that library's own memory, and it is not ours to police. So the seam asks
    # whose kernel it is and gives a foreign one back to Triton's own path,
    # unwrapped - the differential arm `NBX_LAUNCHER=triton` already proves that
    # path works.
    _upstream_getitem = JITFunction.__getitem__
    _upstream_run = JITFunction.run

    def __getitem__(self, grid):
        if not _is_ours(self):
            _c_compiler.ensure()        # Triton's own driver builds a C helper: its compiler found first, or refused by name
            return _upstream_getitem(self, grid)
        return _GridLauncher(self, grid)

    def run(self, *args, grid=None, warmup=False, **kwargs):
        """`JITFunction.run` is the Autotuner's launch path (every autotuned
        kernel: mm, bmm, addmm, conv2d, ...) and `warmup`'s - both routed here."""
        if not _is_ours(self):
            _c_compiler.ensure()
            return _upstream_run(self, *args, grid=grid, warmup=warmup, **kwargs)
        if warmup:
            prepare(self, args, kwargs)
            return None
        return launch(self, grid, *args, **kwargs)

    JITFunction.__getitem__ = __getitem__
    JITFunction.run = run

    # The correctness screen, at the seam the autotuner itself uses to narrow
    # its candidates: `prune_configs` is called once per key, immediately
    # before anything is timed, and by then `self.nargs` holds the real
    # arguments. Wrapping it means the screen sees exactly the configs that
    # were about to be benchmarked, on exactly the tensors they would run on.
    from triton.runtime.autotuner import Autotuner

    if not getattr(Autotuner.prune_configs, "_nbx_screened", False):
        _upstream_prune = Autotuner.prune_configs

        def prune_configs(self, kwargs, *rest):
            configs = _upstream_prune(self, kwargs, *rest)
            if os.environ.get("NBX_AUTOTUNE_SCREEN", "on").lower() == "off":
                return configs
            key = tuple(sorted(
                (k, str(v)) for k, v in (kwargs or {}).items()
                if isinstance(v, (int, float, bool, str))))
            return screen_configs(self, list(configs), key, kwargs,
                                  record_key=autotune_shape_key(self, kwargs))

        prune_configs._nbx_screened = True
        prune_configs._nbx_upstream = _upstream_prune
        Autotuner.prune_configs = prune_configs

    # The screen consults an fp64 oracle by default. A CERTIFIED key never
    # reaches the screen, so this costs nothing where a certification exists;
    # it is paid only on an uncertified key, once for the key and not once per
    # candidate. `NBX_SCREEN_ORACLE=off` keeps the bare consensus for the
    # differential arm.
    if os.environ.get("NBX_SCREEN_ORACLE", "on").lower() != "off":
        try:
            from nbxtensor._impl.ops.screen_oracle import install as _install_oracle
            _install_oracle()
        except Exception as exc:                       # never block a launch
            _log.debug(f"[AUTOTUNE_ORACLE] the oracle provider could not be "
                       f"installed ({type(exc).__name__}: {exc}); the screen runs "
                       f"on the consensus alone")

    # A backend refusal for ONE candidate config costs that config, not the
    # run. Triton's `_bench` already scores `OutOfResources` and friends `inf`
    # and carries on; `MetalNonRecoverableError` descends from `RuntimeError`,
    # so nothing catches it and it ends the sweep. Measured 2026-09-12: five
    # of six blocked models died inside the sweep on one refused config while
    # `conv2d_forward_kernel` declares eighteen, eleven of them servable.
    try:
        from nbxtensor.ops.autotune_refusals import install as _install_refusals
        if not _install_refusals():
            _log.warning("[AUTOTUNE_REFUSED] the autotuner is not importable; a "
                         "refused config will end the sweep instead of being "
                         "excluded")
    except Exception as exc:                           # never block a launch
        _log.warning(f"[AUTOTUNE_REFUSED] the refusal policy could not be installed "
                     f"({type(exc).__name__}: {exc}); a refused config will end the "
                     f"sweep")

    _installed = True
    return True


# ---------------------------------------------------------------------------
# The benchmarker the autotuner uses: CUDA events through the allocator's
# runtime handle - Triton's own asks torch for its timing and its buffers.
# ---------------------------------------------------------------------------

def do_bench(fn, warmup=25, rep=100, grad_to_none=None, quantiles=None, return_mode="mean", budget_ms=None,
             size_repetitions_by="repetition", **_):
    """`triton.testing.do_bench`'s contract (ms; quantiles or mean/min/max), flush and timing through the runtime.
    `size_repetitions_by`: "repetition" (a run's first tuning) or "kernel" (certification's count, kept comparable)."""
    if size_repetitions_by not in ("repetition", "kernel"):
        raise ValueError(f"size_repetitions_by={size_repetitions_by!r}: 'repetition' or 'kernel'")
    _note_autotune_sweep()
    import time
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor.backend import completion_bound as _completion
    fn()
    # the candidate's first completion waited on within the device file's bound: one that never completes is
    # refused by name (`completion_bound`), never a hang of the sweep
    _completion.wait(lambda: DeviceAllocator.stream_synchronize(0), _completion.bound_s(),
                     getattr(fn, "__qualname__", "a sweep candidate"))
    # the device's caches flushed before every timed call, as upstream does, with the device's one scratch sized
    # from its device file (`_bench_flush_scratch`); `bench_would_swap` counts the same allocation from the same size
    flush = _bench_flush_scratch()
    n, t_est = _launches_an_interval(fn, _probe_within_budget(fn, budget_ms))
    warm = time.perf_counter() + warmup / 1000.0          # submitting a short kernel outlasts running it: whichever is over first
    for _i in range(max(1, int(warmup / max(t_est, 1e-3)))):
        fn()
        if time.perf_counter() > warm:
            break
    times = np.asarray(_timed_repetitions(fn, lambda: DeviceAllocator.fill_device_bytes(flush.data_ptr(), 0, flush._nbytes),
                                          rep, n, t_est, size_repetitions_by), dtype=np.float64)
    if quantiles is not None:
        return [float(q) for q in np.quantile(times, quantiles)]
    return float(getattr(np, return_mode)(times)) if return_mode in ("mean", "min", "max", "median") else float(times.mean())


def _probe_within_budget(fn, budget_ms):
    """ONE probing launch (ms) before those that size an interval: five blind ones cost >12 min on a 2.5-min bf16
    candidate. The budget is the sweep wrapper's, PUBLISHED (Triton's `_bench` chain is not ours to re-sign)."""
    from nbxtensor.ops import autotune_refusals as refusals
    with contextlib.suppress(Exception):
        budget_ms = refusals.current_budget_ms() if budget_ms is None else budget_ms
    t_probe = _time_ms(fn, 1)
    if budget_ms is not None and t_probe > budget_ms:
        raise CandidateOverTimeBudget(t_probe, budget_ms)
    with contextlib.suppress(Exception):
        refusals.note_candidate_time(t_probe)
    return t_probe


def timer() -> str:
    """How a time is taken, as a certificate states it. The caches are emptied before an interval, not before each launch
    of it: a short kernel is timed as a run meets it, on operands the kernel before it has just written or that it read a
    step ago."""
    from nbxtensor.backend import completion_bound as _completion
    ms, most = _completion.timed_interval()
    return (f"device time, stream held while submitted; {ms:g} ms or more of launches an interval ({most} at most), "
            f"caches emptied before the first")


def _launches_an_interval(fn, one: float):
    """(launches one timed interval holds, the ms of one of them): as many as fill the device file's
    `autotune.timed_interval`. Counted on the device: `one`, a launch timed alone, carries what an interval costs at its
    ends, so a kernel of a few us read alone would give an interval many times too short."""
    from nbxtensor.backend import completion_bound as _completion
    ms, most = _completion.timed_interval()
    n = 1
    while n * one < 0.9 * ms and n < most:
        n = min(most, max(2 * n, math.ceil(ms / max(one, 1e-6))))
        one = _time_ms(fn, n)
    return n, one


def _timed_repetitions(fn, clear, rep, n, t_est, by):
    """The times (ms) of one launch, each read over an interval of `n` launches behind one flush. by="repetition":
    as many as `rep` ms of whole repetitions hold, the flush included (by the kernel alone, 10 000 x 256 MB clears: trial M
    of 0.6.13 > 10 min); by="kernel": as many as `rep` ms of the kernel hold, certification's count."""
    import time
    began = time.perf_counter()
    clear()
    times = [_time_ms(fn, n)]
    per = 1000.0 * (time.perf_counter() - began) if by == "repetition" else 0.0
    for _i in range(max(1, int(rep / max(per, n * t_est, 1e-3))) - 1):
        clear()
        times.append(_time_ms(fn, n))
    return times


class CandidateOverTimeBudget(Exception):
    """One autotune candidate exceeded the sweep's measured time budget.

    Carries the two numbers so the exclusion can be ANNOUNCED with them: a
    candidate scored out for time without its time is a silent narrowing.
    """

    def __init__(self, took_ms: float, budget_ms: float):
        self.took_ms = float(took_ms)
        self.budget_ms = float(budget_ms)
        super().__init__(
            f"one launch took {took_ms:.1f} ms against a budget of "
            f"{budget_ms:.1f} ms derived from this sweep's own measurements")


def _time_ms(fn, n: int) -> float:
    """The device's time (ms) for one of `n` calls submitted together: the stream is held until the last is submitted
    (`backend.stream_hold`), so the interval between the two events holds none of the host's time."""
    from nbxtensor.backend import completion_bound as _completion
    from nbxtensor.memory.allocator import DeviceAllocator
    bound = _completion.bound_s()
    start = DeviceAllocator.create_event(timing=True); end = DeviceAllocator.create_event(timing=True)
    try:
        with _metal_profile.paused(), DeviceAllocator.hold_stream(0, bound) as hold:
            DeviceAllocator.record_event(start, 0)
            for _i in range(n):
                fn()
            DeviceAllocator.record_event(end, 0)
        DeviceAllocator.event_synchronize(end)
        if hold.expired:
            raise _completion.CandidateWaitedForTheDevice(getattr(fn, "__qualname__", "a sweep candidate"), bound)
        return DeviceAllocator.event_elapsed_ms(start, end) / n
    finally:
        DeviceAllocator.destroy_event(start); DeviceAllocator.destroy_event(end)


# ---------------------------------------------------------------------------
# The launcher contract's CUDA client (`nbxtensor.backend.launcher_contract`,
# Metal workstream 2026-09-05): a driver COMPILES a jit function plus an
# explicit signature / constexprs / specialization markers into a
# CompiledKernel, and LAUNCHES it with a grid and a flat argument list -
# integer addresses for pointers (each verified with the allocator), typed
# scalars otherwise. Streams and events are the allocator's. `CudaDriver`
# carries this surface; the same checker that gates the Metal driver gates it.
# ---------------------------------------------------------------------------

class CudaCompiledKernel:
    """The result of compiling once, launched many times (contract object)."""

    binary_kind = "cubin"

    def __init__(self, name, binary, block_size, shared_memory, constexprs, specialization, binding, signature, function,
                 driver=None):
        self.name = name
        self.binary = binary
        self.block_size = block_size
        self.shared_memory = shared_memory
        self.constexprs = dict(constexprs)
        self.specialization = dict(specialization)
        self.binding = tuple(binding)
        self._signature = signature          # name -> triton type, non-constexpr, in binding order
        self._function = function
        self._driver = driver if driver is not None else CudaDriver.instance()   # the driver that compiled it
        self.binary_kind = self._driver.artifact_kind

    def launch(self, grid, args, stream: int = 0) -> None:
        args = list(args)
        if len(args) != len(self.binding):
            raise TypeError(f"NeuroBrix launcher: {self.name} takes {len(self.binding)} arguments, {len(args)} given")
        params = []
        for slot, value in zip(self.binding, args):
            if slot.is_pointer:
                params.append(("ptr", int(value)))     # ownership is the driver's refusal, below
            else:
                params.append(_pack_param(slot.dtype, value))
        params.append(("ptr", 0))    # global scratch (Triton >= 3.6 ABI)
        params.append(("ptr", 0))    # profile scratch
        g = tuple(int(x) for x in grid) + (1,) * (3 - len(grid))
        self._driver.launch(self._function, g, (self.block_size, 1, 1), self.shared_memory, int(stream), params)


def driver() -> Driver:
    """The driver this process launches through - the launcher's backend
    and the contract's client are one object (`CudaDriver` on CUDA; the
    Metal driver registers itself behind the same interface)."""
    return active_driver()


def driver_identity() -> str:
    """The backend and its driver's version (`Driver.version`), as one text: what a fact proven on this device was
    proven under. Refused by name (NotImplementedError) where the driver reports no version."""
    d = driver()
    return f"{getattr(target(), 'backend', '?')} {d.version()}"
