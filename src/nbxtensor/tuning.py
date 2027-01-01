"""Public tuning, cost-model, certification, and hardware-profile doors."""
from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, NamedTuple, Optional, Tuple, Union

if TYPE_CHECKING:
    import os

__all__ = [
    "BroadcastClonePyroxy",
    "ChainSentinel",
    "FusionUpsampleProxy",
    "OperandSpec",
    "SdpaMathBudget",
    "TileBlend",
    "active_hardware",
    "arch_fingerprint",
    "autotune_bucket",
    "autotune_cache",
    "autotune_harness",
    "autotune_settings",
    "autotuner",
    "autotuners",
    "axis_slices",
    "bench_flush_to_allocate",
    "bind_hardware",
    "bind_hardware_file",
    "bucket_of",
    "capture_autotune",
    "certified",
    "certifying",
    "chunked_math_attention_cost",
    "configs_for",
    "conv3d_chunked_cost",
    "conv3d_cost",
    "copied_operands",
    "declare_proof_cards",
    "export_ew_proofs",
    "flash_attention_cost",
    "hardware_file",
    "kernel_qual",
    "launch_key",
    "launch_keys",
    "launch_observer",
    "math_attention_cost",
    "matrix_unit",
    "without_matrix_unit",
    "writes_in_its_copy",
    "measure_ms",
    "oracles",
    "read_seconds",
    "registered_kernels",
    "reset_run_caches",
    "residual_chain_bands",
    "result_strides",
    "resolve_op",
    "sdpa_math_budget",
    "sdpa_route",
    "seed_autotune",
    "tiling_sizes",
    "tolerance_for",
    "unit_flash_takes",
]


def copied_operands(op: str, operands, transposed: bool = False, over=None, shape=None) -> Tuple[int, ...]:
    """The positions of the `operands` (`OperandSpec`s, None where absent) that `op` copies to one row-major run before it
    reads them, each as many times as it is copied: a copy as large as the operand, alive until the operation returns.
    `over`: the axes a softmax, a reduction or a norm runs along (None: all); `transposed`: a convolution's own argument;
    `shape`: the result's, which decides whether an `aten::view` is one or a copy (None: counted as a copy)."""
    from nbxtensor._impl.ops.operand_layout import copied_operands as _copied
    return _copied(op, operands, transposed, over, shape)


def writes_in_its_copy(op: str) -> bool:
    """Whether `op` writes its result in the copy `copied_operands` names of its first operand, when both have one width: a
    planner that counts the result counts no copy beside it (a root-mean-square norm)."""
    from nbxtensor._impl.ops.operand_layout import writes_in_its_copy as _writes
    return _writes(op)


def result_strides(op: str, x, shape=None, **asked) -> Optional[Tuple[int, ...]]:
    """The strides of the result of `op` when they follow those of its operand `x` (an `OperandSpec`), None when it lies
    row-major. A view is told its result's `shape` and what its schema names (`dim0`, `dim1`, `dims`, `dim`, `step`,
    `stride`)."""
    from nbxtensor._impl.ops.operand_layout import result_strides as _strides
    return _strides(op, x, shape, **asked)


def math_attention_cost(
    q,
    k,
    v,
    mask=None,
    is_causal: bool = False,
    native_bf16=None,
    force_accum=None,
    contract_half: bool = False,
    unit=None,
    weights=None,
):
    """Estimate memory and compute cost for unfused math attention."""
    from nbxtensor._impl.ops.attention_wrappers import math_attention_cost as _cost
    return _cost(
        q,
        k,
        v,
        mask=mask,
        is_causal=is_causal,
        native_bf16=native_bf16,
        force_accum=force_accum,
        contract_half=contract_half,
        unit=unit,
        weights=weights,
    )


def chunked_math_attention_cost(
    q,
    k,
    v,
    chunk_rows: int,
    mask=None,
    is_causal: bool = False,
    native_bf16=None,
    force_accum=None,
    contract_half: bool = False,
    unit=None,
    weights=None,
):
    """Estimate memory and compute cost for row-chunked math attention."""
    from nbxtensor._impl.ops.attention_wrappers import chunked_math_attention_cost as _cost
    return _cost(
        q,
        k,
        v,
        chunk_rows,
        mask=mask,
        is_causal=is_causal,
        native_bf16=native_bf16,
        force_accum=force_accum,
        contract_half=contract_half,
        unit=unit,
        weights=weights,
    )


def flash_attention_cost(
    q,
    k,
    v,
    budget_bytes: int,
    mask=None,
    is_causal: bool = False,
    native_bf16=None,
    force_accum=None,
    contract_half: bool = False,
    unit=None,
    min_chunk_rows=None,
    max_chunks=None,
    weights=None,
):
    """Estimate memory and compute cost for flash attention on a device whose math attention may hold `budget_bytes` of
    scores: a boolean mask's additive bias included, whole or by slices of rows as the call converts it."""
    from nbxtensor._impl.ops.attention_wrappers import flash_attention_cost as _cost
    return _cost(
        q,
        k,
        v,
        budget_bytes,
        mask=mask,
        is_causal=is_causal,
        native_bf16=native_bf16,
        force_accum=force_accum,
        contract_half=contract_half,
        unit=unit,
        min_chunk_rows=min_chunk_rows,
        max_chunks=max_chunks,
        weights=weights,
    )


def conv3d_cost(
    x,
    w,
    stride=1,
    padding=0,
    dilation=1,
    groups: int = 1,
    bias: bool = False,
    out_dtype=None,
    unit=None,
    contract_half: bool = False,
):
    """Estimate workspace and output cost for a 3D convolution (`contract_half`: the store width the caller passes the
    convolution, False the conservative one; read when `out_dtype` is None)."""
    from nbxtensor._impl.ops.conv_wrappers import conv3d_cost as _cost
    return _cost(
        x,
        w,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        bias=bias,
        out_dtype=out_dtype,
        unit=unit,
        contract_half=contract_half,
    )


def conv3d_chunked_cost(
    x,
    w,
    stride=1,
    padding=0,
    dilation=1,
    groups: int = 1,
    bias: bool = False,
    out_dtype=None,
    unit=None,
    contract_half: bool = False,
):
    """Estimate workspace and output cost for a 3D convolution run in chunks of output frames
    (`nbxtensor.nn.functional.conv3d_chunked`; `contract_half`: the store width the caller passes the
    convolution, False the conservative one; read when `out_dtype` is None)."""
    from nbxtensor._impl.ops.conv_wrappers import conv3d_chunked_cost as _cost
    return _cost(
        x,
        w,
        stride=stride,
        padding=padding,
        dilation=dilation,
        groups=groups,
        bias=bias,
        out_dtype=out_dtype,
        unit=unit,
        contract_half=contract_half,
    )


def registered_kernels() -> List[str]:
    """Return sorted names of all autotuned kernels loaded in the process."""
    from nbxtensor.ops.autotune_cache import _autotuners
    return sorted(name for name, _tuner in _autotuners())


def configs_for(kernel_name: str) -> List[Dict[str, Any]]:
    """Return candidate configuration dictionaries for a registered kernel."""
    from nbxtensor.ops.autotune_cache import _autotuners, config_to_dict
    for name, tuner in _autotuners():
        if name == kernel_name:
            return [config_to_dict(cfg) for cfg in getattr(tuner, "configs", ())]
    raise KeyError(f"Unknown registered kernel: {kernel_name!r}")


def launch_key(key: tuple) -> str:
    """Format a tuning launch key tuple into its canonical certificate string."""
    from nbxtensor.ops.autotune_certified import key_repr
    return key_repr(key)


def active_hardware() -> Optional[Tuple[str, str]]:
    """Return `(vendor, name)` for the active hardware description, or None."""
    from nbxtensor.ops.autotune_certified import active_profile as _active_profile
    return _active_profile()


@contextmanager
def bind_hardware(hardware: Any) -> Iterator[Any]:
    """Bind `hardware` as the active hardware description for the current scope."""
    from nbxtensor.backend.capabilities import backend_has_fp64, set_backend_has_fp64
    from nbxtensor.dtype.policy import compute as _compute, set_compute as _set_compute
    from nbxtensor._impl.ops.wrappers import set_hardware_profile

    from nbxtensor.ops.autotune_bucket import clear_ladder_cache

    prev = _compute()
    try:
        prev_fp64 = backend_has_fp64()
        has_prev_fp64 = True
    except Exception:
        prev_fp64 = None
        has_prev_fp64 = False

    if hardware is not None:
        set_hardware_profile(hardware)
    clear_ladder_cache()
    try:
        yield hardware
    finally:
        clear_ladder_cache()
        _set_compute(hardware_profile=prev.hardware_profile, native_bf16=prev.native_bf16)
        if has_prev_fp64 and prev_fp64 is not None:
            set_backend_has_fp64(prev_fp64)


def certifying(on: Optional[bool] = None) -> bool:
    """Query or toggle certification sweep mode."""
    from nbxtensor.ops.autotune_certified import certifying as _certifying
    return _certifying(on)


def oracles():
    """Return the float64 reference oracle module used for kernel verification."""
    from nbxtensor.ops.oracles import fp64
    return fp64


def read_seconds(directory, nbytes: int, sample: int = 256 << 20) -> float:
    """Seconds to read `nbytes` at the rate one worker reads up to `sample` bytes of the `*.safetensors` files under
    `directory` now, the page cache bypassed; `FileNotFoundError` when it holds none."""
    from nbxtensor.io.read_rate import read_seconds as _read_seconds
    return _read_seconds(directory, nbytes, sample=sample)


def reset_run_caches() -> None:
    """Clear per-run op and dtype widening caches at request start."""
    from nbxtensor._impl.ops.elementwise_wrappers import begin_run
    begin_run()


def resolve_op(op_name: str):
    """Resolve a canonical or graph operation name through the backend seam."""
    from nbxtensor._impl.backend import resolve_op as _resolve_op
    return _resolve_op(op_name)


def bench_flush_to_allocate() -> int:
    """Bytes the next timed bench on the current device allocates for its cache flush: 0 once that device holds its
    flush scratch at the size in force (kept for the process), else the size the device file declares. A memory
    price for a bench counts THIS figure, so it never counts a held scratch twice nor guesses a fixed one."""
    from nbxtensor.backend.launcher import bench_flush_to_allocate as _to_allocate
    return int(_to_allocate())


def measure_ms(fn, warmup: int = 25, rep: int = 100) -> float:
    """Measure median execution time of `fn` in milliseconds."""
    from nbxtensor.ops.autotune_harness import time_launch
    return float(time_launch(fn, warmup=warmup, rep=rep))


def unit_flash_takes(*args, **kwargs) -> bool:
    """Return whether the matrix unit accepts flash attention for these operand specs."""
    from nbxtensor.ops.launch_keys import unit_flash_takes as _unit_flash_takes
    return _unit_flash_takes(*args, **kwargs)


def sdpa_route(*args, **kwargs):
    """Select the scaled dot-product attention execution route."""
    from nbxtensor.ops.launch_keys import sdpa_route as _sdpa_route
    return _sdpa_route(*args, **kwargs)


def seed_autotune() -> int:
    """Seed registered autotuners from the process replay artifact."""
    from nbxtensor.ops.autotune_cache import seed
    return int(seed())


def capture_autotune() -> int:
    """Capture active autotuner selections into the process replay artifact."""
    from nbxtensor.ops.autotune_cache import capture
    return int(capture())


def arch_fingerprint() -> Optional[str]:
    """Return the active device architecture fingerprint string, or None."""
    from nbxtensor.ops.autotune_cache import arch_fingerprint as _arch_fingerprint
    return _arch_fingerprint()


def launch_keys():
    """Return the launch-key policy module."""
    from nbxtensor.ops import launch_keys as _launch_keys
    return _launch_keys


def tiling_sizes():
    """Return the declared tiling-size policy module."""
    from nbxtensor.ops import tiling_sizes as _tiling_sizes
    return _tiling_sizes


def certified():
    """Return the certified-configuration lookup module."""
    from nbxtensor.ops import autotune_certified
    return autotune_certified


def matrix_unit(*args, **kwargs):
    """Return the active device's matrix-unit capabilities."""
    from nbxtensor._impl.ops.matrix_units import matrix_unit as _matrix_unit
    return _matrix_unit(*args, **kwargs)


def OperandSpec(*args, **kwargs):
    """Construct a plain operand descriptor for cost estimation."""
    from nbxtensor._impl.ops.operand import Spec
    return Spec(*args, **kwargs)


def autotune_bucket():
    """Return the autotune bucket-ladder module."""
    from nbxtensor.ops import autotune_bucket as _mod
    return _mod


def autotune_cache():
    """Return the autotune replay-cache module."""
    from nbxtensor.ops import autotune_cache as _mod
    return _mod


def autotune_harness():
    """Return the autotune verification harness module."""
    from nbxtensor.ops import autotune_harness as _mod
    return _mod


def autotune_settings():
    """Return the autotune store and miss-explainer settings module."""
    from nbxtensor.ops import autotune_settings as _mod
    return _mod


def launch_observer():
    """Return the kernel launch-observer module."""
    from nbxtensor.ops import launch_observer as _mod
    return _mod


def declare_proof_cards(*args, **kwargs):
    """Declare target cards for elementwise proof subprocesses."""
    from nbxtensor._impl.ops.ew_proof_child import declare_proof_cards as _fn
    return _fn(*args, **kwargs)


def kernel_qual(tuner) -> str:
    """Return the qualified name of an autotuned kernel."""
    from nbxtensor.ops.autotune_cache import qual_of as _qual_of
    return _qual_of(tuner)


def autotuners() -> Dict[str, Any]:
    """Return `{kernel_qual: Autotuner}` for every registered autotuned kernel currently loaded."""
    from nbxtensor.ops.autotune_cache import _autotuners
    return dict(_autotuners())


def autotuner(kernel_qual_name: str) -> Any:
    """Return the registered `Autotuner` object for `kernel_qual_name`; raises `KeyError` if not loaded."""
    tuners = autotuners()
    if kernel_qual_name not in tuners:
        raise KeyError(f"nbxtensor.tuning.autotuner: kernel {kernel_qual_name!r} is not registered")
    return tuners[kernel_qual_name]


@contextmanager
def without_matrix_unit() -> Iterator[None]:
    """Temporarily suppress the active matrix unit (answering `{}`) for tl.dot key/route checks.

    Process-wide (not thread-local); nests cleanly by restoring the previous override on exit."""
    from nbxtensor._impl.ops import matrix_units
    prev = matrix_units._OVERRIDE
    matrix_units._OVERRIDE = {}
    try:
        yield
    finally:
        matrix_units._OVERRIDE = prev


def hardware_file() -> Dict[str, Any]:
    """Return the active device-file dictionary (`{}` when none matched)."""
    from nbxtensor._impl.ops._configs import active_vendor_profile
    return active_vendor_profile()


@contextmanager
def bind_hardware_file(file_or_dict, *, exact: bool = True) -> Iterator[Dict[str, Any]]:
    """Temporarily bind a device-file YAML path or dict for autotune ladders, restoring on exit."""
    from pathlib import Path
    import yaml
    from nbxtensor._impl.ops import _configs
    from nbxtensor.ops.autotune_bucket import clear_ladder_cache

    prev = dict(_configs._ACTIVE_PROFILE)
    try:
        if isinstance(file_or_dict, dict):
            cfg = dict(file_or_dict)
        else:
            p = Path(file_or_dict)
            cfg = dict(yaml.safe_load(p.read_text(encoding="utf-8")) or {})
            cfg.setdefault("_vendor", p.parent.name)
            cfg.setdefault("_profile", p.stem)
        if exact:
            cfg["_exact"] = True
        _configs._ACTIVE_PROFILE.clear()
        _configs._ACTIVE_PROFILE.update(cfg)
        clear_ladder_cache()
        yield dict(_configs._ACTIVE_PROFILE)
    finally:
        _configs._ACTIVE_PROFILE.clear()
        _configs._ACTIVE_PROFILE.update(prev)
        clear_ladder_cache()


class SdpaMathBudget(NamedTuple):
    """Chunked math-attention budget applied by the SDPA wrapper on a device."""
    scores_budget_bytes: int
    min_chunk_rows: int
    max_chunks: int


def sdpa_math_budget(device_idx: Optional[int] = None) -> SdpaMathBudget:
    """Return the `(scores_budget_bytes, min_chunk_rows, max_chunks)` budget for `device_idx` under the bound profile."""
    from nbxtensor._impl.ops.attention_wrappers import (
        _sdpa_math_max_chunks,
        _sdpa_math_min_chunk_rows,
        _sdpa_math_scores_budget_bytes_for,
    )
    if device_idx is None:
        from nbxtensor.device import current as _current_device
        idx = int(_current_device())
    else:
        idx = int(device_idx)
    return SdpaMathBudget(
        scores_budget_bytes=int(_sdpa_math_scores_budget_bytes_for(idx)),
        min_chunk_rows=int(_sdpa_math_min_chunk_rows()),
        max_chunks=int(_sdpa_math_max_chunks()),
    )


def __getattr__(name: str):
    """Lazily expose the tile, proxy, chain and axis-slice helpers and the key and split-size functions of `ops`."""
    if name in ("TileBlend", "BroadcastClonePyroxy", "FusionUpsampleProxy", "ChainSentinel", "axis_slices",
                "bucket_of", "tolerance_for", "residual_chain_bands"):
        import importlib
        mapping = {
            "TileBlend": ("nbxtensor._impl.ops.tiles", "TileBlend"),
            "BroadcastClonePyroxy": ("nbxtensor._impl.ops.fused_upsample_conv", "BroadcastClonePyroxy"),
            "FusionUpsampleProxy": ("nbxtensor._impl.ops.fused_upsample_conv", "FusionUpsampleProxy"),
            "ChainSentinel": ("nbxtensor._impl.ops.residual_chain", "ChainSentinel"),
            "axis_slices": ("nbxtensor._impl.ops.axis_slices", None),
            "bucket_of": ("nbxtensor.ops.autotune_bucket", "bucket_of"),
            "tolerance_for": ("nbxtensor.ops.autotune_certified", "tolerance_for"),
            "residual_chain_bands": ("nbxtensor.ops.tiling_sizes", "residual_chain_bands"),
        }
        mod_name, attr = mapping[name]
        mod = importlib.import_module(mod_name)
        return mod if attr is None else getattr(mod, attr)
    raise AttributeError(f"module 'nbxtensor.tuning' has no attribute {name!r}")


def export_ew_proofs(kept_path: Union[str, "os.PathLike[str]"], shipped_path: Union[str, "os.PathLike[str]"]) -> str:
    """Merge kept element-wise tile proofs (`kept_path`) into a shipped proof table (`shipped_path`)."""
    import os
    from nbxtensor._impl.ops.ew_proof import export as _export
    return _export(os.fspath(kept_path), os.fspath(shipped_path))


def _main(argv: Optional[List[str]] = None) -> None:
    import sys
    args = sys.argv[1:] if argv is None else argv
    if len(args) == 3 and args[0] == "export-ew-proofs":
        print(export_ew_proofs(args[1], args[2]))
    else:
        raise SystemExit(
            "usage: python -m nbxtensor.tuning export-ew-proofs <kept ew_tile_proof.json> <shipped path>"
        )


if __name__ == "__main__":
    _main()
