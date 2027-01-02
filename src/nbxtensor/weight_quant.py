"""Public functional API for native runtime weight quantization (`QuantizedWeight`, `quantized_linear`, ...)."""
from __future__ import annotations

import json
import logging
import math
import os
import struct
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from nbxtensor.dtype.nbx_dtype import DType, parse_dtype
from nbxtensor.tensor import Tensor

_LOG = logging.getLogger(__name__)

__all__ = [
    "VALID_WEIGHT_QUANT_MODES",
    "QuantizedWeight",
    "dequantize_weight_2d",
    "load_quantized_weight",
    "parse_weight_quant_mode",
    "quantize_weight_2d",
    "quantized_addmm",
    "quantized_linear",
    "quantized_matmul",
    "save_quantized_weight",
]

VALID_WEIGHT_QUANT_MODES = ("none", "int8", "int4", "int4_hadamard")
_FLOAT_DTYPES = (DType.float16, DType.bfloat16, DType.float32)
_NBXQ1_MAGIC = b"NBXQ1"
_NP_DTYPE_BY_NAME = {
    "int8": np.int8,
    "uint8": np.uint8,
    "float16": np.float16,
    "float32": np.float32,
}


def parse_weight_quant_mode(mode: Optional[str]) -> Tuple[str, bool]:
    """Validate and parse weight quantization mode into `(base_mode, hadamard)`."""
    if mode is None or str(mode).strip() == "":
        return "none", False
    norm = str(mode).strip().lower()
    if norm == "none":
        return "none", False
    if norm == "int8":
        return "int8", False
    if norm == "int4":
        return "int4", False
    if norm == "int4_hadamard":
        return "int4", True
    if norm in ("2-bit", "int2"):
        raise ValueError(f"ZERO FALLBACK: 2-bit/int2 weight quantization is not supported ({mode!r})")
    raise ValueError(f"ZERO FALLBACK: unsupported weight quant mode {mode!r}; expected one of {VALID_WEIGHT_QUANT_MODES}")


def _fwht_last_dim_numpy(x: np.ndarray, group_size: int = 64) -> np.ndarray:
    """Apply orthonormal block-`group_size` Walsh-Hadamard transform via O(K log g) butterfly."""
    if group_size <= 0 or (group_size & (group_size - 1)) != 0:
        raise ValueError(f"ZERO FALLBACK: FWHT group_size must be a positive power of 2, got {group_size}")
    if x.shape[-1] % group_size != 0:
        raise ValueError(f"ZERO FALLBACK: last dim {x.shape[-1]} not divisible by FWHT group_size={group_size}")
    orig_shape = x.shape
    y = np.asarray(x, dtype=np.float32).reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size).copy()
    h = 1
    while h < group_size:
        y = y.reshape(*y.shape[:-1], group_size // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = np.stack([a + b, a - b], axis=-2).reshape(*orig_shape[:-1], orig_shape[-1] // group_size, group_size)
        h *= 2
    y *= 1.0 / math.sqrt(float(group_size))
    return y.reshape(orig_shape)


def _is_cpu_tensor(t: Tensor) -> bool:
    """Return True if `t` resides on host CPU rather than a GPU device."""
    return str(getattr(t, "device", "")).startswith("cpu")


def _device_str(t: Tensor) -> str:
    """Return the device string (`cpu` or `<backend>:<idx>`) for `t`."""
    if _is_cpu_tensor(t):
        return "cpu"
    from nbxtensor.backend.runtime import gpu_backend
    return f"{gpu_backend()}:{int(t._device_idx)}"


@dataclass
class QuantizedWeight:
    """Container for quantized 2D weight buffers (`none`, `int8`, or `int4`) on host or device."""

    mode: str
    data: Tensor
    scale: Optional[Tensor]
    orig_shape: Tuple[int, int]
    orig_dtype: DType
    group_size: int = 64
    hadamard: bool = False
    pretransposed: bool = False

    def nbytes_total(self) -> int:
        """Return total byte footprint of `data` plus `scale` buffers."""
        total = int(self.data.numel()) * int(self.data.element_size())
        if self.scale is not None:
            total += int(self.scale.numel()) * int(self.scale.element_size())
        return total

    def to(self, device) -> "QuantizedWeight":
        """Move `data` and `scale` buffers to `device` and return a new `QuantizedWeight`."""
        new_data = self.data.to(device)
        new_scale = self.scale.to(device) if self.scale is not None else None
        return QuantizedWeight(
            mode=self.mode,
            data=new_data,
            scale=new_scale,
            orig_shape=self.orig_shape,
            orig_dtype=self.orig_dtype,
            group_size=self.group_size,
            hadamard=self.hadamard,
            pretransposed=self.pretransposed,
        )

    def with_pretransposed(self, flag: bool = True) -> "QuantizedWeight":
        """Return a `QuantizedWeight` with `pretransposed=flag`, transposing buffers if toggled."""
        target = bool(flag)
        if target == self.pretransposed:
            return self
        if _is_cpu_tensor(self.data):
            new_data = Tensor.from_numpy(np.ascontiguousarray(self.data.numpy().T), device="cpu")
            new_scale = (
                Tensor.from_numpy(np.ascontiguousarray(self.scale.numpy().T), device="cpu")
                if (self.scale is not None and self.scale.ndim == 2) else self.scale
            )
        else:
            new_data = self.data.t().contiguous()
            new_scale = self.scale.t().contiguous() if (self.scale is not None and self.scale.ndim == 2) else self.scale
        return QuantizedWeight(
            mode=self.mode,
            data=new_data,
            scale=new_scale,
            orig_shape=self.orig_shape,
            orig_dtype=self.orig_dtype,
            group_size=self.group_size,
            hadamard=self.hadamard,
            pretransposed=target,
        )


def quantize_weight_2d(
    tensor: Tensor | np.ndarray,
    mode: str = "int8",
    *,
    group_size: int = 64,
    hadamard: bool = False,
) -> QuantizedWeight:
    """Quantize a 2D float weight tensor `[N, K]` into `none`, `int8`, `int4`, or `int4_hadamard`."""
    base_mode, mode_hadamard = parse_weight_quant_mode(mode)
    use_hadamard = bool(hadamard or mode_hadamard)
    if base_mode == "none" and use_hadamard:
        raise ValueError("ZERO FALLBACK: hadamard=True requires int4 mode, got mode=none")
    if base_mode == "int8" and use_hadamard:
        raise ValueError("ZERO FALLBACK: hadamard=True is only supported for int4 mode, got mode=int8")

    if isinstance(tensor, Tensor):
        if tensor.ndim != 2:
            raise ValueError(f"ZERO FALLBACK: quantize_weight_2d expects 2D tensor, got shape {tuple(tensor.shape)}")
        if tensor._dtype not in _FLOAT_DTYPES:
            raise ValueError(
                f"ZERO FALLBACK: quantize_weight_2d requires float16/bfloat16/float32 input, got {tensor._dtype}"
            )
        dev = _device_str(tensor)
        orig_dtype = tensor._dtype
        w_np = (tensor.to(DType.float32) if orig_dtype == DType.bfloat16 else tensor).numpy()
    else:
        w_np = np.asarray(tensor)
        if w_np.ndim != 2:
            raise ValueError(f"ZERO FALLBACK: quantize_weight_2d expects 2D array, got shape {w_np.shape}")
        if w_np.dtype == np.float16:
            orig_dtype = DType.float16
        elif w_np.dtype == np.float32:
            orig_dtype = DType.float32
        else:
            raise ValueError(
                f"ZERO FALLBACK: quantize_weight_2d requires float16 or float32 numpy array, got {w_np.dtype}"
            )
        dev = "cpu"

    n_dim, k_dim = int(w_np.shape[0]), int(w_np.shape[1])
    if base_mode == "none":
        data_t = tensor if isinstance(tensor, Tensor) else Tensor.from_numpy(np.ascontiguousarray(w_np), device=dev)
        return QuantizedWeight(
            mode="none", data=data_t, scale=None, orig_shape=(n_dim, k_dim),
            orig_dtype=orig_dtype, group_size=int(group_size), hadamard=False, pretransposed=False,
        )

    w_f32 = np.asarray(w_np, dtype=np.float32)
    if base_mode == "int8":
        amax = np.max(np.abs(w_f32), axis=-1, keepdims=True)
        scale_np = np.maximum(amax / 127.0, 1e-8).astype(np.float32)
        q_np = np.clip(np.rint(w_f32 / scale_np), -127.0, 127.0).astype(np.int8)
        return QuantizedWeight(
            mode="int8",
            data=Tensor.from_numpy(np.ascontiguousarray(q_np), device=dev),
            scale=Tensor.from_numpy(np.ascontiguousarray(scale_np[:, 0]), device=dev),
            orig_shape=(n_dim, k_dim),
            orig_dtype=orig_dtype,
            group_size=int(group_size),
            hadamard=False,
            pretransposed=False,
        )

    g = int(group_size)
    if k_dim % 2 != 0 or k_dim % g != 0:
        raise ValueError(f"ZERO FALLBACK: K={k_dim} must be divisible by 2 and group_size={g} for int4")
    if use_hadamard:
        w_f32 = _fwht_last_dim_numpy(w_f32, group_size=g)
    w_grp = w_f32.reshape(n_dim, k_dim // g, g)
    amax = np.max(np.abs(w_grp), axis=-1, keepdims=True)
    scale_np = np.maximum(amax / 7.0, 1e-8).astype(np.float32)
    q_signed = np.clip(np.rint(w_grp / scale_np), -8.0, 7.0).astype(np.int8)
    q_u4 = (q_signed + 8).astype(np.uint8).reshape(n_dim, k_dim)
    packed = (q_u4[:, 0::2] | (q_u4[:, 1::2] << 4)).astype(np.uint8)
    return QuantizedWeight(
        mode="int4",
        data=Tensor.from_numpy(np.ascontiguousarray(packed), device=dev),
        scale=Tensor.from_numpy(np.ascontiguousarray(scale_np[:, :, 0]), device=dev),
        orig_shape=(n_dim, k_dim),
        orig_dtype=orig_dtype,
        group_size=g,
        hadamard=use_hadamard,
        pretransposed=False,
    )


def dequantize_weight_2d(qw: QuantizedWeight, *, out_dtype: Optional[DType] = None) -> Tensor:
    """Dequantize a `QuantizedWeight` back into a dense 2D `Tensor`."""
    dt = parse_dtype(out_dtype) if out_dtype is not None else qw.orig_dtype
    if dt not in _FLOAT_DTYPES:
        raise ValueError(f"ZERO FALLBACK: unsupported out_dtype {dt} in dequantize_weight_2d")
    if qw.mode == "none":
        return qw.data.to(dt) if qw.data._dtype != dt else qw.data

    if not _is_cpu_tensor(qw.data):
        from nbxtensor._impl.ops.weight_quant import dequantize_weight_gpu, fwht_last_dim_gpu
        # a rotated weight is turned back in float32 and rounded to `dt` once: the inverse transform sums `group_size`
        # codes, and a half-precision input would carry their rounding into every element of the group
        out = dequantize_weight_gpu(
            qw.data, qw.scale, qw.mode, qw.orig_shape, qw.group_size, qw.pretransposed,
            DType.float32 if qw.hadamard else dt,
        )
        if qw.hadamard:
            out = fwht_last_dim_gpu(out.t().contiguous() if qw.pretransposed else out, group_size=qw.group_size)
            if qw.pretransposed:
                out = out.t().contiguous()
            if dt != DType.float32:
                out = out.to(dt)
        return out

    if dt not in (DType.float16, DType.float32):
        raise ValueError(f"ZERO FALLBACK: host CPU dequantize_weight_2d does not support {dt} (no native numpy dtype)")

    n_dim, k_dim = qw.orig_shape
    d_np = qw.data.numpy()
    s_np = qw.scale.numpy()
    if qw.pretransposed:
        d_np = d_np.T
        if s_np.ndim == 2:
            s_np = s_np.T
    if qw.mode == "int8":
        rec = d_np.astype(np.float32) * s_np[:, None]
    elif qw.mode == "int4":
        pk = d_np.astype(np.int32)
        lo = ((pk & 15) - 8).astype(np.float32)
        hi = (((pk >> 4) & 15) - 8).astype(np.float32)
        unpacked = np.stack([lo, hi], axis=-1).reshape(n_dim, k_dim // qw.group_size, qw.group_size)
        rec = (unpacked * s_np[:, :, None]).reshape(n_dim, k_dim)
        if qw.hadamard:
            rec = _fwht_last_dim_numpy(rec, group_size=qw.group_size)
    else:
        raise ValueError(f"ZERO FALLBACK: unsupported mode {qw.mode!r}")

    np_dt = np.float16 if dt == DType.float16 else np.float32
    out_np = rec.T.astype(np_dt) if qw.pretransposed else rec.astype(np_dt)
    return Tensor.from_numpy(np.ascontiguousarray(out_np), device="cpu")


def _require_same_device_family(x: Tensor, other: Tensor, role: str) -> None:
    """Refuse mixed host-CPU / GPU operands explicitly with ZERO FALLBACK."""
    if _is_cpu_tensor(x) != _is_cpu_tensor(other):
        raise ValueError(
            f"ZERO FALLBACK: device mismatch between activation ({_device_str(x)}) and {role} ({_device_str(other)})"
        )


def quantized_linear(x: Tensor, weight: QuantizedWeight | Tensor, bias: Optional[Tensor] = None) -> Tensor:
    """Compute `x @ weight.T (+ bias)` using native quantized weight kernels on GPU."""
    from nbxtensor.functional.linear import matmul as _matmul

    if not isinstance(weight, QuantizedWeight):
        _require_same_device_family(x, weight, "weight")
        if bias is not None:
            _require_same_device_family(x, bias, "bias")
        out = _matmul(x, weight.t())
        return out + bias if bias is not None else out

    _require_same_device_family(x, weight.data, "weight")
    if bias is not None:
        _require_same_device_family(x, bias, "bias")

    if weight.mode == "none":
        w_t = weight.data if weight.pretransposed else weight.data.t()
        out = _matmul(x, w_t)
        return out + bias if bias is not None else out

    x_shape = tuple(int(d) for d in x.shape)
    k_dim = x_shape[-1]
    m_dim = int(x.numel()) // k_dim
    x_2d = x.reshape(m_dim, k_dim)

    if not _is_cpu_tensor(x_2d):
        from nbxtensor._impl.ops.weight_quant import quantized_matmul_gpu
        out_2d = quantized_matmul_gpu(
            x_2d, weight.data, weight.scale, weight.mode,
            weight.orig_shape, weight.group_size, weight.hadamard, weight.pretransposed,
        )
        out = out_2d.reshape(*x_shape[:-1], int(weight.orig_shape[0]))
        if bias is not None:
            out = out + bias
        return out

    if x._dtype not in (DType.float16, DType.float32):
        raise ValueError(f"ZERO FALLBACK: host CPU quantized_linear does not support activation dtype {x._dtype}")
    x_np = x_2d.numpy().astype(np.float32)
    if weight.hadamard:
        x_np = _fwht_last_dim_numpy(x_np, group_size=weight.group_size)
    qw_no_unrot = QuantizedWeight(
        mode=weight.mode, data=weight.data, scale=weight.scale,
        orig_shape=weight.orig_shape, orig_dtype=DType.float32,
        group_size=weight.group_size, hadamard=False, pretransposed=weight.pretransposed,
    )
    w_np = dequantize_weight_2d(qw_no_unrot, out_dtype=DType.float32).numpy()
    res_np = (x_np @ w_np) if weight.pretransposed else (x_np @ w_np.T)
    if bias is not None:
        res_np = res_np + bias.numpy().astype(np.float32)
    np_dt = np.float16 if x._dtype == DType.float16 else np.float32
    return Tensor.from_numpy(
        np.ascontiguousarray(res_np.reshape(*x_shape[:-1], int(weight.orig_shape[0])).astype(np_dt)),
        device="cpu",
    )


def quantized_matmul(a: Tensor, b: QuantizedWeight | Tensor) -> Tensor:
    """Compute matrix product `a @ b` where `b` may be a `QuantizedWeight` (pretransposed or `[N, K]`)."""
    from nbxtensor.functional.linear import matmul as _matmul

    if not isinstance(b, QuantizedWeight):
        _require_same_device_family(a, b, "weight")
        return _matmul(a, b)
    _require_same_device_family(a, b.data, "weight")
    if b.mode == "none":
        b_mat = b.data if b.pretransposed else b.data.t()
        return _matmul(a, b_mat)
    return quantized_linear(a, b, bias=None)


def quantized_addmm(bias: Tensor, a: Tensor, b: QuantizedWeight | Tensor) -> Tensor:
    """Compute `bias + a @ b`, `b` read as `quantized_matmul` reads it: a dense `[K, N]` Tensor, or a `QuantizedWeight`
    (pretransposed or `[N, K]`)."""
    if not isinstance(b, QuantizedWeight):
        _require_same_device_family(a, bias, "bias")
        return quantized_matmul(a, b) + bias
    return quantized_linear(a, b, bias=bias)


def save_quantized_weight(qw: QuantizedWeight, path: str | Path) -> Path:
    """Serialize a `QuantizedWeight` atomically in NBXQ1 binary format using `.numpy().tobytes()`."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data_raw = np.ascontiguousarray(qw.data.numpy()).tobytes()
    scale_raw = np.ascontiguousarray(qw.scale.numpy()).tobytes() if qw.scale is not None else b""
    header = {
        "mode": qw.mode,
        "orig_shape": list(qw.orig_shape),
        "orig_dtype": qw.orig_dtype.name,
        "group_size": int(qw.group_size),
        "hadamard": bool(qw.hadamard),
        "pretransposed": bool(qw.pretransposed),
        "data_shape": [int(d) for d in qw.data.shape],
        "data_dtype": qw.data._dtype.name,
        "data_nbytes": len(data_raw),
        "scale_shape": [int(d) for d in qw.scale.shape] if qw.scale is not None else None,
        "scale_dtype": qw.scale._dtype.name if qw.scale is not None else None,
        "scale_nbytes": len(scale_raw),
    }
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    tmp_path = out_path.with_name(f"{out_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp_path, "wb") as fh:
            fh.write(_NBXQ1_MAGIC)
            fh.write(struct.pack("<I", len(hdr_bytes)))
            fh.write(hdr_bytes)
            fh.write(data_raw)
            if scale_raw:
                fh.write(scale_raw)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError as exc:
                _LOG.warning("Failed to remove temporary NBXQ1 file %s: %s", tmp_path, exc)
    return out_path


def load_quantized_weight(path: str | Path, *, device: str = "cpu") -> QuantizedWeight:
    """Deserialize an NBXQ1 binary file into a `QuantizedWeight` on `device`."""
    in_path = Path(path)
    with open(in_path, "rb") as fh:
        magic = fh.read(len(_NBXQ1_MAGIC))
        if magic != _NBXQ1_MAGIC:
            raise ValueError(f"ZERO FALLBACK: invalid NBXQ1 magic in {in_path}: {magic!r}")
        hdr_len_raw = fh.read(4)
        if len(hdr_len_raw) != 4:
            raise ValueError(f"ZERO FALLBACK: truncated NBXQ1 header length in {in_path}")
        (hdr_len,) = struct.unpack("<I", hdr_len_raw)
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        data_nbytes = int(hdr["data_nbytes"])
        scale_nbytes = int(hdr["scale_nbytes"])
        data_raw = fh.read(data_nbytes)
        scale_raw = fh.read(scale_nbytes) if scale_nbytes > 0 else b""
        if len(data_raw) != data_nbytes or len(scale_raw) != scale_nbytes:
            raise ValueError(f"ZERO FALLBACK: truncated NBXQ1 payload in {in_path}")

    data_dt_name = hdr["data_dtype"]
    data_np_dt = _NP_DTYPE_BY_NAME.get(data_dt_name)
    if data_np_dt is None:
        raise ValueError(f"ZERO FALLBACK: unsupported NBXQ1 data_dtype {data_dt_name!r}")
    data_np = np.frombuffer(data_raw, dtype=data_np_dt).reshape(tuple(int(d) for d in hdr["data_shape"])).copy()
    data_t = Tensor.from_numpy(data_np, device=device)

    scale_t = None
    if hdr.get("scale_shape") is not None:
        scale_dt_name = hdr["scale_dtype"]
        scale_np_dt = _NP_DTYPE_BY_NAME.get(scale_dt_name)
        if scale_np_dt is None:
            raise ValueError(f"ZERO FALLBACK: unsupported NBXQ1 scale_dtype {scale_dt_name!r}")
        scale_np = np.frombuffer(scale_raw, dtype=scale_np_dt).reshape(tuple(int(d) for d in hdr["scale_shape"])).copy()
        scale_t = Tensor.from_numpy(scale_np, device=device)

    return QuantizedWeight(
        mode=str(hdr["mode"]),
        data=data_t,
        scale=scale_t,
        orig_shape=(int(hdr["orig_shape"][0]), int(hdr["orig_shape"][1])),
        orig_dtype=parse_dtype(hdr["orig_dtype"]),
        group_size=int(hdr["group_size"]),
        hadamard=bool(hdr["hadamard"]),
        pretransposed=bool(hdr["pretransposed"]),
    )
