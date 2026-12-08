"""Single private backend seam for executing nbxtensor operations.

Every public operation reaches its implementation through this seam
(`execute` / `get_op`), taking only tensors, shapes, dtypes, and devices.
A future Rust driver backend replaces `TritonBackend` here without changing
any public API or engine caller.
"""
from __future__ import annotations

from dataclasses import dataclass
import importlib
from typing import Any, Callable, Dict, Optional, Protocol, Tuple, runtime_checkable


@dataclass(frozen=True)
class TensorDesc:
    """Plain-data FFI tensor descriptor mapped one-to-one by a Rust driver backend."""

    ptr: int
    shape: Tuple[int, ...]
    strides: Tuple[int, ...]
    dtype: str
    device: str


def describe_tensor(tensor: Any) -> TensorDesc:
    """Extract plain FFI data (ptr, shape, strides, dtype, device) from a Tensor-like object."""
    ptr = int(getattr(tensor, "data_ptr")() if callable(getattr(tensor, "data_ptr", None)) else getattr(tensor, "ptr", 0))
    shape = tuple(int(s) for s in getattr(tensor, "shape", ()))
    strides_attr = getattr(tensor, "stride", None)
    strides = tuple(int(s) for s in (strides_attr() if callable(strides_attr) else getattr(tensor, "strides", ())))
    dt = getattr(tensor, "nbx_dtype", None) or getattr(tensor, "dtype", "")
    dtype = getattr(dt, "name", str(dt))
    device = str(getattr(tensor, "device", ""))
    return TensorDesc(ptr=ptr, shape=shape, strides=strides, dtype=dtype, device=device)


@runtime_checkable
class BackendDriver(Protocol):
    """Contract every execution backend implements behind the public API."""

    name: str

    def resolve(self, op_name: str) -> Optional[Callable[..., Any]]:
        """Return the callable implementing `op_name`, or None if unsupported."""
        ...

    def execute(self, op_name: str, *args: Any, **kwargs: Any) -> Any:
        """Execute `op_name` with public tensor/shape/dtype/device arguments."""
        ...


class TritonBackend:
    """Default Python/Triton backend adapter over nbxtensor's kernel wrappers."""

    name = "triton"

    def __init__(self) -> None:
        self._dispatch: Optional[Callable[[str], Optional[Callable[..., Any]]]] = None
        self._resolved: Dict[str, Optional[Callable[..., Any]]] = {}

    def _dispatch_fn(self) -> Callable[[str], Optional[Callable[..., Any]]]:
        if self._dispatch is not None:
            return self._dispatch
        try:
            mod = importlib.import_module("nbxtensor._impl.ops.dispatch")
            self._dispatch = mod.dispatch
            return self._dispatch
        except ModuleNotFoundError as exc:
            raise NotImplementedError("nbxtensor._impl.backend: no _impl.ops.dispatch module available") from exc

    def _special_op(self, op_name: str) -> Optional[Callable[..., Any]]:
        if op_name == "fused_moe":
            return importlib.import_module("nbxtensor._impl.ops.moe_fused").fused_moe
        if op_name == "tiled_conv2d":
            return importlib.import_module("nbxtensor._impl.ops.fused_upsample_conv").tiled_conv2d
        if op_name == "tiled_upsample_conv2d":
            return importlib.import_module("nbxtensor._impl.ops.fused_upsample_conv").tiled_upsample_conv2d
        if op_name == "normalize":
            def _normalize(x, p: float = 2.0, dim: int = 1, eps: float = 1e-12):
                import numpy as np
                if isinstance(x, np.ndarray):
                    if p == 2.0 and dim == -1:
                        return importlib.import_module("nbxtensor._impl.ops.embedding_pool").l2_normalize(x)
                norm = importlib.import_module("nbxtensor._impl.ops.norm_wrappers").vector_norm_wrapper(
                    x, ord=p, dim=dim, keepdim=True
                )
                denom = self.execute("clamp", norm, min_val=eps)
                return self.execute("div", x, denom)
            return _normalize
        return None

    def resolve(self, op_name: str) -> Optional[Callable[..., Any]]:
        """Resolve `op_name` from the active op dispatch table."""
        if op_name in self._resolved:
            return self._resolved[op_name]
        fn = self._dispatch_fn()(op_name)
        if fn is None:
            fn = self._special_op(op_name)
        self._resolved[op_name] = fn
        return fn

    def execute(self, op_name: str, *args: Any, **kwargs: Any) -> Any:
        """Execute `op_name` through the Triton op dispatch table."""
        fn = self.resolve(op_name)
        if fn is None:
            from nbxtensor.errors import NotOnThisBackend
            raise NotOnThisBackend(f"nbxtensor: {op_name!r} is not implemented on backend {self.name!r}")
        return fn(*args, **kwargs)


_ACTIVE_BACKEND: BackendDriver = TritonBackend()


def get_backend() -> BackendDriver:
    """Return the active backend driver."""
    return _ACTIVE_BACKEND


def set_backend(backend: BackendDriver) -> BackendDriver:
    """Swap the active backend driver and return the previous one."""
    global _ACTIVE_BACKEND
    prev = _ACTIVE_BACKEND
    _ACTIVE_BACKEND = backend
    return prev


def get_op(op_name: str) -> Callable[..., Any]:
    """Return a callable executing `op_name` through the active backend seam."""
    fn = _ACTIVE_BACKEND.resolve(op_name)
    if fn is None:
        from nbxtensor.errors import NotOnThisBackend
        raise NotOnThisBackend(f"nbxtensor: {op_name!r} is not implemented on backend {_ACTIVE_BACKEND.name!r}")
    return fn


def resolve_op(op_name: str) -> Optional[Callable[..., Any]]:
    """Resolve `op_name` through the active backend seam, returning None if unsupported."""
    return _ACTIVE_BACKEND.resolve(op_name)


def execute(op_name: str, *args: Any, **kwargs: Any) -> Any:
    """Execute `op_name` through the active backend seam."""
    return _ACTIVE_BACKEND.execute(op_name, *args, **kwargs)
