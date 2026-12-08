"""Single private backend seam for executing nbxtensor operations.

Every public operation reaches its implementation through this seam
(`execute` / `get_op`), taking only tensors, shapes, dtypes, and devices.
A future Rust driver backend replaces `TritonBackend` here without changing
any public API or engine caller.
"""
from __future__ import annotations

import importlib
from typing import Any, Callable, Optional, Protocol, runtime_checkable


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

    def _dispatch_fn(self) -> Callable[[str], Optional[Callable[..., Any]]]:
        for mod_name in ("nbxtensor._impl.ops.dispatch", "nbxtensor.ops.dispatch"):
            try:
                mod = importlib.import_module(mod_name)
                return mod.dispatch
            except ModuleNotFoundError:
                continue
        raise NotImplementedError("nbxtensor._impl.backend: no ops.dispatch module available")

    def resolve(self, op_name: str) -> Optional[Callable[..., Any]]:
        """Resolve `op_name` from the Triton op dispatch table."""
        return self._dispatch_fn()(op_name)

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


def execute(op_name: str, *args: Any, **kwargs: Any) -> Any:
    """Execute `op_name` through the active backend seam."""
    return _ACTIVE_BACKEND.execute(op_name, *args, **kwargs)
