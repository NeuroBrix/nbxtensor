"""A kernel's identity: a stable name it declares once, never the module its code lives in (card 1959).

Every key, record and file the library writes about a kernel (its autotune key, its certificates, the census of the
keys a model asks for) is built from this name. Moving a kernel's code, or porting it to another language, then
touches no data.

    @kernel_identity("softmax.forward")
    @triton.jit
    def softmax_forward_kernel(...): ...

The decorator goes on the innermost jit function, under any autotune or heuristics wrapper; `name_of` sees through
those wrappers. A name is dotted and lowercase, its family first then its variant, and names no backend, vendor or
code location (`RULE`, `FORBIDDEN`). It depends on nothing else in the library.
"""
from __future__ import annotations

import re
from typing import Dict, Tuple

__all__ = ["kernel_identity", "name_of", "kernel", "names", "legacy_paths", "REGISTRY", "RULE", "FORBIDDEN",
           "KernelNameRefused", "KernelNameTaken", "KernelNameMissing"]

RULE = re.compile(r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")
FORBIDDEN: Tuple[str, ...] = ("cuda", "triton", "hip", "rocm", "metal", "apple", "nbx", "ops", "kernel")

REGISTRY: Dict[str, object] = {}        # name -> the jit function declared under it


class KernelNameRefused(ValueError):
    """A declared kernel name breaks the naming rule."""


class KernelNameTaken(ValueError):
    """Two kernels declared one name."""


class KernelNameMissing(LookupError):
    """A kernel was asked its name and declares none."""


def _where(fn) -> str:
    inner = getattr(fn, "fn", fn)
    return f"{getattr(inner, '__module__', '?')}.{getattr(inner, '__qualname__', getattr(inner, '__name__', '?'))}"


def _check(name: str) -> None:
    if not isinstance(name, str) or not RULE.match(name):
        raise KernelNameRefused(f"kernel name {name!r}: dotted lowercase words, family first then variant "
                                f"({RULE.pattern})")
    words = [w for w in re.split(r"[._]", name) if w]
    bad = sorted(set(words) & set(FORBIDDEN))
    if bad:
        raise KernelNameRefused(f"kernel name {name!r} names {', '.join(bad)}: a name says what the kernel computes, "
                                "never a backend, a vendor or where its code lives")


def kernel_identity(name: str):
    """Declare the stable name of the jit function this decorates; a malformed or taken name is refused at import."""
    _check(name)

    def declare(fn):
        held = REGISTRY.get(name)
        if held is not None and held is not fn:
            raise KernelNameTaken(f"kernel name {name!r} is declared by {_where(held)} and again by {_where(fn)}")
        fn.__kernel_name__ = name
        REGISTRY[name] = fn
        return fn

    return declare


def name_of(kernel) -> str:
    """The stable name a kernel declared, through autotune and heuristics wrappers; an undeclared kernel is refused
    by name, never answered with its module path."""
    k = kernel
    for _ in range(8):                  # a wrapper holds the function it wraps in `fn`
        name = getattr(k, "__dict__", {}).get("__kernel_name__")
        if name is not None:
            return name
        if not hasattr(k, "fn"):
            break
        k = k.fn
    raise KernelNameMissing(f"{_where(kernel)} declares no kernel name: put @kernel_identity(\"family.variant\") on "
                            "its jit function")


def kernel(name: str):
    """The jit function declared under `name`."""
    try:
        return REGISTRY[name]
    except KeyError:
        raise KernelNameMissing(f"no kernel is declared under {name!r} in this process") from None


def names() -> Tuple[str, ...]:
    """Every name declared in this process, sorted."""
    return tuple(sorted(REGISTRY))


def legacy_paths() -> Dict[str, str]:
    """{the module path data recorded a kernel under before stable names: its name}: each declared function's own
    path, and the path of every module attribute wrapping one (a tuner bound under another name recorded that name).
    A transition tool for the one data rewrite; it leaves with that rewrite (ORCH 08/12)."""
    import sys
    paths = {_where(fn): name for name, fn in REGISTRY.items()}
    for module_name, module in list(sys.modules.items()):
        if module is None or not module_name.startswith("nbxtensor."):
            continue
        for attr, obj in list(vars(module).items()):
            if hasattr(obj, "fn"):
                try:
                    paths.setdefault(f"{module_name}.{attr}", name_of(obj))
                except KernelNameMissing:
                    pass
    return paths
