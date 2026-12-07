"""A package's public names resolved at first use: `import nbxtensor.<package>` opens no runtime, and the name is read
from the module that defines it the first time it is asked for (PEP 562)."""
from __future__ import annotations

import importlib
from typing import Callable, Dict


def attach(package: str, names: Dict[str, str], namespace: dict) -> Callable[[str], object]:
    """The `__getattr__` of `package`: each of `names` ({name: defining module}) imported on first use and kept in
    `namespace` (the package's globals); any other name refused as Python refuses it."""
    def __getattr__(name: str):
        if name not in names:
            raise AttributeError(f"module {package!r} has no attribute {name!r}")
        value = getattr(importlib.import_module(names[name]), name)
        namespace[name] = value
        return value
    return __getattr__
