"""CI ratchet ensuring owned nbxtensor public contracts name no CUDA or Triton terms.

Covers the host, device, memory, I/O, random, terminal, interop, inspection, and
profile modules via AST inspection so it runs on any host without a GPU.
The OFFENDERS set shrinks only: new leaks fail CI, and coordinated renames with
ops/ and the engine must remove the corresponding entry from OFFENDERS.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

FORBIDDEN = re.compile(r"(cuda|triton)", re.IGNORECASE)

# Coordinated renames shared with ops/ and the engine; shrinks only.
OFFENDERS = {
    "nbxtensor.memory.allocator:DeviceAllocator.malloc_cuda",
    "nbxtensor.memory.allocator:DeviceAllocator.free_cuda",
    "nbxtensor.memory.allocator:DeviceAllocator.memset_cuda",
    "nbxtensor.memory.allocator:DeviceAllocator.ensure_triton_device",
    "nbxtensor.memory.paged_kv:PagedTritonKVCache",
}


def _owned_modules() -> list[tuple[str, Path]]:
    root = Path(__file__).resolve().parents[1] / "src" / "nbxtensor"
    out: list[tuple[str, Path]] = []
    for sub in ("memory", "io", "random", "interop"):
        sub_dir = root / sub
        if sub_dir.exists():
            for path in sorted(sub_dir.glob("*.py")):
                if not path.name.startswith("_"):
                    out.append((f"nbxtensor.{sub}.{path.stem}", path))
    for name in ("device.py", "terminal.py", "inspection.py", "host.py", "profile.py"):
        path = root / name
        if path.exists():
            out.append((f"nbxtensor.{path.stem}", path))
    return out


def _check_callable(mod: str, qual: str, node: ast.FunctionDef | ast.AsyncFunctionDef, found: set[str]) -> None:
    if FORBIDDEN.search(node.name):
        found.add(f"{mod}:{qual}")
    for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs:
        if FORBIDDEN.search(arg.arg):
            found.add(f"{mod}:{qual}({arg.arg})")
    defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
    for default in defaults:
        if FORBIDDEN.search(ast.unparse(default)):
            found.add(f"{mod}:{qual}={ast.unparse(default)}")


def _scan_owned_contract_leaks() -> set[str]:
    found: set[str] = set()
    for mod, path in _owned_modules():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not node.name.startswith("_"):
                    _check_callable(mod, node.name, node, found)
            elif isinstance(node, ast.ClassDef):
                if node.name.startswith("_"):
                    continue
                if FORBIDDEN.search(node.name):
                    found.add(f"{mod}:{node.name}")
                for item in node.body:
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not item.name.startswith("_"):
                        _check_callable(mod, f"{node.name}.{item.name}", item, found)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and not target.id.startswith("_") and FORBIDDEN.search(target.id):
                        found.add(f"{mod}:{target.id}")
    return found


def test_no_new_cuda_or_triton_in_owned_public_contracts() -> None:
    """Public symbols, arguments, and defaults in owned modules must not leak CUDA or Triton."""
    found = _scan_owned_contract_leaks()
    new_leaks = found - OFFENDERS
    stale = OFFENDERS - found
    assert not new_leaks, f"New CUDA/Triton terms in owned public contracts: {sorted(new_leaks)}"
    assert not stale, f"Remove resolved entries from OFFENDERS: {sorted(stale)}"
