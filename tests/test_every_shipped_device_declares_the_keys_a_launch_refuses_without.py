"""Every device file the library ships declares every key a launch REFUSES without.

A key read from the device profile and refused by name when absent (`raise` on a missing value) stops a run on a
card whose file lacks it: `serve --triton` on an RTX 4070 (ada) refused "the hardware profile declares no
`autotune_screen_max_bytes`" (issue #34; that key now resolves to the library's policy where no file states it). No
card is ever refused for a value we can source, so the walk below reads the refused keys from the library's own source (an assignment from `active_vendor_profile().get("<key>")` whose
`None`/falsy branch raises) and fails on any shipped file that lacks one. A new refused key is found without a list
to keep up to date.

What this test would do if the code were wrong: a shipped device file without a refused key, or a scan that no
longer sees the refusals it is built on — RED."""
import ast
from pathlib import Path

import yaml

import nbxtensor

PACKAGE = Path(nbxtensor.__file__).resolve().parent
DEVICES = PACKAGE / "backend" / "devices"


def _profile_get_key(node):
    """`active_vendor_profile().get("<key>")` -> "<key>", else None."""
    if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get"):
        return None
    owner = node.func.value
    if not (isinstance(owner, ast.Call) and isinstance(owner.func, ast.Name)
            and owner.func.id == "active_vendor_profile"):
        return None
    if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
        return node.args[0].value
    return None


def _tests_absence_of(test, name):
    """`name is None` or `not name`."""
    if isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == name:
        return any(isinstance(op, ast.Is) for op in test.ops) and all(
            isinstance(c, ast.Constant) and c.value is None for c in test.comparators)
    return (isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
            and isinstance(test.operand, ast.Name) and test.operand.id == name)


def refused_keys():
    """{key: "file:line"} of every profile key a function raises without."""
    found = {}
    for path in sorted(PACKAGE.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for fn in (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))):
            read = {}
            for node in ast.walk(fn):
                if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                    key = _profile_get_key(node.value)
                    if key:
                        read[node.targets[0].id] = (key, node.lineno)
            for node in ast.walk(fn):
                if not isinstance(node, ast.If):
                    continue
                for name, (key, line) in read.items():
                    if _tests_absence_of(node.test, name) and any(isinstance(s, ast.Raise) for s in node.body):
                        found.setdefault(key, f"{path.relative_to(PACKAGE)}:{line}")
    return found


def shipped_device_files():
    from nbxtensor.backend.device_files import UNBOUND
    # the generic entry (read only when no device file is in force) is not a device file
    return sorted(p for p in DEVICES.rglob("*.yml") if p != UNBOUND)


def test_the_scan_sees_the_screen_refusal_it_is_built_on():
    keys = refused_keys()
    assert "autotune_screen_rtol" in keys, keys


def test_every_shipped_device_file_declares_every_refused_key():
    keys = refused_keys()
    files = shipped_device_files()
    assert files, f"no device file under {DEVICES}"
    missing = []
    for path in files:
        profile = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        for key, where in sorted(keys.items()):
            if profile.get(key) in (None, {}, []):
                missing.append(f"{path.relative_to(DEVICES)}: {key} (refused at {where})")
    assert not missing, "shipped device files without a key a launch refuses without:\n  " + "\n  ".join(missing)


#: The settings a launch reads with a meaning for their ABSENCE (no cap, unbounded, no floor): a file that leaves one
#: out runs differently from the classes that state it. Every NVIDIA file states each, with its source beside it.
NVIDIA_STATES = (
    ("pipelining", "max_num_stages"),
    ("memory", "sdpa_math_max_scores_bytes"),
    ("memory", "sdpa_math_min_chunk_rows"),
    ("memory", "alloc_pool_parked_cap_fraction"),
)


def _value(profile, path):
    node = profile
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None
        node = node[key]
    return node


def test_every_nvidia_device_file_states_what_a_launch_reads_by_its_absence():
    files = sorted((DEVICES / "nvidia").glob("*.yml"))
    assert files, f"no NVIDIA device file under {DEVICES}"
    missing = [f"{path.name}: {'.'.join(key)}" for path in files
               for key in NVIDIA_STATES if _value(yaml.safe_load(path.read_text(encoding="utf-8")) or {}, key) is None]
    assert not missing, "NVIDIA device files leaving a setting to its absence:\n  " + "\n  ".join(missing)


#: NVIDIA architectures no card of ours has run: no hand table of flash tiles, so the flash kernel takes the
#: certified path (tiles pruned by the compiler's shared memory). Each file says why, in one marked comment.
UNRUN_NVIDIA = ("ada", "turing", "pascal", "maxwell", "blackwell", "blackwell_consumer")


def test_an_architecture_never_run_takes_the_certified_flash_path_and_says_why():
    for arch in UNRUN_NVIDIA:
        path = DEVICES / "nvidia" / f"{arch}.yml"
        text = path.read_text(encoding="utf-8")
        assert "sdpa_thresholds" not in (yaml.safe_load(text) or {}), f"{path.name}: a hand table of unmeasured tiles"
        assert "# sdpa_thresholds: absent on purpose" in text, f"{path.name}: no note saying why it has no table"
