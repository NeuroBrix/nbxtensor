"""A public exception has ONE home, `nbxtensor.errors`: no module of the library defines a
class of the same name beside it. Two definitions are two classes: the library raising its own copy would slip past a
user's `except nbxtensor.errors.<Name>`.

What it would do if the claim were wrong: a second `class <Name>` anywhere under src, or a raise site whose class is
not the one in errors — red, naming the file."""
import ast
from pathlib import Path

import pytest

import nbxtensor.errors as errors

SRC = Path(__file__).resolve().parents[1] / "src" / "nbxtensor"
PUBLIC = [n for n in errors.__all__ if isinstance(getattr(errors, n), type) and issubclass(getattr(errors, n), BaseException)]


def _classes_named(names):
    found = {}
    for path in SRC.rglob("*.py"):
        if path.name == "errors.py" and path.parent == SRC:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ClassDef) and node.name in names:
                found.setdefault(node.name, []).append(f"{path.relative_to(SRC)}:{node.lineno}")
    return found


def test_no_public_exception_is_defined_twice():
    twice = _classes_named(set(PUBLIC))
    assert not twice, f"defined beside nbxtensor.errors: {twice}"


@pytest.mark.parametrize("module, name", [("nbxtensor._impl.ops.ew_proof_child", "ProofCouldNotRun"),
                                          ("nbxtensor._impl.ops.ew_proof_child", "DeviceFault"),
                                          ("nbxtensor._impl.ops.ew_proof", "TileUnproven"),
                                          ("nbxtensor._impl.ops.ew_synthetic", "NotSynthesisable"),
                                          ("nbxtensor._impl.ops.ew_synthetic", "WideNotProvable"),
                                          ("nbxtensor.ops.autotune_certified", "KeyNotCertified"),
                                          ("nbxtensor.ops.autotune_certified", "UnreadableKey"),
                                          ("nbxtensor.ops.autotune_harness", "KeyTooLargeForClass")])
def test_the_library_raises_the_class_a_user_catches(module, name):
    import importlib
    assert getattr(importlib.import_module(module), name) is getattr(errors, name)


def test_a_wide_form_that_cannot_be_proven_is_a_launch_that_cannot_be_synthesised():
    """The proof catches every launch it cannot synthesise, the wide form included (`ew_proof.prove`)."""
    assert issubclass(errors.WideNotProvable, errors.NotSynthesisable)
