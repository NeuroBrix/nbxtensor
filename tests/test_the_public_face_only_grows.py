"""The public face is what API.md documents (DESIGN rule 10): the names at the top level and in each namespace's
`__all__`. The face only grows: a name recorded in `_public_face.json` never leaves it (a removal is a version's
decision, made by editing that file in the same change). Every face name carries a docstring, is written in a fenced
code block of docs/API.md (a signature or an example), and is named by a test. That a name
exported by any other public module is documented is `test_every_exported_name_is_documented.py`."""
import importlib
import inspect
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RECORDED = json.loads((ROOT / "tests" / "_public_face.json").read_text())
FACES = ["nbxtensor", "nbxtensor.functional", "nbxtensor.nn.functional", "nbxtensor.linalg", "nbxtensor.memory",
         "nbxtensor.dtype", "nbxtensor.random", "nbxtensor.io", "nbxtensor.quant", "nbxtensor.interop",
         "nbxtensor.tuning", "nbxtensor.audio", "nbxtensor.vision", "nbxtensor.host_ops"]
NAMESPACES = {"linalg", "nn", "random"}           # the top level's sub-namespaces, documented as namespaces


def face(module_name):
    module = importlib.import_module(module_name)
    names = list(getattr(module, "__all__"))
    return [n for n in names if not (module_name == "nbxtensor" and n in NAMESPACES)]


def code_words():
    text = (ROOT / "docs" / "API.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```[a-z]*\n(.*?)```", text, flags=re.S)
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", "\n".join(blocks)))


def test_the_recorded_faces_are_the_faces_tested():
    assert sorted(RECORDED) == sorted(FACES)


@pytest.mark.parametrize("module_name", FACES)
def test_no_recorded_name_leaves_the_face(module_name):
    gone = sorted(set(RECORDED[module_name]) - set(face(module_name)))
    assert not gone, f"{module_name} lost {gone}: a removal edits tests/_public_face.json in the same change"


@pytest.mark.parametrize("module_name", FACES)
def test_every_face_name_is_documented_and_tested(module_name):
    module = importlib.import_module(module_name)
    words = code_words()
    tests = set()
    for path in (ROOT / "tests").glob("*.py"):
        if path.name != Path(__file__).name:
            tests |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", path.read_text(errors="replace")))
    undocumented = [n for n in face(module_name) if not inspect.getdoc(getattr(module, n))]
    not_in_api = [n for n in face(module_name) if n not in words]
    untested = [n for n in face(module_name) if n not in tests]
    assert not undocumented, f"{module_name}: no docstring for {undocumented}"
    assert not not_in_api, f"{module_name}: not in a code block of docs/API.md: {not_in_api}"
    assert not untested, f"{module_name}: no test names {untested}"
