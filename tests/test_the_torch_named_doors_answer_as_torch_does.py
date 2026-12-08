"""The torch-named doors (`nbxtensor.add`, `nbxtensor.matmul`, `nbxtensor.nn.functional.gelu`, ...) take torch's
arguments and give torch's answers: each case of tests/_lot4_door_cases.py is evaluated here with nbxtensor on the
device and compared with torch 2.14.0's answer on the CPU (tests/_lot4_door_goldens.json, recorded once by
tools/record_the_door_goldens.py: the suite stays torch-free). Exact for integers, booleans and moves of
entries; floats within 2e-5 relative, 2e-6 absolute (a device's transcendental functions round in the last place where
the CPU's do; a wrong argument mapping is off by far more). Every door is also one call of the op map entry it names,
so it computes what that op computes, bit for bit (`test_each_door_is_its_op`)."""
import inspect
import json
import re
from pathlib import Path

import numpy as np
import pytest

import nbxtensor
import nbxtensor.nn.functional as NF
from _lot4_door_cases import CASES, exact, inputs

GOLD = json.loads((Path(__file__).parent / "_lot4_door_goldens.json").read_text())
assert GOLD["torch"].startswith("2.14.0"), GOLD["torch"]


def _host(value):
    if isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, tuple) and all(isinstance(v, int) for v in value):
        return {"shape_of": list(value)}
    if isinstance(value, (tuple, list)):
        return [_host(v) for v in value]
    arr = value.numpy()
    return {"dtype": str(arr.dtype), "shape": list(arr.shape), "data": arr.reshape(-1).tolist()}


def _same(got, want, strict: bool, where: str):
    if isinstance(want, list):
        assert isinstance(got, list) and len(got) == len(want), f"{where}: {len(got)} answers, torch {len(want)}"
        for i, (g, w) in enumerate(zip(got, want)):
            _same(g, w, strict, f"{where}[{i}]")
        return
    if not isinstance(want, dict) or "shape_of" in want:
        assert got == want, f"{where}: {got!r} != torch {want!r}"
        return
    assert got["shape"] == want["shape"], f"{where}: shape {got['shape']} != torch {want['shape']}"
    assert got["dtype"] == want["dtype"], f"{where}: dtype {got['dtype']} != torch {want['dtype']}"
    g, w = np.asarray(got["data"]), np.asarray(want["data"])
    if strict or w.dtype.kind in "biu":
        assert np.array_equal(g, w, equal_nan=True), f"{where}: {g[:8]} != torch {w[:8]}"
    else:
        assert np.allclose(g, w, rtol=2e-5, atol=2e-6, equal_nan=True), \
            f"{where}: largest difference {np.nanmax(np.abs(g - w))} (torch {w[:6]}, here {g[:6]})"


@pytest.mark.parametrize("case_id, expr, specs", CASES, ids=[c[0] for c in CASES])
def test_the_door_answers_as_torch(case_id, expr, specs):
    want = GOLD["cases"][case_id]
    assert want.get("expr") == expr, f"{case_id}: the goldens were recorded for another expression: re-record them"
    env = {k: nbxtensor.tensor(v) for k, v in inputs(case_id, specs).items()}
    env.update(M=nbxtensor, F=NF, D16="float16", tuple=tuple)
    got = eval(expr, env)
    got = tuple(got) if isinstance(got, list) else got
    _same(_host(got), want["answer"], exact(case_id), case_id)


def _doors():
    import nbxtensor.functional as fn
    out = [(f"nbxtensor.{n}", getattr(nbxtensor, n)) for n in fn.__all__ if n != "tensor"]
    out += [(f"nbxtensor.nn.functional.{n}", getattr(NF, n)) for n in NF.__all__]
    return out


@pytest.mark.parametrize("name, fn", _doors(), ids=[n for n, _ in _doors()])
def test_each_door_is_its_op(name, fn):
    """Each door's docstring names the op map entry (or entries) it calls, each exists, and the door's source calls no
    other op: the door adds no computation of its own beyond torch's argument rules. Only `_op("...")` calls are seen:
    a door that calls another door is not followed into it. One does: `stft(center=True)` pads its input through the
    `pad` door before its own op, as torch pads it; its answer is still checked against torch's by the cases."""
    from nbxtensor._impl.ops.dispatch import dispatch
    doc = inspect.getdoc(fn) or ""
    if "(no op:" in doc:                           # a host copy, no op map entry: it must then call none
        assert "_op(" not in inspect.getsource(fn), f"{name}: says no op but calls one"
        return
    named = re.findall(r"\(ops?\s+([^)]*)\)", doc)
    assert named, f"{name}: the docstring names no op"
    ops = set(re.findall(r"`([a-z0-9_]+)`", named[-1]))
    assert ops and all(dispatch(op) is not None for op in ops), f"{name}: {ops} not all in the op map"
    called = set(re.findall(r'_op\("([a-z0-9_]+)"\)', inspect.getsource(fn)))
    assert called <= ops, f"{name}: calls {called - ops} its docstring does not name"


def test_every_example_of_the_face_in_the_api_is_a_case_checked_here():
    """docs/API.md section 0 shows the doors through these cases: each example line is one of them, so every example
    the reader copies is an answer this file holds to torch's."""
    from pathlib import Path
    text = (Path(__file__).resolve().parents[1] / "docs" / "API.md").read_text(encoding="utf-8")
    section = text[text.index("## 0. The public face"):text.index("### The namespaces:")]
    lines = [line for block in re.findall(r"```python\n(.*?)```", section, flags=re.S) for line in block.splitlines()
             if line.startswith(("nt.", "F."))]
    expressions = {expr.replace("M.", "nt.") for _, expr, _ in CASES}
    assert lines and not [line for line in lines if line not in expressions]
