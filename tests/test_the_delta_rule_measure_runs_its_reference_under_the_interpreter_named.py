"""`tools/measure_the_chunked_gated_delta_rule.py` runs its fla reference child under `--fla-python`, the interpreter of
an environment where the reference imports as shipped (never a shim that patches it to import), and the result names
both interpreters with their versions. An interpreter that does not run is refused by name (exit 2), before any card
is touched. Host only: the child is a stand-in script."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("measure_gdr", ROOT / "tools" / "measure_the_chunked_gated_delta_rule.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)


def test_the_reference_child_runs_under_the_interpreter_named(monkeypatch, tmp_path):
    seen = []

    def run(cmd, **kw):
        seen.append(cmd)
        return type("R", (), {"returncode": 0, "stdout": json.dumps({"time": {}}) + "\n", "stderr": ""})()
    monkeypatch.setattr(M.subprocess, "run", run)
    M.run_fla({"x": 1}, "/opt/ref/bin/python3.14")
    assert seen[0][0] == "/opt/ref/bin/python3.14" and seen[0][2] == "--fla-child"


def test_an_interpreter_is_named_with_its_own_version():
    got = M.interpreter(sys.executable)
    assert got == {"path": sys.executable, "version": sys.version.split()[0]}


def test_an_interpreter_that_does_not_run_is_refused_by_name(tmp_path, capsys):
    missing = str(tmp_path / "no_python")
    with pytest.raises(ValueError, match="--fla-python .*no_python: does not run"):
        M.interpreter(missing)
    rc = M.main(["--card", "c", "--device", "cuda:0", "--warmup", "1", "--reps", "4", "--out",
                 str(tmp_path / "r.json"), "--fla-python", missing])
    assert rc == 2 and "--fla-python" in capsys.readouterr().err
    assert not (tmp_path / "r.json").exists()



def test_the_reference_starts_on_a_card_the_parent_gave_back(monkeypatch):
    """The measuring parent's pool keeps the memory of its freed tensors; the reference child ran out of memory beside
    10.80 GiB the parent still held (V100 16 GB, 2026-12-08). Before each child: the pool's parked blocks go back to
    the driver FIRST, then the card's free memory is read on the device measured, for the result and the log."""
    from nbxtensor import memory
    calls = []
    monkeypatch.setattr(memory, "release_cached", lambda: calls.append("release") or 0)
    monkeypatch.setattr(memory, "device_free_bytes", lambda idx=None: calls.append(("free", idx)) or 15 * 2 ** 30)
    assert M.card_left_for_the_reference("cuda:1") == 15 * 2 ** 30
    assert calls == ["release", ("free", 1)]
