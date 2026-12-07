"""Record torch's answers for the cases of the torch-named doors (tests/_lot4_door_cases.py) into
tests/_lot4_door_goldens.json, which tests/test_the_torch_named_doors_answer_as_torch_does.py reads.

This tool is the only process that imports torch: the library's suite reads the recorded file and stays torch-free.
Re-record after adding or changing a case, with the torch the goldens name (2.14.0, on the CPU):

    python tools/record_the_door_goldens.py

A case torch itself refuses is recorded as its error, so the test can tell a refusal from an answer."""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

TESTS = Path(__file__).resolve().parent.parent / "tests"
sys.path.insert(0, str(TESTS))
import _lot4_door_cases as C  # noqa: E402  (the cases live beside the test that reads them)


def _host(value):
    """A torch result as the cases encode it: a tensor as a NumPy array, a size as a tuple."""
    if isinstance(value, torch.Tensor):
        return value.detach().numpy()
    if isinstance(value, torch.Size):
        return tuple(value)
    return value


def record() -> dict:
    out = {"torch": torch.__version__, "device": "cpu", "cases": {}}
    for case_id, expr, specs in C.CASES:
        env = {k: torch.from_numpy(v.copy()) for k, v in C.inputs(case_id, specs).items()}
        env.update(M=torch, F=F, D16=torch.float16, tuple=tuple)
        try:
            value = eval(expr, env)
        except Exception as e:
            out["cases"][case_id] = {"error": f"{type(e).__name__}: {e}"}
            print("torch refuses", case_id, e)
            continue
        if isinstance(value, tuple) and not isinstance(value, torch.Size):
            value = tuple(_host(v) for v in value)
        else:
            value = _host(value)
        out["cases"][case_id] = {"expr": expr, "answer": C.encode(value)}
    return out


if __name__ == "__main__":
    goldens = record()
    (TESTS / "_lot4_door_goldens.json").write_text(json.dumps(goldens, separators=(",", ":")))
    print(len(goldens["cases"]), "cases recorded, torch", torch.__version__)
