"""The element-wise proof writes the kernel's declared name in each record it makes, the refusal that measured nothing
as well as the judged proof, so the table it fills is read back under the name every other record uses. Run with no
card: the worker, the guard and the synthetic launches are stood in for; what is checked is the record's assembly."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from nbxtensor import kernel_names
from nbxtensor._impl import kernel_identity as KI
from nbxtensor._impl.ops import ew_proof


@pytest.fixture
def declared_kernel():
    kernel_names.declared()                                   # every kernel module loaded, every name declared
    kernel = KI.REGISTRY["matmul"]
    inner = kernel
    while hasattr(inner, "fn"):
        inner = inner.fn
    assert inner.__name__ != "matmul"                         # the function's own name is not the declared one
    return kernel


def test_a_refusal_that_measured_nothing_names_the_declared_kernel(declared_kernel):
    rec = ew_proof._unkept(declared_kernel, "unguarded", "no guard here")
    assert rec["kernel"] == "matmul" and rec["unkept"] is True


def test_a_judged_proof_names_the_declared_kernel(declared_kernel, monkeypatch):
    from nbxtensor.memory import guarded
    from nbxtensor._impl.ops import elementwise_launch, ew_proof_child, ew_synthetic, ew_tile
    monkeypatch.setattr(guarded, "guard_kind", lambda: "vmm")
    monkeypatch.setattr(elementwise_launch, "class_candidates", lambda: [(256, 4, 3)])
    monkeypatch.setattr(ew_synthetic, "synthesise", lambda *a: [SimpleNamespace(count=7, layout="flat")])
    monkeypatch.setattr(ew_synthetic, "recipe_of", lambda kernel: None)
    monkeypatch.setattr(ew_proof, "canary", lambda guard: "")
    monkeypatch.setattr(ew_proof_child, "write_job", lambda *a: ("unused", 64))
    monkeypatch.setattr(ew_proof_child, "run_candidates", lambda where, cands: ({}, None))
    monkeypatch.setattr(ew_tile, "declared_independence", lambda kernel: True)
    monkeypatch.setattr(ew_proof, "judge", lambda *a: {"passed": [(256, 4, 3)], "faults": [], "dissent": []})
    monkeypatch.setattr(ew_proof, "_count", lambda seconds, nbytes: None)
    rec = ew_proof.prove(declared_kernel, {}, {}, None, ["matmul"])
    assert rec["kernel"] == "matmul" and rec["ladder"] == [7] and rec["guard"] == "vmm"
