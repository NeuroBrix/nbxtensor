"""Records written before kernels declared names (certificates named after the function, keys holding the module
path) move to the declared names in one rewrite: files renamed, names inside replaced byte for byte, the plan made
before anything is written, a collision refused, a record of a kernel that is gone listed and left alone."""
from __future__ import annotations

import json

import pytest

from nbxtensor import kernel_names


def _tree(root):
    d = root / "nvidia" / "volta"
    d.mkdir(parents=True)
    (d / "addmm_kernel.fp16.json").write_text('{"kernel": "nbxtensor.ops.matmul.addmm_kernel",\n "entries": {}}\n')
    (d / "refused.16g.jsonl").write_text('{"kernel": "matmul_kernel", "key": "(1, 2)"}\n\n')
    (d / "gone_kernel.fp16.json").write_text('{"kernel": "gone_kernel"}\n')
    return d


def test_a_record_tree_moves_to_the_declared_names_byte_for_byte(tmp_path):
    d = _tree(tmp_path)
    plan = kernel_names.rename_records(tmp_path)
    assert (d / "addmm_kernel.fp16.json").exists()                  # a plan writes nothing
    assert [n.rsplit("/", 1)[-1] for _, n in plan["files"]] == ["matmul.addmm.fp16.json"]
    assert plan["unmatched"] == [str(d / "gone_kernel.fp16.json")]
    kernel_names.rename_records(tmp_path, apply=True)
    assert (d / "matmul.addmm.fp16.json").read_text() == '{"kernel": "matmul.addmm",\n "entries": {}}\n'
    assert (d / "refused.16g.jsonl").read_text() == '{"kernel": "matmul", "key": "(1, 2)"}\n\n'
    assert (d / "gone_kernel.fp16.json").exists() and not (d / "addmm_kernel.fp16.json").exists()
    again = kernel_names.rename_records(tmp_path)
    assert again["files"] == [] and again["rewritten"] == []        # once done, nothing left to move


def test_only_tuned_kernels_are_renamed_and_a_helper_s_name_in_a_record_is_kept(tmp_path):
    table = kernel_names.renames()
    for helper in ("sigmoid", "argsort", "relu_fn", "row_max"):       # jit helpers no tuner holds: they key nothing
        assert helper not in table
    d = tmp_path / "nvidia" / "volta"
    d.mkdir(parents=True)
    rec = '{"kernel": "matmul_kernel", "op": "sigmoid", "note": "argsort"}\n'
    (d / "refused.16g.jsonl").write_text(rec)
    kernel_names.rename_records(tmp_path, apply=True)
    assert (d / "refused.16g.jsonl").read_text() == '{"kernel": "matmul", "op": "sigmoid", "note": "argsort"}\n'


def test_a_rename_onto_an_existing_file_is_refused_before_anything_is_written(tmp_path):
    d = _tree(tmp_path)
    (d / "matmul.addmm.fp16.json").write_text("{}")
    with pytest.raises(kernel_names.RenameRefused, match="exists"):
        kernel_names.rename_records(tmp_path, apply=True)
    assert json.loads((d / "refused.16g.jsonl").read_text().splitlines()[0])["kernel"] == "matmul_kernel"


#: the kernels whose declaration a certifier reads each trait on, and only those
CONSUMED = {
    "padded_row": {"softmax.forward", "softmax.forward_looped", "mean.forward", "sum.forward", "amax.forward",
                   "groupnorm.forward"},
    "element_count_key": {"elementwise.launch"},
    "matrix_unit_candidate": {"matmul", "matmul.addmm"},
}


def test_each_trait_is_declared_on_exactly_its_kernels():
    names = kernel_names.declared()
    for field, want in CONSUMED.items():
        have = {n for n in names if getattr(kernel_names.traits(n), field)}
        assert have == want, f"{field}: declared on {sorted(have)}, read on {sorted(want)}"


def test_traits_are_a_typed_record_and_an_unknown_name_is_refused():
    from nbxtensor._impl.kernel_identity import KernelNameMissing
    t = kernel_names.traits("matmul")
    assert t == kernel_names.KernelTraits(matrix_unit_candidate=True)
    with pytest.raises(AttributeError):
        t.padded_rows                                           # a misspelt trait fails, never reads False
    with pytest.raises(Exception):
        t.padded_row = True                                     # frozen
    with pytest.raises(KernelNameMissing):
        kernel_names.traits("no.such_kernel")
