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


def test_only_the_kernel_positions_move_and_any_other_string_is_kept(tmp_path):
    d = tmp_path / "nvidia" / "volta"
    d.mkdir(parents=True)
    # a tuned kernel's old name in fields that are not its format's kernel position: never ours to rewrite
    (d / "refused.16g.jsonl").write_text('{"kernel": "matmul_kernel", "op": "matmul_kernel", "note": "addmm_kernel"}\n')
    (d / "addmm_kernel.fp16.json").write_text('{"kernel": "addmm_kernel", "entries": {"k": {"by": "matmul_kernel"}}}\n')
    (d / "notes.json").write_text('{"kernel": "matmul_kernel"}\n')                # no record format of the library
    plan = kernel_names.rename_records(tmp_path, apply=True)
    assert (d / "refused.16g.jsonl").read_text() == '{"kernel": "matmul", "op": "matmul_kernel", "note": "addmm_kernel"}\n'
    assert (d / "matmul.addmm.fp16.json").read_text() == \
        '{"kernel": "matmul.addmm", "entries": {"k": {"by": "matmul_kernel"}}}\n'
    assert (d / "notes.json").read_text() == '{"kernel": "matmul_kernel"}\n' and plan["other"] == [str(d / "notes.json")]


def test_a_replay_cache_and_the_proof_table_move_their_kernel_keys(tmp_path):
    rc = tmp_path / "replay_cache"
    rc.mkdir()
    key = "nbxtensor.ops.matmul.matmul_kernel::(64, 64)"
    (rc / "autotune_configs_x.json").write_text(json.dumps({key: {"note": "nbxtensor.ops.matmul.matmul_kernel::"}}))
    vid = json.dumps(["nbxtensor.ops.matmul.matmul_kernel", [], []])
    (rc / "ew_tile_proof.json").write_text(json.dumps({"stamps": {"s": {"variants": {vid: {"kernel": "matmul_kernel"}}}}}))
    kernel_names.rename_records(tmp_path, apply=True)
    replay = json.loads((rc / "autotune_configs_x.json").read_text())
    assert list(replay) == ["matmul::(64, 64)"]
    proofs = json.loads((rc / "ew_tile_proof.json").read_text())["stamps"]["s"]["variants"]
    assert [json.loads(v)[0] for v in proofs] == ["matmul"]
    assert list(proofs.values()) == [{"kernel": "matmul"}]                   # the variant record's own kernel field


def test_a_census_moves_its_rows_and_chunk_launches_and_keeps_the_rest(tmp_path):
    d = tmp_path / "census" / "nvidia" / "volta"
    d.mkdir(parents=True)
    k = "nbxtensor.ops.matmul.matmul_kernel"
    (d / "16g.jsonl").write_text(json.dumps({"kernel": k, "model": "matmul_kernel"}) + "\n")
    (d / "16g.chunks.jsonl").write_text(json.dumps({"model": "m", "candidates": [
        {"graph": [[k, "(1,)", "fp32", 1]], "attention": [[64, k, "(2,)", "fp32", 1]], "rows": 3}]}) + "\n")
    (d / "16g.inputs.jsonl").write_text(json.dumps({"model": k}) + "\n")         # holds no kernel position
    plan = kernel_names.rename_records(tmp_path, apply=True)
    assert json.loads((d / "16g.jsonl").read_text()) == {"kernel": "matmul", "model": "matmul_kernel"}
    cand = json.loads((d / "16g.chunks.jsonl").read_text())["candidates"][0]
    assert cand["graph"][0][0] == "matmul" and cand["attention"][0][1] == "matmul"
    assert json.loads((d / "16g.inputs.jsonl").read_text()) == {"model": k} and plan["other"] == []


def test_a_census_row_of_a_kernel_the_library_no_longer_has_is_listed_and_left(tmp_path):
    d = tmp_path / "census"
    d.mkdir()
    rows = [{"kernel": "gone_stage_kernel"}, {"kernel": "gone_stage_kernel"}, {"kernel": "matmul_kernel"}]
    (d / "16g.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "16g.chunks.jsonl").write_text(json.dumps({"candidates": [{"graph": [["gone_stage_kernel", "(1,)", "fp32", 1]]}]}))
    plan = kernel_names.rename_records(tmp_path, apply=True)
    assert plan["unmatched"] == [f"{d / '16g.chunks.jsonl'}: 1 rows of gone_stage_kernel",
                                 f"{d / '16g.jsonl'}: 2 rows of gone_stage_kernel"]
    assert [json.loads(r)["kernel"] for r in (d / "16g.jsonl").read_text().splitlines()] == \
        ["gone_stage_kernel", "gone_stage_kernel", "matmul"]


def test_a_proof_variant_kernel_field_not_written_as_the_format_writes_it_is_refused(tmp_path):
    rc = tmp_path / "replay_cache"
    rc.mkdir()
    body = '{"stamps": {"s": {"variants": {"[\\"matmul\\", [], []]": {"kernel" : "matmul_kernel"}}}}}'
    (rc / "ew_tile_proof.json").write_text(body)
    with pytest.raises(kernel_names.RenameRefused, match="not written as the format writes it"):
        kernel_names.rename_records(tmp_path, apply=True)
    assert (rc / "ew_tile_proof.json").read_text() == body


def test_a_kernel_token_outside_a_chunk_position_refuses_the_line(tmp_path):
    d = tmp_path / "census"
    d.mkdir()
    k = "nbxtensor.ops.matmul.matmul_kernel"
    (d / "16g.chunks.jsonl").write_text(json.dumps({"model": k, "candidates": [{"graph": [[k, "(1,)", "fp32", 1]]}]}))
    with pytest.raises(kernel_names.RenameRefused, match="found 2 times"):
        kernel_names.rename_records(tmp_path, apply=True)


def test_a_record_kept_under_its_old_and_its_new_name_is_refused_and_nothing_is_written(tmp_path):
    rc = tmp_path / "replay_cache"
    rc.mkdir()
    old = json.dumps(["nbxtensor.ops.matmul.matmul_kernel", [], []])
    new = json.dumps(["matmul", [], []])
    body = json.dumps({"stamps": {"s": {"variants": {old: {"kernel": "matmul_kernel"}, new: {"kernel": "matmul"}}}}})
    (rc / "ew_tile_proof.json").write_text(body)
    (rc / "refused.16g.jsonl").write_text('{"kernel": "matmul_kernel"}\n')
    with pytest.raises(kernel_names.RenameRefused, match="two entries of one object"):
        kernel_names.rename_records(tmp_path, apply=True)
    assert (rc / "ew_tile_proof.json").read_text() == body
    assert (rc / "refused.16g.jsonl").read_text() == '{"kernel": "matmul_kernel"}\n'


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
