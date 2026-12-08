"""A certified directory holds the kernels' certificates and, beside them, files of another kind with their own
reader: the generator alias file and the element-wise TILE proof table (`ew_proof`, its own format). The certificate
gate and every walk of certificates (`files`) took the tile proof table for a certificate and refused it ("format is
not one of ..."), so a directory that ships one never re-read clean. The table belongs to `ew_proof`, which names it
once. Card-less: no kernel runs."""
import json

from nbxtensor.ops import autotune_certified as C
from nbxtensor._impl.ops import ew_proof


def test_the_tile_proof_table_is_named_once_by_its_owner():
    assert ew_proof.TABLE == "ew_tile_proof.json"


def test_a_certificate_walk_never_yields_the_tile_proof_table(tmp_path):
    prof = tmp_path / "nvidia" / "volta"
    prof.mkdir(parents=True)
    (prof / "matmul_kernel.fp16.json").write_text(json.dumps({"format": C.FORMAT, "entries": {}}))
    (prof / ew_proof.TABLE).write_text(json.dumps({"header": "a tile proof", "stamps": {}}))
    (prof / C.GENERATOR_ALIASES).write_text(json.dumps({"aliases": []}))
    assert [p.name for p in C.files(tmp_path)] == ["matmul_kernel.fp16.json"]


def test_the_walk_skips_exactly_the_files_their_owners_declare_and_nothing_named_twice():
    assert C.not_certificates() == (C.GENERATOR_ALIASES, ew_proof.TABLE)
    import inspect
    assert "ew_tile_proof" not in inspect.getsource(C.files) and "GENERATOR_ALIASES" not in inspect.getsource(C.files)
