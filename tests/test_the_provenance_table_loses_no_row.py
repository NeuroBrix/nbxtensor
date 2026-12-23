"""`tools/kernels_provenance_audit.py` writes the kernels' provenance table whole, or writes nothing.

Before: it looked for the kernels in a folder they had left, found one file, and replaced 102 rows by 2 without a word."""
import importlib.util
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
KERNEL = "src/nbxtensor/_impl/ops/addcmul.py"


@pytest.fixture
def audit(tmp_path, monkeypatch):
    """The tool over a copy of what it reads: the kernels, the notices, the table."""
    spec = importlib.util.spec_from_file_location("kernels_provenance_audit", ROOT / "tools/kernels_provenance_audit.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    for folder in tool.KERNEL_FOLDERS:
        (tmp_path / folder).mkdir(parents=True)
        for f in (ROOT / folder).glob("*.py"):
            shutil.copy(f, tmp_path / folder)
    (tmp_path / "docs").mkdir()
    shutil.copy(ROOT / tool.TABLE, tmp_path / tool.TABLE)
    shutil.copy(ROOT / "THIRD_PARTY_NOTICES.md", tmp_path)
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    monkeypatch.setattr("sys.argv", ["kernels_provenance_audit.py"])
    return tool


def _rows(path):
    return [line for line in path.read_text().splitlines() if line.startswith("| `")]


def test_the_tables_rows_come_out_as_they_are_written(audit):
    audit.main()
    assert _rows(audit.ROOT / audit.TABLE) == _rows(ROOT / audit.TABLE)


@pytest.mark.parametrize("empty", [0, 1])
def test_a_folder_with_no_kernel_is_an_error_that_names_it(audit, empty):
    folder, table = audit.KERNEL_FOLDERS[empty], (audit.ROOT / audit.TABLE).read_text()
    for f in (audit.ROOT / folder).glob("*.py"):
        f.unlink()
    with pytest.raises(SystemExit, match=f"{folder} holds no kernel"):
        audit.main()
    assert (audit.ROOT / audit.TABLE).read_text() == table


def test_a_table_that_would_lose_a_row_is_not_written(audit, monkeypatch):
    table = (audit.ROOT / audit.TABLE).read_text()
    (audit.ROOT / KERNEL).unlink()
    with pytest.raises(SystemExit, match=f"would lose 1 row.*{KERNEL}"):
        audit.main()
    assert (audit.ROOT / audit.TABLE).read_text() == table
    monkeypatch.setattr("sys.argv", ["kernels_provenance_audit.py", "--drop", KERNEL])
    audit.main()
    kept = _rows(audit.ROOT / audit.TABLE)
    assert len(kept) == len(_rows(ROOT / audit.TABLE)) - 1 and not any(f"`{KERNEL}`" in row for row in kept)


def test_the_evidence_already_written_stays_without_a_match_file(audit):
    path = audit.ROOT / audit.TABLE
    row = next(r for r in _rows(path) if f"`{KERNEL}`" in r)
    said = row.rsplit(" | ", 1)[0] + " | compared by hand |"
    path.write_text(path.read_text().replace(row, said))
    audit.main()
    assert said in _rows(path)


def test_a_file_whose_class_moved_does_not_keep_the_evidence_of_its_former_class(audit):
    path = audit.ROOT / audit.TABLE
    row = next(r for r in _rows(path) if f"`{KERNEL}`" in r)
    file, upstream, licence, cls, _ = row.strip("| ").split(" | ", 4)
    assert cls != "A"
    path.write_text(path.read_text().replace(row, f"| {file} | {upstream} | {licence} | A | compared by hand |"))
    audit.main()
    now = next(r for r in _rows(path) if f"`{KERNEL}`" in r)
    assert f" | {cls} | " in now and "compared by hand" not in now
