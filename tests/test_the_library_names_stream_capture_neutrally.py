"""The library names its stream capture neutrally and writes no long dash.

nbxtensor offers one blind, low-level primitive: capture the work issued on a GPU stream and replay it. Its source and
its documentation call it stream capture, a captured stream replay or a replay graph, never by a vendor product name or
an engine-level name. The real driver and runtime C entry points (`cuGraphLaunch`, `cudaGraphInstantiate`, ...) are the
only exception: they are symbols the library loads, not wording.

Read as text, never imported, so it runs on any machine with no card.
"""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCANNED = (ROOT / "src" / "nbxtensor", ROOT / "docs")
SUFFIXES = {".py", ".md", ".txt", ".yml", ".yaml", ".json", ".toml", ".c", ".h", ".cpp", ".cu", ".metal"}

# A driver or runtime C symbol: cuGraphLaunch, cudaGraphInstantiate, cuStreamBeginCapture, ...
C_SYMBOL = re.compile(r"\bcu(?:da)?Graph[A-Z]\w*")
FORBIDDEN = re.compile(r"cuda[ _-]?graph|command[ _-]?graph|sequence[ _-]?graph", re.I)
LONG_DASH = "\u2014"


def _scanned_files():
    for root in SCANNED:
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix in SUFFIXES:
                yield p


def _offending_lines(check):
    found = []
    for p in _scanned_files():
        text = p.read_text(encoding="utf-8", errors="replace")
        for n, line in enumerate(text.splitlines(), 1):
            if check(line):
                found.append(f"{p.relative_to(ROOT)}:{n}: {line.strip()[:120]}")
    return found


def test_the_scan_reads_the_library_and_its_docs():
    files = list(_scanned_files())
    assert any(p.name == "replay_graph.py" for p in files)
    assert any(p.name == "API.md" for p in files)


def test_no_vendor_or_engine_name_for_the_stream_capture():
    found = _offending_lines(lambda line: FORBIDDEN.search(C_SYMBOL.sub("", line)) is not None)
    assert not found, "stream capture named by a vendor or engine name:\n" + "\n".join(found)


def test_the_driver_symbols_stay_allowed():
    assert not FORBIDDEN.search(C_SYMBOL.sub("", "_ck(api.cuGraphLaunch(exec, stream)) and cudaGraphInstantiate"))
    assert FORBIDDEN.search(C_SYMBOL.sub("", "one " + "CU" + "DA graph per stretch"))


def test_no_long_dash_in_the_library_or_its_docs():
    found = _offending_lines(lambda line: LONG_DASH in line)
    assert not found, "U+2014 found:\n" + "\n".join(found)
