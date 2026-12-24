"""Every name a public module exports has its whole door: a place in the module's `__all__` and an entry in
docs/API.md. An addition without one is refused here; `tools/api_audit.py` says what counts as an entry."""
import re

import pytest

from tools import api_audit

API = (api_audit.ROOT / "docs" / "API.md").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _paths_read_again():
    """What a test puts in a module is not remembered for the next one."""
    api_audit._at.cache_clear()
    yield
    api_audit._at.cache_clear()


def test_every_exported_name_is_documented():
    missing = api_audit.undocumented()
    assert not missing, f"exported, and not in a code block of its module's part of docs/API.md: {missing}"


def test_every_public_definition_is_exported():
    left_out = api_audit.not_exported()
    assert not left_out, f"public names absent from their `__all__` (export or underscore them): {left_out}"


@pytest.mark.parametrize("module,name", [("nbxtensor.host_ops", "supports"), ("nbxtensor.memory", "kv_stage_bytes"),
                                         ("nbxtensor.nn.functional", "tile_starts")])
def test_a_name_taken_out_of_the_document_is_reported(module, name):
    found = api_audit.undocumented(re.sub(rf"\b{name}\b", "gone", API))
    assert f"{module}.{name}" in found


def _without_entry(module, name, by=None):
    """docs/API.md with the entry of `name` in the part of `module` taken out, or renamed `by`: one line changed."""
    lines = API.splitlines()
    entry = re.compile(rf"(?:def |class )?{name}\b(?=[(:. =]|$)")
    at = next(n for n, current, code, depth in api_audit._api_lines(API)
              if module in current and code and not depth and entry.match(code))
    lines[at - 1] = entry.sub(by, lines[at - 1], count=1) if by else f"# the word {name} stays, in a comment"
    return "\n".join(lines)


@pytest.mark.parametrize("module,name", [("nbxtensor.backend.launcher", "install"),
                                         ("nbxtensor.backend.launcher", "driver"),
                                         ("nbxtensor.ops.autotune_certified", "files"),
                                         ("nbxtensor.ops.autotune_certified", "served"),
                                         ("nbxtensor.ops.autotune_cache", "seed"), ("nbxtensor.host", "provided")])
def test_a_common_word_is_no_entry(module, name):
    assert api_audit.undocumented(_without_entry(module, name)) == [f"{module}.{name}"]


def test_a_renamed_entry_is_reported():
    module = "nbxtensor.backend.stream_hold"
    assert api_audit.undocumented(_without_entry(module, "held", by="def hhh")) == [f"{module}.held"]


def test_a_new_function_named_by_a_common_word_is_reported(monkeypatch):
    from nbxtensor.ops import autotune_certified
    monkeypatch.setattr(autotune_certified, "device", lambda: None, raising=False)
    monkeypatch.setattr(autotune_certified, "__all__", [*autotune_certified.__all__, "device"])
    assert api_audit.undocumented() == ["nbxtensor.ops.autotune_certified.device"]


@pytest.mark.parametrize("line", ["evaluate(supports, x)", "def evaluate(op, supports=None) -> supports",
                                  "evaluate(op)   # supports: a word of the comment",
                                  "def evaluate(op,\n    supports=None)",
                                  'evaluate("supports")', "supporting: int"])
def test_a_word_inside_an_entry_is_no_entry(line):
    names = api_audit.documented(f"### `nbxtensor.host_ops`\n\n```python\n{line}\n```\n")
    assert "supports" not in names["nbxtensor.host_ops"]


@pytest.mark.parametrize("line", ["supports(op)", "def supports(op) -> bool", "class supports", "supports: bool",
                                  "supports = 1", "nbxtensor.host_ops.supports(op)"])
def test_a_declared_name_is_an_entry(line):
    names = api_audit.documented(f"### `nbxtensor.host_ops`\n\n```python\n{line}\n```\n")
    assert "supports" in names["nbxtensor.host_ops"]


def test_every_documented_signature_is_the_code_s():
    assert api_audit.differing_signatures() == []


@pytest.mark.parametrize("entry,differs", [
    ("def install(force: Optional[bool] = None) -> bool", False), ("def install() -> bool", True),
    ("def install(forced=None)", True), ("def install(force=None,\n            again=False)", True),
    ("def install(force=None, ...)", False), ("def install(100 MB)", True)])
def test_a_signature_that_is_not_the_code_s_is_reported(entry, differs):
    found = api_audit.differing_signatures(f"### `nbxtensor.backend.launcher`\n\n```python\n{entry}\n```\n")
    assert bool(found) == differs, found


@pytest.mark.parametrize("entry,differs", [
    ("def resolve(step, *, axis=0, rate=1.5, marker=...)", False),
    ("def resolve(step, axis=0, rate=1.5, marker=...)", True),
    ("def resolve(step, *, axis=1, rate=1.5, marker=...)", True),
    ("def resolve(step, *, axis, rate=1.5, marker=...)", True),
    ("def resolve(step=None, *, axis=0, rate=1.5, marker=...)", True),
    ("def resolve(step, *, axis=0, rate=RATE, marker=...)", False),
    ("def resolve(step, *, axis=0, rate=1.5, marker=None)", True)])
def test_a_default_or_a_keyword_only_mark_that_is_not_the_code_s_is_reported(monkeypatch, entry, differs):
    from nbxtensor.backend import launcher
    space = {"RATE": 1.5, "_UNSET": object()}
    exec("def resolve(step, *, axis=0, rate=RATE, marker=_UNSET, _inside=0): pass", space)
    monkeypatch.setattr(launcher, "resolve", space["resolve"], raising=False)
    found = api_audit.differing_signatures(f"### `nbxtensor.backend.launcher`\n\n```python\n{entry}\n```\n")
    assert bool(found) == differs, found


def _block(code, module="nbxtensor.host_ops"):
    return f"### `{module}`\n\n```python\n{code}\n```\n"


def _made(monkeypatch, source):
    """The names `source` defines, put in `nbxtensor.backend.launcher`."""
    from nbxtensor.backend import launcher
    space = {"__name__": launcher.__name__}
    exec(source, space)
    for name, value in space.items():
        if not name.startswith("__"):
            monkeypatch.setattr(launcher, name, value, raising=False)


@pytest.mark.parametrize("entry,differs", [
    ("resolve(step, size=64)", False), ("resolve(step, size=32)", True), ("resolve(step, 64)", False),
    ("from nbxtensor.backend.launcher import resolve\nresolve(step, size=32)", False)])
def test_a_default_of_an_entry_without_def_is_the_code_s(monkeypatch, entry, differs):
    _made(monkeypatch, "def resolve(step, size=64): pass")
    assert bool(api_audit.differing_signatures(_block(entry, "nbxtensor.backend.launcher"))) == differs


@pytest.mark.parametrize("entry,differs", [
    ("class Held(size, rate=2)", False), ("class Held(size, rate=3)", True), ("class Held(sizes)", True),
    ("class Held(Base)", False), ("class Held(dict)", True), ("class Held:", False),
    ("class Held:\n    def step(n, last=False)", False), ("class Held:\n    def step(n, last=True)", True)])
def test_a_class_or_a_method_that_is_not_the_code_s_is_reported(monkeypatch, entry, differs):
    _made(monkeypatch, "class Base: pass\nclass Held(Base):\n    def __init__(self, size, rate=2): pass\n"
                       "    def step(self, n, last=False): pass")
    assert bool(api_audit.differing_signatures(_block(entry, "nbxtensor.backend.launcher"))) == differs


@pytest.mark.parametrize("entry,differs", [
    ("class Refused(RuntimeError)", False), ("class Refused(ValueError)", True),
    ("def passed(*args, **kwargs)", False), ("def passed(size)", True)])
def test_a_wrong_base_of_an_exception_or_a_forwarder_s_parameters_are_reported(monkeypatch, entry, differs):
    _made(monkeypatch, "class Refused(RuntimeError): pass\ndef passed(*args, **kwargs): pass")
    assert bool(api_audit.differing_signatures(_block(entry, "nbxtensor.backend.launcher"))) == differs


def test_a_method_its_class_has_not_got_is_refused(monkeypatch):
    _made(monkeypatch, "class Held:\n    def step(self): pass")
    text = _block("class Held:\n    def step()\n    def gone()", "nbxtensor.backend.launcher")
    assert api_audit.wrong_addresses(text) == ["6: nbxtensor.backend.launcher.Held.gone"]


def test_no_bracket_of_the_document_hides_an_entry():
    assert api_audit.open_brackets() == []


@pytest.mark.parametrize("code,at", [
    ("evaluate(op,\n    x)\nsupports(op)", None), ('evaluate("a cut (\nstring")\nsupports(op)', 7),
    ("evaluate(op\ndef supports(op)", 5), ("evaluate(op\nclass supports", 5), ("evaluate(op\nasync def f()", 5)])
def test_an_open_bracket_is_refused_by_its_line(code, at):
    assert api_audit.open_brackets(_block(code)) == (
        [f"{at}: the bracket line 4 opens is not closed"] if at else [])


def test_an_entry_below_an_open_bracket_is_read():
    assert "gone" in api_audit.documented(_block("evaluate(op\ndef gone(op)"))["nbxtensor.host_ops"]


def test_every_entry_is_written_once():
    assert api_audit.written_twice() == []


@pytest.mark.parametrize("code,twice", [
    ("def supports(op)\nsupports(op)", False), ("def supports(op)\ndef supports(op)", True),
    ("class supports\ndef supports(op)", True)])
def test_an_entry_written_twice_is_refused(code, twice):
    assert api_audit.written_twice(_block(code)) == (
        ["5: nbxtensor.host_ops.supports: written line 4 already"] if twice else [])


def test_an_entry_two_modules_share_is_written_under_one():
    text = _block("def supports(op)") + _block("def supports(op)", "nbxtensor.memory")
    assert api_audit.written_twice(text) == []
    assert api_audit.written_twice(text + _block("def supports(op)")) == [
        "14: nbxtensor.host_ops.supports: written line 4 already"]


def test_every_entry_of_the_document_is_read():
    """Each `def` and `class` line at the margin of a code block, renamed, is reported: none is skipped."""
    lines, fenced, renamed = API.splitlines(), False, []
    for at, line in enumerate(lines):
        fenced ^= line.startswith("```")
        header = re.match(r"((?:async )?def |class )(\w+)", line) if fenced else None
        if header:
            lines[at] = f"{header[1]}gone_{at + 1}{line[header.end():]}"
            renamed.append(at + 1)
    seen = {int(one.partition(":")[0]) for one in api_audit.wrong_addresses("\n".join(lines))
            if ".gone_" in one}
    assert len(renamed) > 1000 and set(renamed) == seen, sorted(set(renamed) - seen)


def test_every_address_of_the_document_leads_to_something():
    wrong = api_audit.wrong_addresses()
    assert not wrong, f"docs/API.md writes these, and nothing is there: {wrong}"


def test_a_heading_put_back_under_a_module_that_does_not_exist_is_refused():
    real, gone = "`nbxtensor.host_ops`", "nbxtensor.ops.inplace"
    at = next(n for n, line in enumerate(API.splitlines(), 1) if line.startswith("#") and real in line)
    text = API.splitlines()
    text[at - 1] = text[at - 1].replace(real, f"`{gone}`")
    assert api_audit.wrong_addresses("\n".join(text)) == [f"{at}: {gone}"]


@pytest.mark.parametrize("line,wrong", [
    ("supports(op)", None), ("gone(op)", "nbxtensor.host_ops.gone"),
    ("def gone(op) -> bool", "nbxtensor.host_ops.gone"),
    ("class gone", "nbxtensor.host_ops.gone"), ("host_ops.gone(op)", "nbxtensor.host_ops.gone"),
    ("supports(op)   # as nbxtensor.host_ops.gone does", "nbxtensor.host_ops.gone"),
    ('supports("nbxtensor.host_ops.gone")', None),
    ("import nbxtensor as nt\nanswer = nt.host_ops.supports(op)", None),
    ("import nbxtensor as nt\nanswer = nt.gone(op)", "nbxtensor.gone"),
    ("from nbxtensor.host_ops import supports, gone", "nbxtensor.host_ops.gone")])
def test_a_name_its_module_has_not_got_is_refused(line, wrong):
    found = api_audit.wrong_addresses(f"### `nbxtensor.host_ops`\n\n```python\n{line}\n```\n")
    assert [one.partition(": ")[2] for one in found] == ([wrong] if wrong else [])


def test_a_path_of_the_prose_that_leads_nowhere_is_refused():
    assert api_audit.wrong_addresses("See `nbxtensor.host_ops.supports` and `nbxtensor.ops.tiles`.\n") == [
        "1: nbxtensor.ops.tiles"]


def test_a_name_written_under_another_module_is_not_documented():
    text = "### `nbxtensor.host_ops`: a table\n\n```python\nevaluate(op)\n```\n\nIn prose, `supports` is no entry.\n"
    names = api_audit.documented(text)
    assert names["nbxtensor.host_ops"] >= {"evaluate"} and "supports" not in names["nbxtensor.host_ops"]
    found = api_audit.undocumented(text)
    assert "nbxtensor.host_ops.supports" in found and "nbxtensor.host_ops.evaluate" not in found
    assert "nbxtensor.memory.stats" in found


def test_a_public_definition_left_out_of_all_is_reported(monkeypatch):
    real = api_audit.exported()
    real["nbxtensor.host_ops"].remove("supports")
    monkeypatch.setattr(api_audit, "exported", lambda: real)
    assert api_audit.not_exported() == ["nbxtensor.host_ops.supports"]


def test_a_public_constant_left_out_of_all_is_reported(monkeypatch):
    real = api_audit.exported()
    real["nbxtensor.memory.pool"].remove("POOL_ALIGN")
    monkeypatch.setattr(api_audit, "exported", lambda: real)
    assert api_audit.not_exported() == ["nbxtensor.memory.pool.POOL_ALIGN"]
