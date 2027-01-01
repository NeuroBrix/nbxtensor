"""`Tensor.from_numpy(arr, device=...)`: an array placed on a NAMED device selects that device first. Without the
argument it lands on the current device, whatever a call before left current: `from_numpy(x).to(device=...)` places the
array twice when that is another one (and until `Tensor.to` moved, left it there: five uploads were written so).
What this would do if the code were wrong: on a plan across two cards, a table or a block uploaded to the other card
and read as its own - a wrong result with no error."""
import numpy as np
import pytest

from nbxtensor.backend.runtime import gpu_backend
from nbxtensor.errors import DeviceNotNamed
from nbxtensor.memory.allocator import DeviceAllocator
from nbxtensor.tensor import Tensor


@pytest.fixture
def order(monkeypatch):
    log, real_set, real_malloc = [], DeviceAllocator.set_device, DeviceAllocator.alloc_device
    current = DeviceAllocator.get_device()

    def select(d):
        log.append(("select", int(d)))
        return real_set(current)                       # one device here: the selection is recorded, the card unchanged
    monkeypatch.setattr(DeviceAllocator, "set_device", staticmethod(select))
    monkeypatch.setattr(DeviceAllocator, "alloc_device",
                        staticmethod(lambda n, *a, **k: (log.append(("alloc",)), real_malloc(n, *a, **k))[1]))
    return log


@pytest.mark.parametrize("name", [lambda i: i, lambda i: f"{gpu_backend()}:{i}"], ids=["ordinal", "text"])
@pytest.mark.parametrize("away", [0, 2, 3])
def test_the_named_device_is_selected_before_the_array_s_memory_is_taken(order, name, away):
    index = DeviceAllocator.get_device() + away
    t = Tensor.from_numpy(np.arange(6, dtype=np.float32), device=name(index))
    # the current device is not selected again: the call costs a driver round trip and changes nothing
    assert order == ([("select", index)] if away else []) + [("alloc",)]
    assert np.array_equal(t.numpy(), np.arange(6, dtype=np.float32))


def test_without_a_device_nothing_is_selected(order):
    Tensor.from_numpy(np.zeros(4, np.float32))
    assert order == [("alloc",)]


def test_a_bare_backend_name_is_its_device_0(order):
    """`Device.parse`: "kind" alone names device 0 of that backend."""
    Tensor.from_numpy(np.zeros(4, np.float32), device=gpu_backend())
    away = DeviceAllocator.get_device() != 0
    assert order == ([("select", 0)] if away else []) + [("alloc",)]


@pytest.mark.parametrize("device", ["cuda:x", "tape", "cuda:0,cuda:1", -1, True, 2.0])
def test_a_device_the_library_cannot_name_is_refused_never_read_as_device_0(order, device):
    with pytest.raises(DeviceNotNamed):
        Tensor.from_numpy(np.zeros(4, np.float32), device=device)
    assert order == []


def _moved_after_upload(tree):
    """Lines of `<...>.from_numpy(...).to(<a device>)`: the `.to` of a from_numpy call that names a device by keyword
    or hands a positional that is not a dtype (a variable holding "cuda:N" is one - the form the first version of
    this test, a pattern on `device=` and literals, did not see: five tables of the expert store)."""
    import ast
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "to"):
            continue
        src = node.func.value
        if not (isinstance(src, ast.Call) and isinstance(src.func, ast.Attribute) and src.func.attr == "from_numpy"):
            continue
        names_device = any(k.arg == "device" for k in node.keywords)
        positional_not_dtype = any("dtype" not in ast.unparse(a).lower() for a in node.args)
        if names_device or positional_not_dtype:
            yield node.lineno


def test_the_reader_sees_a_device_held_in_a_variable_and_lets_a_dtype_cast_pass():
    import ast
    seen = list(_moved_after_upload(ast.parse(
        "a = T.from_numpy(x).to(dev)\n"
        "b = T.from_numpy(x).to(device=d)\n"
        "c = T.from_numpy(np.array([1],\n    dtype=np.int64)).to(f'cuda:{i}')\n"
        "d = T.from_numpy(x).to(DType.FLOAT16)\n"
        "e = T.from_numpy(x).to(dtype=dt)\n"
        "f = T.from_numpy(x, device=3)\n")))
    assert seen == [1, 2, 3]


def test_no_upload_in_the_library_is_written_as_from_numpy_then_to_a_device():
    """The library's own source only, found from this file (tests/ beside src/): a walk out of the repository by a
    guessed layout read the library's files on one machine and nothing at all on another."""
    import ast
    from pathlib import Path
    import nbxtensor
    repo = Path(__file__).resolve().parents[1]
    src = repo / "src" / "nbxtensor"
    files = sorted(src.rglob("*.py"))
    assert files, src
    imported = Path(nbxtensor.__file__).resolve()
    if not {"site-packages", "dist-packages"} & set(imported.parts):          # an installed wheel is another copy
        assert imported.parent == src.resolve(), (src, imported)
    bad = []
    for f in files:
        bad += [f"{f.relative_to(repo)}:{n}" for n in _moved_after_upload(ast.parse(f.read_text()))]
    assert not bad, bad
