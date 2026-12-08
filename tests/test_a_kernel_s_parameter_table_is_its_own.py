"""The launcher's parameter table of a kernel is that kernel's, never the table of a kernel that lived before it
(the library suite's order-dependent red: `test_a_kernel_its_signature_does_not_determine_...` read
another test's freed kernel's parameters, `['o', 'n']`, and failed with KeyError 'width' in the whole suite only).

The table was cached by `id(kernel)`; Python gives a freed object's id to the next one, so a kernel built at run time
(a test's local kernel, an application's generated one) could launch with a dead kernel's parameter names.

What it would do if the claim were wrong: among kernels built and freed one after another, one reads the names of a
kernel before it — red."""
from nbxtensor.backend import launcher


class _Param:
    def __init__(self, name):
        self.name, self.is_constexpr, self.has_default, self.default = name, False, False, None
        self.do_not_specialize = self.do_not_specialize_on_alignment = False


class _Kernel:
    def __init__(self, names):
        self.params = [_Param(n) for n in names]


def test_each_kernel_reads_its_own_parameter_names():
    ids, wrong = set(), []
    for i in range(50):
        k = _Kernel([f"p{i}_a", f"p{i}_b"])           # built, read, freed: the next one is likely given its id
        ids.add(id(k))
        names = [row[0] for row in launcher._param_table(k)]
        if names != [f"p{i}_a", f"p{i}_b"]:
            wrong.append((i, names))
        del k
    assert len(ids) < 50, "no id was reused here: this run proves nothing"
    assert not wrong, wrong[:3]


def test_each_kernel_gets_its_own_compiled_cache(monkeypatch):
    """The launcher's per-kernel compiled cache (`_binder`) holds compiled binaries by specialization: inherited
    through a reused id, a new kernel would launch a freed kernel's binary for the same specialization."""
    import triton.compiler
    monkeypatch.setattr(triton.compiler, "make_backend", lambda target: object())
    monkeypatch.setattr(launcher, "target", lambda: None)
    ids, shared, before = set(), [], None
    for i in range(50):
        k = _Kernel([f"p{i}"])
        ids.add(id(k))
        b = launcher._binder(k)
        if b is before:
            shared.append(i)
        before = b
        del k
    assert len(ids) < 50, "no id was reused here: this run proves nothing"
    assert not shared, shared[:5]
