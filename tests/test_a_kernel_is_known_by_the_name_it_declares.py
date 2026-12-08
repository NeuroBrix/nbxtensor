"""A kernel's identity is the stable name it declares, never its module path:
every autotune key, certificate file and census record about a kernel is built from that name, so moving
its code or porting it touches no data.

What it would do if the claim were wrong: an undeclared kernel answered with its module path, a name taken twice, a
malformed or backend-naming name accepted, a wrapper hiding the name, or an autotune identity or certificate file
still carrying a module path — each red."""
import pytest

from nbxtensor._impl import kernel_identity as K


class _Jit:
    """A stand-in jit function: what the decorator receives (it holds its Python function in `fn`)."""

    def __init__(self, qualname):
        def body():
            pass
        body.__qualname__ = qualname
        self.fn = body
        self.__name__ = qualname


class _Wrapper:
    """A stand-in autotune or heuristics wrapper: it holds what it wraps in `fn`."""

    def __init__(self, inner):
        self.fn = inner


@pytest.fixture
def clean_registry(monkeypatch):
    monkeypatch.setattr(K, "REGISTRY", {})
    monkeypatch.setattr(K, "TRAITS", {})            # a test declaration never overwrites a real kernel's traits
    return K.REGISTRY


def test_a_declared_name_is_read_through_its_wrappers(clean_registry):
    k = K.kernel_identity("softmax.forward")(_Jit("softmax_forward_kernel"))
    assert K.name_of(k) == "softmax.forward"
    assert K.name_of(_Wrapper(_Wrapper(k))) == "softmax.forward"
    assert K.kernel("softmax.forward") is k and K.names() == ("softmax.forward",)


def test_an_undeclared_kernel_is_refused_never_given_its_path(clean_registry):
    with pytest.raises(K.KernelNameMissing, match="declares no kernel name"):
        K.name_of(_Jit("matmul_kernel"))


def test_a_name_is_taken_once(clean_registry):
    K.kernel_identity("matmul")(_Jit("a"))
    with pytest.raises(K.KernelNameTaken, match="'matmul'"):
        K.kernel_identity("matmul")(_Jit("b"))


@pytest.mark.parametrize("bad", ["Matmul", "matmul.", ".matmul", "mat-mul", "matmul_kernel", "attention.triton",
                                 "cuda_copy", "ops.add", "nbx.add", "copy.metal"])
def test_a_malformed_or_backend_naming_name_is_refused(bad):
    with pytest.raises(K.KernelNameRefused):
        K.kernel_identity(bad)


@pytest.mark.parametrize("good", ["matmul", "softmax.forward_looped", "attention.flash_m8n8k4", "loops.drop", "flip.rank1"])
def test_a_word_is_refused_whole_never_inside_another(good):
    K.kernel_identity(good)            # only checks the name


def test_the_autotune_identity_is_the_declared_name(clean_registry):
    from nbxtensor.ops import autotune_cache
    k = K.kernel_identity("matmul")(_Jit("matmul_kernel"))
    assert autotune_cache.qual_of(_Wrapper(k)) == "matmul"
    with pytest.raises(K.KernelNameMissing):
        autotune_cache.qual_of(_Wrapper(_Jit("matmul_kernel")))


def test_every_name_data_recorded_a_kernel_under_maps_to_its_declared_name():
    from nbxtensor import kernel_names
    table = kernel_names.renames()
    assert table["nbxtensor.ops.flash_attention.flash_attention_certified_kernel"] == "attention.flash.forward"
    assert table["nbxtensor.ops.matmul.matmul_kernel"] == "matmul"
    assert table["addmm_kernel"] == "matmul.addmm"                  # a certificate file is named by the function
    assert set(table.values()) <= set(kernel_names.declared())
    assert not any(p.startswith("nbxtensor._impl.") for p in table), "a path no data ever recorded"


def test_a_certificate_file_is_named_by_the_kernel_name():
    from nbxtensor.ops import autotune_certified as C
    p = C.file_for("apple", "apple_m4_pro", "softmax.forward", "fp32")
    assert p.name == "softmax.forward.fp32.json" and p.parent.name == "apple_m4_pro"


def test_every_library_kernel_declares_its_name():
    import importlib
    import pkgutil
    import nbxtensor
    missing = []
    for info in pkgutil.walk_packages(nbxtensor.__path__, "nbxtensor."):
        try:
            mod = importlib.import_module(info.name)
        except Exception:
            continue
        for v in vars(mod).values():
            if type(v).__name__ in ("JITFunction", "GluonJITFunction") and getattr(getattr(v, "fn", None), "__module__", "") == info.name:
                try:
                    K.name_of(v)
                except K.KernelNameMissing:
                    missing.append(f"{info.name}.{v.__name__}")
    assert not missing, (len(missing), missing[:10])
