"""An operation asked in float64 is computed in float64: the kernel, the numbers it is given, and the door.

Without a card: the launcher's binding is read as it is, and NVIDIA's instructions are generated for one architecture
by the compiler alone (no driver, no launch). The values themselves are proven on a card
(`test_fp64_values_on_the_card.py`)."""
import ast
import importlib
import inspect
import pkgutil
import re
import textwrap

import numpy as np
import pytest

import nbxtensor._impl.ops as ops
from nbxtensor._impl import fp64, kernel_identity
from nbxtensor._impl.kernel_identity import kernel
from nbxtensor.backend.launcher import nbx_binder

for _m in pkgutil.iter_modules(ops.__path__):
    importlib.import_module(f"nbxtensor._impl.ops.{_m.name}")


class _Ptr:
    """A tensor to the binder: an address and a dtype."""
    def __init__(self, dtype):
        self.dtype = type("D", (), {"name": dtype})()

    def data_ptr(self):
        return 4096


def _jit(name):
    k = kernel(name)
    while not hasattr(k, "arg_names"):
        k = k.fn
    return k


def _bound(name, dtype, **values):
    k = _jit(name)
    args = [_Ptr(dtype) if n.endswith("_ptr") else values.get(n, 7) for n in k.arg_names if n not in ("BLOCK_SIZE", "INT_EXP")]
    return dict(zip(k.arg_names, nbx_binder(k, args, {"BLOCK_SIZE": 64})[1]))


@pytest.mark.parametrize("name,number", [("mul.scalar", "scalar"), ("div.scalar", "scalar"), ("add.scalar", "scalar"),
                                         ("arange", "step"), ("pow.forward", "exponent"), ("pow.scalar_base", "base"),
                                         ("full", "fill_value"), ("clamp.forward", "min_val")])
def test_a_number_given_to_a_launch_over_fp64_elements_is_an_fp64_number(name, number):
    k = _jit(name)
    given = {p: 0.1 for p in k.arg_names if p in ("scalar", "start", "step", "exponent", "base", "fill_value", "min_val", "max_val")}
    if name == "clamp.forward":
        args = [_Ptr("float64"), _Ptr("float64"), 7, 0.1, 0.9]
        spec = dict(zip(k.arg_names, nbx_binder(k, args, {"has_min": True, "has_max": True, "BLOCK_SIZE": 64})[1]))
        assert spec[number] == ("fp64", None)
        return
    assert _bound(name, "float64", **given)[number] == ("fp64", None)
    for narrow in ("float32", "float16", "bfloat16"):
        assert _bound(name, narrow, **given)[number] == ("fp32", None)


def _ptx(name, dtype, numbers, overrides=None):
    """The NVIDIA instructions of kernel `name` over `dtype`, from the compiler alone."""
    from triton.backends.compiler import GPUTarget
    from triton.backends.nvidia import compiler as nv
    from triton.compiler.compiler import ASTSource, make_backend
    from triton._C.libtriton import ir
    held = nv.get_ptx_version_from_options
    nv.get_ptx_version_from_options = lambda *a, **k: 80          # the header's version, which asks a Linux program
    try:
        k, backend = _jit(name), make_backend(GPUTarget("cuda", 70, 32))
        params = inspect.signature(k.fn).parameters
        const = {n: (p.default if p.default is not inspect._empty else {"BLOCK_SIZE": 64, "NDIM": 2, "BLOCK_M": 8,
                                                                         "BLOCK_N": 64, "OP": "maximum"}.get(n, True))
                 for n, p in params.items() if "constexpr" in str(p.annotation)}
        if "act_func" in const:
            const["act_func"] = "gelu"
        if overrides:
            const.update(overrides)
        sig = {n: ("*i64" if re.search("shape|stride", n) else "*" + dtype) if re.search("_ptr$|_buf$|_strides$|^shape$|^X$|^Out$", n)
               and not re.search("^stride_", n) else (numbers if n in _NUMBERS else "i64") for n in params if n not in const}
        src = ASTSource(k, sig, const, {})
        options = backend.parse_options({"num_warps": 4})
        context = ir.context()
        ir.load_dialects(context)
        backend.load_dialects(context)
        out = src.make_ir(backend.target, options, backend.get_codegen_implementation(options), backend.get_module_map(), context)
        stages = {}
        backend.add_stages(stages, options, src.language)
        for ext, stage in stages.items():
            if ext == "cubin":
                break
            out = stage(out, {})
        return re.sub(r"//.*", "", out.split(".section\t.debug")[0])
    finally:
        nv.get_ptx_version_from_options = held


_NUMBERS = {"scalar", "start", "step", "exponent", "base", "fill_value", "value", "alpha", "beta", "threshold", "divisor",
            "negative_slope", "min_val", "max_val", "correction", "inverse"}


def _is_launched(name):
    """A kernel a launch binds to memory; the others are parts of one, compiled with it."""
    return any(re.search("_ptr$|^X$|^Out$", n) for n in _jit(name).arg_names)


_ELEMENT_WISE = sorted(filter(_is_launched, (fp64.COMPUTES | {
    "cos.forward", "sin.forward", "exp.forward", "exp2.forward", "log.forward", "log2.forward", "sqrt.forward",
    "reciprocal.forward", "sigmoid.forward", "silu.forward", "erf.forward", "le.forward", "le.scalar", "floor.forward",
    "floor.ceil_forward", "floor.trunc_forward", "add.scalar", "mul.scalar", "div.scalar", "sub.rsub_forward", "arange",
    "add.forward", "sub.forward", "mul.forward", "div.forward", "full", "fill", "pow.scalar_base", "pow.elements",
    "floor_divide.forward", "floor_divide.scalar"})
    - {"argmin", "atan2.atan", "atan2.unit", "cummax.scan_part_max", "cummin.scan_part_min", "floor.round_half_even",
       "cumsum.scan_part_sum", "cumsum.scan_part_sum_abc", "max_reduce", "min_reduce", "trace", "copy", "strided_copy.nd",
       "floor_divide.of_floats", "remainder.of_floats", "maximum.of_floats",
       "floor.of_subnormals", "floor.whole_above", "floor.whole_below", "remainder.signed_zero"}))
#: the device library's own double functions that read an fp32 estimate or the high word inside (`__nv_tanh`, `__nv_erf`)
_LIBRARY_ESTIMATES = {"tanh.forward", "erf.forward", "mish.forward", "gelu.forward", "glu.forward"}
#: the kernels that choose the larger or the smaller of two floats by their bits
_BY_THE_BITS = {"maximum.forward", "minimum.forward", "clamp.forward", "relu.forward", "binary_strided.elements_strided_nd"}


@pytest.mark.parametrize("name", _ELEMENT_WISE)
def test_the_instructions_of_an_element_wise_kernel_over_fp64_never_pass_through_fp32(name):
    code = _ptx(name, "fp64", "fp64")
    if name in _BY_THE_BITS:            # no float instruction at all: 64 bits are loaded, compared and stored
        assert re.search(r"ld\.global[.\w]*\.b64", code) and re.search(r"st\.global[.\w]*\.b64", code)
        assert ".f32" not in code and ".f16" not in code
    else:
        assert ".f64" in code or name in ("full", "fill")
    if name not in _LIBRARY_ESTIMATES:
        assert not re.search(r"cvt\.\w+\.f32\.f64|cvt\.f64\.f32", code)
    assert "rsqrt.approx" not in code


def test_an_fp32_number_would_be_seen():
    """The check above can fail: the number handed in fp32, as the launcher did, shows as a widening."""
    assert re.search(r"cvt\.f64\.f32", _ptx("div.scalar", "fp64", "fp32"))


def test_binary_strided_pow_in_fp64_never_passes_through_fp32():
    """`binary_strided.elements_strided_nd` with OP="pow" uses fp64 libdevice.pow, never the fp32 formula."""
    code = _ptx("binary_strided.elements_strided_nd", "fp64", "fp64", overrides={"OP": "pow"})
    assert ".f64" in code
    assert not re.search(r"cvt\.\w+\.f32\.f64|cvt\.f64\.f32", code)


def test_maximum_of_floats_is_registered_in_fp64_computes():
    """`maximum.of_floats` stays registered in `fp64.COMPUTES` (cardless guard)."""
    assert "maximum.of_floats" in fp64.COMPUTES
    assert "maximum.of_floats" in kernel_identity.REGISTRY
    assert "maximum.of_floats" not in fp64.REFUSES


def _source(k):
    while not inspect.isfunction(k):
        k = k.fn
    return k.__name__, textwrap.dedent(inspect.getsource(k))


def test_every_kernel_that_names_a_narrower_float_is_judged():
    """A kernel whose source names a narrower float (or a matrix product) either has an fp64 branch or is refused: a
    new one in neither list fails here, by name."""
    unjudged = []
    for name, k in kernel_identity.REGISTRY.items():
        tree = ast.parse(_source(k)[1])
        code = ast.unparse(tree).replace(repr(ast.get_docstring(tree.body[0]) or "\0"), "")
        if re.search(r"tl\.float32|tl\.float16|tl\.bfloat16|tl\.dot\(", code) and name not in fp64.COMPUTES | fp64.REFUSES:
            unjudged.append(name)
    assert not [n for n in unjudged if not n.startswith("ew_canary")], unjudged
    assert not fp64.COMPUTES & fp64.REFUSES
    assert not (fp64.COMPUTES | fp64.REFUSES) - set(kernel_identity.REGISTRY)


@pytest.mark.parametrize("name", ["matmul", "softmax.forward", "layernorm.forward", "conv2d.forward", "attention.flash.forward"])
def test_a_kernel_that_computes_in_fp32_refuses_fp64_elements_by_name(name):
    with pytest.raises(fp64.Fp64Refused, match=re.escape(name)):
        fp64.refuse_narrowing(kernel(name))


def test_the_launcher_asks_the_door():
    k = _jit("softmax.forward")
    args = [_Ptr("float64") if n.endswith("_ptr") else 7 for n in k.arg_names]
    with pytest.raises(fp64.Fp64Refused):
        nbx_binder(k, args, {})
    nbx_binder(k, [_Ptr("float32") if n.endswith("_ptr") else 7 for n in k.arg_names], {})
