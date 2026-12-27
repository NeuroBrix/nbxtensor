"""An allocation or a cast made after a tensor takes its `nbx_dtype`, never its `dtype`: `dtype` is the Triton type a
kernel stores through, which names a boolean uint8, so the result of an operation on a mask is no longer a mask.

The control reads the code (`ast`), the whole library. Three readings of a `dtype` are not a tensor's Triton type and
are told by what they are: code inside a `@triton.jit` kernel (its values are Triton's), numpy's own constructors, and
`self.dtype` of a class that is not the tensor."""
import ast
from pathlib import Path

import nbxtensor
import pytest

ROOT = Path(nbxtensor.__file__).parent
MAKERS = {"empty", "zeros", "ones", "full", "tensor", "from_numpy", "empty_host", "empty_like", "zeros_like", "ones_like",
          "full_like", "new_empty", "new_zeros", "new_ones", "new_full", "arange", "to", "Tensor"}
#: what is read there is not a tensor: an entry of a file's layout, whose `dtype` is the library's own, the array of
#: another library, after the tensor was told apart by `isinstance`, and a cost's operand (`operand.Spec`), whose `dtype`
#: is the library's name.
NOT_A_TENSOR = {"io/direct.py:_host_views", "tensor.py:type_as", "_impl/ops/attention_wrappers.py:math_attention_cost",
                "_impl/ops/attention_wrappers.py:chunked_math_attention_cost",
                "_impl/ops/attention_wrappers.py:flash_attention_cost"}


def _name(node):
    return node.attr if isinstance(node, ast.Attribute) else getattr(node, "id", None)


def _is_kernel(node):
    return isinstance(node, ast.FunctionDef) and any(
        "jit" == _name(d.func if isinstance(d, ast.Call) else d) for d in node.decorator_list)


def _reads_a_triton_type(node, aliases, in_tensor):
    """Whether an argument is `<x>.dtype`, or a name bound to one; a conditional is its two answers."""
    if isinstance(node, ast.IfExp):
        return _reads_a_triton_type(node.body, aliases, in_tensor) or _reads_a_triton_type(node.orelse, aliases, in_tensor)
    if isinstance(node, ast.BoolOp):
        return any(_reads_a_triton_type(v, aliases, in_tensor) for v in node.values)
    if isinstance(node, ast.Call) and _name(node.func) in ("parse_dtype", "str"):
        return any(_reads_a_triton_type(a, aliases, in_tensor) for a in node.args)
    if isinstance(node, ast.Name):
        return node.id in aliases
    return (isinstance(node, ast.Attribute) and node.attr == "dtype"
            and (in_tensor or _name(node.value) != "self"))


def allocations_with_a_triton_type(source, where):
    """`where:function` of every maker called outside a kernel with a tensor's `dtype`, and of every `parse_dtype` of one:
    the library's type it gives back is already the wrong one, whatever it is handed to next."""
    found = []

    def visit(node, function, aliases, in_tensor):
        for child in ast.iter_child_nodes(node):
            if _is_kernel(child):
                continue
            if isinstance(child, ast.ClassDef):
                visit(child, child.name, set(), child.name == "Tensor")
                continue
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                bound = {t.id for n in ast.walk(child) if isinstance(n, ast.Assign)
                         and _reads_a_triton_type(n.value, set(), in_tensor) for t in n.targets if isinstance(t, ast.Name)}
                visit(child, child.name, bound, in_tensor)
                continue
            if isinstance(child, ast.Call) and _name(child.func) in MAKERS | {"parse_dtype"} \
                    and _name(getattr(child.func, "value", None)) != "np":
                given = [*child.args, *(k.value for k in child.keywords)]
                if any(_reads_a_triton_type(a, aliases, in_tensor) for a in given):
                    found.append(f"{where}:{function}")
            visit(child, function, aliases, in_tensor)

    visit(ast.parse(source), "module", set(), False)
    return found


def _library():
    return {str(p.relative_to(ROOT)): p.read_text() for p in sorted(ROOT.rglob("*.py"))}


def test_no_allocation_takes_a_triton_type():
    found = {f for where, source in _library().items() for f in allocations_with_a_triton_type(source, where)}
    assert found == NOT_A_TENSOR


@pytest.mark.parametrize("where, function, good, bad", [
    ("_impl/ops/index_wrappers.py", "index_select_wrapper",
     "_nt.empty(out_shape, dtype=x.nbx_dtype", "_nt.empty(out_shape, dtype=x.dtype"),
    ("_impl/ops/reduction_wrappers.py", "amax_wrapper",
     "_nt.empty(batch_dim, dtype=x.nbx_dtype", "_nt.empty(batch_dim, dtype=x.dtype"),
    ("_impl/ops/index_wrappers.py", "masked_fill", "value.to(x.nbx_dtype)", "value.to(x.dtype)"),
    ("fused_ops.py", "fused_residual_rms_norm", "is not None else x.nbx_dtype", "is not None else parse_dtype(x.dtype)"),
])
def test_the_control_catches_the_triton_type_put_back(where, function, good, bad):
    source = _library()[where]
    assert good in source
    assert f"{where}:{function}" in allocations_with_a_triton_type(source.replace(good, bad), where)


@pytest.mark.parametrize("body, caught", [
    ("def f(x):\n    return empty((2,), x.dtype)", True), ("def f(x):\n    d = x.dtype\n    return empty((2,), dtype=d)", True),
    ("def f(x, d):\n    return empty((2,), dtype=d if d else x.dtype)", True),
    ("def f(x, d):\n    return empty((2,), dtype=d or x.dtype)", True),
    ("def f(x):\n    return empty((2,), dtype=parse_dtype(x.dtype))", True),
    ("def f(x):\n    d = parse_dtype(x.dtype)\n    return _empty((2,), dtype=d)", True),
    ("def f(x):\n    return g(parse_dtype(str(x.dtype)))", True),
    ("def f(x, d):\n    return g(parse_dtype(d))", False),
    ("def f(x):\n    return g(x.dtype)", False),
    ("class Tensor:\n    def f(self):\n        return empty((2,), self.dtype)", True),
    ("class Pool:\n    def f(self):\n        return empty((2,), self.dtype)", False),
    ("def f(x):\n    return empty((2,), x.nbx_dtype)", False), ("def f(x):\n    return np.empty((2,), x.dtype)", False),
    ("@triton.jit\ndef k(x):\n    return tl.zeros([2], dtype=x.dtype)", False),
])
def test_the_control_tells_a_tensor_s_type_from_the_others(body, caught):
    assert bool(allocations_with_a_triton_type(body, "m")) is caught
