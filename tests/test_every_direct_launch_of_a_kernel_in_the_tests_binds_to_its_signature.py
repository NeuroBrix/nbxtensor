"""A card test that launches a kernel past its tuner (`kernel.fn[grid](...)`) hands it every parameter the kernel
declares, each at its own place. Without a card such a test is skipped, so an argument added to a kernel breaks it
unseen: `conv2d_forward_kernel` gained `batch_dim_key` and one of its callers kept landing its strides one place early.
Read from the sources, no card."""
import ast
import pathlib

import pytest

HERE = pathlib.Path(__file__).parent
KERNELS = HERE.parent / "src" / "nbxtensor" / "_impl" / "ops"


def _kernels():
    found = {}
    for path in sorted(KERNELS.rglob("*.py")):
        for n in ast.parse(path.read_text()).body:
            if isinstance(n, ast.FunctionDef) and any(
                    ast.unparse(d).split("(")[0] == "triton.jit" for d in n.decorator_list):
                found.setdefault(n.name, []).append(n)
    return found


KERNEL = _kernels()
#: What `triton.jit` reads for itself: launch options no kernel declares.
OPTIONS = {"num_warps", "num_stages", "num_ctas"}


def _launches():
    """(file:line, kernel, call) of every `<kernel>.fn[...](...)` of the tests whose kernel is named there."""
    for path in sorted(HERE.rglob("*.py")):
        text = path.read_text()
        if ".fn[" not in text:
            continue
        for n in ast.walk(ast.parse(text)):
            f = n.func if isinstance(n, ast.Call) else None
            if isinstance(f, ast.Subscript) and isinstance(f.value, ast.Attribute) and f.value.attr == "fn":
                name = ast.unparse(f.value.value).split(".")[-1]
                if name in KERNEL:
                    yield pytest.param(name, n, id=f"{path.name}:{n.lineno}")


def _unbound(kernel, call):
    """What this call leaves wrong: the first misplaced argument, or the parameters it never gives. `*t.stride()` fills
    the run of parameters `<operand>_..._stride` of one operand."""
    names = [a.arg for a in kernel.args.args]
    required, at = names[:len(names) - len(kernel.args.defaults)], 0
    for arg in call.args:
        if not isinstance(arg, ast.Starred):
            at += 1
            continue
        assert ast.unparse(arg.value).endswith(".stride()"), f"unread: {ast.unparse(arg)}"
        if at >= len(names) or not names[at].endswith("_stride"):
            return f"{ast.unparse(arg)} lands on {names[at:at + 1]}"
        operand = names[at].split("_")[0]
        if at and names[at - 1].endswith("_stride") and names[at - 1].split("_")[0] == operand:
            return f"{ast.unparse(arg)} starts in the middle of the strides, at {names[at]}"
        while at < len(names) and names[at].endswith("_stride") and names[at].split("_")[0] == operand:
            at += 1
    if at > len(names):
        return f"{at} positional arguments for {len(names)} parameters"
    given, named = names[:at], [k.arg for k in call.keywords if k.arg and k.arg not in OPTIONS]
    wrong = [k for k in named if k in given or k not in names]
    missing = [] if any(k.arg is None for k in call.keywords) else [p for p in required if p not in given + named]
    return f"wrong names {wrong}, missing {missing}" if wrong or missing else None


@pytest.mark.parametrize("name,call", list(_launches()))
def test_a_direct_launch_gives_every_parameter_its_place(name, call):
    (kernel,) = KERNEL[name]
    assert _unbound(kernel, call) is None


def test_the_launches_are_found():
    assert "conv2d_forward_kernel" in {p.values[0] for p in _launches()}


@pytest.mark.parametrize("call,wrong", [
    ("k(x, 1, 2, *x.stride(), size=3)", None),
    ("k(x, 1, *x.stride(), size=3)", "*x.stride() lands on ['n_key']"),
    ("k(x, 1, 2, 3, *x.stride(), size=3)", "*x.stride() starts in the middle of the strides, at x_col_stride"),
    ("k(x, 1, 2, *x.stride())", "wrong names [], missing ['size']"),
    ("k(x, 1, 2, *x.stride(), size=3, other=1)", "wrong names ['other'], missing []"),
    ("k(x, 1, 2, *x.stride(), size=3, n=1)", "wrong names ['n'], missing []"),
    ("k(x, 1, 2, *x.stride(), size=3, num_warps=4, num_stages=2)", None),
    ("k(x, 1, 2, *x.stride(), **tile)", None),
    ("k(x, 1, 2, 3, 4, 5, 6, 7)", "8 positional arguments for 7 parameters"),
])
def test_a_misplaced_argument_is_named(call, wrong):
    kernel = ast.parse("def k(x_pointer, n, n_key, x_row_stride, x_col_stride, size, block=8): pass").body[0]
    assert _unbound(kernel, ast.parse(call).body[0].value) == wrong
