"""Static AST guard: universal tests must never hardcode CUDA device strings or libcudart.

On Apple Metal (and future non-CUDA backends), `Tensor.from_numpy(..., device="cuda:0")`
raises because `device.kind != gpu_backend()`, and `ctypes.CDLL("libcudart.so")` fails
silently so memory-gated tests skip with "0.0 GB free" instead of running on Metal.

This guard enforces two rules across all `tests/**/*.py` files (ignoring docstrings and
this guard file itself):
  - Rule A: no `libcudart` or `cudaMemGetInfo` string literal and no `def _cuda_free_bytes`
    outside the closed table `LIBCUDART_ALLOWED_FILES`.
  - Rule B: no `"cuda:0"` string literal and no `device="cuda"` keyword argument outside
    the closed tables `CUDA_ONLY_CARD_TEST_FILES` (each verified to carry an explicit CUDA
    `skipif` guard) and `UNIT_CONTRACT_OR_FAKE_CARD_FILES` (unit tests using fake tensors,
    monkeypatched backends, or device-name contract checks).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
REPO_ROOT = TESTS_DIR.parent
SELF_REL = Path(__file__).resolve().relative_to(REPO_ROOT).as_posix()

LIBCUDART_ALLOWED_FILES: dict[str, str] = {
    "tests/test_device_rng_graph_capture.py": (
        "CUDA stream capture / cuGraph proof guarded by _has_cuda()"
    ),
    "tests/test_a_device_question_the_runtime_refuses_is_raised_by_name.py": (
        "unit table of driver call names (cudaMemGetInfo) for error-message contract"
    ),
    "tests/test_the_device_runtime_is_reached_from_one_seam.py": (
        "static runtime-seam guard verifying src/ never loads libcudart directly"
    ),
}

CUDA_ONLY_CARD_TEST_FILES: dict[str, str] = {
    "tests/test_an_element_wise_tile_is_proven_on_the_variant_it_reaches.py": (
        "CUDA-only card proof guarded by @pytest.mark.skipif(not _cuda(), ...)"
    ),
    "tests/test_device_rng_graph_capture.py": (
        "CUDA stream capture proof guarded by @pytest.mark.skipif(not _has_cuda(), ...)"
    ),
    "tests/test_a_decode_step_replayed_after_a_parked_cache_gives_the_eager_bytes.py": (
        "CUDA stream capture proof guarded by @pytest.mark.skipif(_rt.gpu_backend() != 'cuda' ...)"
    ),
    "tests/test_no_tensor_item_during_graph_recording.py": (
        "CUDA graph recording proof guarded by @pytest.mark.skipif(not _has_cuda(), ...)"
    ),
}

UNIT_CONTRACT_OR_FAKE_CARD_FILES: dict[str, str] = {
    "tests/_doors_namespaces_and_tensor.py": (
        "the doors that read a device's name are given the spellings their contract lists; no card is addressed by them"
    ),
    "tests/test_a_bf16_weight_past_the_half_range_is_held_at_65504_and_a_nan_stays_one.py": (
        "unit test using simulated _direct_card.HostCard"
    ),
    "tests/test_a_composite_s_unnamed_product_is_not_under_the_contract.py": (
        "unit test using _Fake tensor double"
    ),
    "tests/test_a_device_name_is_read_once_for_every_backend.py": (
        "device_names parser contract testing mps:0 and cuda:0 names"
    ),
    "tests/test_a_direct_read_gives_the_reference_reader_s_bytes_per_dtype.py": (
        "unit test using simulated _direct_card.HostCard (card cell uses gpu_backend())"
    ),
    "tests/test_a_direct_read_refuses_a_bad_file_or_a_bad_size_by_name.py": (
        "unit test using simulated _direct_card.HostCard"
    ),
    "tests/test_a_fixed_state_is_allocated_zero_written_reordered_copied_and_forgotten.py": (
        "unit test under monkeypatched host allocator fixture"
    ),
    "tests/test_a_host_tensor_never_takes_a_device_short_path.py": (
        "unit test with monkeypatched runtime and fake allocator pool"
    ),
    "tests/test_a_launch_grid_past_the_axis_limit_is_split.py": (
        "unit test with monkeypatched gpu_backend returning cuda"
    ),
    "tests/test_a_launch_s_reference_reads_its_second_operand_once.py": (
        "unit test using SimpleNamespace fake tensor"
    ),
    "tests/test_a_product_stores_the_width_its_caller_passes.py": (
        "unit test using _Op fake tensor and monkeypatched empty"
    ),
    "tests/test_a_read_s_weights_are_converted_together.py": (
        "unit test using simulated _direct_card.HostCard"
    ),
    "tests/test_a_staging_slot_is_reused_only_once_the_event_after_its_copies_completed.py": (
        "unit test using simulated _direct_card.HostCard"
    ),
    "tests/test_a_tensor_goes_where_it_is_told_or_refuses.py": (
        "unit test with monkeypatched gpu_backend and fake allocator"
    ),
    "tests/test_a_weight_load_maps_no_file.py": (
        "unit test using simulated _direct_card.HostCard"
    ),
    "tests/test_adjacent_tensors_are_read_in_runs_within_the_gap_and_the_bound.py": (
        "unit test using simulated _direct_card.HostCard"
    ),
    "tests/test_an_explicit_fp16_is_not_a_missing_dtype.py": (
        "unit test using SimpleNamespace fake tensor"
    ),
    "tests/test_backend_seam.py": (
        "unit test checking TensorDesc metadata with SimpleNamespace"
    ),
    "tests/test_batch_norm_and_linalg_norm.py": (
        "unit test using _FakeTensor double"
    ),
    "tests/test_conv_transpose2d_and_fold.py": (
        "unit tests using _FakeTensor / _TensorObj doubles"
    ),
    "tests/test_device_placement_on_non_cuda_non_metal_backend.py": (
        "unit contract test verifying foreign cuda:0 refusal on other backends"
    ),
    "tests/test_gemm_route_no_tensor_leak.py": (
        "unit test using fake tensor class with default device string"
    ),
    "tests/test_lstm_fused_cell.py": (
        "unit test using _FakeTensor double"
    ),
    "tests/test_native_core.py": (
        "unit test using mock tensor object"
    ),
    "tests/test_phase1_kernels_and_routes.py": (
        "unit test using raw-pointer Tensor and _FakeKernel"
    ),
    "tests/test_the_delta_rule_measure_runs_its_reference_under_the_interpreter_named.py": (
        "unit test checking CLI --device forwarding with monkeypatched subprocess.run"
    ),
    "tests/test_the_functional_names_place_on_a_named_device.py": (
        "unit contract test verifying cuda:0 is refused when gpu_backend() == metal"
    ),
    "tests/test_the_host_reads_a_unified_tensor_where_it_lies.py": (
        "unit test using raw-pointer Tensor with monkeypatched gpu_backend == cuda"
    ),
    "tests/test_the_last_memory_mechanisms_leave_the_triton_engine.py": (
        "unit test using _HostT fake tensor object"
    ),
    "tests/test_the_lstm_recurrence_is_outside_the_contract.py": (
        "unit test using _Operand / SimpleNamespace fake tensors"
    ),
    "tests/test_topk_stage2_merge.py": (
        "unit test using _FakeTensor double"
    ),
    "tests/test_a_block_of_a_replaced_runtime_never_frees_a_live_tensor_s.py": (
        "unit test using fake runtime and _NATIVE.fast_empty with simulated device label"
    ),
    "tests/test_a_copy_between_two_cards_waits_for_its_source_and_keeps_it_alive.py": (
        "unit test using raw-pointer Tensor double with positional cuda device string"
    ),
    "tests/test_a_device_context_is_given_back_whole.py": (
        "unit test using raw-pointer Tensor doubles with monkeypatched DeviceAllocator"
    ),
    "tests/test_a_tensor_names_the_device_its_memory_is_on.py": (
        "unit contract test constructing zero-size raw Tensor under monkeypatched gpu_backend"
    ),
    "tests/test_device_select_specifiers.py": (
        "unit contract table of device specifier strings (metal:0, cuda:1, rocm:2)"
    ),
    "tests/test_dtype_device_none_shadowing.py": (
        "unit test using zero-pointer fake Tensor and device string contract checks"
    ),
    "tests/test_pinned_host_allocator.py": (
        "unit test using raw-pointer Tensor doubles over fake stream ops"
    ),
    "tests/test_vector_norm_axes_and_device_label.py": (
        "unit contract test verifying device_label refuses string cuda:0"
    ),
}


def _docstring_constant_ids(tree: ast.AST) -> set[int]:
    """Return ids of AST Constant nodes that serve as module/class/function docstrings."""
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def scan_rule_a_source(source: str, filename: str = "<memory>") -> list[tuple[int, str]]:
    """Find forbidden libcudart / cudaMemGetInfo literals or _cuda_free_bytes definitions."""
    tree = ast.parse(source, filename=filename)
    doc_ids = _docstring_constant_ids(tree)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_cuda_free_bytes":
            hits.append((node.lineno, "def _cuda_free_bytes"))
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_ids
        ):
            if "libcudart" in node.value:
                hits.append((node.lineno, f"libcudart literal {node.value!r}"))
            elif "cudaMemGetInfo" in node.value:
                hits.append((node.lineno, f"cudaMemGetInfo literal {node.value!r}"))
    return sorted(hits)


_CUDA_INDEX_RE = re.compile(r"^cuda:\d+$")
_TENSOR_CONSTRUCTORS_AND_TRANSFERS = frozenset({
    "Tensor", "from_raw", "from_numpy", "from_dlpack",
    "empty", "zeros", "ones", "full", "arange", "linspace", "eye",
    "rand", "randn", "tensor", "to", "as_tensor",
})


def scan_rule_b_source(source: str, filename: str = "<memory>") -> list[tuple[int, str]]:
    """Find hardcoded "cuda:N" literals, f-strings `f"cuda:{...}"`, keyword `device="cuda"`,
    or positional `"cuda"` arguments in tensor constructors/transfers."""
    tree = ast.parse(source, filename=filename)
    doc_ids = _docstring_constant_ids(tree)
    hits: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in doc_ids
            and _CUDA_INDEX_RE.match(node.value)
        ):
            hits.append((node.lineno, f'string literal "{node.value}"'))
        elif isinstance(node, ast.JoinedStr) and node.values:
            first = node.values[0]
            if (
                isinstance(first, ast.Constant)
                and isinstance(first.value, str)
                and first.value.startswith("cuda:")
            ):
                hits.append((node.lineno, 'f-string "cuda:{...}"'))
        elif isinstance(node, ast.Call):
            fn_name = (
                node.func.id if isinstance(node.func, ast.Name)
                else (node.func.attr if isinstance(node.func, ast.Attribute) else None)
            )
            for kw in node.keywords:
                if (
                    kw.arg == "device"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value == "cuda"
                ):
                    hits.append((node.lineno, 'keyword argument device="cuda"'))
            if fn_name in _TENSOR_CONSTRUCTORS_AND_TRANSFERS:
                for arg in node.args:
                    if isinstance(arg, ast.Constant) and arg.value == "cuda":
                        hits.append((node.lineno, f'positional argument "cuda" in {fn_name}(...)'))
    return sorted(hits)


def has_explicit_cuda_skipif_guard(source: str, filename: str = "<memory>") -> bool:
    """Return True if the AST contains an explicit skipif / skip guard checking CUDA backend."""
    tree = ast.parse(source, filename=filename)

    def _expr_checks_cuda(expr: ast.AST) -> bool:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.Name) and sub.id in {"_has_cuda", "_cuda"}:
                return True
            if isinstance(sub, ast.Attribute) and sub.attr == "gpu_backend":
                return True
            if isinstance(sub, ast.Name) and sub.id == "gpu_backend":
                return True
        return False

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            is_skipif = (
                (isinstance(func, ast.Attribute) and func.attr == "skipif")
                or (isinstance(func, ast.Name) and func.id == "skipif")
            )
            if is_skipif and node.args and _expr_checks_cuda(node.args[0]):
                return True
        elif isinstance(node, ast.If) and _expr_checks_cuda(node.test):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    f = sub.func
                    if (
                        (isinstance(f, ast.Attribute) and f.attr == "skip")
                        or (isinstance(f, ast.Name) and f.id == "skip")
                    ):
                        return True
    return False


def test_rule_a_no_libcudart_or_cuda_free_bytes_outside_allowlist() -> None:
    offenders: list[str] = []
    for path in sorted(TESTS_DIR.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel == SELF_REL:
            continue
        hits = scan_rule_a_source(path.read_text(encoding="utf-8"), filename=rel)
        if hits and rel not in LIBCUDART_ALLOWED_FILES:
            details = ", ".join(f"L{ln}:{why}" for ln, why in hits)
            offenders.append(f"{rel} ({details})")
    assert not offenders, (
        "Universal tests must query nbxtensor.memory.device_free_bytes() instead of "
        "loading libcudart / cudaMemGetInfo directly:\n  " + "\n  ".join(offenders)
    )
    for rel in LIBCUDART_ALLOWED_FILES:
        assert (REPO_ROOT / rel).is_file(), f"allowlisted file missing: {rel}"


def test_rule_b_no_hardcoded_cuda_outside_closed_tables() -> None:
    overlap = set(CUDA_ONLY_CARD_TEST_FILES) & set(UNIT_CONTRACT_OR_FAKE_CARD_FILES)
    assert not overlap, f"files listed in both Rule B tables: {sorted(overlap)}"
    allowed = set(CUDA_ONLY_CARD_TEST_FILES) | set(UNIT_CONTRACT_OR_FAKE_CARD_FILES)

    offenders: list[str] = []
    seen_hits: set[str] = set()
    for path in sorted(TESTS_DIR.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        if rel == SELF_REL:
            continue
        hits = scan_rule_b_source(path.read_text(encoding="utf-8"), filename=rel)
        if hits:
            seen_hits.add(rel)
            if rel not in allowed:
                details = ", ".join(f"L{ln}:{why}" for ln, why in hits[:5])
                offenders.append(f"{rel} ({details})")

    assert not offenders, (
        'Universal tests must use device=0 / device=t.device / device_label(0) instead of '
        'hardcoding "cuda:0" or device="cuda":\n  ' + "\n  ".join(offenders)
    )

    missing_files = [rel for rel in sorted(allowed) if not (REPO_ROOT / rel).is_file()]
    assert not missing_files, f"stale entries in Rule B tables (file missing): {missing_files}"

    stale_entries = sorted(allowed - seen_hits)
    assert not stale_entries, (
        f"stale entries in Rule B tables (no longer contain hardcoded cuda): {stale_entries}"
    )


def test_cuda_only_card_test_files_all_have_explicit_cuda_guard() -> None:
    unguarded: list[str] = []
    for rel in sorted(CUDA_ONLY_CARD_TEST_FILES):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        if not has_explicit_cuda_skipif_guard(src, filename=rel):
            unguarded.append(rel)
    assert not unguarded, (
        "Files in CUDA_ONLY_CARD_TEST_FILES must define/apply an explicit CUDA skipif guard:\n  "
        + "\n  ".join(unguarded)
    )


def test_scanner_catches_hardcoded_cuda_and_libcudart_and_ignores_docstrings() -> None:
    bad_cuda0 = """
from nbxtensor import Tensor
def test_universal(x):
    t = Tensor.from_numpy(x, device="cuda:0")
    return t
"""
    assert scan_rule_b_source(bad_cuda0) == [(4, 'string literal "cuda:0"')]

    bad_kw = """
from nbxtensor import ones
def test_universal():
    return ones((4,), device="cuda")
"""
    assert scan_rule_b_source(bad_kw) == [(4, 'keyword argument device="cuda"')]

    bad_libcudart = """
import ctypes
def _cuda_free_bytes():
    lib = ctypes.CDLL("libcudart.so")
    return lib
"""
    hits_a = scan_rule_a_source(bad_libcudart)
    assert (3, "def _cuda_free_bytes") in hits_a
    assert any("libcudart" in why for _, why in hits_a)

    doc_only = '''"""Historical note: this used device="cuda:0" and libcudart.so before."""
def test_clean():
    """Docstring mentioning cuda:0 and cudaMemGetInfo is not code."""
    return 0
'''
    assert scan_rule_a_source(doc_only) == []
    assert scan_rule_b_source(doc_only) == []


def test_cuda_guard_detector_rejects_unguarded_file_and_accepts_skipif() -> None:
    unguarded = """
import pytest
def test_something():
    x = "cuda:0"
    return x
"""
    assert not has_explicit_cuda_skipif_guard(unguarded)

    guarded_skipif = """
import pytest
@pytest.mark.skipif(not _has_cuda(), reason="CUDA only")
def test_cuda_graph():
    x = "cuda:0"
    return x
"""
    assert has_explicit_cuda_skipif_guard(guarded_skipif)

    guarded_runtime = """
import pytest
def test_cuda_only():
    if gpu_backend() != "cuda":
        pytest.skip("CUDA only")
    return "cuda:0"
"""
    assert has_explicit_cuda_skipif_guard(guarded_runtime)


def test_a_skipif_about_something_else_guards_nothing() -> None:
    for condition in ('sys.platform == "win32"', "DA.device_count() < 2", 'os.environ.get("SLOW") is None'):
        other = f'''
import pytest
@pytest.mark.skipif({condition}, reason="not about the backend")
def test_something():
    return "cuda:0"
'''
        assert not has_explicit_cuda_skipif_guard(other), condition


def test_rule_a_reaches_a_literal_at_any_depth() -> None:
    nested = '''
class TestMemory:
    def test_free(self):
        if True:
            with open("x"):
                def probe():
                    return [lambda: getattr(lib, "cudaMemGetInfo")]
                def _cuda_free_bytes():
                    return 0
        return probe
'''
    hits = scan_rule_a_source(nested)
    assert [line for line, _ in sorted(hits)] == [7, 8], hits


def test_rule_b_reads_code_beside_a_docstring_and_not_the_docstring() -> None:
    mixed = '''
class TestDevice:
    """cuda:0"""
    def test_it(self):
        """cuda:1"""
        return zeros((4,), device="cuda:2")
'''
    assert scan_rule_b_source(mixed) == [(6, 'string literal "cuda:2"')]


def test_scanner_catches_positional_cuda_cuda_n_and_fstring_and_ignores_docstrings() -> None:
    pos_cuda = """
from nbxtensor import Tensor
def test_universal(h):
    return Tensor.from_raw(h._data_ptr, (), h._dtype, "cuda", base=h)
"""
    assert scan_rule_b_source(pos_cuda) == [(4, 'positional argument "cuda" in from_raw(...)')]

    cuda_n = """
from nbxtensor import zeros
def test_universal():
    return zeros((4,), device="cuda:2")
"""
    assert scan_rule_b_source(cuda_n) == [(4, 'string literal "cuda:2"')]

    fstr_cuda = """
from nbxtensor import ones
def test_universal(dev):
    return ones((4,), device=f"cuda:{dev}")
"""
    assert scan_rule_b_source(fstr_cuda) == [(4, 'f-string "cuda:{...}"')]

    doc_with_all = '''"""Docstring mentioning "cuda:1" and f"cuda:{dev}" and Tensor(..., "cuda")."""
def test_clean():
    """Another docstring with "cuda:2" and libcudart.so."""
    return 0
'''
    assert scan_rule_b_source(doc_with_all) == []
    assert scan_rule_a_source(doc_with_all) == []

    cuda_only_skipif = """
import pytest
@pytest.mark.skipif(_rt.gpu_backend() != "cuda", reason="CUDA only")
def test_cuda_feature(dev):
    return f"cuda:{dev}"
"""
    assert has_explicit_cuda_skipif_guard(cuda_only_skipif)
    assert scan_rule_b_source(cuda_only_skipif) == [(5, 'f-string "cuda:{...}"')]
