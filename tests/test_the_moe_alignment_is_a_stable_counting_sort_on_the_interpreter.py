"""The routing alignment (`moe_wrappers.moe_align_block_size`, its launches `moe_align.launch`) is a STABLE COUNTING
SORT: each program counts its contiguous chunk of the flat routing per expert, a scan over the chunks gives each
chunk's base per expert and the padded offsets, the sentinel fill (stage 2) is unchanged, and each program scatters
its tokens in order. Its three outputs (sorted ids, block experts, padded total) must be BYTE-IDENTICAL to the kernels
it replaced (`_moe_align_before`: stage 3 ranked each token among ALL earlier ones, n^2 compares) and to the plain
reference (numpy's stable argsort, `_moe_align_before.reference`), on any host: Triton's interpreter runs both on torch
CPU buffers in child processes (`_moe_align_interpreter_run.py`, the cases dealt over the cores it may use), each tuned
kernel pinned to a configuration its pruning keeps, the configuration changing from case to case.

The prune reads `memory.max_shared_memory_per_block` of the profile in force, and a host with no device has none (the
library refuses by name): each child PINS a named device file's budget, never the host's, so the proof is the same on
any host. It runs twice, concurrently: at the Metal file (apple_m4_pro, 32 KB) and at a CUDA class file (volta, 96 KB),
both prune spaces proven; the wider budget must keep more configurations somewhere, or the second run proves nothing new.

The cases: experts 32/64/128/256 x top_k 1/4/6/8, routings uniform (ties everywhere), hot (one expert in every token),
sparse (most experts empty) and out of range (ids < 0 or >= E, skipped by both); n from 1 to several chunks, n not a
multiple of the chunk, with the library's chunk and with chunks of 128 and 32 (many chunks: the scan crosses its row tiles); every
census key's (block, experts, length class) the certified directories hold for the kernels replaced (Apple M4 Pro and
Volta, the library's `config/autotune/*/moe_align_stage1_kernel.int64.json`: blocks 16/64/128, experts 32/64/128,
classes 65 536 / 1 048 576 / 16 777 216 — the class is carried, never read by the bodies, so the interpreter draws a
small n under it; the device test draws at the class floors).

The complexity guard (no interpreter needed): in the counting and scattering kernels no loop runs from 0 to n — each
program's work is bounded by its chunk, never by the whole routing; the same check flags the replaced stage 3.

Needs torch for the interpreter's buffers (the library never imports it): without it the interpreter part skips by
name. What it catches: a chunk counted twice or not at all, a scan off by one chunk or one expert, a token placed at
another rank among its expert's tokens (an unstable order), a padded offset or block expert wrong, an out-of-range id
counted - red."""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"

MODES = ("uniform", "hot", "sparse", "oob")
CENSUS = [(bs, e, nb) for nb in (65536, 1048576, 16777216) for e in (32, 64, 128) for bs in (16, 64, 128)]

CASES = {}
_i = 0
for _e in (32, 64, 128, 256):
    for _k in (1, 4, 6, 8):
        for _tokens, _ch in ((1, None), (37, 128), (300, 128), (260, None)):
            _mode, _bs = MODES[_i % 4], (16, 64, 128)[_i % 3]
            CASES[f"E{_e}-k{_k}-T{_tokens}-{_mode}-BS{_bs}-CH{_ch or 'lib'}"] = dict(
                tokens=_tokens, top_k=_k, E=_e, BS=_bs, mode=_mode, seed=1000 + _i, cfg=_i, CH=_ch, nb=65536)
            _i += 1
for _bs, _e, _nb in CENSUS:
    CASES[f"census-BS{_bs}-E{_e}-nb{_nb}"] = dict(tokens=211, top_k=8, E=_e, BS=_bs, mode=MODES[_i % 4],
                                                  seed=2000 + _i, cfg=_i, CH=(None, 128, 32)[_i % 3], nb=_nb)
    _i += 1
CASES["one-pair"] = dict(tokens=1, top_k=1, E=64, BS=16, mode="uniform", seed=7, cfg=0, CH=None, nb=65536)
CASES["many-chunks-not-a-multiple"] = dict(tokens=611, top_k=8, E=128, BS=64, mode="uniform", seed=8, cfg=3,
                                           CH=None, nb=65536)
CASES["scan-rows-past-every-tile"] = dict(tokens=330, top_k=8, E=64, BS=16, mode="uniform", seed=10, cfg=2, CH=32,
                                         nb=1048576)
CASES["all-to-one-expert-k1"] = dict(tokens=900, top_k=1, E=32, BS=16, mode="hot", seed=9, cfg=5, CH=128,
                                     nb=65536)


#: the device files whose shared-memory budgets prune the kernels in the two runs: Metal 32 KB, a CUDA class 96 KB
PINS = ("apple/apple_m4_pro", "nvidia/volta")
#: children per device file: the cores this process may use (its affinity, where the system has one) shared by the
#: two runs, at least one each, at most eight
_CORES = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 2)
SHARDS = max(1, min(8, _CORES // len(PINS)))


@pytest.fixture(scope="module")
def results():
    try:
        import torch  # noqa: F401  (the interpreter's buffers; torch is never imported by the library)
    except ImportError:
        pytest.skip("needs torch for Triton's interpreter buffers: torch is absent on this host")
    env = dict(os.environ, TRITON_INTERPRET="1", PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join([str(SRC), str(HERE), os.environ.get("PYTHONPATH", "")]))
    # the interpreter is one core's work per child: the cases are dealt round-robin over SHARDS children per device
    # file, every case run once, the rows put back in case order
    names = list(CASES)
    shards = [names[i::SHARDS] for i in range(SHARDS)]
    children = {(pin, i): subprocess.Popen([sys.executable, str(HERE / "_moe_align_interpreter_run.py"),
                                            json.dumps([CASES[n] for n in part]), pin],
                                           env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                for pin in PINS for i, part in enumerate(shards) if part}
    out = {pin: {} for pin in PINS}
    for (pin, i), child in children.items():
        stdout, stderr = child.communicate(timeout=3600)
        assert child.returncode == 0, _failed(pin, shards[i], child.returncode, stderr)
        rows = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
        assert len(rows) == len(shards[i]), \
            f"{pin}: {len(rows)} results for the {len(shards[i])} cases {shards[i]}:\n{stderr[-3000:]}"
        out[pin].update(zip(shards[i], rows))
    return {pin: {n: out[pin][n] for n in names} for pin in PINS}


def _failed(pin, cases, code, stderr):
    """What a failed child says: the device file it ran at, its exit code (a negative one is the signal that ended it),
    its cases and the end of its error output."""
    return f"the interpreter run at {pin} failed with exit code {code}, its cases {cases}:\n{stderr[-3000:]}"


def test_a_failed_child_names_its_exit_code_and_its_cases():
    said = _failed("pin_a", ["k1-T1"], -9, "Killed")
    assert "exit code -9" in said and "['k1-T1']" in said and said.endswith("Killed")


@pytest.mark.parametrize("pin", PINS)
@pytest.mark.parametrize("name", list(CASES))
def test_the_alignment_is_the_kernel_it_replaced_and_the_stable_sort_byte_for_byte(results, name, pin):
    r = results[pin][name]
    outs = ("sorted ids", "block experts", "padded total")
    assert all(r["old_ref"]), f"{name}: the frozen kernels differ from the reference in {r['old_ref']} (the test's own check)"
    assert all(r["new_ref"]), f"{name} at {pin} (n={r['n']}): {[o for o, s in zip(outs, r['new_ref']) if not s]} differ from the stable sort"
    assert all(r["new_old"]), f"{name} at {pin} (n={r['n']}): {[o for o, s in zip(outs, r['new_old']) if not s]} differ from the replaced kernels"


def test_each_run_pruned_at_its_own_device_files_budget_and_the_wider_one_keeps_more(results):
    from nbxtensor.backend import device_files
    for pin in PINS:
        want = device_files.describe(*pin.split("/"))["memory"]["max_shared_memory_per_block"]
        assert {r["budget"] for r in results[pin].values()} == {want}, f"{pin}: not pruned at its file's {want} bytes"
    narrow, wide = (results[p] for p in PINS)
    assert all(wide[c]["kept"][k] >= narrow[c]["kept"][k] for c in CASES for k in narrow[c]["kept"])
    assert any(wide[c]["kept"][k] > narrow[c]["kept"][k] for c in CASES for k in narrow[c]["kept"]), \
        "the 96 KB budget kept no configuration the 32 KB one pruned: both runs proved the same space"


def test_the_cases_cover_every_census_key_and_both_chunk_sizes():
    keys = {(c["BS"], c["E"], c["nb"]) for c in CASES.values()}
    assert set(CENSUS) <= keys
    assert {c["CH"] for c in CASES.values()} == {None, 128, 32}
    assert {c["top_k"] for c in CASES.values()} >= {1, 4, 6, 8}
    assert {c["E"] for c in CASES.values()} >= {32, 64, 128, 256}


def _loops_over_the_whole_routing(path: Path, kernel: str):
    """The `for ... in range(start, stop[, step])` loops of `kernel` whose start is the literal 0 and whose stop names
    `n` (the whole routing): one such loop in a per-program body makes the total work n x programs."""
    tree = ast.parse(path.read_text())
    fn = next(f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == kernel)
    found = []
    for node in ast.walk(fn):
        if isinstance(node, ast.For) and isinstance(node.iter, ast.Call) and getattr(node.iter.func, "id", "") == "range":
            a = node.iter.args
            start, stop = (a[0], a[1]) if len(a) > 1 else (ast.Constant(0), a[0])
            names = {x.id for x in ast.walk(stop) if isinstance(x, ast.Name)}
            if isinstance(start, ast.Constant) and start.value == 0 and "n" in names:
                found.append(node.lineno)
    return found


def test_no_program_of_the_counting_sort_walks_the_whole_routing():
    lib = SRC / "nbxtensor" / "_impl" / "ops" / "moe_align.py"
    for kernel in ("moe_align_count_kernel", "moe_align_scatter_kernel"):
        assert _loops_over_the_whole_routing(lib, kernel) == [], f"{kernel} loops over all n in one program"
    # the instrument goes red on what it guards against: the replaced rank walked every n in every program
    assert _loops_over_the_whole_routing(HERE / "_moe_align_before.py", "before_stage3_kernel")
    tree = ast.parse(lib.read_text())
    names = {f.name for f in ast.walk(tree) if isinstance(f, ast.FunctionDef)}
    assert not names & {"moe_align_stage1_kernel", "moe_align_stage3_kernel"}, "the replaced kernels are retired"


def _static_unrolls(path, kernel):
    """The `tl.static_range` loops of `kernel`: each unrolls its body once per step at compile time."""
    tree = ast.parse(Path(path).read_text())
    fn = next(f for f in ast.walk(tree) if isinstance(f, ast.FunctionDef) and f.name == kernel)
    return [n.lineno for n in ast.walk(fn) if isinstance(n, ast.For) and isinstance(n.iter, ast.Call)
            and isinstance(n.iter.func, ast.Attribute) and n.iter.func.attr == "static_range"]


def test_no_kernel_of_the_counting_sort_unrolls_its_expert_loop():
    """The expert chunks are a loop, never a compile-time unroll: unrolled BE / BF times, a wide tile at few warps
    compiled for minutes and past the compile bound (BE 256), so the cost of compiling grew with the expert count."""
    lib = SRC / "nbxtensor" / "_impl" / "ops" / "moe_align.py"
    for kernel in ("moe_align_count_kernel", "moe_align_scan_kernel", "moe_align_stage2_kernel",
                   "moe_align_scatter_kernel"):
        assert _static_unrolls(lib, kernel) == [], f"{kernel} unrolls a loop at compile time"
