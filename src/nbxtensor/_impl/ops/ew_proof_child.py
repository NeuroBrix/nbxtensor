"""The child side of the element-wise tile proof (`ops/ew_proof.py`), and the parent's handling of its children.

The proof runs a variant on SYNTHETIC launches made from the variant alone (`ops/ew_synthetic.py`): the parent writes
them as a job (`write_job`: each launch's buffers - type, extent, alignment, fill - its scalars, and its grid at every
candidate tile), never a byte of a real launch. A fault on the device (an illegal address) is sticky: the process that
meets it can launch nothing after. So the candidates run in a worker process (CUDA_LAUNCH_BLOCKING=1; on Metal,
shader validation on, `memory.metal.SHADER_VALIDATION`). For each candidate, for each synthetic launch, the worker
allocates every buffer GUARDED (`memory.guarded`: its end against an unmapped granule on CUDA, against the end of a
dedicated MTLBuffer checked by shader validation on Metal), fills it, launches, waits, and digests every buffer
(the launch's writes are not named, so all of them are compared), then frees them: the worker holds one launch's
buffers at a time, kilobytes to megabytes. A lane that touches past its extent faults (CUDA) or is reported by
validation (Metal): the worker ends on it, the parent records that candidate's fault, and a fresh worker resumes at
the next candidate.

THE WORKER'S CARD (the project lead, 24/11/2026; register row 444; qa 24/11: never a card the run was not given, never
a context to ask): each worker the proof starts runs on the FREEST OF THE RUN'S OWN CARDS OF THE LAUNCH'S STAMP
(`proof_device`). The candidates are the cards the APPLICATION DECLARED for this run (`declare_proof_cards`: NeuroBrix
declares its plan's cards and the run's `--proof-card`), the launch's own card among them; a run that declared none (a
library test, a tool) has the launch's own card alone - never "every visible card": on a shared machine a visible card
may be someone else's. Among them, the cards that compile the same binary (the launch card's compute capability, a
device attribute read without a context), the one with the most free memory, read from NVML (`nvmlDeviceGetMemoryInfo`,
the card found by its PCI bus id, `cuDeviceGetPCIBusId` of this process's ordinal: NVML numbers the boards, the
process its visible cards) - no context is opened on any card to ask. Without NVML (no management library, HIP) the
launch's own card alone, said once by name. The worker's environment carries the choice (`worker_env`: the backend's
visibility variable narrowed to that one card), so the worker's context opens there and nowhere else. A model that
filled its card (deepseek-moe-16b on V100 32 GB: its card at 32 169 MiB used, the other at 709 MiB) no longer puts the
proof's context on the full card when the run declares the spare one.

The worker holds nothing on the card while the parent runs: after each job it waits for the device and empties its
pool back to the driver, and it EXITS once no job came for IDLE_SECONDS (the idle bound, 2 s); the parent's next
job starts a fresh one. Before those 2 s are out it still has its context there: a parent whose allocation is refused
meanwhile closes it (`_Worker.leave`, asked by the allocator as an idle reclaimer), waits for its end and tries once
more. And before each start the parent gives its own parked memory back to the driver (`_Worker._card_with_room`): a
proof is never refused for room the parent holds and does not use.

    python -m nbxtensor._impl.ops.ew_proof_child serve [idle seconds]
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
import pickle
import queue
import subprocess
import sys
import tempfile
import threading
from typing import Any, Dict, List, Tuple
from nbxtensor.errors import ProofCouldNotRun, DeviceFault

# The job is pickled by the parent into its own private temporary directory (mkdtemp, mode 0700) and read back only
# by the worker it starts: it carries dtype objects and constexpr values JSON cannot hold. Nothing outside this
# process pair writes it.

_DYING_SECONDS = 10          # a worker whose pipe closed is ending by itself: its own exit code is waited for this long
_CHILD_SECONDS = 600         # a candidate that hangs this long is recorded as a fault, not waited on
#: THE IDLE BOUND: a worker that receives no job for this many seconds EXITS - its device context (about 300 MB on a
#: V100) and anything it held leave the card while the parent runs (Flex.1-alpha, 16 GB V100, 23/11/2026: a worker
#: kept alive between proofs held 2.2 to 2.7 GB the parent's generation then lacked). A first launch proves its
#: variants in bursts; the next burst starts a fresh worker.
IDLE_SECONDS = 2.0
#: the exit code of a worker that ended on its idle bound: it read no job, so the job the parent sent is sent again
IDLE_EXIT = 75
#: the exit code of a worker that met a DEVICE fault (a kernel fault status at the launch or the synchronize after it,
#: `backend.faults.KERNEL_FAULTS`; a shader-validation report on Metal): the candidate's fault, recorded
DEVICE_EXIT = 76
#: the exit code of a worker whose job could not run (any other exception): the proof could not run, never a fault
UNRUN_EXIT = 77
#: a worker's device context, about (a V100's); what closing an idle worker is said to give back (`_Worker.leave`)
CONTEXT_BYTES = 300 * 1024 * 1024
#: The room (bytes) a worker needs on the card beside its job's buffers: its context (`CONTEXT_BYTES`), its modules
#: and the guards' granules. With the job's bytes it is what a start is REFUSED under; it never decides whether the
#: parent gives its parked memory back.
MIN_PROOF_FREE_BYTES = 512 * 1024 * 1024
#: the file of a job's directory that says the device bytes the worker holds at once for it (`write_job`)
_ROOM = "room"
_CU_LIMIT_STACK_SIZE = 0
_BASE_STACK_LIMIT: List[Any] = [None]       # [int] once read from the CUDA context in this worker


class _ProofOutOfMemory(ProofCouldNotRun):
    """A `ProofCouldNotRun` caused solely by insufficient device memory (never a host error, timeout or fault)."""
    oom = True


def _cuda_driver_lib():
    """The CUDA driver library (`libcuda`) in a CUDA worker, or None on any other backend / cardless host."""
    try:
        from nbxtensor.backend import runtime as _rt
        if _rt.gpu_backend() != "cuda":
            return None
        from nbxtensor.backend.launcher import CudaDriver
        return CudaDriver.instance().lib
    except Exception:
        return None


def _capture_base_stack_limit() -> None:
    """Read this CUDA context's initial `CU_LIMIT_STACK_SIZE` once, before any kernel launch raises it."""
    if _BASE_STACK_LIMIT[0] is not None:
        return
    lib = _cuda_driver_lib()
    if lib is None or not hasattr(lib, "cuCtxGetLimit"):
        return
    val = ctypes.c_size_t()
    if lib.cuCtxGetLimit(ctypes.byref(val), ctypes.c_int(_CU_LIMIT_STACK_SIZE)) == 0:
        _BASE_STACK_LIMIT[0] = int(val.value)


def _reset_stack_limit() -> None:
    """Lower `CU_LIMIT_STACK_SIZE` back to the context base when a candidate raised it, so the CUDA driver
    immediately returns the per-thread local stack slab before the next candidate launches."""
    base = _BASE_STACK_LIMIT[0]
    if base is None:
        return
    lib = _cuda_driver_lib()
    if lib is None or not hasattr(lib, "cuCtxGetLimit") or not hasattr(lib, "cuCtxSetLimit"):
        return
    cur = ctypes.c_size_t()
    if lib.cuCtxGetLimit(ctypes.byref(cur), ctypes.c_int(_CU_LIMIT_STACK_SIZE)) == 0 and int(cur.value) > base:
        lib.cuCtxSetLimit(ctypes.c_int(_CU_LIMIT_STACK_SIZE), ctypes.c_size_t(base))


def _is_device_oom(exc: BaseException) -> bool:
    """Whether `exc` is a device out-of-memory refusal (CUDA_ERROR_OUT_OF_MEMORY = 2, OutOfDeviceMemory, or VMM
    status 2), never a sticky kernel fault (700, 714..719)."""
    from nbxtensor.backend.faults import DeviceStatusError
    from nbxtensor.errors import OutOfDeviceMemory
    if isinstance(exc, OutOfDeviceMemory):
        return True
    if isinstance(exc, DeviceStatusError):
        return exc.status == 2
    if isinstance(exc, RuntimeError):
        msg = str(exc)
        if "(status 2)" in msg and ("cuMemCreate" in msg or "cuMemMap" in msg or "guarded buffer" in msg):
            return True
    return False


class _View:
    """A pointer argument rebuilt in the child: what the launcher reads of a tensor (address, dtype, extent)."""

    def __init__(self, address, dtype, shape, strides, elem):
        """A rebuilt pointer argument: address, dtype, shape, strides, element size."""
        self._address, self.dtype, self.shape, self._strides, self._elem = address, dtype, shape, strides, elem

    def data_ptr(self):
        """The rebuilt pointer address, aligned as the original."""
        return self._address

    def stride(self):
        """The strides, in elements."""
        return self._strides

    def element_size(self):
        """The bytes one element of the argument takes."""
        return self._elem


# ---------------------------------------------------------------------------
# parent: the job
# ---------------------------------------------------------------------------
def write_job(kernel, launches, cands, options: Dict[str, Any], guard: str) -> Tuple[str, int]:
    """(job directory, synthetic bytes): the variant's synthetic launches (`ew_synthetic.synthesise`) written for
    the worker - each buffer as its description (type, elements, alignment, fill, seed), each scalar and constexpr
    as its value, each launch's grid evaluated at every candidate tile - with the guard the worker must build. The
    directory also says the room the job takes on the card (`_ROOM`): its largest launch's buffers, the worker holding
    one launch at a time."""
    from nbxtensor._impl.ops.elementwise_launch import ew_grid_of
    from nbxtensor._impl.ops.ew_synthetic import Buf
    from nbxtensor._impl.ops.ew_tile import EwTile
    jobs, total, room = [], 0, 0
    for ln in launches:
        params, bufs, held = {}, [], 0
        for name, v in ln.args.items():
            if isinstance(v, Buf):
                params[name] = ("buf", len(bufs))
                bufs.append((v.ty, v.elements, v.elem, v.aligned, v.fill, v.seed))
                held += v.nbytes
            else:
                params[name] = ("val", v)
        total, room = total + held, max(room, held)
        grid = ew_grid_of(*ln.axes)
        grids = [list(int(g) for g in grid({"_": EwTile(c[0], 0, "tile")})) for c in cands]
        jobs.append({"params": params, "bufs": bufs, "grids": grids, "count": ln.count, "layout": ln.layout})
    spec = {"module": kernel.fn.__module__, "name": kernel.__name__, "launches": jobs, "guard": guard,
            "options": {k: v for k, v in options.items() if k not in ("num_warps", "num_stages")}}
    where = tempfile.mkdtemp(prefix="nbx_ew_proof_")
    with open(os.path.join(where, "spec.pkl"), "wb") as fh:
        pickle.dump(spec, fh)
    with open(os.path.join(where, _ROOM), "w") as fh:
        fh.write(str(room))
    return where, total


# ---------------------------------------------------------------------------
# parent: the children
# ---------------------------------------------------------------------------
def run_candidates(where: str, cands) -> Tuple[Dict[tuple, tuple], Any]:
    """{tile: ('fault', text) | ('ran', digests)} over every candidate, and the differ of two digest tuples. A
    candidate is a FAULT only when its worker recorded a device fault (`DeviceFault`, exit DEVICE_EXIT); any other end
    of a worker on a candidate - an exception it recorded as not run, a signal, a timeout, an exit with nothing
    recorded - raises ProofCouldNotRun naming it: no verdict on the tile. One exception is asked again, once: a job
    that could not run in a worker already alive while this process holds parked memory on its card - the parent ran
    since that worker started, and the fresh one starts with that memory given back."""
    results: Dict[tuple, tuple] = {}
    start = 0
    retried_parked = False
    while start < len(cands):
        with open(os.path.join(where, "cands.json"), "w") as fh:
            json.dump([list(c) for c in cands], fh)
        try:
            rc, err = _child(["run", where, str(start)])
        except ProofCouldNotRun as exc:
            if getattr(exc, "oom", False):
                for c in cands[start:]:
                    results.setdefault(tuple(c), ("oom", str(exc)))
                break
            raise
        ended = _read_out(where, start, results, cands)
        if len(results) == len(cands) and rc == 0:
            break
        if ended is not None and ended[0] == "fault" and rc == DEVICE_EXIT:
            at = ended[1]
            results[tuple(cands[at])] = ("fault", ended[2])
            start = at + 1
            continue
        if ended is not None and ended[0] == "unrun" and rc == UNRUN_EXIT and not retried_parked \
                and not _WORKER.fresh and _parked(_WORKER.device[0]) > 0:
            retried_parked = True                # said here: whoever runs the jobs need not start a fresh worker
            start = ended[1]
            continue
        why = (ended[2] if ended is not None and ended[0] == "unrun" else
               ("timed out" if rc == TIMED_OUT else f"signal {-rc}" if rc < 0 else f"exit {rc}")
               + f", nothing recorded: {err[-600:].strip()}")
        at = ended[1] if ended is not None else start
        raise ProofCouldNotRun(f"candidate {tuple(cands[at]) if at is not None and at < len(cands) else '?'}: "
                               f"{why}")
    return results, lambda a, b: first_difference(where, a, b)


#: `_Worker.ask`'s code for a job the worker did not answer within its time (the worker killed): a TIMEOUT, told apart
#: from the exit code of a worker that died on the job (a signal's is -1 to -64)
TIMED_OUT = -1000


def exit_meaning(code: int) -> str:
    """What a worker's exit code says, for a message: its own codes by name, a signal by number."""
    named = {IDLE_EXIT: "it ended on its idle bound", DEVICE_EXIT: "a device fault in a proof job",
             UNRUN_EXIT: "a proof job that could not run", TIMED_OUT: "it did not answer in time"}
    if code in named:
        return named[code]
    if code < 0:
        return f"killed by signal {-code}"
    return "an uncaught exception (its traceback is on its stderr)" if code == 1 else "an unexplained exit"


def _card_arch(ordinal: int):
    """The compute capability of the visible card `ordinal` (70 for sm_70) on a CUDA process; None on a backend whose
    cards are not told apart here (that card is then never chosen for the proof but the launch's own)."""
    from nbxtensor.backend import runtime as _rt
    if _rt.gpu_backend() != "cuda":
        return None
    from nbxtensor.backend.launcher import CudaDriver
    return CudaDriver.instance().capability_of(int(ordinal))


_DECLARED_CARDS = None              # the run's cards (visible ordinals) an application declared; None: none declared
_SAID: set = set()                  # the fallbacks already said, once each


def declare_proof_cards(ordinals) -> None:
    """The application states the cards THIS RUN WAS GIVEN, as visible ordinals of this process (NeuroBrix: its plan's
    cards and the run's `--proof-card`): the only cards a proof's worker may run on, the launch's own card always among
    them. None forgets the declaration (the launch's own card alone). A negative ordinal is refused by name."""
    global _DECLARED_CARDS
    if ordinals is None:
        _DECLARED_CARDS = None
        return
    cards = sorted({int(i) for i in ordinals})
    if any(i < 0 for i in cards):
        raise ValueError(f"declare_proof_cards: {cards}: a visible ordinal is 0 or more")
    _DECLARED_CARDS = tuple(cards)


def declared_proof_cards():
    """The run's cards as declared (`declare_proof_cards`), a sorted tuple of visible ordinals; None when none was."""
    return _DECLARED_CARDS


def _say_once(key: str, text: str) -> None:
    """Print one `[ew-proof]` line on stderr the first time `key` is met in this process, never again."""
    if key not in _SAID:
        _SAID.add(key)
        print(f"[ew-proof] {text}", file=sys.stderr)


class _NvmlMemory(ctypes.Structure):
    """NVML's nvmlMemory_t: the card's total, free and used bytes, as `nvmlDeviceGetMemoryInfo` fills it."""
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]


def _card_free_bytes(ordinals) -> "Dict[int, int] | None":
    """{visible ordinal: free bytes} of each card, from NVML (`nvmlDeviceGetHandleByPciBusId_v2`, then
    `nvmlDeviceGetMemoryInfo`), each card found by its PCI bus id (`CudaDriver.pci_bus_id_of`, a device query): no
    context is opened on any card. None when NVML does not answer (no management library, a backend without one, a
    card NVML does not find): the caller then has the launch's card alone."""
    from nbxtensor.backend import runtime as _rt
    from nbxtensor.backend.process_memory import _nvml
    if _rt.gpu_backend() != "cuda":
        return None
    lib = _nvml(_rt.backend_table().get("management_libs"))
    if lib is None:
        return None
    from nbxtensor.backend.launcher import CudaDriver
    drv = CudaDriver.instance()
    out = {}
    for i in ordinals:
        bus = ctypes.create_string_buffer(drv.pci_bus_id_of(int(i)).encode())
        handle, mem = ctypes.c_void_p(), _NvmlMemory()
        if lib.nvmlDeviceGetHandleByPciBusId_v2(bus, ctypes.byref(handle)) != 0:
            return None
        if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(mem)) != 0:
            return None
        out[int(i)] = int(mem.free)
    return out


def proof_device() -> Tuple[int, int]:
    """(visible ordinal, its free bytes or -1 unread) of the card the proof's next worker runs on: the FREEST OF THE
    RUN'S DECLARED CARDS of the launch's stamp (`declare_proof_cards`; none declared: the launch's own card alone) -
    those whose compute capability is the launch card's, the launch's own card included, the most free memory by NVML
    (`_card_free_bytes`, no context opened), the lowest ordinal on a tie. Without NVML, the launch's own card, said
    once. A declared card this process does not see is refused by name. With one device, that device and its free
    bytes read the same way (-1 when NVML does not answer): a single visible card is where a full card meets the
    worker, so its room is read too."""
    from nbxtensor.memory.allocator import DeviceAllocator as DA
    seen = DA.device_count()
    if seen <= 1:
        free = _card_free_bytes([0])
        return 0, (free[0] if free is not None and 0 in free else -1)
    own = int(DA.get_device())
    declared = _DECLARED_CARDS or ()
    unseen = [i for i in declared if not 0 <= i < seen]
    if unseen:
        raise ProofCouldNotRun(f"the run declared card(s) {unseen} for the proof (`declare_proof_cards`), and this "
                               f"process sees {seen} card(s), ordinals 0 to {seen - 1}")
    given = sorted({own, *declared})
    if len(given) == 1:
        free = _card_free_bytes([own])
        return own, (free[own] if free is not None and own in free else -1)
    arch = _card_arch(own)
    same = [i for i in given if i == own or (arch is not None and _card_arch(i) == arch)]
    if len(same) == 1:
        free = _card_free_bytes([own])
        return own, (free[own] if free is not None and own in free else -1)
    free = _card_free_bytes(same)
    if free is None:
        from nbxtensor.backend import runtime as _rt
        _say_once("no-nvml", f"no free-memory reading without opening a context (NVML, "
                  f"{list(_rt.backend_table().get('management_libs') or []) or 'none for this backend'}, does not "
                  f"answer): the proof's worker runs on the launch's own card {own} alone, not on the run's cards {same}")
        return own, -1
    best = max(same, key=lambda i: (free[i], -i))
    return best, free[best]


def _parked(dev: int) -> int:
    """The device bytes this process holds on card `dev` and does not use (its pool's free blocks)."""
    from nbxtensor.memory import pool_cached_bytes
    return int(pool_cached_bytes(dev))


def worker_env(ordinal: int, base: Dict[str, str] = None) -> Dict[str, str]:
    """The environment of a worker on the visible card `ordinal`: the backend's visibility variable (its table's
    `visible_env`; the innermost one its runtime reads, `install_help.visible_env_read`, else the last the backend
    names) narrowed to the one entry that IS that card in this process's numbering. A backend with no such variable
    (Metal: one device) is unchanged. An ordinal past the entries this process's variable lists is refused by name."""
    from nbxtensor.backend import runtime as _rt
    from nbxtensor.backend.install_help import visible_env_read
    env = dict(os.environ if base is None else base)
    names, var = visible_env_read(_rt.backend_table(), env)
    if not names:
        return env
    var = var or names[-1]
    if var not in env:
        env[var] = str(int(ordinal))
        return env
    entries = [e.strip() for e in env[var].split(",") if e.strip()]
    if not 0 <= int(ordinal) < len(entries):
        raise ProofCouldNotRun(f"the proof's card {ordinal} is not among the {len(entries)} card(s) {var}="
                               f"{env[var]!r} lists")
    env[var] = entries[int(ordinal)]
    return env


def _line_within(stream, limit: float):
    """The next line of `stream` (a pipe or the worker's stdin), waiting at most `limit` seconds: the line (''
    at end of file) or None when none came in time. A reader thread and a queue, never `select` on the pipe: on
    Windows `select` takes sockets only and refuses a pipe with WinError 10038. The reader is a daemon and ends
    with its stream: the caller that gets None kills the process behind it; the worker holds the pipe's write end
    alone (`_take_protocol_stream`), so its death closes the pipe and frees the reader."""
    box: "queue.Queue[str]" = queue.Queue(1)
    threading.Thread(target=lambda: box.put(stream.readline()), daemon=True).start()
    try:
        return box.get(timeout=limit)
    except queue.Empty:
        return None


class _Worker:
    """ONE child process that serves a burst of proofs (coordinator 23/11: a process and a device context per
    variant would put seconds times the variant count into a first launch) and holds NOTHING on the card while the
    parent runs: after every job it returns every block to the driver (`_release_device`), and it exits once no job
    came for IDLE_SECONDS, or as soon as an allocation of the parent lacks its room (`leave`). Started at a job when
    none is alive (the first proof, after a fault killed it, after its idle exit). Requests and replies are JSON lines
    on its stdin / a duplicate of its stdout; its own prints go to stderr, kept in a file so a fault's text can be
    read."""
    started = 0                      # children started in this run (the record's measure)

    def __init__(self, idle: float = None):
        """No process yet: it starts at the first job. `idle`: its idle bound (default IDLE_SECONDS)."""
        self.proc = None
        self.err = None
        self.idle = IDLE_SECONDS if idle is None else float(idle)
        self.device: Tuple[int, int] = (-1, -1)      # (visible ordinal, free bytes at the choice) of the live worker
        self.room = 0                                # the device bytes the job being sent holds at once
        self.fresh = True                            # the last job was sent to a worker started for it
        self._busy = threading.Lock()                # held while a job is in flight: `leave` never closes a worker then

    def ask(self, job: dict, timeout: float = None) -> Tuple[int, str]:
        """(0, '') when the job finished; (exit code, its stderr since the job began) when the child died on it. A
        worker that had ended on its idle bound when the job reached it read nothing: a fresh one is asked."""
        with self._busy:
            self.room = int(job.get("room", 0))
            code, text = self._ask(job, timeout)
            if code == IDLE_EXIT:
                code, text = self._ask(job, timeout)
            return code, text

    def leave(self, dev: int) -> int:
        """The idle worker closed and its end waited for, because the parent's allocation on card `dev` was refused
        (`memory.register_idle_reclaimer`): the bytes given back, about (its context). 0, and nothing done, when no
        worker was on that card, or while a job is in flight. One that ended by itself since the refusal counts: its
        room came back after the driver said no."""
        if not self._busy.acquire(blocking=False):
            return 0
        try:
            if self.proc is None or self.device[0] != int(dev):
                return 0
            self.kill()
            return CONTEXT_BYTES
        finally:
            self._busy.release()

    def _ask(self, job: dict, timeout: float = None) -> Tuple[int, str]:
        """One sending of `job` to the live worker (started if none is). An idle worker whose card lost its memory
        margin (`MIN_PROOF_FREE_BYTES - CONTEXT_BYTES + self.room`, its own context already paid) is closed and
        restarted on the freest card with room."""
        self.fresh = self.proc is None or self.proc.poll() is not None
        if not self.fresh and self.device[0] >= 0:
            free_map = _card_free_bytes([self.device[0]])
            if free_map is not None and self.device[0] in free_map:
                if 0 <= free_map[self.device[0]] < (MIN_PROOF_FREE_BYTES - CONTEXT_BYTES) + self.room:
                    self.kill()
                    self.fresh = True
        if self.fresh:
            self._start()
        mark = self.err.tell() if self.err else 0
        try:
            self.proc.stdin.write(json.dumps(job) + "\n")
            self.proc.stdin.flush()
        except BrokenPipeError:                   # it ended on its idle bound before the line reached it
            return self.proc.wait(), ""
        limit = _CHILD_SECONDS if timeout is None else timeout
        try:
            reply = _line_within(self.proc.stdout, limit)
        except BaseException:
            # The parent was interrupted while the job ran (a test's timeout, a signal, a KeyboardInterrupt): the job
            # is still in the worker, and its end (a reply, or a death on the job's removed files) would answer the
            # NEXT job sent. The worker goes with the interrupted job (the 240 s timeout of one test read as
            # "compile worker died (exit 77)" by the next, 2026-12-08).
            self.kill()
            raise
        if reply:
            return 0, ""
        code = self._end(dying=reply is not None)
        self.err.seek(mark)
        text = self.err.read()
        self.err.seek(0, 2)
        return (code if reply is not None else TIMED_OUT), (text if reply is not None
                                                     else f"timed out after {limit:g} s: {text[-400:]}")

    def _end(self, dying: bool) -> int:
        """The exit code of a worker that did not reply. `dying`: its pipe is closed, so it is ending by itself and its
        own code is waited for: killed at once, a Python error read "killed by signal 9". One that never ends, or that
        ran out of its time, is killed."""
        if dying:
            try:
                return self.proc.wait(timeout=_DYING_SECONDS)
            except subprocess.TimeoutExpired:
                pass
        if self.proc.poll() is None:
            self.proc.kill()
        return self.proc.wait()

    def kill(self):
        """End the live worker now, whatever it is doing, and reap it: a job in flight is abandoned with it."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
        self._reap()

    def _reap(self):
        """Close and reap the worker that ended (its idle bound, a fault, a timeout) before another starts: its stdin
        may still hold the job line that could not reach it, and left to the collector it would be flushed into the
        dead pipe ("Exception ignored ... BrokenPipeError"); its stderr file is closed (no descriptor kept per
        restart)."""
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:              # the undelivered line: the descriptor is closed all the same
                pass
            self.proc.stdout.close()
            self.proc.wait()
            self.proc = None
        if self.err is not None:
            self.err.close()
            self.err = None

    def _card_with_room(self) -> Tuple[int, int]:
        """The card of the next worker (`proof_device`: ordinal, free bytes or -1 unread) once this process has given
        back what it keeps parked there, whatever the card's free memory: that room is not used, and a kernel's launch
        may need more than its buffers (its stack). A card still short of the worker's room and the job's is asked for
        the application's idle memory (`DeviceAllocator.reclaim_idle`), then refused by name with the bytes."""
        from nbxtensor.memory import return_to_driver
        from nbxtensor.memory.allocator import DeviceAllocator
        need = MIN_PROOF_FREE_BYTES + self.room
        given: set = set()
        card, free = proof_device()
        while card not in given and _parked(card) > 0:      # the give-back may make another card the freest
            given.add(card)
            return_to_driver(card)
            card, free = proof_device()
        if 0 <= free < need and DeviceAllocator.reclaim_idle(card) > 0:
            return_to_driver(card)
            card, free = proof_device()
        if 0 <= free < need:
            mib = 1024 * 1024
            raise _ProofOutOfMemory(
                f"insufficient free GPU memory on proof card {card} ({free // mib} MiB free, need at least "
                f"{-(-need // mib)} MiB to spawn an isolated proof worker without OOMing a loaded model: "
                f"{MIN_PROOF_FREE_BYTES // mib} MiB for the worker and {self.room} bytes for the job)")
        return card, free

    def _start(self):
        """Start the worker process on the freest of the run's declared cards of the launch's stamp, this process's
        parked memory given back there first (`_card_with_room`; the card carried by its environment: `worker_env`),
        its stderr kept in a temporary file. A worker that ended is reaped first (`_reap`). From then on a refused
        allocation of this process may close it between two jobs (`leave`)."""
        self._reap()
        self.err = tempfile.TemporaryFile("w+")
        from nbxtensor.memory.metal import SHADER_VALIDATION
        self.device = self._card_with_room()
        from nbxtensor.memory import register_idle_reclaimer
        from nbxtensor.memory.allocator import DeviceAllocator
        register_idle_reclaimer(self.leave)
        env = worker_env(self.device[0]) if DeviceAllocator.device_count() > 1 else dict(os.environ)    # one: as is
        env["CUDA_LAUNCH_BLOCKING"] = "1"
        if _metal():
            env[SHADER_VALIDATION] = "1"         # every access checked against its buffer's length (the guard)
        self.proc = subprocess.Popen([sys.executable, "-m", "nbxtensor._impl.ops.ew_proof_child", "serve", repr(self.idle)],
                                     env=env,
                                     stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, text=True)
        _Worker.started += 1


_WORKER = _Worker()


def _child(argv) -> Tuple[int, str]:
    """One job for the run's worker: ['run', spec dir, first candidate], with the room it takes on the card."""
    with open(os.path.join(argv[1], _ROOM)) as fh:
        room = int(fh.read())
    return _WORKER.ask({"mode": argv[0], "where": argv[1], "start": int(argv[2]) if len(argv) > 2 else 0,
                        "room": room})


def _read_out(where, start, results, cands):
    """The worker's record of a job begun at `start`: its finished candidates entered in `results`, and how it ended
    on a candidate it did not finish - ('fault', index, text) for a device fault, ('unrun', index, text) for any
    other exception it caught, ('open', index, '') for one it began and recorded nothing of; None when it began none."""
    path = os.path.join(where, f"out{start}.jsonl")
    ended = None
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        for line in fh:
            ev = json.loads(line)
            if "start" in ev:
                ended = ("open", ev["start"], "")
            elif "done" in ev:
                results[tuple(cands[ev["done"]])] = ("ran", tuple(ev["digests"]))
                ended = None
            elif "fault" in ev:
                ended = ("fault", ev["fault"], ev["text"])
            elif "oom" in ev:
                results[tuple(cands[ev["oom"]])] = ("oom", ev["text"])
                ended = None
            elif "unrun" in ev:
                ended = ("unrun", ev["unrun"], ev["text"])
    return ended


def first_difference(where: str, a, b) -> dict:
    """The first element where digest tuple `a` differs from `b`: the synthetic launch (its count and layout), the
    parameter, the byte, both values (bits)."""
    spec = pickle.load(open(os.path.join(where, "spec.pkl"), "rb"))
    flat = [(li, name, ln) for li, ln in enumerate(spec["launches"])
            for name, p in ln["params"].items() if p[0] == "buf"]
    for k, (da, db) in enumerate(zip(a, b)):
        if da == db:
            continue
        li, name, ln = flat[k]
        xa = open(os.path.join(where, f"r{k}_{da}.bin"), "rb").read()
        xb = open(os.path.join(where, f"r{k}_{db}.bin"), "rb").read()
        byte = next(i for i in range(min(len(xa), len(xb))) if xa[i] != xb[i])
        elem = ln["bufs"][ln["params"][name][1]][2]
        at = byte - byte % elem
        return {"launch": li, "count": ln["count"], "layout": ln["layout"], "parameter": name, "byte": byte,
                "element_bytes": elem, "candidate": xa[at:at + elem].hex(), "agreeing": xb[at:at + elem].hex()}
    return {}


def _metal() -> bool:
    """Whether this process's device is Metal (its worker then runs with shader validation)."""
    from nbxtensor.backend import runtime as _rt
    try:
        return _rt.gpu_backend() == "metal"
    except Exception:
        return False


# ---------------------------------------------------------------------------
# child
# ---------------------------------------------------------------------------
def _child_run(where: str, start: int) -> None:
    """The worker's proof job: every candidate from `start`, each running every synthetic launch on freshly guarded
    buffers (allocated, filled, launched, waited, digested, freed). Its end on a candidate is RECORDED before the
    worker exits: a device fault (`DeviceFault`) as the candidate's fault (exit DEVICE_EXIT), any other exception as
    "not run" (exit UNRUN_EXIT) - the parent never reads a host error as a fault."""
    import traceback
    out = open(os.path.join(where, f"out{start}.jsonl"), "a")
    at = None
    try:
        import importlib
        from nbxtensor._impl.ops.ew_synthetic import Buf, fill_bytes
        spec = pickle.load(open(os.path.join(where, "spec.pkl"), "rb"))
        cands = json.load(open(os.path.join(where, "cands.json")))
        kernel = getattr(importlib.import_module(spec["module"]), spec["name"])
        blobs = [[fill_bytes(Buf("", *b)) for b in ln["bufs"]] for ln in spec["launches"]]
        for i in range(start, len(cands)):
            at = i
            out.write(json.dumps({"start": i}) + "\n")
            out.flush()
            try:
                digests = _candidate(where, spec, kernel, blobs, cands[i], i)
            except BaseException as exc:
                if _is_device_oom(exc):
                    _reset_stack_limit()
                    out.write(json.dumps({"oom": i, "text": f"{type(exc).__name__}: {exc}"[:600]}) + "\n")
                    out.flush()
                    continue
                raise
            out.write(json.dumps({"done": i, "digests": digests}) + "\n")
            out.flush()
    except DeviceFault as fault:
        out.write(json.dumps({"fault": at, "text": str(fault)[-1200:]}) + "\n")
        out.flush()
        os._exit(DEVICE_EXIT)                   # a CUDA fault is sticky: this worker launches nothing more
    except BaseException as exc:                # noqa: BLE001  every other end is "could not run", recorded so
        out.write(json.dumps({"unrun": at, "text": f"{type(exc).__name__}: {exc}"[:600] + " | "
                              + traceback.format_exc()[-600:]}) + "\n")
        out.flush()
        os._exit(UNRUN_EXIT)


def _candidate(where: str, spec: dict, kernel, blobs, cand, i: int) -> List[str]:
    """One candidate over every synthetic launch of the job: each buffer guarded and filled, the launch made and
    waited (`_launch_waited`: its device faults raised as `DeviceFault`), every buffer digested, then freed; the
    digests."""
    from nbxtensor.backend.launcher import _snapshot_ranges
    block, warps, stages = cand
    digests: List[str] = []
    for li, ln in enumerate(spec["launches"]):
        held = _guarded(spec["guard"], ln["bufs"], blobs[li])
        try:
            _capture_base_stack_limit()
            kw = _kwargs(ln, held, block)
            _launch_waited(kernel, tuple(ln["grids"][i]), kw, spec, warps, stages)
            _raise_reported(spec["guard"], spec["name"], ln, cand)
            for (ty, elements, elem, *_r), g in zip(ln["bufs"], held):
                data = _snapshot_ranges(int(g.address), [(0, max(elements, 1) * elem)])
                d = hashlib.sha256(data).hexdigest()[:24]
                path = os.path.join(where, f"r{len(digests)}_{d}.bin")
                if not os.path.exists(path):
                    with open(path, "wb") as fh:
                        fh.write(data)
                digests.append(d)
        finally:
            for g in held:
                g.free()
            _reset_stack_limit()
    return digests


def _launch_waited(kernel, grid, kw: dict, spec: dict, warps: int, stages: int) -> None:
    """The launch and the synchronize after it; a kernel fault status of either (`faults.KERNEL_FAULTS`: the 700 and
    its kin) raised as `DeviceFault`. Every other exception - the launcher refusing an argument, a compile error -
    goes up as it is: not a device fault."""
    from nbxtensor.backend.faults import DeviceStatusError
    from nbxtensor.backend.launcher import launch
    from nbxtensor.device import synchronize
    try:
        launch(kernel, grid, **kw, **spec["options"], num_warps=warps, num_stages=stages)
        synchronize()
    except DeviceStatusError as err:
        if err.kernel_fault():
            raise DeviceFault(f"{type(err).__name__} at {err.call}: {err}") from err
        raise


def _guarded(kind: str, bufs, blobs) -> list:
    """Every buffer of one synthetic launch, guarded (`memory.guarded.guarded`) and filled with its bytes."""
    import ctypes
    from nbxtensor.memory.allocator import DeviceAllocator
    from nbxtensor.memory.guarded import guard_kind, guarded
    if guard_kind() != kind:
        raise RuntimeError(f"ZERO FALLBACK: the proof's worker has guard {guard_kind()!r}, its job asks {kind!r}")
    held = []
    try:
        for (ty, elements, elem, aligned, _fill, _seed), blob in zip(bufs, blobs):
            g = guarded(len(blob), elem, aligned)
            held.append(g)
            host = (ctypes.c_char * len(blob)).from_buffer_copy(blob)
            DeviceAllocator.memcpy(int(g.address), ctypes.addressof(host), len(blob), kind=1)
    except BaseException:
        for g in held:
            g.free()
        raise
    return held


def _raise_reported(kind: str, name: str, ln: dict, cand) -> None:
    """On Metal: raise what shader validation reported for the launch just waited on (an access past a buffer's
    length), so the worker ends on this candidate as a CUDA fault ends it."""
    if kind != "metal-validation":
        return
    from nbxtensor.backend.metal_device import runtime
    reports = runtime().take_validation_reports()
    if reports:
        raise DeviceFault(f"shader validation: {name} at tile {tuple(cand)} touched past an extent (synthetic launch "
                           f"count {ln['count']}, {ln['layout']}): {reports[0][:600]}")


def _kwargs(ln: dict, held, block: int) -> Dict[str, Any]:
    """One synthetic launch's keyword arguments in the worker: pointers as views of the guarded buffers, the tile at
    the candidate's."""
    from nbxtensor._impl.ops.ew_synthetic import dtype_of
    from nbxtensor._impl.ops.ew_tile import EwTile
    kw = {}
    for name, p in ln["params"].items():
        if p[0] == "buf":
            ty, elements, elem = ln["bufs"][p[1]][:3]
            kw[name] = _View(int(held[p[1]].address), dtype_of(ty)[0], (max(elements, 1),), (1,), elem)
        elif isinstance(p[1], EwTile) and p[1].role == "tile":
            kw[name] = block
        else:
            kw[name] = int(p[1]) if isinstance(p[1], EwTile) else p[1]
    return kw


def _release_device() -> int:
    """After a job: wait for the device, return every wholly free pool segment to the driver (the pool EMPTIED, not
    kept as a cache), and answer the bytes this process still holds through the account (0 after a proof: every
    synthetic buffer was freed after its launch)."""
    from nbxtensor.memory.allocator import DeviceAllocator as DA
    if not DA._cuda_live_bytes:
        return 0                                # no device touched by this job (a compile): nothing to release
    DA.device_synchronize()
    DA._pool_flush(None)
    return sum(DA._cuda_live_bytes.values())


def _take_protocol_stream():
    """The worker's reply stream: a duplicate of its stdout pipe (not inheritable), with descriptor 1 itself moved to
    stderr. Nothing the worker starts (a compiler run by a compile, with stdout inherited) then holds the pipe's
    write end: the parent's reader gets end of file the moment the worker dies, never when its last descendant does,
    and a child's print can no longer land in the reply stream."""
    proto = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    return proto


def _serve(idle: float = IDLE_SECONDS) -> None:
    """The worker: one job per line on stdin, one reply line on the protocol stream when it finished; the device
    released after each job (`_release_device`); an exit (IDLE_EXIT) once no job came for `idle` seconds."""
    from nbxtensor.backend import compile_bound
    compile_bound.IN_WORKER = True             # this process's own launches never ask another worker
    proto = _take_protocol_stream()
    sys.stdout = sys.stderr                    # a kernel's or the library's print never reaches the protocol
    while True:
        line = _line_within(sys.stdin, idle)
        if line is None:
            proto.close()
            os._exit(IDLE_EXIT)                # its context and everything it held leave the card with it
        if not line:
            return
        job = json.loads(line)
        if job["mode"] == "run":
            _child_run(job["where"], job["start"])
        elif job["mode"] == "compile":
            from nbxtensor.backend.compile_bound import compile_in_worker
            compile_in_worker(job["where"], job.get("target"))
        else:
            raise SystemExit(f"unknown job {job['mode']!r}")
        held = _release_device()
        if held:
            print(f"[ew-proof] worker: {held} bytes still held through the account after a job", file=sys.stderr)
        proto.write("{}\n")
        proto.flush()


if __name__ == "__main__":
    if sys.argv[1] == "serve":
        _serve(float(sys.argv[2]) if len(sys.argv) > 2 else IDLE_SECONDS)
    else:
        raise SystemExit(f"unknown mode {sys.argv[1]!r}")
