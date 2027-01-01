"""Run by `test_the_moe_alignment_is_a_stable_counting_sort_on_the_interpreter` in a child process started with
TRITON_INTERPRET=1 (Triton's interpreter is chosen before Triton is imported, so never in the test's process): the
alignment's launches (`moe_align.launch`) and the frozen kernels it replaced (`_moe_align_before`) on NumPy CPU
buffers, each tuned kernel pinned to ONE of its configurations that its own pruning keeps (the case's `cfg` picks
which, so the cases walk the configurations).

argv[2] names the device file whose shared-memory budget prunes every tuned kernel (`apple/apple_m4_pro`, 32 KB;
`nvidia/volta`, 96 KB): it is PINNED here, as the one in force, whatever this host resolves. A host with no device
(Triton's interpreter on a CPU box) has no profile in force, and the library refuses a prune it cannot read
(ZERO FALLBACK): the interpreter's proof must run anywhere, so it reads its budget from a named file, never from the
host, and the test runs it once per prune space.

argv[1] is a JSON list of cases; one JSON line per case on stdout: for each of the three outputs (sorted ids, block
experts, padded total), whether the new launches equal the plain reference, the frozen kernels the reference, and the
new launches the frozen kernels, byte for byte. A case: tokens, top_k, E, BS, mode, seed, cfg, CH (null: the library's
chunk), nb (the key's length class: carried, never read by the kernels' bodies)."""
import json
import os
import sys


def _main():
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise SystemExit("_moe_align_interpreter_run.py: run me with TRITON_INTERPRET=1 (the test does)")

    import numpy as np

    import _moe_align_before as B
    from nbxtensor.backend import device_files
    from nbxtensor._impl.ops import _configs
    from nbxtensor._impl.ops import moe_align as MA

    VENDOR, ARCH = sys.argv[2].split("/")
    PROFILE = device_files.describe(VENDOR, ARCH)
    BUDGET = int(PROFILE["memory"]["max_shared_memory_per_block"])
    _configs.arch_smem_budget = lambda: BUDGET               # the prune's budget (`fits_shared_memory` reads it per call)
    _configs.active_vendor_profile = lambda: dict(PROFILE)   # and the profile in force, as the gated delta rule's test pins it

    TUNED = {name: getattr(MA, name) for name in
             ("moe_align_count_kernel", "moe_align_scan_kernel", "moe_align_stage2_kernel", "moe_align_scatter_kernel")}


    class _InterpStorage:
        def __init__(self, arr):
            self._arr = arr

        def data_ptr(self):
            return self._arr.ctypes.data

        def cpu(self):
            return self

        def copy_(self, other):
            if other._arr is not self._arr:
                np.copyto(self._arr, other._arr)


    class _InterpBuffer:
        """Contiguous NumPy host buffer exposing the minimal protocol Triton's CPU interpreter expects."""

        def __init__(self, arr, dtype_name=None, offset=0, shape=None, strides=None):
            self._arr = np.ascontiguousarray(arr)
            self._dtype_name = dtype_name or str(self._arr.dtype)
            self._offset = offset
            self._shape = tuple(self._arr.shape) if shape is None else tuple(shape)
            self._strides = tuple(s // self._arr.itemsize for s in self._arr.strides) if strides is None else tuple(strides)
            self._storage = _InterpStorage(self._arr)

        @property
        def dtype(self):
            return self._dtype_name

        @property
        def shape(self):
            return self._shape

        def size(self, dim=None):
            return self._shape if dim is None else self._shape[dim]

        def stride(self, dim=None):
            return self._strides if dim is None else self._strides[dim]

        def storage_offset(self):
            return self._offset

        def data_ptr(self):
            return self._arr.ctypes.data + self._offset * self._arr.itemsize

        def untyped_storage(self):
            return self._storage

        def new_empty(self, *_a, **_k):
            return _InterpBuffer(self._arr, self._dtype_name)

        def set_(self, storage, offset, size, stride):
            self._arr = storage._arr
            self._storage = storage
            self._offset = offset
            self._shape = tuple(size)
            self._strides = tuple(stride)
            return self

        def numpy(self):
            return self._arr


    class Pinned:
        """A tuned kernel launched at the `cfg`-th configuration its own pruning keeps for the launch's arguments."""

        def __init__(self, tuner, cfg):
            self.tuner, self.cfg, self.kept = tuner, cfg, 0

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                prune = getattr(self.tuner, "early_config_prune", None)
                kept = prune(self.tuner.configs, {}, **kwargs) if prune else self.tuner.configs
                assert kept, f"{self.tuner.fn.__name__}: no configuration kept for {kwargs}"
                self.kept = max(self.kept, len(kept))
                c = kept[self.cfg % len(kept)]
                meta = dict(kwargs, **c.kwargs)
                g = grid(meta) if callable(grid) else grid
                return self.tuner.fn[g](*args, **meta, num_warps=c.num_warps, num_stages=c.num_stages)
            return launch


    def run(case):
        pinned = {name: Pinned(tuner, case["cfg"]) for name, tuner in TUNED.items()}
        for name, p in pinned.items():
            setattr(MA, name, p)
        E, bs, nb = case["E"], case["BS"], case["nb"]
        ids_np = B.draw(case["tokens"], case["top_k"], E, case["mode"], case["seed"])
        n = ids_np.size
        BE = max(1 << (E - 1).bit_length(), 16)
        max_total, max_blocks = B.sizes(n, bs, E)
        ids = _InterpBuffer(ids_np)

        def full_i64(shape, val):
            return _InterpBuffer(np.full(shape, val, dtype=np.int64))

        def empty_i64(shape):
            return _InterpBuffer(np.empty(shape, dtype=np.int64))

        def outs():
            return (full_i64((max_total,), -7), full_i64((max_blocks,), -7), full_i64((1,), -7))

        new = outs()
        CH = case["CH"] or MA.CHUNK
        P = -(-n // CH)
        ws = [full_i64((P * BE,), -7) for _ in range(2)] + [full_i64((E,), -7) for _ in range(2)]
        MA.launch(ids, *ws, *new, n, max_total, bs, BE, E, nb, CH=CH)
        old = outs()
        B.launch_before(ids, empty_i64((E,)), empty_i64((E,)), old[2], old[0], old[1], n, max_total, bs, BE,
                        E, nb, s1=(128, 64, 4), s3=(128, 128, 4))
        ref = B.reference(ids_np, bs, E)
        new = [t.numpy() for t in new]
        old = [t.numpy() for t in old]
        same = lambda a, b: bool(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes())  # noqa: E731
        return {"n": n, "budget": BUDGET, "kept": {name: p.kept for name, p in pinned.items()}, "new_ref": [same(a, b) for a, b in zip(new, ref)],
                "old_ref": [same(a, b) for a, b in zip(old, ref)],
                "new_old": [same(a, b) for a, b in zip(new, old)]}


    for c in json.loads(sys.argv[1]):
        print(json.dumps(run(c)), flush=True)


if __name__ == "__main__":
    _main()
