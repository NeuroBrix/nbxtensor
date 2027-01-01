"""Run by `test_the_moe_route_over_tokens_is_its_plain_reference_on_the_interpreter` in a child process started with
TRITON_INTERPRET=1 (Triton's interpreter must be chosen before Triton is imported, so never in the test's process):
the routing kernel launched through the op's own launch (`moe_route._launch`) on NumPy CPU buffers, pinned to ONE of
its configurations (the interpreter has no timer to tune with; the case names which).

argv[1] is a JSON list of cases; one JSON line per case goes to stdout: the indices and weights of the ONE launch over
every row, and whether each row launched ALONE gives the same bytes. A case: E, H, B (null: hidden [T, H]), T, dtype
("float32" | "float16" | "bfloat16"), seed, bias_mean (null: no bias), zero_rows (rows of hidden set to zero: every
logit 0, an exact tie), cfg, attrs (the op's attributes).
"""
import json
import os
import sys


def _main():
    if os.environ.get("TRITON_INTERPRET") != "1":
        raise SystemExit("_moe_route_interpreter_run.py: run me with TRITON_INTERPRET=1 (the test does)")

    import numpy as np

    from _interp_buffer import _InterpBuffer, _InterpStorage, as_buf as _as_buf, as_view as _as_view, f32_to_bf16_bits
    from _moe_route_draw import draw
    from nbxtensor._impl.ops import moe_route as R

    TUNER = R.moe_route_kernel


    class Pinned:
        """The tuned kernel launched at one of its configurations."""

        def __init__(self, tuner, cfg):
            self.fn, self.cfg = tuner.fn, cfg

        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                return self.fn[grid](*args, **dict(kwargs, **self.cfg.kwargs))
            return launch


    def route(hidden, w, b, case):
        """One launch over hidden's rows: (indices [rows, k], weights [rows, k]) as host arrays."""
        a, E, H = case["attrs"], case["E"], case["H"]
        B, T = (1,) + tuple(hidden.shape[:1]) if hidden.dim() == 2 else tuple(hidden.shape[:2])
        idx = _InterpBuffer(np.empty((B * T, a["top_k"]), dtype=np.int64))
        wt = _InterpBuffer(np.empty((B * T, a["top_k"]), dtype=np.float32))
        R._launch(hidden, w, b, idx, wt, B, T, H, E, **a)
        return idx.numpy(), wt.numpy()


    def run(case):
        R.moe_route_kernel = Pinned(TUNER, TUNER.configs[case["cfg"] % len(TUNER.configs)])
        B, T, E, H, dt = case["B"], case["T"], case["E"], case["H"], case["dtype"]
        x, w, b = draw((B or 1) * T, E, H, case["seed"], case["bias_mean"])
        x[case["zero_rows"]] = 0.0
        x_raw = f32_to_bf16_bits(np.ascontiguousarray(x, np.float32)) if dt == "bfloat16" else np.ascontiguousarray(x, np.dtype(dt))
        x_shaped = x_raw if B is None else x_raw.reshape(B, T, H)
        if case.get("pad"):       # a view with a batch stride wider than T rows: a slice of a longer buffer
            buf = np.zeros((B, T + case["pad"], H), dtype=x_raw.dtype)
            buf[:, :T] = x_shaped
            storage = _InterpStorage(buf)
            hidden = _as_view(buf[:, :T], dt, base_storage=storage)
            assert hidden.stride(0) != T * hidden.stride(1)
        else:
            hidden = _InterpBuffer(np.ascontiguousarray(x_shaped), dt)
        wd = _as_buf(w, dt)
        bd = None if b is None else _InterpBuffer(np.ascontiguousarray(b, np.float32))
        idx, wt = route(hidden, wd, bd, case)
        rows = x_raw.reshape(-1, H)
        alone = [route(_InterpBuffer(np.ascontiguousarray(rows[r:r + 1]), dt), wd, bd, case) for r in range(rows.shape[0])]
        same = [bool(np.array_equal(i[0], idx[r]) and wt[r].tobytes() == v[0].tobytes())
                for r, (i, v) in enumerate(alone)]
        return {"idx": idx.tolist(), "wt": wt.astype(np.float64).tolist(), "alone_same_bytes": same}


    for c in json.loads(sys.argv[1]):
        print(json.dumps(run(c)), flush=True)


if __name__ == "__main__":
    _main()
