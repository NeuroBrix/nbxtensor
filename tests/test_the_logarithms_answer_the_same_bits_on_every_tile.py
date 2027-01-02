"""`log`, `log2` and `log10` are declared tile-independent: an fp32 value has one answer whatever tile computes it. The
proof of a fresh replay cache compares every candidate tile; one that differs by a unit in the last place is a product
the compiler fused in one tile and not in another."""

import json
import subprocess
import sys
import textwrap

from _library_path import child_env


def test_every_tile_of_a_logarithm_answers_the_same_bits(needs_device, tmp_path):
    """On a card, with no proof kept or shipped: the counts take both alignment variants of the element count (a
    multiple of 16, and not), and every candidate tile of every variant passes."""
    body = """
        import numpy as np
        import nbxtensor as nt
        from nbxtensor._impl.ops import ew_proof

        rng = np.random.default_rng(4331)
        for name, reference in (("log", np.log), ("log2", np.log2), ("log10", np.log10)):
            for count in (1 << 16, (1 << 16) + 1):
                x = np.exp2(rng.uniform(-126, 127, count)).astype(np.float32)
                x[:4096] = rng.uniform(0.5, 2.0, 4096)          # where the sum cancels
                got = getattr(nt, name)(nt.tensor(x, device=0)).numpy()
                want = reference(x.astype(np.float64))
                off = np.abs(got.astype(np.float64) - want) / np.spacing(np.abs(want).astype(np.float32))
                print(name, count, "units in the last place", off.max())
                assert off.max() <= 1.0, (name, count)
    """
    env = child_env(NEUROBRIX_REPLAY_CACHE=str(tmp_path / "replay"), TRITON_CACHE_DIR=str(tmp_path / "triton"),
                    NBX_AUTOTUNE_CERTIFIED="off")
    r = subprocess.run([sys.executable, "-c", textwrap.dedent(body)], env=env, capture_output=True, text=True,
                       timeout=1800)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-3000:]
    print(r.stdout)
    kept = json.loads((tmp_path / "replay" / "ew_tile_proof.json").read_text())
    proofs = [(vid, rec) for stamp in kept["stamps"].values() for vid, rec in stamp["variants"].items()
              if rec["kernel"] in ("log.forward", "log2.forward", "log10.forward")]
    for vid, rec in proofs:
        print(vid[:60], "passed", len(rec["passed"]), "dissent", len(rec["dissent"]), "refused", rec["refused"])
    assert len(proofs) >= 6, [vid for vid, _ in proofs]
    assert all(rec["refused"] is None and rec["dissent"] == [] for _, rec in proofs)
