"""Random: seeded host streams (MT19937) and reproducible draws.

`Generator`: one seeded host generator object (`random.generator`). The run stream (`random.rng_stream`): one seed per
run (`set_run_seed`), its draws (`next_normal`, `next_uniform`, `init_draw`, `next_seed` for a kernel), `active`."""
from nbxtensor._lazy import attach

_NAMES = {"Generator": "nbxtensor.random.generator",
          **{n: "nbxtensor.random.rng_stream" for n in ("set_run_seed", "active", "next_seed", "next_normal",
                                                        "next_uniform", "init_draw")}}
__all__ = list(_NAMES)
__getattr__ = attach(__name__, _NAMES, globals())
