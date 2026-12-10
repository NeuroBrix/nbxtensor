"""Random: seeded host streams (MT19937) and reproducible draws.

`Generator`: one seeded host generator object (`random.generator`). `mt_randn`: one-shot seeded normal draw
matching `torch.randn` on CPU (`random.mt19937`). The run stream (`random.rng_stream`): one seed per run
(`set_run_seed`), its draws (`next_normal`, `next_uniform`, `init_draw`, `next_seed` for a kernel), `active`."""
from nbxtensor._lazy import attach

_NAMES = {"Generator": "nbxtensor.random.generator",
          "mt_randn": "nbxtensor.random.mt19937",
          **{n: "nbxtensor.random.rng_stream" for n in ("set_run_seed", "active", "next_seed", "next_normal",
                                                        "next_uniform", "init_draw")},
          **{n: "nbxtensor.random.seeded_draw" for n in ("SeededDrawStream", "seeded_gaussian",
                                                         "draw_from_probabilities", "draw_from_masked_logits",
                                                         "apply_repetition_penalty")},
          **{n: "nbxtensor.random.rng_pin" for n in ("pinned_seed", "pinned_normal")},
          **{n: "nbxtensor.random.device_rng" for n in ("device_rng_state", "is_rng_graph_capturable", "manual_seed")}}
__all__ = list(_NAMES)
__getattr__ = attach(__name__, _NAMES, globals())
