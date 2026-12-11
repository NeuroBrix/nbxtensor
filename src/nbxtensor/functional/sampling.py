"""Random draws by torch's names (`nbxtensor.bernoulli`, `multinomial`, `dropout` is `nn.functional`'s): each one call of
the op map, drawing from the library's run stream (`nbxtensor.random`); a torch `generator=` is refused by name."""
from __future__ import annotations

from nbxtensor.functional._door import _dtype, _op, _placement, _refuse

__all__ = ["apply_token_bitmask", "bernoulli", "multinomial", "outside_nucleus", "penalize_repeats", "rand", "randn",
           "randn_like"]


def bernoulli(input, *, generator=None, out=None):
    """0 or 1 per entry, 1 with the probability the entry holds (op `bernoulli`)."""
    _refuse("bernoulli", generator=generator, out=out)
    return _op("bernoulli")(input)


def multinomial(input, num_samples, replacement=False, *, generator=None, out=None):
    """`num_samples` indices drawn per row of `input`, each with the probability its weight holds (op `multinomial`)."""
    _refuse("multinomial", generator=generator, out=out)
    return _op("multinomial")(input, num_samples, replacement)


def rand(*size, dtype=None, device=None, out=None):
    """Draw uniform `[0, 1)` random values of `size` from the run stream (op `rand`)."""
    _refuse("rand", out=out)
    shape = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list)) else size
    return _op("rand")(shape, dtype=_dtype(dtype), device=_placement(device, "nbxtensor.rand"))


def randn(*size, dtype=None, device=None, out=None):
    """Draw standard normal random values of `size` from the run stream (op `randn`)."""
    _refuse("randn", out=out)
    shape = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list)) else size
    return _op("randn")(shape, dtype=_dtype(dtype), device=_placement(device, "nbxtensor.randn"))


def randn_like(input, *, dtype=None, device=None, out=None):
    """Draw standard normal random values with the shape of `input` (op `randn_like`)."""
    _refuse("randn_like", out=out)
    return _op("randn_like")(input, dtype=_dtype(dtype), device=_placement(device, "nbxtensor.randn_like"))


def apply_token_bitmask(logits, bitmask) -> None:
    """Mask disallowed token logits in place from a packed bitmask (op `apply_token_bitmask`)."""
    _op("apply_token_bitmask")(logits, bitmask)


def outside_nucleus(cumulative, top_p: float):
    """Return boolean mask of sorted tokens outside cumulative probability `top_p` (op `outside_nucleus`)."""
    return _op("outside_nucleus")(cumulative, top_p)


def penalize_repeats(logits, seen_ids, penalty: float):
    """Apply repetition `penalty` to `logits` at `seen_ids` (op `penalize_repeats`)."""
    return _op("penalize_repeats")(logits, seen_ids, penalty)
