"""Random draws by torch's names (`nbxtensor.bernoulli`, `multinomial`, `dropout` is `nn.functional`'s): each one call of
the op map, drawing from the library's run stream (`nbxtensor.random`); a torch `generator=` is refused by name."""
from __future__ import annotations

from nbxtensor.functional._door import _op, _refuse

__all__ = ["bernoulli", "multinomial"]


def bernoulli(input, *, generator=None, out=None):
    """0 or 1 per entry, 1 with the probability the entry holds (op `bernoulli`)."""
    _refuse("bernoulli", generator=generator, out=out)
    return _op("bernoulli")(input)


def multinomial(input, num_samples, replacement=False, *, generator=None, out=None):
    """`num_samples` indices drawn per row of `input`, each with the probability its weight holds (op `multinomial`)."""
    _refuse("multinomial", generator=generator, out=out)
    return _op("multinomial")(input, num_samples, replacement)
