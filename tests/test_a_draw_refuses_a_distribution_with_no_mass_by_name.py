"""A seeded draw refuses, by name, a distribution it cannot sample (every logit masked to -inf, a NaN logit or a +inf
logit), instead of selecting a token from it. A refused distribution consumes no
draw of the stream, so the stream stays in step with the other engine's. A valid distribution that holds masked
(-inf) logits is drawn as before."""
from __future__ import annotations

import numpy as np
import pytest

from nbxtensor.random.seeded_draw import SeededDrawStream, UnusableDistribution

NEG = -np.inf


@pytest.mark.parametrize("logits", [[NEG, NEG], [NEG, NEG, NEG, NEG], [0.5, np.nan, 1.0], [0.5, np.inf, 1.0]],
                         ids=["two_masked", "all_masked", "a_nan_logit", "a_pos_inf_logit"])
def test_draw_refuses_it_and_consumes_no_draw(logits):
    stream = SeededDrawStream(7)
    with pytest.raises(UnusableDistribution, match="not finite"):
        stream.draw(logits, temperature=1.0)
    assert stream.draws == 0


@pytest.mark.parametrize("logits", [[NEG, NEG, NEG], [0.5, np.nan, 1.0], [0.5, np.inf, 1.0]],
                         ids=["all_masked", "a_nan_logit", "a_pos_inf_logit"])
def test_draw_chattts_refuses_it_and_consumes_no_draw(logits):
    stream = SeededDrawStream(7)
    with pytest.raises(UnusableDistribution, match="not finite"):
        stream.draw_chattts(logits, temperature=1.0, top_p=1.0, top_k=0)
    assert stream.draws == 0


def test_a_refusal_is_a_value_error():
    assert issubclass(UnusableDistribution, ValueError)


def test_masked_logits_in_a_valid_distribution_are_drawn_as_before():
    logits = [NEG, 2.0, NEG, 1.0]
    for draw in ("draw", "draw_chattts"):
        stream = SeededDrawStream(11)
        kwargs = dict(temperature=1.0) if draw == "draw" else dict(temperature=1.0, top_p=1.0, top_k=0)
        picks = {getattr(stream, draw)(logits, **kwargs) for _ in range(64)}
        assert picks <= {1, 3} and stream.draws == 64, (draw, picks)
