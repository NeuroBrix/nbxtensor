"""`certified_config`: the setting a kernel would launch with, asked without launching it. A tuner of one candidate files
nothing in its cache (Triton launches that candidate as it is), so the question answered None after every launch, and
the caller swept again for a setting there is no choice about.

If the code were wrong: a None for the only candidate, a setting invented where several stand and none is known, or a
known setting passed over fails a case below. No card: the tuner is a stand-in and the key is given."""
from types import SimpleNamespace

import pytest

from nbxtensor._impl.ops import _configs


@pytest.mark.parametrize("configs, cache, key, want", [
    (["only"], {}, (1, "fp16"), "only"),
    (["only"], {}, None, "only"),                        # whatever the key: there is nothing to choose
    (["a", "b"], {}, (1, "fp16"), None),                 # a choice nobody made yet: the caller lets the tuner sweep
    (["a", "b"], {(1, "fp16"): "b"}, (1, "fp16"), "b"),
    (["a", "b"], {(1, "fp16"): "b"}, None, None)])
def test_the_setting_a_launch_would_use(monkeypatch, configs, cache, key, want):
    asked = []
    monkeypatch.setattr(_configs, "_resolve_key", lambda *a: asked.append(a[0]) or key)
    tuned = SimpleNamespace(configs=configs, cache=cache)
    assert _configs.certified_config(tuned, (), {}) == want
    assert asked == [tuned]                              # the key is offered to the census either way
