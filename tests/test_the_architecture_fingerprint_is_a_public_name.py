"""The architecture key a measured or calibrated record is filed under (`<backend>-<arch>`, `device.target_name`) is
read by applications under a public name: `ops.autotune_cache.arch_fingerprint` (None when the driver cannot say)."""
from nbxtensor.ops import autotune_cache as C


def test_the_fingerprint_is_the_target_name(monkeypatch):
    import nbxtensor.device as D
    monkeypatch.setattr(D, "target_name", lambda: "cuda-70")
    assert C.arch_fingerprint() == "cuda-70"


def test_a_driver_that_cannot_say_gives_no_fingerprint(monkeypatch):
    import nbxtensor.device as D

    def refuse():
        raise RuntimeError("no driver")
    monkeypatch.setattr(D, "target_name", refuse)
    assert C.arch_fingerprint() is None


def test_no_private_spelling_is_left():
    assert not hasattr(C, "_arch_fingerprint")
