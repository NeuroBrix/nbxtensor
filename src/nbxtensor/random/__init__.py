"""Random: seeded streams (the vendor CPU generator's MT19937) and torch-free draws; `Generator`, one seeded host
generator object (`random.generator`)."""

__all__ = ["Generator"]


def __getattr__(name):
    """`Generator`, imported at first use."""
    if name == "Generator":
        from nbxtensor.random.generator import Generator
        return Generator
    raise AttributeError(f"module 'nbxtensor.random' has no attribute {name!r}")
