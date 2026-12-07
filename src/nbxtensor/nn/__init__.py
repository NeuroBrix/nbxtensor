"""Neural-network functions, torch's `torch.nn` names: `nbxtensor.nn.functional` (activations, normalisations, pooling,
attention, losses), each one call of the op map. Nothing is imported until a name is used."""

__all__ = ["functional"]


def __getattr__(name):
    """`functional`, imported at first use."""
    if name == "functional":
        import importlib
        value = importlib.import_module("nbxtensor.nn.functional")
        globals()[name] = value
        return value
    raise AttributeError(f"module 'nbxtensor.nn' has no attribute {name!r}")
