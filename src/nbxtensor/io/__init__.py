"""Reading tensors from their files: the weight reader (`Reader`, its width grown by its own measure), weights read into
arenas (`load_into_arenas`) or placed from host bytes (`place_held`), and a graph constant's bytes as a host array
(`constant_array`). Resolved at first use: importing opens no runtime."""
from nbxtensor._lazy import attach

_NAMES = {"Reader": "nbxtensor.io.reader", "Growth": "nbxtensor.io.reader",
          "load_into_arenas": "nbxtensor.io.safetensors", "place_held": "nbxtensor.io.safetensors",
          "constant_array": "nbxtensor.io.constants", "archived_storage": "nbxtensor.io.constants"}
__all__ = list(_NAMES)
__getattr__ = attach(__name__, _NAMES, globals())
