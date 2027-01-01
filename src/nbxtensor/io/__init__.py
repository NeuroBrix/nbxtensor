"""Reading tensors from their files: the weight reader (`Reader`, its width grown by its own measure, `Growth`), the
direct reader of safetensors files (`read_safetensors`: positioned reads, never a mapping, through a page-locked
staging ring to a card), a stored constant's bytes as a host array (`constant_array`, `archived_storage`,
`read_stored_constants`), host tensors placed on a card with no host copy (`place_host_tensors`), the tensors of a
pickled checkpoint read without running it (`read_pickled_tensors`). Resolved at first use: importing opens no
runtime."""
from nbxtensor._lazy import attach

_NAMES = {"Reader": "nbxtensor.io.reader", "Growth": "nbxtensor.io.reader",
          "constant_array": "nbxtensor.io.constants", "archived_storage": "nbxtensor.io.constants",
          "read_stored_constants": "nbxtensor.io.constants", "StoredConstant": "nbxtensor.io.constants",
          "read_pickled_tensors": "nbxtensor.io.pickled",
          "read_seconds": "nbxtensor.io.read_rate", "cold_read_gbps": "nbxtensor.io.read_rate",
          "evict": "nbxtensor.io.read_rate",
          "ShardMaps": "nbxtensor.io.mapped_shards", "advise_no_cache": "nbxtensor.io.mapped_shards",
          "can_drop_pages": "nbxtensor.io.mapped_shards",
          "SF_DTYPE_INFO": "nbxtensor.io.safetensors", "mapped_view": "nbxtensor.io.safetensors",
          "fp16_range_scan": "nbxtensor.io.safetensors", "load_to_pinned_host": "nbxtensor.io.safetensors",
          "held_form": "nbxtensor.io.safetensors", "place_in_arena": "nbxtensor.io.safetensors",
          "place_held": "nbxtensor.io.safetensors", "place_host_tensors": "nbxtensor.io.safetensors",
          "convert_into": "nbxtensor.io.safetensors",
          "convert_workspace_bytes": "nbxtensor.io.safetensors",
          **{n: "nbxtensor.io.safetensors" for n in ("ShardRef", "ShardConcat", "ShardStack", "concat_shards",
                                                     "stack_shards")},
          "read_safetensors": "nbxtensor.io.direct", "ShardLayout": "nbxtensor.io.direct",
          "coalesce": "nbxtensor.io.direct", "read_bound": "nbxtensor.io.direct",
          "convert_read_bound": "nbxtensor.io.direct",
          "direct_storage_status": "nbxtensor.io.direct"}
__all__ = list(_NAMES) + ["safetensors"]   # noqa: F822 - a submodule, resolved by __getattr__
_attach = attach(__name__, _NAMES, globals())


def __getattr__(name: str):
    """Resolve io names and the `safetensors` submodule lazily."""
    if name == "safetensors":
        import importlib as _imp
        return _imp.import_module("nbxtensor.io.safetensors")
    return _attach(name)
