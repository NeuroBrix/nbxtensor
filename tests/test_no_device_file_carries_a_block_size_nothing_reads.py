"""Every `block_sizes` key a device file states is one the library reads: a tile setting nothing reads is a value
that looks like it matters and changes nothing, so it is not shipped."""

from pathlib import Path

import yaml

import nbxtensor

DEVICES = Path(nbxtensor.__file__).resolve().parent / "backend" / "devices"

#: The `block_sizes` keys the library reads (ops/linalg_wrappers.py, ops/reduction_wrappers.py,
#: ops/elementwise_wrappers.py).
READ = {"dequant_gemv", "argmin", "argmax", "reduction_2d"}


def test_no_device_file_carries_a_block_size_nothing_reads():
    files = sorted(DEVICES.rglob("*.yml"))
    assert files, f"no device file under {DEVICES}"
    unread = [f"{path.relative_to(DEVICES)}: block_sizes.{key}"
              for path in files
              for key in sorted(((yaml.safe_load(path.read_text()) or {}).get("block_sizes") or {}).keys())
              if key not in READ]
    assert not unread, "device files carrying a block size nothing reads:\n  " + "\n  ".join(unread)
