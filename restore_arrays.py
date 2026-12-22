"""Materialize the released integer arrays for the unmodified runners."""

import json
from pathlib import Path

import numpy as np


def restore_arrays(root):
    for source in root.glob("C1_*/results/**/*.arrays.json"):
        dest = source.with_name(source.name.removesuffix(".arrays.json") + ".npz")
        arrays = {name: np.array(item["values"], dtype=item["dtype"]).reshape(item["shape"])
                  for name, item in json.loads(source.read_text(encoding="utf-8")).items()}
        if dest.exists():
            with np.load(dest, allow_pickle=False) as local:
                if set(local.files) != set(arrays) or any(
                    local[key].dtype != values.dtype or not np.array_equal(local[key], values)
                    for key, values in arrays.items()
                ):
                    raise ValueError(f"Stale local array file {dest.name}")
        else:
            np.savez_compressed(dest, **arrays)
