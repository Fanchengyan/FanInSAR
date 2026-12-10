"""Explicit Zarr formats and compatibility with legacy arrays."""

# ruff: noqa: INP001

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import zarr

from faninsar.io.storage._zarr_stac import (
    inspect_zarr_array_metadata,
    read_zarr_array,
    write_zarr_array,
)
from faninsar.io.storage.arrays import ChunkedZarrArrayStore
from faninsar.io.writers import write_pair

if TYPE_CHECKING:
    from pathlib import Path


def test_writers_use_v3_despite_v2_global_default(tmp_path: Path) -> None:
    """Physical, descriptor, and group writers explicitly create v3 stores."""
    values = np.asfortranarray([[0, 2], [3, 0]], dtype=np.int64)
    physical_path = tmp_path / "physical.zarr"
    store = ChunkedZarrArrayStore(root=tmp_path / "arrays", chunks=(1, 2))
    group_path = tmp_path / "pair.zarr"
    with zarr.config.set(default_zarr_format=2):
        write_zarr_array(physical_path, values)
        descriptor = store.write("array.zarr", values, {})
        write_pair({"value": values}, str(group_path), format="zarr")

    assert zarr.open_array(str(physical_path), mode="r").metadata.zarr_format == 3
    assert zarr.open_array(descriptor.uri, mode="r").metadata.zarr_format == 3
    assert zarr.open_group(str(group_path), mode="r").metadata.zarr_format == 3
    np.testing.assert_array_equal(read_zarr_array(physical_path), values)
    np.testing.assert_array_equal(
        store.read(descriptor, (slice(None), slice(None))), values
    )
    np.testing.assert_array_equal(
        zarr.open_group(str(group_path), mode="r")["value"][:], values
    )


def test_legacy_v2_array_and_descriptor_remain_readable(tmp_path: Path) -> None:
    """Existing v2 arrays are identified automatically without migration."""
    values = np.array([[0, 2], [3, 0]], dtype=np.int64)
    old_path = tmp_path / "legacy.zarr"
    legacy = zarr.open_array(
        str(old_path), mode="w", shape=values.shape, dtype=values.dtype, zarr_format=2
    )
    legacy[:] = values
    store = ChunkedZarrArrayStore(root=tmp_path / "arrays", chunks=(1, 2))
    descriptor = store.write("new.zarr", values, {})
    descriptor = replace(descriptor, uri=str(old_path))

    assert inspect_zarr_array_metadata(old_path) == (values.shape, values.dtype)
    np.testing.assert_array_equal(read_zarr_array(old_path), values)
    np.testing.assert_array_equal(
        store.read(descriptor, (slice(None), slice(None))), values
    )
    assert (old_path / ".zarray").is_file()
    assert not (old_path / "zarr.json").exists()
