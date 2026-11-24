"""Qualify the private nearest pyramid with physically read tile files."""

from __future__ import annotations

import gc
import weakref
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

import dask.array as da
import numpy as np
import pytest
import xarray as xr
import zarr
from dask import delayed

from faninsar.plotting.viewer.overview import (
    NearestOverview,
    Preview,
    read_qualified_preview,
)


def test_physical_nearest_overview(tmp_path: Path) -> None:
    """Count physical image/support decodes and verify aligned crop semantics."""
    reads = []

    def read_tile(
        path: Path, kind: str, observation: int, row: int, col: int
    ) -> np.ndarray:
        reads.append((kind, observation, row, col))
        return np.load(path)

    planes = {"image": [], "support": []}
    for kind, plane in planes.items():
        for obs in range(2):
            rows = []
            for row in range(4):
                cols = []
                for col in range(4):
                    path = tmp_path / f"{kind}-{obs}-{row}-{col}.npy"
                    dtype = np.float32 if kind == "image" else bool
                    data = np.full((256, 256), kind == "image", dtype=dtype)
                    if obs == 0 and row == 0 and col == 0:
                        data[:16, :16] = 2 if kind == "image" else True
                    np.save(path, data)
                    cols.append(
                        da.from_delayed(
                            delayed(read_tile)(path, kind, obs, row, col),
                            shape=(256, 256),
                            dtype=dtype,
                        )
                    )
                rows.append(da.concatenate(cols, axis=1))
            plane.append(da.concatenate(rows, axis=0))
    coords = {"dates": [0, 1], "y": np.arange(16384), "x": np.arange(16384)}
    image_store = zarr.open_array(
        str(tmp_path / "native-image.zarr"),
        mode="w",
        shape=(2, 16384, 16384),
        chunks=(1, 256, 256),
        dtype="float32",
        fill_value=1,
    )
    mask_store = zarr.open_array(
        str(tmp_path / "native-support.zarr"),
        mode="w",
        shape=(2, 16384, 16384),
        chunks=(1, 256, 256),
        dtype="bool",
        fill_value=False,
    )
    image_store[0, :256, :256] = 2
    mask_store[0, :256, :256] = True
    full_values = da.from_zarr(image_store)
    full_support = da.from_zarr(mask_store)
    full = xr.Dataset(
        {"value": (("dates", "y", "x"), full_values)},
        coords={**coords, "valid_mask": (("dates", "y", "x"), full_support)},
    )
    overview_coords = {
        "dates": coords["dates"],
        "y": coords["y"][::16],
        "x": coords["x"][::16],
    }
    values = xr.DataArray(
        da.stack(planes["image"]), dims=("dates", "y", "x"), coords=overview_coords
    )
    support = xr.DataArray(
        da.stack(planes["support"]), dims=values.dims, coords=overview_coords
    )
    revision = [1]
    source = NearestOverview(full, "value", values, support, 16, lambda: revision[0])
    source.bind(full)

    def read(
        view: xr.Dataset,
        height: int,
        width: int,
        step: int = 16,
        *,
        full_resolution: bool = False,
    ) -> Preview | None:
        return read_qualified_preview(
            view,
            "value",
            observation_axis="dates",
            observation_index=0,
            burst=None,
            height=height,
            width=width,
            step=step,
            full_resolution=full_resolution,
        )

    result = read(full, 16384, 16384)
    assert result is not None
    assert result.values.shape == (1024, 1024)
    assert result.values.dtype == np.float32
    assert np.all(result.values[:16, :16] == 2)
    assert np.all(result.values[16:, :] == 1)
    assert result.valid_mask[:16, :16].all()
    assert not result.valid_mask[16:, :].any()
    for row, col in [(0, 0), (15, 15), (16, 16), (999, 999)]:
        assert result.values[row, col] == image_store[0, row * 16, col * 16]
        assert result.valid_mask[row, col] == mask_store[0, row * 16, col * 16]
    assert len(reads) == 32
    assert len({r for r in reads if r[0] == "image"}) == 16
    assert sum(256 * 256 * 4 for r in reads if r[0] == "image") == 4 * 1024 * 1024
    assert all(r[1] == 0 for r in reads)
    reads.clear()
    crop = full.isel(y=slice(4096, 12288), x=slice(4096, 12288))
    source.bind(crop)
    result = read(crop, 8192, 8192)
    assert result is not None
    assert result.values.shape == (512, 512)
    assert {r[2:] for r in reads if r[0] == "image"} == {(1, 1), (1, 2), (2, 1), (2, 2)}
    reads.clear()
    assert read(crop, 8192, 8192, full_resolution=True) is None
    assert read(crop, 8192, 8192, step=15) is None
    assert not reads
    revision[0] = 2
    assert read(crop, 8192, 8192) is None
    assert not reads


def test_unregistered_source_and_mutation() -> None:
    """A source must opt in and remain bound to the same lazy data."""
    arr = xr.DataArray(
        da.ones((32, 32), chunks=(16, 16)),
        dims=("y", "x"),
        coords={"y": np.arange(32), "x": np.arange(32)},
    )
    full = xr.Dataset({"value": arr})
    kwargs = {
        "observation_axis": None,
        "observation_index": None,
        "burst": None,
        "height": 32,
        "width": 32,
        "step": 2,
        "full_resolution": False,
    }
    assert read_qualified_preview(full, "value", **kwargs) is None
    source = NearestOverview(
        full,
        "value",
        arr.isel(y=slice(None, None, 2), x=slice(None, None, 2)),
        None,
        2,
        lambda: 1,
    )
    source.bind(full)
    assert read_qualified_preview(full, "value", **kwargs) is not None
    full["value"] = full["value"] + 1
    assert read_qualified_preview(full, "value", **kwargs) is None
    with pytest.raises(ValueError, match="pinned source has changed"):
        source.bind(full)


def test_distinct_variables_and_dataset_lifetime() -> None:
    """Bindings coexist for variables and do not retain their source dataset."""
    coords = {"y": np.arange(32), "x": np.arange(32)}
    one = xr.DataArray(da.ones((32, 32), chunks=16), dims=("y", "x"), coords=coords)
    two = one * 2
    full = xr.Dataset({"one": one, "two": two})
    first = NearestOverview(
        full,
        "one",
        one.isel(y=slice(None, None, 2), x=slice(None, None, 2)),
        None,
        2,
        lambda: 1,
    )
    second = NearestOverview(
        full,
        "two",
        two.isel(y=slice(None, None, 2), x=slice(None, None, 2)),
        None,
        2,
        lambda: 1,
    )
    first.bind(full)
    second.bind(full)
    kwargs = {
        "observation_axis": None,
        "observation_index": None,
        "burst": None,
        "height": 32,
        "width": 32,
        "step": 2,
        "full_resolution": False,
    }
    assert np.all(read_qualified_preview(full, "one", **kwargs).values == 1)
    assert np.all(read_qualified_preview(full, "two", **kwargs).values == 2)
    weak = weakref.ref(full)
    del full
    gc.collect()
    assert weak() is None


def test_revision_changes_during_read() -> None:
    """Discard a preview if its pinned source changes during the read."""
    revision = [1]

    def decode() -> np.ndarray:
        revision[0] = 2
        return np.ones((16, 16), dtype=np.float32)

    coords = {"y": np.arange(32), "x": np.arange(32)}
    full = xr.Dataset(
        {"value": (("y", "x"), da.ones((32, 32), chunks=16, dtype=np.float32))},
        coords=coords,
    )
    overview = xr.DataArray(
        da.from_delayed(delayed(decode)(), shape=(16, 16), dtype=np.float32),
        dims=("y", "x"),
        coords={"y": coords["y"][::2], "x": coords["x"][::2]},
    )
    source = NearestOverview(full, "value", overview, None, 2, lambda: revision[0])
    source.bind(full)
    assert (
        read_qualified_preview(
            full,
            "value",
            observation_axis=None,
            observation_index=None,
            burst=None,
            height=32,
            width=32,
            step=2,
            full_resolution=False,
        )
        is None
    )
    assert revision[0] == 2
