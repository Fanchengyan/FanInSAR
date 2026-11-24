"""Verify committed default time-series access does not read raster chunks."""

# ruff: noqa: INP001

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import dask.array as da
import numpy as np
import pytest

from faninsar.processing.errors import InvalidProcessingStateError
from faninsar.stack.session import Stack
from tests.stack.test_reference_points import _stack, _write_geo_unwrapped

if TYPE_CHECKING:
    from pathlib import Path


def test_default_timeseries_is_lazy_and_stale_access_reads_no_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Access and freshness validation defer pixel reads until computation."""
    import zarr

    stack = _stack(tmp_path, dates=("20240101", "20240113"))
    _write_geo_unwrapped(stack, {"20240101_20240113": np.ones((1, 1))})
    expected = stack.invert_timeseries().phase_cumulative_rad.copy()
    reopened = Stack.open(stack.config.work_dir)
    original_get = zarr.Array.__getitem__
    reads: list[str] = []

    def record(self: Any, key: Any) -> Any:
        reads.append(self.name)
        return original_get(self, key)

    monkeypatch.setattr(zarr.Array, "__getitem__", record)
    view = reopened.timeseries
    assert view.default is view
    assert isinstance(view.cumulative_phase.data, da.Array)
    assert not reads
    np.testing.assert_allclose(view.cumulative_phase.compute(), expected)
    assert reads
    item_path = stack.config.work_dir / "ifg/ml_1x1/20240101_20240113/unwrap/item.json"
    item = json.loads(item_path.read_text())
    item["properties"]["faninsar:write_id"] = "changed"
    item_path.write_text(json.dumps(item))
    reads.clear()
    with pytest.raises(KeyError, match="No default"):
        _ = reopened.timeseries.default
    assert not reads


def test_default_timeseries_rejects_replaced_product(tmp_path: Path) -> None:
    """A lazy default view does not silently read a replaced product."""
    stack = _stack(tmp_path, dates=("20240101", "20240113"))
    _write_geo_unwrapped(stack, {"20240101_20240113": np.ones((1, 1))})
    stack.invert_timeseries()
    view = stack.timeseries.default.cumulative_phase
    stack.invert_timeseries(overwrite=True)
    with pytest.raises(InvalidProcessingStateError, match=r"write.id|changed|replaced"):
        view.compute(scheduler="single-threaded")


def test_lazy_reader_accepts_large_existing_chunk(tmp_path: Path) -> None:
    """An existing chunk above the ordinary encoded limit remains readable."""
    import zarr

    from faninsar.timeseries.io import (
        invert_unwrapped_pairs,
        read_timeseries_lazy,
        write_timeseries_product,
    )
    from faninsar.timeseries.results import SpatialMetadata

    result = invert_unwrapped_pairs(
        {"20240101_20240113": np.ones((1, 1))}, wavelength_m=0.056
    )
    values = np.random.default_rng(4).random((2, 1100, 1100))
    result = replace(
        result,
        phase_cumulative_rad=values,
        phase_increments_rad=np.zeros((1, 1100, 1100)),
        residual_phase_pairs_rad=np.zeros((1, 1100, 1100)),
        displacement_cumulative_m=None,
        displacement_increments_m=None,
        valid_pixel_mask=None,
        spatial=SpatialMetadata(domain="radar", shape=(1100, 1100), grid_identity="g"),
    )
    path = write_timeseries_product(result, tmp_path / "timeseries")
    group = zarr.open_group(str(path / "timeseries.zarr"), mode="a")
    del group["cumulative"]
    group.create_array("cumulative", data=values, chunks=values.shape)
    assert group["cumulative"].chunks == values.shape
    assert (path / "timeseries.zarr/cumulative/c/0/0/0").stat().st_size > 16 * 1024**2
    np.testing.assert_array_equal(
        read_timeseries_lazy(path).phase_cumulative_rad[1].compute(), values[1]
    )


def test_default_timeseries_rejects_swapped_chunk(tmp_path: Path) -> None:
    """A deferred read rejects a chunk replaced by an external symlink."""
    stack = _stack(tmp_path, dates=("20240101", "20240113"))
    _write_geo_unwrapped(stack, {"20240101_20240113": np.ones((1, 1))})
    stack.invert_timeseries()
    view = stack.timeseries.default.cumulative_phase
    chunk = stack.config.work_dir / "timeseries/timeseries.zarr/cumulative/c/1/0/0"
    foreign = tmp_path / "foreign"
    chunk.rename(foreign)
    chunk.symlink_to(foreign)
    with pytest.raises(ValueError, match="Unsafe or inaccessible Zarr path"):
        view.compute(scheduler="single-threaded")


@pytest.mark.parametrize(
    "metadata_key", ["zarr.json", "cumulative/zarr.json", "item.json"]
)
def test_default_timeseries_rejects_metadata_changes(
    tmp_path: Path, metadata_key: str
) -> None:
    """A cached view rejects changes to product or Zarr decode metadata."""
    stack = _stack(tmp_path, dates=("20240101", "20240113"))
    _write_geo_unwrapped(stack, {"20240101_20240113": np.ones((1, 1))})
    stack.invert_timeseries()
    product = stack.config.work_dir / "timeseries"
    chunk = product / "timeseries.zarr/cumulative/c/0/0/0"
    chunk.unlink(missing_ok=True)
    view = stack.timeseries.cumulative_phase
    metadata = product / (
        "item.json"
        if metadata_key == "item.json"
        else f"timeseries.zarr/{metadata_key}"
    )
    document = json.loads(metadata.read_text())
    if metadata_key == "cumulative/zarr.json":
        document["fill_value"] = 99
    elif metadata_key == "item.json":
        document["properties"]["faninsar:test"] = "changed"
    else:
        document["attributes"]["metadata"]["reference"] = {"policy": "changed"}
    metadata.write_text(json.dumps(document))
    with pytest.raises(InvalidProcessingStateError, match="metadata changed"):
        view.compute(scheduler="single-threaded")


def test_default_timeseries_rejects_v2_metadata_change(tmp_path: Path) -> None:
    """Zarr v2 array metadata is pinned for deferred reads too."""
    import zarr

    stack = _stack(tmp_path, dates=("20240101", "20240113"))
    _write_geo_unwrapped(stack, {"20240101_20240113": np.ones((1, 1))})
    stack.invert_timeseries()
    asset = stack.config.work_dir / "timeseries/timeseries.zarr"
    group = zarr.open_group(str(asset), mode="r")
    attrs = dict(group.attrs)
    arrays = {name: group[name][:] for name in group.array_keys()}
    shutil.rmtree(asset)
    group = zarr.open_group(str(asset), mode="w", zarr_format=2)
    group.attrs.update(attrs)
    for name, data in arrays.items():
        group.create_array(name, data=data, chunks=data.shape)
    view = stack.timeseries.cumulative_phase
    metadata = asset / "cumulative/.zarray"
    document = json.loads(metadata.read_text())
    document["fill_value"] = 99
    metadata.write_text(json.dumps(document))
    with pytest.raises(InvalidProcessingStateError, match="metadata changed"):
        view.compute(scheduler="single-threaded")
