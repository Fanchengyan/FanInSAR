"""Concrete scientific view types follow qualified physical evidence."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from faninsar.network.readers._indexed import (
    BurstMixin,
    BurstRadarDataArray,
    GeoDataArray,
    InSARDataArray,
    RadarDataArray,
)
from faninsar.processing.errors import InvalidProcessingStateError
from tests.network.test_indexed_burst_regressions import _scene_stack

if TYPE_CHECKING:
    from pathlib import Path


def test_types_follow_selection_and_current_values(tmp_path: Path) -> None:
    """Supported operations classify their result without loading samples."""
    array = _scene_stack(tmp_path).scenes.amplitude
    assert isinstance(array, BurstRadarDataArray)
    assert isinstance(array, RadarDataArray)
    assert isinstance(array, BurstMixin)
    result = (array.isel(dates=[2, 0]) * np.float32(2)).where(array.x < 10)
    assert isinstance(result, BurstRadarDataArray)
    assert result.data.chunks is not None
    merged = result.merge_bursts()
    assert isinstance(merged, BurstRadarDataArray)
    assert merged.merge_bursts() is merged
    assert type(merged.isel(x=0, y=0)) is InSARDataArray
    assert not hasattr(merged.isel(x=0, y=0), "geocode")


def test_unproven_results_have_no_scientific_methods(tmp_path: Path) -> None:
    """Misaligned arithmetic and arbitrary transformations fail closed."""
    array = _scene_stack(tmp_path).scenes.amplitude.isel(dates=0)
    mismatched = array.isel(bursts=0, drop=True) + array.isel(bursts=1, drop=True)
    assert type(mismatched) is InSARDataArray
    for result in (
        array.assign_coords(x=array.x + 10),
        array.reset_index("bursts"),
        array.set_index(x="x"),
        array.swap_dims({"x": "x"}),
        array.rename({"x": "col"}),
        array.transpose(..., "x", "y"),
        np.abs(array),
        array.astype(np.float64),
        array.copy(),
        array.roll(x=1, roll_coords=True),
        array.sortby("x", ascending=False),
        array.fillna(0),
        array.expand_dims(extra=[1]),
    ):
        assert type(result) in (InSARDataArray, xr.DataArray)
        assert not hasattr(result, "geocode")
        assert not hasattr(result, "merge_bursts")


def test_mutated_evidence_revalidated_at_execution(tmp_path: Path) -> None:
    """A stale binding cannot invoke scientific operations through a typed view."""
    array = _scene_stack(tmp_path).scenes.amplitude.isel(dates=0)
    stale = copy.copy(array._faninsar_source)
    stale._dataset = stale._dataset.assign_coords(x=stale._dataset.x + 10)
    array._faninsar_source = stale
    with pytest.raises(InvalidProcessingStateError):
        array.merge_bursts()
    with pytest.raises(InvalidProcessingStateError):
        array.geocode()
    assert type(array * 2) is InSARDataArray


def test_geographic_class_has_no_radar_methods() -> None:
    """A map-grid view exposes its true type and shares the lazy data."""
    original = xr.DataArray(
        np.ones((2, 2)), dims=("y", "x"), coords={"y": [1, 0], "x": [0, 1]}
    ).rio.write_crs("EPSG:4326")
    result = InSARDataArray.from_array(
        original, support=xr.ones_like(original, dtype=bool)
    )
    assert type(result) is GeoDataArray
    assert result.data is original.data
    assert not hasattr(result, "geocode")
    assert not hasattr(result, "merge_bursts")


def test_geocode_returns_geographic_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Geocoding returns the geographic class and aligned support lazily."""
    from faninsar.network.readers import _geocode_views

    array = _scene_stack(tmp_path).scenes.amplitude.isel(dates=0)
    stack = array._faninsar_source._stack
    monkeypatch.setattr(stack, "_geocode_destination_grid", lambda grid: grid)
    monkeypatch.setattr(_geocode_views, "_qualification", lambda *_args: ())

    def build(
        view: InSARDataArray, *_args: object
    ) -> tuple[xr.DataArray, xr.DataArray]:
        output = xr.DataArray(
            view.data, dims=view.dims, coords=view.coords, name=view.name
        ).rio.write_crs("EPSG:4326")
        return output, view.valid_mask

    monkeypatch.setattr(_geocode_views, "_build", build)
    result = array.geocode()
    assert type(result) is GeoDataArray
    assert result.data.name == array.data.name
    assert not hasattr(result, "geocode")


def test_unbound_constructors_cannot_execute_science() -> None:
    """Constructing a subtype does not forge geometry or layout evidence."""
    unbound = BurstRadarDataArray(
        np.ones((2, 2)), dims=("y", "x"), coords={"y": [0, 1], "x": [0, 1]}
    )
    with pytest.raises(InvalidProcessingStateError):
        unbound.geocode()
    with pytest.raises(InvalidProcessingStateError):
        unbound.merge_bursts()
    plain = InSARDataArray(np.ones((2, 2)), dims=("y", "x"))
    with pytest.raises(InvalidProcessingStateError):
        RadarDataArray.geocode(plain)
    with pytest.raises(InvalidProcessingStateError):
        BurstMixin.merge_bursts(plain)


def test_empty_selection_loses_scientific_capability(tmp_path: Path) -> None:
    """Zero coverage or observation identity cannot authorize science."""
    array = _scene_stack(tmp_path).scenes.amplitude
    empty_views = (
        array.isel(dates=[]),
        array.isel(y=slice(0, 0)),
        array.drop_isel(bursts=[0, 1]),
        array.where(array.x < -100, drop=True),
    )
    for view in empty_views:
        assert type(view) is InSARDataArray
        assert not hasattr(view, "merge_bursts")
        assert not hasattr(view, "geocode")
