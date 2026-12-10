"""Tests for the selection-aware in-memory geocoding backend."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pytest
import rioxarray
import xarray as xr
from affine import Affine

from faninsar.interferograms.readers import _geocode_views as views
from faninsar.interferograms.readers._indexed import _SpatialFrame
from faninsar.processing.errors import InvalidProcessingStateError
from faninsar.processing.geocoding import RadarCoordinates
from faninsar.processing.geometry.grids import GridSpec


class _Array(xr.DataArray):
    """Minimal support-bearing array for exercising the graph builder."""

    __slots__ = ("_faninsar_support",)


def _grid() -> GridSpec:
    return GridSpec("EPSG:4326", Affine(0.1, 0, 10, 0, -0.1, 20), shape=(2, 2))


def _source() -> SimpleNamespace:
    layer = SimpleNamespace(full_radar_shape=(4, 4))
    cell = SimpleNamespace(layer=layer, base=None)
    return SimpleNamespace(
        _stack=object(),
        _frame=_SpatialFrame((4, 4), "radar"),
        _obs_dims=("dates",),
        _sources={"amplitude": {("date",): cell}},
        _spatial_origin=(0, 0),
    )


def test_qualification_preserves_crop_origin_and_rejects_stride() -> None:
    """Only physically contiguous spatial selections qualify."""
    source = _source()
    array = xr.DataArray(
        np.ones((2, 2), dtype=np.float32),
        dims=("y", "x"),
        coords={"y": [1, 2], "x": [2, 3]},
        name="amplitude",
    )
    assert views._qualification(array, source) == ("continuous", (4, 4), (1, 1), (1, 2))
    with pytest.raises(ValueError, match="contiguous"):
        views._qualification(array.assign_coords(x=[0, 2]), source)


def test_graph_uses_current_values_and_preserves_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Selected values and support are consumed only when the graph computes."""
    calls = []

    def sample(
        values: np.ndarray, support: np.ndarray, *_args: object
    ) -> tuple[np.ndarray, np.ndarray]:
        calls.append(1)
        return values * 3, support

    monkeypatch.setattr(views, "_sample_plane", sample)
    values = da.from_array(
        np.arange(8, dtype=np.float32).reshape(2, 2, 2), chunks=(1, 2, 2)
    )
    array = _Array(
        values,
        dims=("dates", "y", "x"),
        coords={"dates": ["b", "a"], "y": [0, 1], "x": [0, 1]},
        name="amplitude",
    )
    array._faninsar_support = xr.DataArray(
        da.from_array(
            np.array([[[True, False], [True, True]], [[False, True], [True, True]]]),
            chunks=(1, 2, 2),
        ),
        dims=array.dims,
        coords=array.coords,
    )
    out, valid = views._build(
        array, _source(), _grid(), ("continuous", (4, 4), (1, 1), (0, 0))
    )
    assert not calls
    assert out.rio.crs.to_string() == "EPSG:4326"
    assert list(out.dates.values) == ["b", "a"]
    np.testing.assert_array_equal(out.compute(), np.arange(8).reshape(2, 2, 2) * 3)
    np.testing.assert_array_equal(valid.compute(), array._faninsar_support.compute())
    assert calls


def test_dataset_preflight_reports_all_variables_without_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Dataset preflight aggregates failures before destination resolution."""
    dataset = xr.Dataset(
        {
            "unknown_a": (("y", "x"), np.ones((2, 2))),
            "unknown_b": (("y", "x"), np.ones((2, 2))),
        }
    )
    monkeypatch.setattr(views, "_build", lambda *_args: pytest.fail("work started"))
    with pytest.raises(InvalidProcessingStateError, match=r"unknown_a.*unknown_b"):
        views.geocode_dataset(dataset, grid=_grid())


def test_sample_plane_interpolates_current_values_and_masks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Continuous sampling uses fractional coordinates and the current mask."""
    from faninsar.processing import geocoding
    from faninsar.processing.geometry import managed_dem

    class Engine:
        def __init__(self, *_args: object, **kwargs: object) -> None:
            pass

        def coordinates(self) -> RadarCoordinates:
            return RadarCoordinates(
                np.array([[0.0, 0.5], [1.0, 1.0]]),
                np.array([[0.0, 0.5], [0.0, 1.0]]),
                np.ones((2, 2), dtype=bool),
            )

    monkeypatch.setattr(geocoding, "Geocoder", Engine)
    monkeypatch.setattr(managed_dem, "wgs84_bounds", lambda _grid: None)
    stack = SimpleNamespace(
        _dem_request_bounds=lambda bounds: bounds,
        _ensure_dem_covers_request=lambda _bounds: None,
        _geocode_geometry=lambda _shape: object(),
        _geometry_dem=lambda: None,
        _call_with_dem_coverage=lambda _bounds, fn: fn(),
        reference="ref",
        config=SimpleNamespace(device="cpu", work_dir=Path()),
    )
    values = np.array([[0, 2], [4, 6]], dtype=np.float32)
    result, valid = views._sample_plane(
        values,
        np.ones((2, 2), dtype=bool),
        stack,
        _grid(),
        "continuous",
        (2, 2),
        (1, 1),
        (0, 0),
        False,
    )
    np.testing.assert_allclose(result, [[0, 3], [4, 6]])
    assert valid.all()
    support = np.ones((2, 2), dtype=bool)
    support[1, 1] = False
    result, valid = views._sample_plane(
        values, support, stack, _grid(), "continuous", (2, 2), (1, 1), (0, 0), False
    )
    assert not valid[1, 1]
    assert np.isnan(result[1, 1])
    destination = GridSpec(
        "EPSG:4326",
        Affine(0.1, 0, 10, 0, -0.1, 20),
        shape=(2, 2),
        validity=np.array([[True, False], [True, True]]),
    )
    result, valid = views._sample_plane(
        values,
        np.ones((2, 2), dtype=bool),
        stack,
        destination,
        "continuous",
        (2, 2),
        (1, 1),
        (0, 0),
        False,
    )
    assert not valid[0, 1]
    assert np.isnan(result[0, 1])
