"""Native conversion preserves variable-specific pixel support."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
import xarray as xr

import faninsar as fi
from faninsar.interferograms import SceneDataset
from faninsar.interferograms.readers._indexed import InSARDataArray
from faninsar.plotting.viewer.explorer import explore_dataset

if TYPE_CHECKING:
    from pathlib import Path


def _assert_native_viewers(
    dataset: xr.Dataset, variable: str, values: np.ndarray, support: np.ndarray
) -> None:
    """Both public viewers display the same supported pixels."""
    expected = np.where(support, values, np.nan)
    plot = fi.DatasetPlot(
        dataset, variables=variable, interactive=False, ref_points=None
    )
    try:
        assert plot.model.current is not None
        np.testing.assert_allclose(plot.model.current.values, expected, equal_nan=True)
        np.testing.assert_allclose(
            np.ma.filled(plot.image.get_array(), np.nan), expected, equal_nan=True
        )
    finally:
        plot.close()
    explorer = explore_dataset(dataset, variable=variable, ref_points=None)
    try:
        assert explorer.model.current is not None
        np.testing.assert_allclose(
            explorer.model.current.values, expected, equal_nan=True
        )
        np.testing.assert_allclose(
            explorer._views[0].source.data["image"][0], expected, equal_nan=True
        )
    finally:
        explorer.close()


def test_native_array_explicit_support_overrides_conflicting_coordinate() -> None:
    """Explicit support wins without modifying the source or materializing it."""
    values = da.from_array(np.arange(4.0).reshape(2, 2), chunks=(1, 2))
    old = np.array([[False, True], [True, True]])
    chosen = np.array([[True, False], [True, True]])
    raw = xr.DataArray(
        values,
        dims=("y", "x"),
        name="phase",
        coords={"valid_mask": (("y", "x"), old)},
        attrs={"units": "rad"},
    )
    support = xr.DataArray(da.from_array(chosen, chunks=(1, 2)), dims=("y", "x"))
    managed = InSARDataArray.from_array(raw, role="circular_phase", support=support)
    native = managed.to_xarray()
    assert type(native) is xr.DataArray
    assert native.name == raw.name
    np.testing.assert_array_equal(native.coords["valid_mask"], chosen)
    assert native.data is values
    assert isinstance(native.data, da.Array)
    assert any(isinstance(coord.data, da.Array) for coord in native.coords.values())
    np.testing.assert_array_equal(raw.coords["valid_mask"], old)
    assert raw.attrs == {"units": "rad"}
    _assert_native_viewers(
        native.to_dataset(), "phase", np.arange(4.0).reshape(2, 2), chosen
    )


def test_native_dataset_preserves_distinct_and_absent_support(tmp_path: Path) -> None:
    """Distinct masks and an unmasked variable remain isolated through NetCDF."""
    values = np.arange(4.0).reshape(2, 2)
    lazy = da.from_array(values, chunks=(1, 2))
    first = np.array([[True, False], [True, True]])
    second = np.array([[False, True], [True, True]])
    raw = xr.Dataset(dict.fromkeys(("a", "b", "c"), (("y", "x"), lazy)))
    supports = {
        "a": xr.DataArray(da.from_array(first, chunks=(1, 2)), dims=("y", "x")),
        "b": xr.DataArray(da.from_array(second, chunks=(1, 2)), dims=("y", "x")),
    }
    managed = SceneDataset.from_dataset(raw, supports=supports)
    before = {name: dict(managed[name].attrs) for name in managed.data_vars}
    native = managed.to_xarray()
    assert {name: dict(managed[name].attrs) for name in managed.data_vars} == before
    assert type(native) is xr.Dataset
    assert set(native.data_vars) == {"a", "b", "c"}
    assert native.a.data is managed.a.data
    assert isinstance(native.a.data, da.Array)
    assert any(isinstance(coord.data, da.Array) for coord in native.coords.values())
    assert set(raw.variables) == {"a", "b", "c"}
    assert all(not raw[name].attrs for name in raw.data_vars)
    expected = {"a": first, "b": second, "c": np.ones((2, 2), dtype=bool)}
    for name, mask in expected.items():
        _assert_native_viewers(native, name, values, mask)
    path = tmp_path / "native.nc"
    native.to_netcdf(path)
    with xr.open_dataset(path) as reopened:
        assert set(reopened.data_vars) == {"a", "b", "c"}
        for name, mask in expected.items():
            _assert_native_viewers(reopened, name, values, mask)


def test_native_dataset_shared_support_and_variable_override() -> None:
    """A variable-specific override does not change shared support for peers."""
    values = np.arange(4.0).reshape(2, 2)
    shared = np.array([[True, False], [True, True]])
    override = np.array([[False, True], [True, True]])
    raw = xr.Dataset(
        {
            "a": (("y", "x"), values),
            "b": (("y", "x"), values),
            "valid_mask": (("y", "x"), shared),
        }
    )
    managed = SceneDataset.from_dataset(
        raw, supports={"a": xr.DataArray(override, dims=("y", "x"))}
    )
    native = managed.to_xarray()
    assert set(native.data_vars) == set(raw.data_vars)
    np.testing.assert_array_equal(raw.valid_mask, shared)
    _assert_native_viewers(native, "a", values, override)
    _assert_native_viewers(native, "b", values, shared)


def test_timeseries_native_support_keeps_residual_override() -> None:
    """Shared and residual supports remain distinct after native conversion."""
    from faninsar.timeseries.dataset import TimeSeriesDataset

    values = np.arange(4.0).reshape(2, 2)
    shared = np.array([[True, False], [True, True]])
    residual = np.array([[False, True], [True, True]])
    source = TimeSeriesDataset(
        {
            "cumulative_phase": (("y", "x"), values, {"units": "rad"}),
            "residual_phase": (("y", "x"), values, {"units": "rad"}),
            "valid_mask": (("y", "x"), shared),
            "residual_valid_mask": (("y", "x"), residual),
        }
    )
    before = {name: dict(source[name].attrs) for name in source.data_vars}
    native = source.to_xarray()
    assert set(native.data_vars) == set(source.data_vars)
    assert {name: dict(source[name].attrs) for name in source.data_vars} == before
    _assert_native_viewers(native, "cumulative_phase", values, shared)
    _assert_native_viewers(native, "residual_phase", values, residual)


def test_native_reduced_mask_is_fraction_not_support() -> None:
    """A mean of mask samples remains numeric data and is not reused as support."""
    source = SceneDataset(
        {
            "a": (("dates", "y", "x"), [[[1.0, 2.0]], [[3.0, 4.0]]]),
            "valid_mask": (("dates", "y", "x"), [[[True, False]], [[False, True]]]),
        }
    )
    native = source.mean("dates").to_xarray()
    np.testing.assert_allclose(native.valid_mask, [[0.5, 0.5]])
    _assert_native_viewers(
        native, "a", np.array([[2.0, 3.0]]), np.ones((1, 2), dtype=bool)
    )


def test_native_source_backed_support_is_lazy(tmp_path: Path) -> None:
    """Conversion carries physical source support without executing its graph."""
    from dask.callbacks import Callback

    from tests.interferograms.test_indexed_burst_regressions import _scene_stack

    source = _scene_stack(tmp_path).scenes.default.isel(dates=0)[["amplitude"]]
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        native = source.to_xarray()
    assert not tasks
    assert set(native.data_vars) == {"amplitude"}
    assert isinstance(native.amplitude.data, da.Array)
    assert any(isinstance(coord.data, da.Array) for coord in native.coords.values())
    selected = source.amplitude
    assert selected.valid_mask is not None
    # Observe both paths after leaving the no-computation assertion.
    actual = native.amplitude.to_dataset()
    np.testing.assert_array_equal(
        actual[
            next(name for name in actual.coords if name not in source.coords)
        ].compute(),
        selected.valid_mask.compute(),
    )
