"""Dataset support and role propagation across xarray operations."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from faninsar.interferograms.readers._indexed import SceneDataset
from faninsar.timeseries.dataset import TimeSeriesDataset
from faninsar.timeseries.results import TimeSeries


def test_result_decodes_independent_support_lazily() -> None:
    """Solver support must not hide valid residuals outside the solution."""
    phase = da.from_array(np.array([[[0, 7]], [[2, 8]]], dtype=np.float32))
    residual = da.from_array(np.array([[[4, 0]], [[0, 3]]], dtype=np.float32))
    result = TimeSeries(
        pair_ids=("20200101_20200102", "20200102_20200103"),
        dates=("20200101", "20200102"),
        phase_increments_rad=phase,
        phase_cumulative_rad=phase,
        residual_phase_pairs_rad=residual,
        metadata={},
        valid_pixel_mask=da.from_array(np.array([[True, False]])),
        residual_valid_mask=da.from_array(np.array([[[False, True]], [[True, False]]])),
    )
    dataset = result.to_dataset()
    assert "valid_region" not in dataset.coords
    assert "residual_valid_mask" not in dataset.variables
    assert "valid_mask" not in dataset.variables
    assert isinstance(dataset.residual_phase.data, da.Array)
    assert dataset.residual_phase.dtype == np.float32
    np.testing.assert_allclose(
        dataset.residual_phase.compute(), [[[np.nan, 0]], [[0, np.nan]]]
    )
    np.testing.assert_allclose(
        dataset.cumulative_phase.compute(), [[[0, np.nan]], [[2, np.nan]]]
    )
    np.testing.assert_allclose(
        dataset.isel(pairs=0).residual_phase.compute(), [[np.nan, 0]]
    )
    native = dataset.to_xarray()
    assert isinstance(native.residual_phase.data, da.Array)
    np.testing.assert_allclose(
        native.residual_phase.compute(), [[[np.nan, 0]], [[0, np.nan]]]
    )


def test_timeseries_shared_mask_data_variable_and_selection() -> None:
    """A spatial data-variable mask is shared and follows selections."""
    dataset = TimeSeriesDataset(
        {
            "cumulative_phase": (("time", "y", "x"), np.ones((2, 2, 2))),
            "other": (("time", "y", "x"), np.ones((2, 2, 2))),
            "valid_mask": (("y", "x"), [[True, False], [True, True]]),
        }
    )
    assert np.shares_memory(
        dataset.cumulative_phase.valid_mask.data, dataset.valid_mask.data
    )
    assert np.shares_memory(dataset.other.valid_mask.data, dataset.valid_mask.data)
    assert dataset.valid_mask.valid_mask is None
    np.testing.assert_array_equal(dataset.isel(x=1).other.valid_mask, [False, True])
    np.testing.assert_array_equal(
        dataset[["other"]].other.valid_mask, dataset.valid_mask
    )
    plot = dataset.cumulative_phase.isel(time=0).plot(
        ref_points=None, interactive=False
    )
    try:
        np.testing.assert_array_equal(
            plot.model.current.valid_mask, [[True, False], [True, True]]
        )
    finally:
        plot.close()


def test_timeseries_subset_preserves_independent_residual_support() -> None:
    """Residual support remains distinct from the shared spatial mask."""
    dataset = TimeSeriesDataset(
        {
            "residual_phase": (("pair", "y", "x"), np.ones((1, 1, 2))),
            "residual_valid_mask": (("pair", "y", "x"), [[[False, True]]]),
            "valid_mask": (("y", "x"), [[True, False]]),
        }
    )
    selected = dataset[["residual_phase"]]
    np.testing.assert_array_equal(selected.residual_phase.valid_mask, [[[False, True]]])
    assert np.shares_memory(
        selected.residual_phase.valid_mask.data, dataset.residual_valid_mask.data
    )


@pytest.mark.parametrize("dataset_type", [TimeSeriesDataset, SceneDataset])
def test_dataset_ufunc_and_replacement_remove_roles(dataset_type: type) -> None:
    """Nonphysical Dataset transformations do not retain scientific roles."""
    raw = xr.Dataset(
        {
            "phase": (
                ("y", "x"),
                [[0.1, 0.2], [0.3, 0.4]],
                {"units": "rad", "faninsar:role": "circular_phase"},
            )
        }
    )
    dataset = (
        dataset_type(raw)
        if dataset_type is TimeSeriesDataset
        else dataset_type.from_dataset(raw)
    )
    assert dataset.phase.role is not None
    assert "faninsar:role" not in np.square(dataset).phase.attrs
    assert (
        "faninsar:role" not in dataset.where(dataset.phase > 0.2, other=9).phase.attrs
    )
    assert "faninsar:role" in dataset.where(dataset.phase > 0.2).phase.attrs
    assert dataset.phase.role is not None
