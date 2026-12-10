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
    assert "valid_mask" not in dataset.variables
    np.testing.assert_array_equal(dataset.valid_region, [[True, False], [True, True]])
    np.testing.assert_array_equal(dataset.isel(x=1).other.valid_region, [False, True])
    np.testing.assert_array_equal(
        dataset[["other"]].other.valid_region, dataset.valid_region
    )
    np.testing.assert_allclose(dataset.other, [[[1, np.nan], [1, 1]]] * 2)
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
    assert "valid_region" not in dataset.coords
    assert "valid_mask" not in dataset.variables
    assert "residual_valid_mask" not in dataset.variables
    np.testing.assert_allclose(selected.residual_phase, [[[np.nan, 1]]])
    np.testing.assert_allclose(selected.to_xarray().residual_phase, [[[np.nan, 1]]])


def test_timeseries_legacy_integer_support_survives_native_conversion() -> None:
    """Integer values retain exact support through a private native reference."""
    dataset = TimeSeriesDataset(
        {
            "counts": (("y", "x"), [[1, 2]]),
            "valid_mask": (("y", "x"), [[True, False]]),
        }
    )
    assert "valid_mask" not in dataset.variables
    native = dataset.to_xarray()
    reference = native.counts.attrs["faninsar:valid_mask"]
    np.testing.assert_array_equal(native.coords[reference], [[True, False]])
    np.testing.assert_array_equal(native.counts, [[1, 2]])


def test_timeseries_dynamic_region_retains_exact_support() -> None:
    """Dynamic support becomes a lazy spatial union without losing validity."""
    support = da.from_array(np.array([[[True, False]], [[False, True]]]), chunks=1)
    dataset = TimeSeriesDataset(
        {
            "phase": (("dates", "y", "x"), np.ones((2, 1, 2))),
            "labels": (("dates", "y", "x"), np.array([[[1, 2]], [[3, 4]]])),
        },
        coords={"valid_region": (("dates", "y", "x"), support)},
        attrs={"example": "preserved"},
    )
    assert dataset.attrs["example"] == "preserved"
    assert dataset.valid_region.dims == ("y", "x")
    assert isinstance(dataset.valid_region.data, da.Array)
    np.testing.assert_array_equal(dataset.valid_region.compute(), [[True, True]])
    np.testing.assert_allclose(dataset.phase.compute(), [[[1, np.nan]], [[np.nan, 1]]])
    native = dataset.to_xarray()
    reference = native.labels.attrs["faninsar:valid_mask"]
    np.testing.assert_array_equal(native.coords[reference].compute(), support.compute())


def test_timeseries_dynamic_region_respects_no_support_reference() -> None:
    """An explicitly unsupported variable is not masked by a shared region."""
    dataset = TimeSeriesDataset(
        {
            "phase": (("dates", "y", "x"), [[[1.0, 2.0]], [[3.0, 4.0]]]),
            "independent": (
                ("dates", "y", "x"),
                [[[5.0, 6.0]], [[7.0, 8.0]]],
                {"faninsar:valid_mask": ""},
            ),
        },
        coords={
            "valid_region": (("dates", "y", "x"), [[[True, False]], [[False, False]]])
        },
    )
    np.testing.assert_allclose(dataset.independent, [[[5, 6]], [[7, 8]]])
    np.testing.assert_allclose(dataset.to_xarray().independent, [[[5, 6]], [[7, 8]]])


def test_timeseries_region_data_variable_precedes_legacy_fallback() -> None:
    """Boolean region data is canonical even when a legacy mask is present."""
    dataset = TimeSeriesDataset(
        {
            "phase": (("dates", "y", "x"), [[[1.0, 2.0]]]),
            "valid_region": (("y", "x"), [[True, False]]),
            "valid_mask": (("dates", "y", "x"), [[[False, True]]]),
        }
    )
    assert "valid_region" in dataset.coords
    assert "valid_mask" not in dataset.variables
    np.testing.assert_array_equal(dataset.valid_region, [[True, False]])
    np.testing.assert_allclose(dataset.phase, [[[1, np.nan]]])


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
