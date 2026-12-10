"""Dataset role handling after numerical operations."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from faninsar import VariableRole
from faninsar.interferograms import InterferogramDataset, SceneDataset
from faninsar.timeseries.dataset import TimeSeriesDataset


@pytest.mark.parametrize(
    ("dataset_type", "dimension"),
    [
        (InterferogramDataset, "pairs"),
        (SceneDataset, "dates"),
        (TimeSeriesDataset, "dates"),
    ],
)
def test_mean_retains_lazy_spatial_valid_region(
    dataset_type: type, dimension: str
) -> None:
    """Observation and spatial means preserve the projected spatial region."""
    region = da.from_array(np.array([[True, False], [False, True]]), chunks=(1, 2))
    values = da.from_array(
        np.array([[[1.0, np.nan], [np.nan, 3.0]], [[3.0, np.nan], [np.nan, 5.0]]]),
        chunks=(1, 1, 2),
    )
    dataset = dataset_type(
        xr.Dataset(
            {
                "coherence": (
                    (dimension, "y", "x"),
                    values,
                    {"faninsar:role": "coherence"},
                )
            },
            coords={"valid_region": (("y", "x"), region)},
        )
    )
    result = dataset.mean(dimension)
    assert isinstance(result.coords["valid_region"].data, da.Array)
    assert result.coords["valid_region"].dtype.kind == "b"
    np.testing.assert_array_equal(
        result.coords["valid_region"].compute(), region.compute()
    )
    np.testing.assert_allclose(result.coherence.compute(), [[2, np.nan], [np.nan, 4]])
    assert result.coherence.role == VariableRole.COHERENCE
    native = dataset.to_xarray().mean(dimension)
    assert type(native) is xr.Dataset
    np.testing.assert_array_equal(native.valid_region.compute(), region.compute())
    np.testing.assert_allclose(native.coherence.compute(), [[2, np.nan], [np.nan, 4]])
    projected = result.mean("y")
    assert projected.coords["valid_region"].dims == ("x",)
    np.testing.assert_array_equal(
        projected.coords["valid_region"].compute(), [True, True]
    )
    assert "valid_region" not in projected.mean("x").coords


def test_dynamic_region_is_projected_lazily() -> None:
    """Observation-dependent validity becomes a spatial boolean union."""
    from faninsar.core.xarray_support import spatial_valid_region

    values = da.from_array(
        np.array([[[True, False]], [[False, True]]]), chunks=(1, 1, 2)
    )
    region = spatial_valid_region(xr.Variable(("pairs", "y", "x"), values))
    assert region is not None
    assert region.dims == ("y", "x")
    assert isinstance(region.data, da.Array)
    np.testing.assert_array_equal(region.data.compute(), [[True, True]])


@pytest.mark.parametrize(
    ("dataset_type", "dimension"),
    [
        (InterferogramDataset, "pairs"),
        (SceneDataset, "dates"),
        (TimeSeriesDataset, "dates"),
    ],
)
def test_dataset_reduction_drops_only_changed_roles(
    dataset_type: type, dimension: str
) -> None:
    """Explicit retention qualifies compatible roles without affecting arithmetic."""
    attrs = {"units": "rad", "faninsar:role": "circular_phase"}
    native = xr.Dataset(
        {
            "wrapped_phase": ((dimension, "y", "x"), np.ones((2, 2, 2)), attrs),
            "independent": (("y", "x"), np.ones((2, 2)), attrs),
        }
    )
    dataset = dataset_type(native)
    reduced = dataset.mean(dimension, keep_attrs=True)
    assert reduced.wrapped_phase.role == VariableRole.CIRCULAR_PHASE
    assert reduced.independent.role == VariableRole.CIRCULAR_PHASE
    assert dataset.wrapped_phase.role == VariableRole.CIRCULAR_PHASE
    assert dataset.independent.role == VariableRole.CIRCULAR_PHASE
    assert (
        dataset.wrapped_phase.mean(dimension, keep_attrs=True).role
        == VariableRole.CIRCULAR_PHASE
    )
    assert (-dataset).wrapped_phase.role is None
    assert (dataset + 1).wrapped_phase.role is None


def test_reductions_across_all_dimensions_discard_all_roles() -> None:
    """Explicit retention applies when all dimensions are reduced."""
    attrs = {"units": "rad", "faninsar:role": "circular_phase"}
    dataset = InterferogramDataset(
        {"wrapped_phase": (("pairs", "x"), [[1.0, 2.0]], attrs)}
    )
    assert (
        dataset.mean(keep_attrs=True).wrapped_phase.role == VariableRole.CIRCULAR_PHASE
    )


@pytest.mark.parametrize(
    ("dataset_type", "dimension"),
    [
        (InterferogramDataset, "pairs"),
        (SceneDataset, "dates"),
        (TimeSeriesDataset, "dates"),
    ],
)
def test_dataset_mean_role_policy(dataset_type: type, dimension: str) -> None:
    """Each variable is handled according to its own role and dimensions."""
    phase_attrs = {"units": "rad", "faninsar:role": "linear_phase"}
    circular_attrs = {"units": "rad", "faninsar:role": "circular_phase"}
    dataset = dataset_type(
        xr.Dataset(
            {
                "linear": ((dimension, "x"), [[1.0, 3.0], [3.0, 5.0]], phase_attrs),
                "coherence": (
                    (dimension, "x"),
                    [[0.2, 0.4], [0.6, 0.8]],
                    {"faninsar:role": "coherence"},
                ),
                "wrapped_phase": (
                    (dimension, "x"),
                    np.deg2rad([[179.0, 179.0], [-179.0, -179.0]]),
                    circular_attrs,
                ),
                "independent": ("x", [1.0, 2.0], circular_attrs),
                "mask": (
                    (dimension, "x"),
                    [[True, False], [False, True]],
                    {"faninsar:role": "mask"},
                ),
            }
        )
    )
    default = dataset.mean(dimension)
    assert default.linear.role == VariableRole.LINEAR_PHASE
    assert default.coherence.role == VariableRole.COHERENCE
    assert default.wrapped_phase.role is None
    np.testing.assert_allclose(default.wrapped_phase, 0.0, atol=1e-12)
    np.testing.assert_array_equal(default.independent, dataset.independent)
    retained = dataset.mean(dimension, keep_attrs=True)
    assert retained.linear.role == VariableRole.LINEAR_PHASE
    assert retained.coherence.role == VariableRole.COHERENCE
    assert retained.wrapped_phase.role == VariableRole.CIRCULAR_PHASE
    assert retained.independent.role == VariableRole.CIRCULAR_PHASE
    assert retained.mask.role is None
    np.testing.assert_allclose(retained.mask, 0.5)
    dropped = dataset.mean(dimension, keep_attrs=False)
    for name in ("linear", "coherence", "wrapped_phase", "mask"):
        assert dropped[name].role is None
    assert dataset.wrapped_phase.role == VariableRole.CIRCULAR_PHASE
    assert getattr(retained, "_faninsar_source", None) is None


def test_mean_of_valid_mask_data_variable_is_not_treated_as_support() -> None:
    """Fractional mask averages remain data and cannot mask the reduced view."""
    from faninsar.plotting.viewer.model import FrameModel

    dataset = InterferogramDataset(
        xr.Dataset(
            {
                "coherence": (
                    ("pairs", "y", "x"),
                    [[[0.2, 0.4]], [[0.6, 0.8]]],
                    {"faninsar:role": "coherence"},
                ),
                "valid_mask": (
                    ("pairs", "y", "x"),
                    [[[True, False]], [[False, True]]],
                    {"faninsar:role": "mask"},
                ),
            }
        )
    )
    result = dataset.mean("pairs", keep_attrs=True)
    np.testing.assert_allclose(result.to_xarray().valid_mask, [[0.5, 0.5]])
    assert result.coherence.role == VariableRole.COHERENCE
    assert "valid_region" not in result.coherence.coords
    assert result.valid_mask.role is None
    model = FrameModel(result, variable="coherence", ref_points=None)
    assert model.current is not None
    np.testing.assert_allclose(model.current.values, [[0.4, 0.6]])
    assert result.transpose().coherence.role == VariableRole.COHERENCE
    selected = result[["coherence", "valid_mask"]].copy().isel(x=slice(0, 1)).compute()
    assert selected.coherence.role == VariableRole.COHERENCE
    assert "valid_region" not in selected.coherence.coords
    view = selected.coherence.plot(interactive=False)
    try:
        assert view.model.current is not None
    finally:
        view.close()
