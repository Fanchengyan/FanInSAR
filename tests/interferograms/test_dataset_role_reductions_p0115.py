"""Dataset role handling after numerical operations."""

from __future__ import annotations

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
    assert result.coherence.valid_mask is None
    assert result.valid_mask.role is None
    model = FrameModel(result, variable="coherence", ref_points=None)
    assert model.current is not None
    np.testing.assert_allclose(model.current.values, [[0.4, 0.6]])
    assert result.transpose().coherence.role == VariableRole.COHERENCE
    selected = result[["coherence", "valid_mask"]].copy().isel(x=slice(0, 1)).compute()
    assert selected.coherence.role == VariableRole.COHERENCE
    assert selected.coherence.valid_mask is None
    view = selected.coherence.plot(interactive=False)
    try:
        assert view.model.current is not None
    finally:
        view.close()
