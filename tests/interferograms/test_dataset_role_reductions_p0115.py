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
    """Keep untouched variables qualified while downgrading reduced values."""
    attrs = {"units": "rad", "faninsar:role": "circular_phase"}
    native = xr.Dataset(
        {
            "wrapped_phase": ((dimension, "y", "x"), np.ones((2, 2, 2)), attrs),
            "independent": (("y", "x"), np.ones((2, 2)), attrs),
        }
    )
    dataset = dataset_type(native)
    reduced = dataset.mean(dimension, keep_attrs=True)
    assert reduced.wrapped_phase.role is None
    assert reduced.independent.role == VariableRole.CIRCULAR_PHASE
    assert dataset.wrapped_phase.role == VariableRole.CIRCULAR_PHASE
    assert dataset.independent.role == VariableRole.CIRCULAR_PHASE
    assert dataset.wrapped_phase.mean(dimension, keep_attrs=True).role is None
    assert (-dataset).wrapped_phase.role is None
    assert (dataset + 1).wrapped_phase.role is None


def test_reductions_across_all_dimensions_discard_all_roles() -> None:
    """An unspecified reduction dimension covers every variable."""
    attrs = {"units": "rad", "faninsar:role": "circular_phase"}
    dataset = InterferogramDataset(
        {"wrapped_phase": (("pairs", "x"), [[1.0, 2.0]], attrs)}
    )
    assert dataset.mean(keep_attrs=True).wrapped_phase.role is None
