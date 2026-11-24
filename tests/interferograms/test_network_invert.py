"""Public selected interferogram inversion and model migration tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from faninsar import InterferogramDataset
from faninsar.timeseries import LinearModel, TimeSeriesModels


def _leaf() -> InterferogramDataset:
    """Build a qualified three-pair dataset with one physical pixel."""
    labels = ["20240101_20240113", "20240113_20240125", "20240101_20240125"]
    phase = xr.DataArray(
        np.array([[[1.0]], [[2.0]], [[3.0]]]),
        dims=("pairs", "y", "x"),
        coords={"pairs": labels, "y": [4], "x": [8]},
        attrs={
            "units": "rad",
            "faninsar:role": "unwrapped_phase",
            "domain": "radar",
            "grid_identity": "test-grid",
        },
    )
    return InterferogramDataset.from_dataset(
        xr.Dataset({"unwrapped_phase": phase}),
        supports={"unwrapped_phase": xr.ones_like(phase, dtype=bool)},
    )


def test_default_sbas_and_selected_pairs() -> None:
    """Selected pair rows produce the expected cumulative reference solution."""
    selected = _leaf().sel(pairs=["20240101_20240125", "20240101_20240113"])
    result = selected.invert_timeseries()
    assert result.metadata["method"] == "sbas"
    assert result.pair_ids == ("20240101_20240125", "20240101_20240113")
    np.testing.assert_allclose(
        result.phase_cumulative_rad.compute()[:, 0, 0], [0, 1, 3], atol=1e-5
    )
    assert result.spatial.grid_identity == "test-grid"
    assert result.canonical_path is None


class _KeywordDatesModel(TimeSeriesModels):
    """Temporal model requiring dates passed by keyword."""

    def __init__(self, *, dates: object) -> None:
        super().__init__(dates)
        self._G_br = np.ones((len(self.dates), 1), dtype=np.float32)
        self._param_names = ["constant"]


def test_model_class_uses_selected_dates() -> None:
    """A model class runs with selected acquisition dates."""
    result = (
        _leaf()
        .sel(pairs=["20240101_20240113"])
        .invert_timeseries(model=_KeywordDatesModel)
    )
    assert result.metadata["method"] == "nsbas"
    assert result.dates == ("20240101", "20240113")
    np.testing.assert_allclose(
        result.phase_cumulative_rad.compute()[:, 0, 0], [0, 1], atol=1e-5
    )


def test_configured_model_must_match_selected_dates() -> None:
    """A configured model cannot describe a different temporal grid."""
    model = LinearModel(pd.DatetimeIndex(["2024-01-01", "2024-01-13"]))
    with pytest.raises(ValueError, match="dates"):
        _leaf().invert_timeseries(model=model)


def test_invalid_model_has_configured_instance_hint() -> None:
    """Non-model classes fail at the public inversion boundary."""
    with pytest.raises(TypeError, match="configured instance"):
        _leaf().invert_timeseries(model=object)


class _NeedsConfiguration(TimeSeriesModels):
    """Model whose constructor needs a separate domain input."""

    def __init__(self, dates: object, required: object) -> None:
        super().__init__(dates)
        self._G_br = np.empty((0, 0))
        self._param_names = []


def test_unconstructible_model_has_instance_hint() -> None:
    """Extra model inputs must be configured by the caller."""
    with pytest.raises(TypeError, match="configured instance"):
        _leaf().invert_timeseries(model=_NeedsConfiguration)
