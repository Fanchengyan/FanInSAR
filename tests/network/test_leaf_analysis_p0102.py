"""Standalone labeled interferogram analysis."""

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from faninsar import InterferogramDataset


def make_leaf() -> InterferogramDataset:
    """Create a lazy supported redundant graph."""
    labels = ["20200101_20200102", "20200102_20200103", "20200101_20200103"]
    phase = xr.DataArray(
        da.from_array(
            np.array([[[1.0, 1.0]], [[2.0, 2.0]], [[3.0, 3.0]]]), chunks=(1, 1, 1)
        ),
        dims=("pairs", "y", "x"),
        coords={"pairs": labels},
        attrs={"units": "rad", "faninsar:role": "unwrapped_phase"},
    )
    support = xr.ones_like(phase, dtype=bool)
    support = support.where(~((support.pairs == labels[1]) & (support.x == 1)), False)
    support = support.where(~((support.pairs == labels[2]) & (support.x == 1)), False)
    return InterferogramDataset.from_dataset(
        xr.Dataset({"unwrapped_phase": phase, "unwrapped_corrected": phase * 2}),
        supports={"unwrapped_phase": support, "unwrapped_corrected": support},
    )


def test_open_and_invert_standalone_without_stack() -> None:
    """Selected data and support are used lazily, including invalid pixels."""
    leaf = make_leaf()
    leaf["unwrapped_corrected"].attrs.update(
        units="rad", **{"faninsar:role": "unwrapped_phase"}
    )

    class Reader:
        def read(self, path: str) -> InterferogramDataset:
            return leaf

    opened = InterferogramDataset.open("ignored", reader=Reader)
    result = opened.invert_timeseries(wavelength_m=0.056)
    assert isinstance(result.phase_cumulative_rad, da.Array)
    values = result.phase_cumulative_rad.compute()
    np.testing.assert_allclose(values[:, 0, 0], [0, 1, 3], atol=1e-5)
    assert np.isnan(values[:, 0, 1]).all()
    np.testing.assert_allclose(
        result.displacement_cumulative_m.compute()[:, 0, 0],
        -0.056 / (4 * np.pi) * np.array([0, 1, 3]),
        atol=1e-6,
    )
    corrected = (
        opened.unwrapped_corrected.invert_timeseries().phase_cumulative_rad.compute()
    )
    np.testing.assert_allclose(corrected[:, 0, 0], [0, 2, 6], atol=1e-5)


def test_inversion_rejects_unqualified_phase() -> None:
    """Missing physical role cannot be inferred from a variable name."""
    leaf = make_leaf()
    leaf["unwrapped_phase"].attrs.pop("faninsar:role")
    with pytest.raises(ValueError, match="unwrapped_phase role"):
        leaf.invert_timeseries()


def test_nsbas_model_runs_per_block() -> None:
    """The existing model solver runs against the selected pair graph."""
    from faninsar.timeseries import LinearModel

    result = make_leaf().invert_timeseries(model=LinearModel)
    assert result.metadata["method"] == "nsbas"
    assert isinstance(result.phase_cumulative_rad, da.Array)
    values = result.phase_cumulative_rad.compute()
    assert np.isfinite(values[:, 0, 0]).all()
    assert np.isnan(values[:, 0, 1]).all()
