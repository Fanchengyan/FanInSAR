"""Selected scene formation and real spatial unwrapping."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from faninsar.network.readers._indexed import SceneDataset


def scenes() -> SceneDataset:
    """Construct a lazy scene with explicit roles and a missing pixel."""
    values = np.stack([np.full((8, 8), 2 + 0j), np.full((8, 8), 3 * np.exp(0.4j))])
    coords = {
        "dates": np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]"),
        "y": np.arange(8),
        "x": np.arange(8),
    }
    slc = xr.DataArray(
        da.from_array(values, chunks=(1, 4, 4)),
        dims=("dates", "y", "x"),
        coords=coords,
        attrs={"faninsar:role": "complex"},
    )
    phase = xr.DataArray(
        da.angle(slc.data),
        dims=slc.dims,
        coords=coords,
        attrs={"faninsar:role": "phase", "units": "rad"},
    )
    amp = xr.DataArray(
        da.absolute(slc.data),
        dims=slc.dims,
        coords=coords,
        attrs={"faninsar:role": "amplitude"},
    )
    mask = xr.ones_like(slc, dtype=bool).where(~((slc.y == 0) & (slc.x == 0)), False)
    return SceneDataset.from_dataset(
        xr.Dataset({"slc": slc, "phase_corrected": phase, "amplitude": amp}),
        supports=dict.fromkeys(("slc", "phase_corrected", "amplitude"), mask),
    )


def test_formation_current_values_and_real_unwrap() -> None:
    """Formation follows the primary-conjugate-secondary convention lazily."""
    scene = scenes()
    result = scene.form_interferograms(multilook=(1, 1))
    assert isinstance(result.complex.data, da.Array)
    values = result.complex.compute().values
    np.testing.assert_allclose(values[0, 1:, :], 6 * np.exp(-0.4j), atol=1e-6)
    assert np.isnan(values[0, 0, 0])
    corrected = scene.form_interferograms(phase="phase_corrected", multilook=(2, 2))
    np.testing.assert_allclose(
        corrected.complex.compute().values, 6 * np.exp(-0.4j), atol=1e-6
    )
    unwrapped = corrected.sel(pairs="20200101_20200102").unwrap(
        method="irls", irls_kwargs={"device": "cpu"}
    )
    phase = unwrapped.unwrapped_phase.compute().values
    np.testing.assert_allclose(phase, -0.4, atol=1e-5)
    np.testing.assert_allclose(
        unwrapped.invert_timeseries().phase_cumulative_rad.compute()[:, 1, 1],
        [0, -0.4],
        atol=1e-5,
    )


def test_detached_phase_needs_amplitude_and_matching_units() -> None:
    """Selected phase does not invent amplitude or silently accept degrees."""
    scene = scenes()
    with pytest.raises(ValueError, match="amplitude"):
        scene.phase_corrected.form_interferograms()
    selected = scene.phase_corrected.isel(y=slice(1, 5), x=slice(1, 5))
    amp = scene.amplitude.isel(y=slice(1, 5), x=slice(1, 5))
    result = selected.form_interferograms(amplitude=amp)
    np.testing.assert_allclose(result.complex.compute(), 6 * np.exp(-0.4j), atol=1e-6)
    selected.attrs["units"] = "degrees"
    with pytest.raises(ValueError, match="radians"):
        selected.form_interferograms(amplitude=amp)


def test_committed_selected_scene_uses_physical_samples(tmp_path: object) -> None:
    """The committed view forms from its current crop and per-date support."""
    from pathlib import Path

    from tests.stack.test_indexed_stack import _stack_with_ifg

    stack = _stack_with_ifg(Path(tmp_path))
    group = stack.scenes
    scene = getattr(group, "default", group)
    selected = scene.slc.isel(y=slice(1, 5), x=slice(1, 5))
    result = selected.form_interferograms()
    np.testing.assert_allclose(result.complex.compute(), 2 - 1j)
    phase = scene.phase.isel(y=slice(1, 5), x=slice(1, 5))
    np.testing.assert_allclose(
        phase.form_interferograms(pairs=["20240101_20240113"]).complex.compute(),
        2 - 1j,
        atol=1e-6,
    )


def test_selection_mask_and_invalid_inputs() -> None:
    """Selections preserve support and invalid physical contracts fail early."""
    scene = scenes()
    formed = scene.slc.form_interferograms()
    unwrapped = formed.sel(pairs="20200101_20200102").unwrap(
        method="irls", irls_kwargs={"device": "cpu"}
    )
    support = unwrapped.unwrapped_phase.valid_mask.compute().values
    assert not support[0, 0, 0]
    assert support[0, 1, 1]
    with pytest.raises(ValueError, match="unique"):
        scene.form_interferograms(pairs=["20200101_20200102"] * 2)
    with pytest.raises(ValueError, match="chronological"):
        scene.form_interferograms(pairs=["20200102_20200101"])
    with pytest.raises(ValueError, match="unique looks"):
        scene.form_interferograms(multilook=[])
    phase = scene.phase_corrected
    amp = scene.amplitude
    amp.attrs["channel"] = "other"
    with pytest.raises(ValueError, match="channel"):
        phase.form_interferograms(amplitude=amp)
