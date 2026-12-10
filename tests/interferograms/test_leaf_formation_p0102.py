"""Selected scene formation and real spatial unwrapping."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from faninsar.interferograms.readers._indexed import InterferogramDataset, SceneDataset

if TYPE_CHECKING:
    from pathlib import Path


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


@pytest.mark.parametrize("method", ["snaphu", "irls"])
def test_selected_unwrap_preserves_zero_phase_and_component(
    method: Literal["snaphu", "irls"], tmp_path: Path
) -> None:
    """Both backends preserve zero phase and label zero on supported pixels."""
    shape = (2, 12, 16)
    coords = {
        "pairs": ["20200101_20200102", "20200102_20200103"],
        "y": np.arange(shape[1]),
        "x": np.arange(shape[2]),
    }
    dims = ("pairs", "y", "x")
    values = xr.Dataset(
        {
            "complex": (
                dims,
                da.ones(shape, chunks=(1, 6, 8), dtype=np.complex64),
                {"faninsar:role": "complex"},
            ),
            "coherence": (
                dims,
                da.ones(shape, chunks=(1, 6, 8), dtype=np.float32),
                {"faninsar:role": "coherence", "units": "1"},
            ),
            "wrapped_phase": (
                dims,
                da.zeros(shape, chunks=(1, 6, 8), dtype=np.float32),
                {"faninsar:role": "phase", "units": "rad"},
            ),
        },
        coords=coords,
    )
    support = xr.ones_like(values.complex, dtype=bool) & ~(
        (values.y == 0) & (values.x == 0)
    )
    dataset = InterferogramDataset.from_dataset(
        values, supports=dict.fromkeys(values.data_vars, support)
    )
    if method == "snaphu":
        pytest.importorskip("snaphu")
        options = {"work_dir": tmp_path}
    else:
        options = {"irls_kwargs": {"device": "cpu"}}

    pair = coords["pairs"][1]
    unwrapped = dataset.sel(pairs=pair).unwrap(method=method, **options).compute()
    expected = support.sel(pairs=[pair]).values
    np.testing.assert_array_equal(unwrapped.unwrapped_phase._faninsar_support, expected)
    np.testing.assert_allclose(unwrapped.unwrapped_phase.values[expected], 0, atol=1e-6)
    assert np.isnan(unwrapped.unwrapped_phase.values[~expected]).all()
    assert unwrapped.connected_components.dtype == np.dtype(np.uint32)
    np.testing.assert_array_equal(unwrapped.connected_components.values[expected], 0)
    np.testing.assert_array_equal(unwrapped.connected_components.values[~expected], 0)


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
    support = unwrapped.unwrapped_phase._faninsar_support.compute().values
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


def test_detached_pair_metadata_is_not_a_plan() -> None:
    """An unbound attribute cannot authorize an implicit scientific graph."""
    dates = np.array(["2020-01-01", "2020-01-02", "2020-01-03"], dtype="datetime64[ns]")
    raw = xr.DataArray(
        da.ones((3, 4, 4), chunks=(1, 4, 4), dtype=np.complex64),
        dims=("dates", "y", "x"),
        coords={"dates": dates, "y": range(4), "x": range(4)},
        attrs={
            "faninsar:role": "complex",
            "faninsar:source_pairs": ["20200101_20200103"],
        },
    )
    leaf = SceneDataset.from_dataset(
        xr.Dataset({"slc": raw}), supports={"slc": xr.ones_like(raw, dtype=bool)}
    )
    with pytest.raises(ValueError, match="requires pairs"):
        leaf.form_interferograms()
    result = leaf.form_interferograms(pairs=["20200101_20200103"])
    assert result.pairs.names.tolist() == ["20200101_20200103"]


@pytest.mark.parametrize(
    "convention", ["secondary_minus_primary", "primary_minus_secondary"]
)
def test_pair_convention_is_not_a_scene_convention(convention: str) -> None:
    """Do not silently reinterpret an IFG sign as scene phase orientation."""
    scene = scenes()
    scene.phase_corrected.attrs["faninsar:phase_convention"] = convention
    with pytest.raises(ValueError, match=r"scene.*phase convention"):
        scene.phase_corrected.form_interferograms(amplitude=scene.amplitude)


def test_nonzero_corrected_screen_persists_and_reopens(tmp_path: object) -> None:
    """A qualified actual correction survives a named version and uses its plan."""
    from pathlib import Path

    from faninsar import VariableRole
    from faninsar.stack.product_groups import ProductGroup
    from tests.stack.test_indexed_stack import _stack_with_ifg

    stack = _stack_with_ifg(Path(tmp_path))
    original = stack.add_scenes("saved", stack.scenes.default)
    screen = xr.DataArray(
        [0.0, 0.25],
        dims="dates",
        coords={"dates": original.dates},
        attrs={"units": "rad"},
    )
    updated = original.add_variable(
        "corrected", original.phase - screen, role=VariableRole.PHASE
    )
    assert "corrected" not in original
    fresh = ProductGroup(stack.scenes._root, "scenes", lambda: None)["saved"]
    assert "corrected" in updated
    raw = fresh.slc.form_interferograms().complex.compute()
    corrected = fresh.form_interferograms(phase="corrected").complex.compute()
    np.testing.assert_allclose(raw, 2 - 1j, atol=1e-6, equal_nan=True)
    np.testing.assert_allclose(
        corrected, (2 - 1j) * np.exp(0.25j), atol=1e-6, equal_nan=True
    )
    assert np.isfinite(corrected).any()
    selected = fresh.corrected.isel(y=slice(2, 8), x=slice(2, 8))
    selected_result = selected.form_interferograms().complex.compute()
    np.testing.assert_allclose(selected_result, (2 - 1j) * np.exp(0.25j), atol=1e-6)
    looked = fresh.form_interferograms(phase="corrected", multilook=(2, 2))
    unw = looked.unwrap(method="irls", irls_kwargs={"device": "cpu"})
    phase = unw.unwrapped_phase.compute().values
    expected_phase = np.angle((2 - 1j) * np.exp(0.25j))
    np.testing.assert_allclose(phase, expected_phase, atol=1e-5)
    cumulative = unw.invert_timeseries().phase_cumulative_rad.compute()
    np.testing.assert_allclose(cumulative[1], expected_phase, atol=1e-5)


def test_formation_look_inventory_and_selected_support() -> None:
    """Scalar and vector look requests return independent grids and real masks."""
    from faninsar import Look, Looks

    scene = scenes()
    single = scene.form_interferograms(multilook=Look(1, 1))
    vector = scene.form_interferograms(multilook=Looks([(1, 1)]))
    multi = scene.form_interferograms(multilook=[(1, 1), (2, 2)])
    assert "looks" not in single.dims
    assert vector.sizes["looks"] == 1
    assert multi.sizes["looks"] == 2
    fine = multi.sel(looks=(1, 1))
    coarse = multi.sel(looks=(2, 2))
    assert fine.sizes["y"] == fine.sizes["x"] == 8
    assert coarse.sizes["y"] == coarse.sizes["x"] == 4
    assert np.isnan(fine.coherence.compute()).all()
    assert np.isfinite(coarse.coherence.compute()).all()
    assert not fine.complex._faninsar_support.compute().values[0, 0, 0]
    assert coarse.complex._faninsar_support.compute().values[0, 0, 0]
    assert fine.complex._faninsar_support.compute().values[0, 0, 1]
    assert not fine.coherence._faninsar_support.compute().values.any()
    assert coarse.coherence._faninsar_support.compute().values.all()
    cropped = fine.isel(y=slice(1, 4), x=slice(1, 4))
    np.testing.assert_allclose(cropped.complex.compute(), 6 * np.exp(-0.4j), atol=1e-6)
    assert cropped.complex._faninsar_support.compute().values.all()


def test_bound_and_pinned_plan_survive_selection_and_reopen(tmp_path: object) -> None:
    """Only qualified selected Stack and immutable named plans supply pairs."""
    from pathlib import Path

    from faninsar.stack.product_groups import ProductGroup
    from tests.interferograms.test_stack_reader_baseline import (
        _stack_with_scene_baselines,
    )

    stack = _stack_with_scene_baselines(Path(tmp_path))
    stack.set_plan(pairs=["20240101_20240125", "20240113_20240125"])
    scene = stack.scenes.default
    selected = scene.sel(dates=["2024-01-13", "2024-01-25"])
    assert selected.form_interferograms().pairs.names.tolist() == ["20240113_20240125"]
    named = stack.add_scenes("saved", scene)
    stack.set_plan(pairs=["20240101_20240113"])
    fresh = ProductGroup(stack.scenes._root, "scenes", lambda: None)["saved"]
    assert set(fresh.form_interferograms().pairs.names) == {
        "20240101_20240125",
        "20240113_20240125",
    }
    assert set(named.slc.form_interferograms().pairs.names) == {
        "20240101_20240125",
        "20240113_20240125",
    }
    assert fresh.sel(
        dates=["2024-01-13", "2024-01-25"]
    ).form_interferograms().pairs.names.tolist() == ["20240113_20240125"]
    assert fresh.form_interferograms(
        pairs=["20240101_20240113"]
    ).pairs.names.tolist() == ["20240101_20240113"]
    assert stack.pairs.names.tolist() == ["20240101_20240113"]
