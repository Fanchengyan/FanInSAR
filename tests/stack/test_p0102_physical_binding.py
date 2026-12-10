"""Immutable physical layout and baseline bindings for named products."""

from __future__ import annotations

import numpy as np
import pytest

from faninsar import VariableRole
from faninsar.io.storage.ifg_store import write_ifg_artifact
from faninsar.stack.product_groups import ProductGroup
from tests.interferograms.test_indexed_burst_regressions import FIRST_ID, _scene_stack
from tests.interferograms.test_stack_reader_baseline import _stack_with_scene_baselines


def test_burst_named_snapshot_merges_its_own_current_values(tmp_path):
    """Bound layout is immutable and merge reads the named assets, including changes."""
    stack = _scene_stack(tmp_path)
    source = stack.scenes.default
    expected = source.merge_bursts().slc.values
    saved = stack.add_scenes("named", source)
    assert hasattr(saved, "merge_bursts")
    np.testing.assert_array_equal(
        saved.available("slc").values, source.available("slc").values
    )
    np.testing.assert_allclose(
        saved.merge_bursts().slc.values, expected, equal_nan=True
    )
    np.testing.assert_allclose(
        saved.phase.merge_bursts().values,
        source.phase.merge_bursts().values,
        equal_nan=True,
    )
    selection = saved.sel(bursts=[FIRST_ID]).isel(x=slice(0, 10))
    np.testing.assert_allclose(
        selection.merge_bursts().slc.values,
        source.sel(bursts=[FIRST_ID]).isel(x=slice(0, 10)).merge_bursts().slc.values,
        equal_nan=True,
    )
    corrected = saved.add_variable("corrected", source.phase, role=VariableRole.PHASE)
    corrected = corrected.add_variable(
        "double", saved.slc * 2, role=VariableRole.COMPLEX
    )
    fork = stack.add_scenes("fork", corrected)
    np.testing.assert_allclose(
        fork.double.merge_bursts().values, expected * 2, equal_nan=True
    )
    assert hasattr(fork.corrected, "merge_bursts")
    reopened = ProductGroup(stack.scenes._root, "scenes", lambda: None)["fork"]
    np.testing.assert_allclose(
        reopened.corrected.merge_bursts().values,
        source.phase.merge_bursts().values,
        equal_nan=True,
    )
    # Original layout can disappear without changing a committed named version.
    import shutil

    shutil.rmtree(stack._layout_dir())
    np.testing.assert_allclose(
        reopened.slc.merge_bursts().values, expected, equal_nan=True
    )
    other_path = tmp_path / "other"
    other_path.mkdir()
    other = _scene_stack(other_path)
    cross_stack = other.add_scenes("imported", reopened)
    np.testing.assert_allclose(
        cross_stack.slc.merge_bursts().values, expected, equal_nan=True
    )


@pytest.fixture
def pinned_baseline_views(tmp_path):
    """Create and reopen a named product with a pinned measured baseline."""
    stack = _stack_with_scene_baselines(tmp_path)
    a = stack._scene_provider()["20240101"].store
    b = stack._scene_provider()["20240113"].store
    write_ifg_artifact(
        stack.config.work_dir / "ifg" / "ml_1x1" / "20240101_20240113",
        pair=("20240101", "20240113"),
        looks=(1, 1),
        grid_identity=a.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={"primary": a.write_id, "secondary": b.write_id},
        complex_ifg=np.ones((8, 8), np.complex64),
        valid_mask=np.ones((8, 8), bool),
    )
    leaf = stack.interferograms.default.sel(pairs=["20240101_20240113"])
    saved = stack.add_interferograms("named", leaf)
    np.testing.assert_equal(saved.baseline.values, [0, 87])
    import json

    item_path = b.root / "item.json"
    item = json.loads(item_path.read_text())
    item["properties"]["faninsar:baseline_perpendicular_m"] = 999.0
    item_path.write_text(json.dumps(item))
    fork = stack.add_interferograms("fork", saved)
    reopened = ProductGroup(stack.interferograms._root, "interferograms", lambda: None)[
        "fork"
    ]
    return fork, reopened


def test_named_selected_baselines_are_pinned(pinned_baseline_views):
    """Measured signed baseline values survive selection, forking and reopen."""
    fork, reopened = pinned_baseline_views
    np.testing.assert_equal(
        reopened.sel(pairs="20240101_20240113").baseline.values, [0, 87]
    )
    assert fork.baseline.to_pair_wise(fork.pairs).iloc[0] == pytest.approx(87)


def test_named_pinned_baseline_provenance_reopens(pinned_baseline_views):
    """Provenance survives named-product capture, reopen and pair selection."""
    _, reopened = pinned_baseline_views
    baseline = reopened.sel(pairs="20240101_20240113").baseline
    np.testing.assert_equal(baseline.values, [0, 87])
    assert (baseline.kind, baseline.units) == ("perpendicular", "m")
    assert baseline.reference_date == np.datetime64("2024-01-01")


def test_complete_stack_reopen_keeps_burst_and_baselines(tmp_path):
    """Real Stack.open restores named physical assets and measured baseline."""
    from faninsar.io.storage.scene_store import write_scene
    from faninsar.stack.session import Stack
    from tests.interferograms.test_merge_views_p0074 import (
        _PHYSICAL_IDS,
        _physical_units,
        _publish_stack_layout,
    )
    from tests.stack.test_reopen import _stack
    from tests.support.scene_stores import coreg_dir

    stack = _stack(tmp_path)
    stack.prepare_data()
    ref = write_scene(
        coreg_dir(stack.config.work_dir, "20240101"),
        date_id="20240101",
        reference_id="20240101",
        domain="radar",
        mission="sentinel1",
        units=_physical_units(1, 2),
        grid_shape=(8, 16),
        overwrite=True,
    )
    sec = write_scene(
        coreg_dir(stack.config.work_dir, "20240113"),
        date_id="20240113",
        reference_id="20240101",
        domain="radar",
        mission="sentinel1",
        units=_physical_units(1, 2),
        grid_shape=(8, 16),
        inputs={"reference": ref.write_id},
        properties={
            "faninsar:baseline_parallel_m": 0.0,
            "faninsar:baseline_perpendicular_m": -31.0,
        },
        overwrite=True,
    )
    _publish_stack_layout(stack, source_ids=_PHYSICAL_IDS)
    named = stack.add_scenes("burst", stack.scenes.default)
    expected = named.slc.merge_bursts().values
    write_ifg_artifact(
        stack.config.work_dir / "ifg/ml_1x1/20240101_20240113",
        pair=("20240101", "20240113"),
        looks=(1, 1),
        grid_identity=ref.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={"primary": ref.write_id, "secondary": sec.write_id},
        complex_ifg=np.ones((8, 16), np.complex64),
        valid_mask=np.ones((8, 16), bool),
    )
    stack.add_interferograms("measured", stack.interferograms.default)
    reopened = Stack.open(stack.config.work_dir, device="cpu")
    np.testing.assert_allclose(
        reopened.scenes.burst.slc.merge_bursts().values, expected, equal_nan=True
    )
    np.testing.assert_equal(reopened.interferograms.measured.baseline.values, [0, -31])


def test_reserved_support_cannot_be_supplied_in_manual_schema(tmp_path):
    """Untrusted schemas cannot manufacture internal support evidence."""
    import xarray as xr

    stack = _scene_stack(tmp_path)
    template = xr.Dataset(
        {"phase": ("x", np.array([0.0])), "__faninsar_support_phase": ("x", [True])}
    )
    with pytest.raises(ValueError, match="Reserved"):
        stack.add_scenes("bad", like=template)


def test_date_phase_screen_preserves_validity_and_forms_after_reopen(tmp_path):
    """Real temporal screen subtraction retains only finite physical support."""
    import xarray as xr

    from tests.stack.test_indexed_stack import _stack_with_ifg

    stack = _stack_with_ifg(tmp_path)
    original = stack.add_scenes("saved", stack.scenes.default)
    screen = xr.DataArray(
        [0.0, 0.25],
        dims="dates",
        coords={"dates": original.dates},
        attrs={"units": "rad"},
    )
    corrected = original.add_variable(
        "corrected", original.phase - screen, role=VariableRole.PHASE
    )
    assert "corrected" not in original
    fresh = ProductGroup(stack.scenes._root, "scenes", lambda: None)["saved"]
    trial = fresh.form_interferograms(phase="corrected")
    plain = fresh.form_interferograms(phase="slc")
    np.testing.assert_allclose(
        trial.complex.values,
        plain.complex.values * np.exp(0.25j),
        equal_nan=True,
        rtol=1e-6,
    )
    result = trial.unwrap(
        method="irls", irls_kwargs={"device": "cpu"}
    ).invert_timeseries(wavelength_m=0.056)
    assert result.los_displacement is not None
    nan_screen = xr.DataArray(
        [0.0, np.nan],
        dims="dates",
        coords={"dates": fresh.dates},
        attrs={"units": "rad"},
    )
    reduced = fresh.phase - nan_screen
    assert not reduced._faninsar_support.isel(dates=1).values.any()
    unitless = screen.copy()
    unitless.attrs = {}
    for wrong in (screen.assign_attrs(units="m"), unitless):
        with pytest.raises(ValueError, match="radian units"):
            _ = fresh.phase - wrong
    shifted = screen.assign_coords(dates=screen.dates.values[::-1])
    with pytest.raises(ValueError, match="dates must match"):
        _ = fresh.phase - shifted
