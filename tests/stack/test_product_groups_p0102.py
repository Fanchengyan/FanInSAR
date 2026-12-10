"""Named product group and immutable snapshot integration tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from faninsar.processing.unwrapping import SpatialIRLS
from faninsar.stack.product_groups import ProductGroup, _store
from tests.stack.test_indexed_stack import _stack_with_ifg
from tests.stack.test_ion_api import FS, _fine_mode_config, _stack_with_scene_units


def test_scene_group_snapshots_reopen_and_reject_partial_writes(tmp_path):
    """Published versions are pinned and selected leaves cannot publish updates."""
    stack = _stack_with_ifg(tmp_path)
    group = stack._product_group("scenes")
    assert stack.scenes.default is not None
    assert list(group) == []
    source = group.default
    first = stack.add_scenes("corrected", source)
    assert group is stack.scenes
    assert group.corrected.identical(first)
    values = xr.zeros_like(first.slc)
    updated = first.add_variable("corrected_phase", values)
    assert "corrected_phase" not in first
    assert "corrected_phase" in updated
    assert "corrected_phase" in group["corrected"]
    with pytest.raises(ValueError, match="complete bound"):
        updated.isel(dates=[0]).add_variable("partial", values.isel(dates=[0]))
    with pytest.raises(RuntimeError, match="conflict"):
        first.add_variable("stale", values)
    fork = stack.add_scenes("fork", updated)
    assert list(group) == ["corrected", "fork"]
    fork_updated = fork.add_variable("fork_only", xr.zeros_like(fork.slc))
    assert "fork_only" in fork_updated
    assert "fork_only" not in group.corrected
    reopened = ProductGroup(group._root, "scenes", lambda: None)
    assert reopened["fork"].identical(fork_updated)
    assert group.sel(dates=source.dates.values[0]).identical(
        source.sel(dates=source.dates.values[0])
    )
    assert set(stack.children["scenes"].children) == {"default", "corrected", "fork"}
    with pytest.raises(KeyError, match="No scenes product"):
        _ = group["missing"]
    with pytest.raises(ValueError):
        stack.add_scenes("sel", source)


def test_manual_timeseries_and_units(tmp_path):
    """Manual publication covers all data and enforces displacement units."""
    stack = _stack_with_ifg(tmp_path)
    data = xr.Dataset(
        {"los_displacement": ("dates", np.array([1.0, 2.0]))}, coords={"dates": [1, 2]}
    )
    with pytest.raises(ValueError, match="mm"):
        stack.add_timeseries("trial", data)
    data.los_displacement.attrs["units"] = "mm"
    with stack.add_timeseries("trial", like=data) as writer:
        for region in writer["los_displacement"].regions():
            writer["los_displacement"][region] = data.los_displacement.data[region]
    leaf = stack.timeseries.trial
    np.testing.assert_array_equal(leaf.los_displacement.values, [1, 2])
    assert leaf.los_displacement.attrs["units"] == "mm"


def test_named_timeseries_preserves_dataset_metadata(tmp_path: Path) -> None:
    """Dataset metadata survives publication, reopening, and snapshot forks."""
    stack = _stack_with_ifg(tmp_path)
    attrs = {"source_versions": [{"pair": "a_b", "version": "123"}], "reference": None}
    data = xr.Dataset({"phase": ("dates", [1.0, 2.0])}, attrs=attrs)
    first = stack.add_timeseries("first", data)
    assert first.attrs == attrs
    fork = stack.add_timeseries("fork", first)
    reopened = ProductGroup(stack.timeseries._root, "timeseries", lambda: None)
    assert reopened["first"].attrs == attrs
    assert reopened["fork"].attrs == attrs
    assert fork.attrs == attrs


def test_corrected_product_normal_workflow(tmp_path):
    """A corrected named scene forms and publishes an analyzable IFG."""
    from faninsar import VariableRole

    stack = _stack_with_ifg(tmp_path)
    source = stack.scenes.default
    corrected = stack.add_scenes("corrected", source)
    corrected = corrected.add_variable(
        "phase_corrected", source.phase, role=VariableRole.PHASE
    )
    trial = corrected.form_interferograms(phase="phase_corrected", multilook=(1, 1))
    committed = stack.add_interferograms("corrected", trial)
    unwrapped = committed.unwrap(method="irls", irls_kwargs={"device": "cpu"})
    result = unwrapped.invert_timeseries()
    output = stack.add_timeseries("corrected", result.to_dataset())
    assert output.identical(stack.timeseries["corrected"])


def test_named_multigrid_snapshot_roundtrip(tmp_path):
    """Every grid of a named inventory survives publication and reopening."""
    stack = _stack_with_ifg(tmp_path)
    trial = stack.scenes.default.form_interferograms(multilook=[(1, 1), (2, 2)])
    saved = stack.add_interferograms("multi", trial)
    assert saved.sel(looks=(1, 1)).sizes["y"] == 12
    assert saved.sel(looks=(2, 2)).sizes["y"] == 6
    fresh = ProductGroup(stack.interferograms._root, "interferograms", lambda: None)[
        "multi"
    ]
    np.testing.assert_allclose(
        fresh.sel(looks=(2, 2)).complex.values,
        trial.sel(looks=(2, 2)).complex.values,
        equal_nan=True,
    )
    assert fresh.sel(looks=(1, 1)).valid_region.dtype == bool


def test_named_unwrap_shares_one_proven_support_asset(tmp_path: Path) -> None:
    """Canonical unwrap siblings retain one explicit, shared support asset."""
    stack = _stack_with_ifg(tmp_path)
    stack.unwrap(SpatialIRLS(max_iter=2, cg_max_iter=4))

    saved = stack.add_interferograms("mask_audit", stack.interferograms.default)
    snapshot = _store(stack.interferograms._root).open("mask_audit")
    aliases = snapshot.metadata["support_aliases"]
    assert aliases["unwrapped_phase"] == "__faninsar_support_connected_components"
    assert aliases["unwrapped_phase"] in snapshot.dataset
    assert "__faninsar_support_unwrapped_phase" not in snapshot.dataset
    assert "__faninsar_support_connected_components" in snapshot.dataset
    np.testing.assert_array_equal(
        saved.unwrapped_phase._faninsar_support.values,
        saved.connected_components._faninsar_support.values,
    )
    assert not saved.unwrapped_phase._faninsar_support.values[0, 0, 0]
    assert np.isnan(saved.unwrapped_phase.values[0, 0, 0])
    assert saved.connected_components.values[0, 0, 0] == 0


def test_named_unwrap_keeps_a_narrowed_support_independent(tmp_path: Path) -> None:
    """A canonical array narrowed with ``where`` cannot borrow its sibling mask."""
    stack = _stack_with_ifg(tmp_path)
    stack.unwrap(SpatialIRLS(max_iter=2, cg_max_iter=4))
    source = stack.interferograms.default
    narrowed = source.copy(deep=False)
    support = source.unwrapped_phase.where(
        ~(
            (source.unwrapped_phase.y == source.unwrapped_phase.y.values[1])
            & (source.unwrapped_phase.x == source.unwrapped_phase.x.values[1])
        ),
        other=0,
    )._faninsar_support
    narrowed._faninsar_supports = {
        **source._faninsar_supports,
        "unwrapped_phase": support,
    }

    stack.add_interferograms("narrowed", narrowed)
    snapshot = _store(stack.interferograms._root).open("narrowed")
    assert "unwrapped_phase" not in snapshot.metadata.get("support_aliases", {})
    assert "connected_components" not in snapshot.metadata.get("support_aliases", {})
    assert "__faninsar_support_unwrapped_phase" in snapshot.dataset
    assert "__faninsar_support_connected_components" in snapshot.dataset


def test_default_unwrap_bootstrap_retains_shared_support_binding(
    tmp_path: Path,
) -> None:
    """The first default-variable write persists existing shared bindings."""
    from faninsar import VariableRole

    stack = _stack_with_ifg(tmp_path)
    stack.unwrap(SpatialIRLS(max_iter=2, cg_max_iter=4))
    source = stack.interferograms.default
    source.add_variable("phase_audit", source.unwrapped_phase, role=VariableRole.PHASE)

    snapshot = _store(stack._product_group("interferograms")._root).open("default")
    aliases = snapshot.metadata["support_aliases"]
    assert aliases["unwrapped_phase"] == "__faninsar_support_connected_components"
    assert "__faninsar_support_unwrapped_phase" not in snapshot.dataset
    assert "__faninsar_support_connected_components" in snapshot.dataset


def test_named_ion_unwrap_shares_one_proven_support_asset(tmp_path: Path) -> None:
    """The ion unwrap branch retains one support asset for both outputs."""
    stack = _stack_with_scene_units(tmp_path)
    stack.estimate_ionosphere(
        config=_fine_mode_config(),
        range_sampling_rate_hz=FS,
        ion_multilook=(1, 1),
        filter_sigma=(0.0, 0.0),
        min_cluster_pixels=1,
        unwrap_method="irls",
        device="cpu",
    )
    stack.form_interferograms(multilook=(1, 1))
    stack.apply_ionosphere_correction(ion_multilook=(1, 1))
    stack.unwrap(SpatialIRLS(max_iter=2, cg_max_iter=4), source="complex_ion")

    saved = stack.add_interferograms("ion_mask_audit", stack.interferograms.default)
    snapshot = _store(stack.interferograms._root).open("ion_mask_audit")
    aliases = snapshot.metadata["support_aliases"]
    assert aliases["unwrapped_ion"] == "__faninsar_support_connected_components_ion"
    assert "__faninsar_support_unwrapped_ion" not in snapshot.dataset
    np.testing.assert_array_equal(
        saved.unwrapped_ion._faninsar_support.values,
        saved.connected_components_ion._faninsar_support.values,
    )


def test_default_variable_bootstraps_one_immutable_version(tmp_path):
    """Editing a full default leaves its original handle and source unchanged."""
    from faninsar import VariableRole

    stack = _stack_with_ifg(tmp_path)
    original = stack.scenes.default
    corrected = original.add_variable(
        "corrected", original.phase, role=VariableRole.PHASE
    )
    assert "corrected" not in original
    assert "corrected" in stack.scenes.default
    assert corrected.form_interferograms(phase="corrected").complex.size
    with pytest.raises(RuntimeError, match="conflict"):
        original.add_variable("stale", original.phase, role=VariableRole.PHASE)
    reopened = ProductGroup(
        stack._product_group("scenes")._root, "scenes", lambda: None
    )
    assert "corrected" in reopened.default
    assert reopened.default.form_interferograms(phase="corrected").complex.size


def test_default_manual_variable_commit_and_failure(tmp_path):
    """Default bootstrap only becomes visible after complete coverage."""
    from faninsar import VariableRole

    stack = _stack_with_ifg(tmp_path)
    source = stack.scenes.default
    with pytest.raises(ValueError, match="Incomplete coverage"):
        with source.add_variable(
            "phase_manual", like=source.phase, role=VariableRole.PHASE
        ):
            pass
    assert "phase_manual" not in stack.scenes.default
    with source.add_variable(
        "phase_manual", like=source.phase, role=VariableRole.PHASE
    ) as dst:
        for region in dst.regions():
            dst[region] = source.phase.data[region]
    assert stack.scenes.default.form_interferograms(phase="phase_manual").complex.size


def test_reopened_crop_uses_original_pixel_origin(tmp_path):
    """Cropping a saved physical grid retains its global multilook origin."""
    stack = _stack_with_ifg(tmp_path)
    stack.add_scenes("saved", stack.scenes.default)
    reopened = ProductGroup(stack.scenes._root, "scenes", lambda: None)["saved"]
    crop = reopened.isel(y=slice(1, 9))
    with pytest.raises(ValueError, match="aligned"):
        crop.form_interferograms(multilook=(1, 2))
    aligned = reopened.isel(y=slice(2, 10)).form_interferograms(multilook=(1, 2))
    full = reopened.form_interferograms(multilook=(1, 2))
    np.testing.assert_allclose(
        aligned.complex.values, full.complex.isel(y=slice(1, 5)).values, equal_nan=True
    )
    assert aligned.complex.attrs["grid_identity"] != full.complex.attrs["grid_identity"]


def test_scoped_multigrid_roundtrip_keeps_selection(tmp_path):
    """Selected look order and scalar pair shape survive a named version."""
    stack = _stack_with_ifg(tmp_path)
    trial = stack.scenes.default.form_interferograms(multilook=[(1, 1), (2, 2)])
    scoped = trial.sel(looks=[(2, 2), (1, 1)], pairs="20240101_20240113")
    saved = stack.add_interferograms("scoped", scoped)
    assert "pairs" not in saved.dims
    assert saved.pairs.names.tolist() == ["20240101_20240113"]
    assert [tuple(look) for look in saved.xindexes["looks"].values] == [(2, 2), (1, 1)]
    assert "pairs" not in saved.sel(looks=(2, 2)).dims


def test_empty_named_inventory_reopens(tmp_path):
    """An explicit empty selection stays empty without inventing grids."""
    stack = _stack_with_ifg(tmp_path)
    trial = stack.scenes.default.form_interferograms(multilook=[(1, 1), (2, 2)])
    empty = trial.sel(looks=[])
    saved = stack.add_interferograms("empty", empty)
    assert saved.sizes["looks"] == 0
    assert (
        ProductGroup(stack.interferograms._root, "interferograms", lambda: None)[
            "empty"
        ].sizes["looks"]
        == 0
    )
