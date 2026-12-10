"""Phase orientation and consumed input provenance for leaf analysis."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from faninsar import InterferogramDataset
from faninsar.io.storage.ifg_store import (
    InterferogramArtifactStore,
    write_unwrapped_artifact,
)
from tests.stack.test_indexed_stack import SHAPE, _stack_with_ifg

if TYPE_CHECKING:
    from pathlib import Path


def test_bound_orientation_and_actual_version_chain(tmp_path: Path) -> None:
    """A contradictory signed convention fails; real committed IDs survive."""
    stack = _stack_with_ifg(tmp_path)
    store = InterferogramArtifactStore.open(
        stack.config.work_dir / "ifg" / "ml_1x1" / "20240101_20240113"
    )
    unwrap = write_unwrapped_artifact(
        store.root,
        unwrapped_phase=np.full(SHAPE, 0.7, dtype=np.float32),
        connected_components=np.ones(SHAPE, dtype=np.int32),
        method="test",
        method_parameters={},
        ifg_manifest_digest=store.write_id,
    )
    array = stack.interferograms.default.unwrapped_phase
    result = array.invert_timeseries(wavelength_m=0.056)
    record = result.metadata["source_versions"][0]
    assert record["ifg_write_id"] == store.write_id
    assert record["unwrap_write_id"] == unwrap.write_id
    from faninsar.io.storage.product import open_product

    assert record["ifg_inputs"] == open_product(store.root).inputs
    assert record["unwrap_inputs"]["ifg"] == store.write_id
    assert result.metadata["source_reference_acquisition"] == "20240101"
    assert result.metadata["temporal_reference"] == "20240101"
    assert result.metadata["reference"] is None
    array.attrs["faninsar:phase_convention"] = "secondary_minus_primary"
    with pytest.raises(ValueError, match="contradicts"):
        array.invert_timeseries(wavelength_m=0.056)


def test_registered_netcdf_reader_opens_real_file(tmp_path: Path) -> None:
    """A named explicit file reader retains provenance and sign evidence."""
    phase = xr.DataArray(
        np.array([[[1.0, 2.0]]], dtype=np.float32),
        dims=("pairs", "y", "x"),
        coords={"pairs": ["20200101_20200102"], "y": [9], "x": [2, 3]},
        attrs={
            "units": "rad",
            "faninsar:role": "unwrapped_phase",
            "faninsar:phase_convention": "primary_minus_secondary",
            "faninsar:source_version": "external-v2",
            "faninsar:source_uri": "urn:example:ifg",
            "faninsar:spatial_reference": "station-1",
        },
    )
    mask = xr.ones_like(phase, dtype=bool)
    path = tmp_path / "ifg.nc"
    xr.Dataset({"unwrapped_phase": phase, "valid_mask": mask}).to_netcdf(
        path, engine="h5netcdf"
    )
    leaf = InterferogramDataset.open(path, reader="netcdf")
    result = leaf.invert_timeseries(wavelength_m=0.056)
    np.testing.assert_allclose(
        result.phase_cumulative_rad.compute()[:, 0, 0], [0, 1], atol=1e-6
    )
    assert result.metadata["source_version"] == "external-v2"
    assert result.metadata["source_uri"] == "urn:example:ifg"
    assert result.metadata["reference"] == "station-1"
    assert result.to_dataset().attrs["reference"] == "station-1"


def test_committed_ifg_unwrap_to_invert_keeps_lineage(tmp_path: Path) -> None:
    """An in-memory unwrap carries actual IFG and scene inputs to inversion."""
    stack = _stack_with_ifg(tmp_path)
    store = InterferogramArtifactStore.open(
        stack.config.work_dir / "ifg" / "ml_1x1" / "20240101_20240113"
    )
    result = stack.interferograms.default.unwrap(
        method="irls", irls_kwargs={"device": "cpu"}
    ).invert_timeseries(wavelength_m=0.056)
    assert result.metadata["source_versions"][0]["ifg_write_id"] == store.write_id
    assert result.metadata["source_versions"][0]["unwrap_write_id"] is None
    np.testing.assert_allclose(
        result.phase_cumulative_rad.compute()[:, 1, 1], [0, 0.7], atol=1e-4
    )


def test_named_ifg_selection_unwraps_with_captured_input_lineage(
    tmp_path: Path,
) -> None:
    """A named IFG copy keeps the selected committed input provenance."""
    from faninsar.io.storage.product import open_product
    from tests.stack.test_reopen import _stack

    pair_ids = ["20240101_20240113", "20240113_20240125"]
    stack = _stack(tmp_path, dates=("20240101", "20240113", "20240125"))
    stack.prepare_data()
    stack.form_interferograms(pairs=pair_ids, phase_filter=None)
    selected_pair = pair_ids[1]
    product = open_product(stack.config.work_dir / "ifg" / "ml_1x1" / selected_pair)
    stack.add_interferograms("wrapped", stack.interferograms.default)
    named = stack.interferograms["wrapped"]
    assert named.pairs.names.tolist() == pair_ids

    unwrapped = named.sel(pairs=[selected_pair]).unwrap(
        method="irls", irls_kwargs={"device": "cpu"}
    )
    assert unwrapped.pairs.names.tolist() == [selected_pair]
    record = {
        "pair": selected_pair,
        "ifg_write_id": product.write_id,
        "ifg_inputs": product.inputs,
        "unwrap_write_id": None,
    }
    assert unwrapped.unwrapped_phase.attrs["faninsar:source_versions"] == [record]

    result = unwrapped.invert_timeseries(wavelength_m=0.056)
    assert result.metadata["source_versions"] == [record]


def test_legacy_named_ifg_selection_unwraps_without_invented_version(
    tmp_path: Path,
) -> None:
    """Old pinned IFG products remain unwrap inputs without fake source IDs."""
    stack = _stack_with_ifg(tmp_path)
    named = stack.add_interferograms("wrapped", stack.interferograms.default)
    named._faninsar_source._pinned_ifg_versions = {}

    result = named.sel(pairs=["20240101_20240113"]).unwrap(
        method="irls", irls_kwargs={"device": "cpu"}
    )
    assert "faninsar:source_versions" not in result.unwrapped_phase.attrs


def test_named_ifg_unwrap_rejects_noncanonical_captured_convention(
    tmp_path: Path,
) -> None:
    """Pinned IFG evidence cannot silently reverse the pair phase convention."""
    stack = _stack_with_ifg(tmp_path)
    named = stack.add_interferograms("wrapped", stack.interferograms.default)
    named._faninsar_source._pinned_ifg_versions["20240101_20240113"][
        "phase_convention"
    ] = "secondary_minus_primary"

    with pytest.raises(ValueError, match="contradicts"):
        named.sel(pairs=["20240101_20240113"]).unwrap(
            method="irls", irls_kwargs={"device": "cpu"}
        )


def test_live_ifg_unwrap_still_requires_committed_input_version(tmp_path: Path) -> None:
    """Only legacy pinned copies may lack a resolvable committed IFG product."""
    stack = _stack_with_ifg(tmp_path)
    view = stack.interferograms.default
    view._faninsar_source._products = {}

    with pytest.raises(ValueError, match="version is unavailable"):
        view.sel(pairs=["20240101_20240113"]).unwrap(
            method="irls", irls_kwargs={"device": "cpu"}
        )


def test_ion_unwrap_branch_uses_corrected_version(tmp_path: Path) -> None:
    """The public corrected variable uses its own unwrap product lineage."""
    from faninsar.io.storage.ion_store import ion_dir, write_ionosphere_artifact
    from faninsar.io.storage.product import open_product
    from tests.stack.test_p0080_ion_correction import _IdentityUnwrapper

    stack = _stack_with_ifg(tmp_path)
    ifg = open_product(stack.config.work_dir / "ifg" / "ml_1x1" / "20240101_20240113")
    write_ionosphere_artifact(
        ion_dir(stack.config.work_dir, "20240101_20240113", (1, 1)),
        pair=("20240101", "20240113"),
        looks=(1, 1),
        domain="radar",
        wavelength_m=0.236,
        grid_identity=ifg.properties["faninsar:grid_identity"],
        method_name="ionosphere_split_spectrum",
        method_parameters={},
        degraded=False,
        degradation_reason=None,
        runtime_fingerprint="a" * 64,
        devices=("cpu",),
        source_manifest_digests=ifg.inputs,
        ionosphere_phase=np.full(SHAPE, 0.1, dtype=np.float32),
        nondispersive_phase=np.zeros(SHAPE, dtype=np.float32),
        weight=np.ones(SHAPE, dtype=np.float32),
    )
    stack.apply_ionosphere_correction(ion_multilook=(1, 1))
    stack.unwrap(_IdentityUnwrapper(), source="complex_ion")
    leaf = stack.interferograms.default.sel(pairs=["20240101_20240113"]).unwrapped_ion
    result = leaf.invert_timeseries()
    product = open_product(
        stack.config.work_dir / "ifg" / "ml_1x1" / "20240101_20240113" / "unwrap_ion"
    )
    assert result.metadata["source_versions"][0]["unwrap_write_id"] == product.write_id
    assert result.metadata["source_versions"][0]["unwrap_inputs"] == product.inputs
    np.testing.assert_allclose(
        result.phase_cumulative_rad.compute()[1, 1, 1], 0.6, atol=1e-5
    )


def test_selected_public_baselines_use_measured_values(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A selected pair graph plots only its real signed scene baselines."""
    from faninsar.io.storage.ifg_store import write_ifg_artifact
    from faninsar.io.storage.scene_store import CoregisteredSceneStore
    from tests.interferograms.test_stack_reader_baseline import (
        PLANNED,
        _stack_with_scene_baselines,
    )

    stack = _stack_with_scene_baselines(tmp_path)
    for label in PLANNED:
        first, second = label.split("_")
        primary = CoregisteredSceneStore.open(stack.config.work_dir / "coreg" / first)
        secondary = CoregisteredSceneStore.open(
            stack.config.work_dir / "coreg" / second
        )
        write_ifg_artifact(
            stack.config.work_dir / "ifg" / "ml_1x1" / label,
            pair=(first, second),
            looks=(1, 1),
            grid_identity=primary.grid_identity,
            filter_name="none",
            filter_parameters={},
            source_manifest_digests={
                "primary": primary.write_id,
                "secondary": secondary.write_id,
            },
            complex_ifg=np.ones((8, 8), np.complex64),
            valid_mask=np.ones((8, 8), dtype=bool),
        )
    selected = stack.interferograms.default.sel(pairs=[PLANNED[1], PLANNED[0]])
    from faninsar import Baselines, Pairs
    from faninsar.interferograms.readers.stack import StackInterferogramCollection

    original = StackInterferogramCollection._baseline_for_pairs
    requested = []

    def record_selected(
        provider: StackInterferogramCollection, pairs: Pairs
    ) -> Baselines:
        requested.append(pairs.names.tolist())
        return original(provider, pairs)

    def reject_full_read(_provider: StackInterferogramCollection) -> None:
        pytest.fail("The selected baseline must not read the full baseline")

    monkeypatch.setattr(
        StackInterferogramCollection, "_baseline_for_pairs", record_selected
    )
    monkeypatch.setattr(
        StackInterferogramCollection, "baseline", property(reject_full_read)
    )
    baseline = selected.baseline
    assert requested == [[PLANNED[1], PLANNED[0]]]
    narrowed = baseline.sel(pairs=[PLANNED[1]])
    np.testing.assert_allclose(narrowed.values, [87, -42.5])
    assert narrowed.reference_date == np.datetime64("2024-01-01")
    assert narrowed.pairs.names.tolist() == [PLANNED[1]]
    np.testing.assert_allclose(baseline.to_pair_wise(selected.pairs), [-129.5, 87])
    assert len(baseline.plot().pairs_collection.get_segments()) == 2


def test_selected_pair_lineage_follows_requested_rows(tmp_path: Path) -> None:
    """Selection retains exact physical products in request order, including repeats."""
    from faninsar.io.storage.ifg_store import write_ifg_artifact
    from faninsar.io.storage.product import open_product
    from faninsar.io.storage.scene_store import CoregisteredSceneStore
    from tests.interferograms.test_stack_reader_baseline import (
        PLANNED,
        _stack_with_scene_baselines,
    )

    stack = _stack_with_scene_baselines(tmp_path)
    records = {}
    for index, label in enumerate(PLANNED):
        first, second = label.split("_")
        primary = CoregisteredSceneStore.open(stack.config.work_dir / "coreg" / first)
        secondary = CoregisteredSceneStore.open(
            stack.config.work_dir / "coreg" / second
        )
        root = stack.config.work_dir / "ifg" / "ml_1x1" / label
        ifg = write_ifg_artifact(
            root,
            pair=(first, second),
            looks=(1, 1),
            grid_identity=primary.grid_identity,
            filter_name="none",
            filter_parameters={},
            source_manifest_digests={
                "primary": primary.write_id,
                "secondary": secondary.write_id,
            },
            complex_ifg=np.ones((8, 8), np.complex64),
            valid_mask=np.ones((8, 8), dtype=bool),
        )
        unwrap = write_unwrapped_artifact(
            root,
            unwrapped_phase=np.full((8, 8), index + 1, np.float32),
            connected_components=np.ones((8, 8), np.int32),
            method="test",
            method_parameters={},
            ifg_manifest_digest=ifg.write_id,
        )
        records[label] = (ifg.write_id, unwrap.write_id, open_product(root).inputs)
    leaf = stack.interferograms.default
    first, _, third = PLANNED
    selected = leaf.sel(pairs=[third, first])
    assert selected.coords["pairs"].values.tolist() == [third, first]
    np.testing.assert_equal(selected.unwrapped_phase.values[:, 1, 1], [3, 1])
    result = selected.invert_timeseries()
    assert result.pair_ids == (third, first)
    assert [record["pair"] for record in result.metadata["source_versions"]] == [
        third,
        first,
    ]
    for record in result.metadata["source_versions"]:
        ifg_id, unwrap_id, ifg_inputs = records[record["pair"]]
        assert (
            record["ifg_write_id"],
            record["unwrap_write_id"],
            record["ifg_inputs"],
        ) == (ifg_id, unwrap_id, ifg_inputs)
        assert record["unwrap_inputs"]["ifg"] == ifg_id
    np.testing.assert_allclose(
        result.phase_cumulative_rad.compute()[:, 1, 1], [0, 1, 3], atol=1e-5
    )
    indexed = leaf.isel(pairs=[2, 0])
    assert indexed.coords["pairs"].values.tolist() == [third, first]
    assert indexed.invert_timeseries().pair_ids == (third, first)
    repeated = leaf.sel(pairs=[third, first, third])
    np.testing.assert_equal(repeated.unwrapped_phase.values[:, 1, 1], [3, 1, 3])
    assert set(repeated.unwrapped_phase._faninsar_source._products) == {first, third}
    with pytest.raises(ValueError, match="unique pairs"):
        repeated.invert_timeseries()
    scalar = leaf.sel(pairs=third)
    assert set(scalar.unwrapped_phase._faninsar_source._products) == {third}
