"""Scientific source and transformed-value contracts for native xarray."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import rasterio
import xarray as xr

from faninsar.interferograms.layers import ProductLayer
from faninsar.io.storage.ifg_store import ifg_artifact_dir, write_ifg_artifact
from faninsar.processing.errors import InvalidProcessingStateError
from tests.interferograms.test_indexed_burst_regressions import (
    FIRST_ID,
    FRAME,
    PAIR,
    SECOND_ID,
    _scene_stack,
    _write_burst_ifgs,
)
from tests.interferograms.test_indexed_collections import _stack_with_bursts
from tests.interferograms.test_merge_views_p0074 import _publish_stack_layout
from tests.stack.test_indexed_stack import _stack_with_ifg

if TYPE_CHECKING:
    from pathlib import Path


def test_transformed_cog_uses_current_values_and_original_support(
    tmp_path: Path,
) -> None:
    """Filling invalid values must retain their exclusion from support."""
    stack = _stack_with_bursts(tmp_path)
    source = stack.scenes.default.slc.isel(
        dates=0, bursts=0, y=slice(0, 2), x=slice(0, 3)
    )
    source.fis.to_cog(tmp_path / "raw.tif")
    transformed = source.fillna(42).real * 3
    transformed.attrs = dict(source.attrs)
    transformed.fis.to_cog(tmp_path / "filtered.tif")

    with rasterio.open(tmp_path / "raw.tif") as dataset:
        assert np.isnan(dataset.read(1)[0, 1].real)
        assert dataset.read_masks(1)[0, 1] == 0
    with rasterio.open(tmp_path / "filtered.tif") as dataset:
        assert dataset.read(1)[0, 1] == 126
        assert dataset.read(1)[1, 1] == 3
        assert dataset.read_masks(1)[0, 1] == 0
        assert dataset.read_masks(1)[0, 0] == 255


def test_transformed_array_without_labels_requires_a_mask(tmp_path: Path) -> None:
    """Explicit region survives dropped labels; absent evidence fails closed."""
    stack = _stack_with_bursts(tmp_path)
    array = stack.scenes.default.slc.isel(dates=0, bursts=0, drop=True).fillna(0)
    array.fis.to_cog(tmp_path / "known-support.tif")
    with rasterio.open(tmp_path / "known-support.tif") as dataset:
        assert dataset.read_masks(1)[0, 1] == 0
        assert dataset.read_masks(1)[0, 0] == 255
    unknown = (
        stack.scenes.default.slc.reset_coords("valid_region", drop=True)
        .isel(dates=0, bursts=0, drop=True)
        .fillna(0)
    )
    with pytest.raises(InvalidProcessingStateError, match="explicit mask"):
        unknown.fis.to_cog(tmp_path / "unknown-support.tif")


def test_vectorized_native_selection_does_not_claim_cartesian_sources(
    tmp_path: Path,
) -> None:
    """Native vectorized indexing still works without a false provenance claim."""
    dataset = _stack_with_bursts(tmp_path).scenes.default
    points = xr.DataArray([0, 1], dims="points")
    selected = dataset.isel(dates=points, bursts=points)
    assert selected.slc.dims == ("points", "y", "x")
    with pytest.raises(InvalidProcessingStateError, match="unmodified"):
        _ = selected.fis.provenance


def test_full_native_array_resolves_a_qualified_geocode_layer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Geocoding receives the scientific layer only for unchanged values."""
    stack = _stack_with_ifg(tmp_path)
    layer = stack.interferograms.default.wrapped_phase.sel(pairs="20240101_20240113")
    expected = stack._interferogram_provider()["20240101_20240113"].wrapped_phase

    def capture(product: ProductLayer, **_kwargs: object) -> ProductLayer:
        return product

    monkeypatch.setattr(ProductLayer, "geocode", capture)
    assert layer.fis.geocode() == expected
    with pytest.raises(InvalidProcessingStateError, match="unmodified"):
        (layer + 1).fis.geocode()


def test_maskless_ifg_burst_padding_is_not_valid(tmp_path: Path) -> None:
    """A legacy Burst without a stored mask supports only its real footprint."""
    stack = _scene_stack(tmp_path)
    _write_burst_ifgs(stack)
    reference = stack._scene_provider()[PAIR[0]].store
    secondary = stack._scene_provider()[PAIR[1]].store
    write_ifg_artifact(
        ifg_artifact_dir(
            stack.config.work_dir,
            (1, 1),
            PAIR,
            representation="burst",
            burst_id=SECOND_ID,
        ),
        pair=PAIR,
        looks=(1, 1),
        grid_identity=reference.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={
            "primary": reference.write_id,
            "secondary": secondary.write_id,
        },
        complex_ifg=np.zeros((8, 8), np.complex64),
        representation="burst",
        burst_id=SECOND_ID,
        row_origin=0,
        col_origin=8,
        grid_shape=FRAME,
        replace_existing=True,
    )
    selected = stack.interferograms.default.sel(bursts=SECOND_ID).isel(pairs=0)
    support = selected.complex._faninsar_support
    np.testing.assert_array_equal(support[:, :8].values, False)
    np.testing.assert_array_equal(support[:, 8:].values, True)
    np.testing.assert_array_equal(selected.complex[:, 8:].values, 0)


def test_old_burst_selection_does_not_switch_to_new_merged_pair(tmp_path: Path) -> None:
    """Publishing a whole Pair cannot widen a previously selected Burst."""
    stack = _scene_stack(tmp_path)
    _write_burst_ifgs(stack)
    subset = stack.interferograms.default.sel(bursts=[FIRST_ID])
    reference = stack._scene_provider()[PAIR[0]].store
    secondary = stack._scene_provider()[PAIR[1]].store
    write_ifg_artifact(
        ifg_artifact_dir(stack.config.work_dir, (1, 1), PAIR),
        pair=PAIR,
        looks=(1, 1),
        grid_identity=reference.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={
            "primary": reference.write_id,
            "secondary": secondary.write_id,
        },
        complex_ifg=np.full(FRAME, 9, np.complex64),
        valid_mask=np.ones(FRAME, dtype=bool),
    )

    merged = subset.fis.merge_bursts().isel(pairs=0)
    np.testing.assert_array_equal(merged.complex[:, :8].values, 1)
    assert np.isnan(merged.complex[:, 8:].values).all()


def test_empty_burst_observation_stays_missing_after_merge(tmp_path: Path) -> None:
    """Merge uses each pair's committed observations, including sparse rows."""
    stack = _scene_stack(tmp_path)
    _write_burst_ifgs(stack)
    pair = ("20240113", "20240125")
    primary = stack._scene_provider()[pair[0]].store
    secondary = stack._scene_provider()[pair[1]].store
    write_ifg_artifact(
        ifg_artifact_dir(
            stack.config.work_dir,
            (1, 1),
            pair,
            representation="burst",
            burst_id=SECOND_ID,
        ),
        pair=pair,
        looks=(1, 1),
        grid_identity=primary.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={
            "primary": primary.write_id,
            "secondary": secondary.write_id,
        },
        complex_ifg=np.full((8, 8), 3, np.complex64),
        valid_mask=np.ones((8, 8), dtype=bool),
        representation="burst",
        burst_id=SECOND_ID,
        row_origin=0,
        col_origin=8,
        grid_shape=FRAME,
    )

    merged = stack.interferograms.default.fis.merge_bursts()
    last = merged.sel(pairs="_".join(pair))
    assert np.isnan(last.complex[:, :8].values).all()
    np.testing.assert_array_equal(last.complex[:, 8:].values, 3)
    pair_ids = ["_".join(pair), "_".join(PAIR)]
    scalar_burst = (
        stack.interferograms.default.sel(pairs=pair_ids)
        .isel(bursts=0)
        .fis.merge_bursts()
    )
    missing = scalar_burst.sel(pairs="_".join(pair))
    assert missing.attrs["representation"] == "merged"
    assert scalar_burst.pairs.names.tolist() == pair_ids
    assert np.isnan(missing.complex.values).all()
    assert not missing.complex._faninsar_support.values.any()
    np.testing.assert_array_equal(scalar_burst.isel(pairs=1).complex[:, :8].values, 1)


def test_public_leaf_preserves_native_subset_merge(tmp_path: Path) -> None:
    """The public leaf and native slice preserve exact source selection."""
    stack = _scene_stack(tmp_path)
    dataset = stack.scenes.default
    narrowed = dataset.sel(bursts=[FIRST_ID]).isel(y=slice(0, 2))
    merged = narrowed.fis.merge_bursts()
    values = merged.sel(dates=np.datetime64("2024-01-13")).slc.values
    assert values.shape == (2, 16)
    np.testing.assert_array_equal(values[:, :8], 1)
    assert np.isnan(values[:, 8:]).all()


def test_native_amplitude_dataarray_merge_matches_dataset_for_all_dates_and_order(
    tmp_path: Path,
) -> None:
    """DataArray merging stays lazy and matches its Dataset source selection."""
    native = _scene_stack(tmp_path).scenes.default
    expected = native.fis.merge_bursts().amplitude

    merged = native.amplitude.fis.merge_bursts()
    assert isinstance(merged, xr.DataArray)
    assert merged.dims == ("dates", "y", "x")
    assert merged.data.chunks is not None
    xr.testing.assert_equal(merged.compute(), expected.compute())

    selected_dates = [2, 0]
    selected = native.amplitude.isel(dates=selected_dates).fis.merge_bursts()
    selected_expected = expected.isel(dates=selected_dates)
    assert selected.dates.values.tolist() == selected_expected.dates.values.tolist()
    assert selected.data.chunks is not None
    xr.testing.assert_equal(selected.compute(), selected_expected.compute())


def test_native_amplitude_dataarray_merge_preserves_scalar_date_coordinate(
    tmp_path: Path,
) -> None:
    """A scalar date label survives DataArray merging with default drop=False."""
    native = _scene_stack(tmp_path).scenes.default
    selected = native.amplitude.isel(dates=0)
    merged = selected.fis.merge_bursts()
    expected = native.fis.merge_bursts().isel(dates=0).amplitude

    assert isinstance(merged, xr.DataArray)
    assert merged.dims == ("y", "x")
    assert merged.coords["dates"].ndim == 0
    assert merged.coords["dates"].item() == selected.coords["dates"].item()
    xr.testing.assert_equal(merged.compute(), expected.compute())

    dropped = native.isel(dates=0, drop=True).fis.merge_bursts()
    expected_dropped = native.fis.merge_bursts().isel(dates=0, drop=True)
    assert "dates" not in dropped.coords
    assert dropped.sizes == {"y": 8, "x": 16}
    xr.testing.assert_equal(
        dropped.amplitude.compute(), expected_dropped.amplitude.compute()
    )


def test_native_ifg_dataarray_merge_preserves_scalar_pair_coordinate(
    tmp_path: Path,
) -> None:
    """A scalar pair label survives DataArray merging for interferograms."""
    stack = _scene_stack(tmp_path)
    _write_burst_ifgs(stack)
    native = stack.interferograms.default
    selected = native["complex"].sel(pairs="_".join(PAIR))
    merged = selected.fis.merge_bursts()
    expected = native.fis.merge_bursts().sel(pairs="_".join(PAIR))["complex"]

    assert isinstance(merged, xr.DataArray)
    assert merged.dims == ("y", "x")
    assert merged.coords["pairs"].ndim == 0
    assert merged.coords["pairs"].item() == selected.coords["pairs"].item()
    xr.testing.assert_equal(merged.compute(), expected.compute())


def test_native_amplitude_dataarray_merge_rejects_transformed_and_standalone_values(
    tmp_path: Path,
) -> None:
    """Typed expressions merge while standalone arrays remain unqualified."""
    native = _scene_stack(tmp_path).scenes.default

    transformed = native.amplitude + 1
    xr.testing.assert_equal(
        transformed.fis.merge_bursts().compute(), transformed.merge_bursts().compute()
    )
    with pytest.raises(InvalidProcessingStateError, match="unmodified"):
        xr.DataArray(np.ones((8, 16)), dims=("y", "x")).fis.merge_bursts()


def test_open_burst_views_reject_replaced_layout(tmp_path: Path) -> None:
    """An older scientific view cannot adopt a new layout generation."""
    stack = _scene_stack(tmp_path)
    _write_burst_ifgs(stack)
    original_scenes, original_ifgs = stack.scenes.default, stack.interferograms.default
    _publish_stack_layout(stack, source_ids=(FIRST_ID, SECOND_ID))
    for original, current in (
        (original_scenes, stack.scenes.default),
        (original_ifgs, stack.interferograms.default),
    ):
        with pytest.raises(InvalidProcessingStateError, match="replaced merge layout"):
            original.fis.merge_bursts()
        assert current.fis.merge_bursts().attrs["representation"] == "merged"
