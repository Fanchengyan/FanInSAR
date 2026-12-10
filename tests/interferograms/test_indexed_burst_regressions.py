"""P0094 core regressions: selected burst merge and per-burst IFG admission."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from faninsar.interferograms.readers._indexed import InSARDataArray

from faninsar.io.storage.ifg_store import ifg_artifact_dir, write_ifg_artifact
from faninsar.io.storage.scene_store import write_scene
from tests.interferograms.test_merge_views_p0074 import (
    _PHYSICAL_IDS,
    _physical_units,
    _publish_stack_layout,
)
from tests.interferograms.test_scene_collection import _stack_with_scenes
from tests.support.scene_stores import coreg_dir

if TYPE_CHECKING:
    from pathlib import Path

FRAME = (8, 16)
FIRST_ID = _PHYSICAL_IDS[0]
SECOND_ID = _PHYSICAL_IDS[1]
PAIR = ("20240101", "20240113")
PAIR_ID = f"{PAIR[0]}_{PAIR[1]}"


def _scene_stack(tmp_path: Path) -> object:
    """Build a three-date Stack whose dates carry the physical burst pair."""
    stack = _stack_with_scenes(tmp_path)
    reference = write_scene(
        coreg_dir(stack.config.work_dir, stack.reference),
        date_id=stack.reference,
        reference_id=stack.reference,
        domain="radar",
        mission="sentinel1",
        units=_physical_units(1.0, 2.0),
        grid_shape=FRAME,
        overwrite=True,
    )
    for date_id in ("20240113", "20240125"):
        write_scene(
            coreg_dir(stack.config.work_dir, date_id),
            date_id=date_id,
            reference_id=stack.reference,
            domain="radar",
            mission="sentinel1",
            units=_physical_units(1.0, 2.0),
            grid_shape=FRAME,
            inputs={"reference": reference.write_id},
            overwrite=True,
        )
    _publish_stack_layout(stack, source_ids=_PHYSICAL_IDS)
    return stack


def _write_burst_ifgs(stack: object, *, mixed_coherence: bool = False) -> None:
    """Commit one burst IFG per physical burst and no merged IFG."""
    primary = stack._scene_provider()["20240101"].store.write_id
    secondary = stack._scene_provider()["20240113"].store.write_id
    reference = stack._scene_provider()["20240101"].store
    for burst_id, value, col0 in (
        (FIRST_ID, 1.0, 0),
        (SECOND_ID, 2.0, 8),
    ):
        write_ifg_artifact(
            ifg_artifact_dir(
                stack.config.work_dir,
                (1, 1),
                PAIR,
                representation="burst",
                burst_id=burst_id,
            ),
            pair=PAIR,
            looks=(1, 1),
            grid_identity=reference.grid_identity,
            filter_name="none",
            filter_parameters={},
            source_manifest_digests={
                "primary": primary,
                "secondary": secondary,
            },
            complex_ifg=np.full((8, 8), value + 0.0j, dtype=np.complex64),
            coherence=(
                np.full((8, 8), 0.5, dtype=np.float32)
                if mixed_coherence and burst_id == FIRST_ID
                else None
            ),
            valid_mask=np.ones((8, 8), dtype=bool),
            representation="burst",
            burst_id=burst_id,
            row_origin=0,
            col_origin=col0,
            grid_shape=FRAME,
        )


def test_scene_merge_bursts_preserves_selected_physical_subset(
    tmp_path: Path,
) -> None:
    """Merging one selected burst must not read the unselected burst."""
    stack = _scene_stack(tmp_path)
    view = stack.scenes.default
    assert isinstance(view, xr.Dataset)
    assert view.indexes["bursts"].names == ["bursts"]

    selected = view.sel(bursts=[FIRST_ID]).isel(x=slice(0, 10))
    merged = selected.merge_bursts()
    assert isinstance(merged, xr.Dataset)
    assert "bursts" not in merged.dims
    assert merged.sizes["x"] == 10
    values = merged.sel(dates=np.datetime64("2024-01-13"))["slc"].values
    support = merged.sel(dates=np.datetime64("2024-01-13"))["valid_region"].values
    assert values.shape == (8, 10)
    np.testing.assert_allclose(values[:, :8], 1.0)
    assert np.isnan(values[:, 8:]).all()
    assert support[:, :8].all()
    assert not support[:, 8:].any()
    assert not np.isclose(values, 2.0).any()

    reduced = view.isel(bursts=view.subswath == "IW1")
    assert "bursts" in reduced.dims
    reduced_merged = reduced.merge_bursts()
    reduced_values = reduced_merged.sel(dates=np.datetime64("2024-01-13"))["slc"].values
    np.testing.assert_allclose(reduced_values[:, :8], 1.0)
    assert np.isnan(reduced_values[:, 8:]).all()

    scalar = view.sel(dates=np.datetime64("2024-01-13"), drop=True)
    assert "dates" not in scalar.dims
    scalar_merged = scalar.sel(bursts=[FIRST_ID]).merge_bursts()
    assert "dates" not in scalar_merged.dims
    assert scalar_merged.dims == {"y": 8, "x": 16}
    scalar_values = scalar_merged["slc"].values
    np.testing.assert_allclose(scalar_values[:, :8], 1.0)
    assert np.isnan(scalar_values[:, 8:]).all()


def test_interferograms_expose_native_burst_axis_when_only_bursts_committed(
    tmp_path: Path,
) -> None:
    """A burst-only Stack admits genuine (pair, burst, y, x) data lazily."""
    stack = _scene_stack(tmp_path)
    _write_burst_ifgs(stack)
    view = stack.interferograms.default
    assert isinstance(view, xr.Dataset)
    assert view.dims == {"pairs": 1, "bursts": 2, "y": 8, "x": 16}
    assert view.indexes["bursts"].names == ["bursts"]
    assert view.indexes["bursts"].tolist() == [FIRST_ID, SECOND_ID]
    assert view.attrs["representation"] == "burst"
    assert "available_complex" not in view.coords
    assert view.available("complex").dims == ("pairs", "bursts")
    assert view.available("complex").values.all()

    first = view.isel(pairs=0, bursts=0)["complex"].values
    second = view.isel(pairs=0, bursts=1)["complex"].values
    np.testing.assert_allclose(first[:, :8], 1.0)
    assert np.isnan(first[:, 8:]).all()
    np.testing.assert_allclose(second[:, 8:], 2.0)
    assert np.isnan(second[:, :8]).all()

    subswath = view.isel(bursts=view.subswath == "IW1")
    assert subswath.indexes["bursts"].tolist() == [FIRST_ID]

    merged = view.merge_bursts()
    assert "bursts" not in merged.dims
    assert merged.dims == {"pairs": 1, "y": 8, "x": 16}
    merged_values = merged.isel(pairs=0)["complex"].values
    np.testing.assert_allclose(merged_values[:, :8], 1.0)
    np.testing.assert_allclose(merged_values[:, 8:], 2.0)

    selected = view.sel(bursts=[FIRST_ID])
    selected_merged = selected.merge_bursts()
    assert "bursts" not in selected_merged.dims
    selected_values = selected_merged.isel(pairs=0)["complex"].values
    np.testing.assert_allclose(selected_values[:, :8], 1.0)
    assert np.isnan(selected_values[:, 8:]).all()
    assert not selected_merged.isel(pairs=0)["valid_region"].values[:, 8:].any()

    report = selected[["complex"]].to_cog(path=tmp_path / "burst-export")
    assert report.complete
    assert report.paths
    assert all("IW1-IW1" not in path.name for path in report.paths)
    assert any(FIRST_ID in path.name for path in report.paths)


def test_interferograms_default_to_merged_when_both_representations_exist(
    tmp_path: Path,
) -> None:
    """A committed merged product remains the default public representation."""
    stack = _scene_stack(tmp_path)
    _write_burst_ifgs(stack)
    primary = stack._scene_provider()["20240101"].store.write_id
    secondary = stack._scene_provider()["20240113"].store.write_id
    reference = stack._scene_provider()["20240101"].store
    write_ifg_artifact(
        stack.config.work_dir / "ifg" / "ml_1x1" / PAIR_ID,
        pair=PAIR,
        looks=(1, 1),
        grid_identity=reference.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={
            "primary": primary,
            "secondary": secondary,
        },
        complex_ifg=np.full(FRAME, 9.0 + 0.0j, dtype=np.complex64),
        valid_mask=np.ones(FRAME, dtype=bool),
    )
    view = stack.interferograms.default
    assert "bursts" not in view.dims
    assert view.dims == {"pairs": 1, "y": 8, "x": 16}
    np.testing.assert_allclose(view.isel(pairs=0)["complex"].values, 9.0)


def test_scene_sel_forwards_method_and_tolerance_to_native_selection(
    tmp_path: Path,
) -> None:
    """Reserved xarray selection keywords are not treated as coordinates."""
    stack = _scene_stack(tmp_path)
    view = stack.scenes.default.sel(
        dates=np.datetime64("2024-01-13"),
        drop=True,
    )
    nearest = view.sel(y=1.4, x=2.2, method="nearest", tolerance=0.6)
    assert nearest.coords["y"].values == 1
    assert nearest.coords["x"].values == 2
    expected = view.isel(y=1, x=2)["slc"].values
    np.testing.assert_array_equal(nearest["slc"].values, expected)
    np.testing.assert_allclose(nearest["slc"].values[0], 1.0)
    # x=2 lies only in the first burst's footprint, so the second is invalid.
    assert np.isnan(nearest["slc"].values[1])


def test_corrected_ion_variables_use_the_corrected_product_support(
    tmp_path: Path,
) -> None:
    """Ion variables never inherit the ordinary IFG support mask."""
    import rasterio

    stack = _scene_stack(tmp_path)
    reference = stack._scene_provider()["20240101"].store
    primary = reference.write_id
    secondary = stack._scene_provider()["20240113"].store.write_id
    pair_root = stack.config.work_dir / "ifg" / "ml_1x1" / PAIR_ID
    write_ifg_artifact(
        pair_root,
        pair=PAIR,
        looks=(1, 1),
        grid_identity=reference.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={"primary": primary, "secondary": secondary},
        complex_ifg=np.ones(FRAME, dtype=np.complex64),
        valid_mask=np.ones(FRAME, dtype=bool),
    )
    corrected_mask = np.ones(FRAME, dtype=bool)
    corrected_mask[0, 0] = False
    from faninsar.io.storage.ifg_store import write_complex_ion_artifact
    from faninsar.io.storage.ion_store import ion_dir
    from faninsar.io.storage.product import open_product
    from tests.stack.test_p0080_ion_correction import _write_ion

    _write_ion(stack, looks=(1, 1), shape=FRAME, screen=0.1)
    ion = open_product(ion_dir(stack.config.work_dir, PAIR_ID, (1, 1)))
    write_complex_ion_artifact(
        pair_root,
        complex_ifg=np.zeros(FRAME, dtype=np.complex64),
        valid_mask=corrected_mask,
        ion_write_id=ion.write_id,
        ion_looks=(1, 1),
        interpolation="masked_bilinear_unwrapped",
        source_anchor=(0.5, 0.5),
        source_spacing=(1.0, 1.0),
        target_anchor=(0.5, 0.5),
        target_spacing=(1.0, 1.0),
    )
    view = stack.interferograms.default
    cell = view.isel(pairs=0, y=0, x=0)
    np.testing.assert_allclose(cell["complex"].values, 1.0)
    for name in ("complex_ion", "wrapped_ion", "amplitude_ion"):
        assert np.isnan(cell[name].values), name

    report = (
        view[["complex_ion"]]
        .isel(pairs=0, y=slice(0, 1), x=slice(0, 1))
        .to_cog(path=tmp_path / "ion-export")
    )
    assert report.complete
    with rasterio.open(report.paths[0]) as dataset:
        np.testing.assert_allclose(dataset.read(1)[0, 0], 0.0)
        np.testing.assert_array_equal(dataset.dataset_mask()[0, 0], 0)


def test_availability_follows_burst_and_pair_selection(tmp_path: Path) -> None:
    """Per-layer availability reports mixed committed bursts without raster reads."""
    stack = _scene_stack(tmp_path)
    _write_burst_ifgs(stack, mixed_coherence=True)
    view = stack.interferograms.default
    availability = view.available("coherence")
    assert isinstance(availability, InSARDataArray)
    assert type(availability.to_xarray()) is xr.DataArray
    assert availability.dtype == np.dtype(bool)
    assert availability.dims == ("pairs", "bursts")
    np.testing.assert_array_equal(availability.values, [[True, False]])
    np.testing.assert_array_equal(
        view.available("unwrapped_phase").values, [[False, False]]
    )
    assert not any(name.startswith("available_") for name in view.coords)
    selected = view.isel(pairs=0, bursts=[1, 0]).available("coherence")
    assert selected.dims == ("bursts",)
    np.testing.assert_array_equal(selected.values, [False, True])
    assert not bool(view.isel(pairs=0, bursts=1).available("coherence").item())
    with pytest.raises(KeyError):
        view.available("unknown_layer")
