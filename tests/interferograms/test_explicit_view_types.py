"""Concrete scientific view types follow qualified physical evidence."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from faninsar.interferograms.readers._indexed import (
    BurstMixin,
    BurstRadarDataArray,
    GeoDataArray,
    InSARDataArray,
    RadarDataArray,
)
from faninsar.processing.errors import InvalidProcessingStateError
from tests.interferograms.test_indexed_burst_regressions import _scene_stack

if TYPE_CHECKING:
    from pathlib import Path


def test_types_follow_selection_and_current_values(tmp_path: Path) -> None:
    """Supported operations classify their result without loading samples."""
    from faninsar.interferograms.readers._indexed import (
        BurstRadarSceneDataset,
        RadarSceneDataset,
    )

    dataset = _scene_stack(tmp_path).scenes.default
    assert isinstance(dataset, BurstRadarSceneDataset)
    merged_dataset = dataset.merge_bursts()
    assert isinstance(merged_dataset, RadarSceneDataset)
    assert not hasattr(type(merged_dataset), "merge_bursts")
    assert not hasattr(dataset.isel(x=0, y=0), "merge_bursts")
    array = dataset.amplitude
    assert isinstance(array, BurstRadarDataArray)
    assert isinstance(array, RadarDataArray)
    assert isinstance(array, BurstMixin)
    result = (array.isel(dates=[2, 0]) * np.float32(2)).where(array.x < 10)
    assert isinstance(result, BurstRadarDataArray)
    assert result.data.chunks is not None
    merged = result.merge_bursts()
    assert isinstance(merged, RadarDataArray)
    assert not hasattr(merged, "merge_bursts")
    assert type(merged.isel(x=0, y=0)) is InSARDataArray
    assert not hasattr(merged.isel(x=0, y=0), "geocode")


def test_unproven_results_have_no_scientific_methods(tmp_path: Path) -> None:
    """Misaligned arithmetic and arbitrary transformations fail closed."""
    array = _scene_stack(tmp_path).scenes.default.amplitude.isel(dates=0)
    mismatched = array.isel(bursts=0, drop=True) + array.isel(bursts=1, drop=True)
    assert type(mismatched) is InSARDataArray
    for result in (
        array.assign_coords(x=array.x + 10),
        array.reset_index("bursts"),
        array.set_index(x="x"),
        array.swap_dims({"x": "x"}),
        array.rename({"x": "col"}),
        array.transpose(..., "x", "y"),
        np.abs(array),
        array.astype(np.float64),
        array.copy(),
        array.roll(x=1, roll_coords=True),
        array.sortby("x", ascending=False),
        array.fillna(0),
        array.expand_dims(extra=[1]),
        array.reindex(x=array.x[::-1]),
        array.reindex_like(array),
        array.stack(pixel=("y", "x")),
        array.squeeze(),
        array.drop_indexes("x"),
        array.interp(x=[1.5]),
        array.interp_like(array),
        array.stack(pixel=("y", "x")).unstack("pixel"),
    ):
        assert type(result) in (InSARDataArray, xr.DataArray)
        assert not hasattr(result, "geocode")
        assert not hasattr(result, "merge_bursts")


def test_mutated_evidence_revalidated_at_execution(tmp_path: Path) -> None:
    """A stale binding cannot invoke scientific operations through a typed view."""
    array = _scene_stack(tmp_path).scenes.default.amplitude.isel(dates=0)
    stale = copy.copy(array._faninsar_source)
    stale._dataset = stale._dataset.assign_coords(x=stale._dataset.x + 10)
    array._faninsar_source = stale
    with pytest.raises(InvalidProcessingStateError):
        array.merge_bursts()
    with pytest.raises(InvalidProcessingStateError):
        array.geocode()
    assert type(array * 2) is InSARDataArray


def test_qualified_source_rejects_replacement_region(tmp_path: Path) -> None:
    """An explicit region cannot silently override physical source evidence."""
    dataset = _scene_stack(tmp_path).scenes.default
    array = dataset.amplitude
    region = xr.zeros_like(array, dtype=bool)
    with pytest.raises(InvalidProcessingStateError, match="detached array"):
        InSARDataArray.from_array(array, valid_region=region)
    with pytest.raises(InvalidProcessingStateError, match="detached dataset"):
        type(dataset).from_dataset(dataset, valid_region=region)


def test_geographic_class_has_no_radar_methods() -> None:
    """A map-grid view exposes its true type and shares the lazy data."""
    original = xr.DataArray(
        np.ones((2, 2)), dims=("y", "x"), coords={"y": [1, 0], "x": [0, 1]}
    ).rio.write_crs("EPSG:4326")
    result = InSARDataArray.from_array(
        original, support=xr.ones_like(original, dtype=bool)
    )
    assert type(result) is GeoDataArray
    assert result.data is original.data
    assert not hasattr(result, "geocode")
    assert not hasattr(result, "merge_bursts")


def test_detached_dataset_cog_preserves_integer_values_and_support(
    tmp_path: Path,
) -> None:
    """Dataset export uses variable support without converting exact labels."""
    import rasterio

    from faninsar.interferograms.readers._indexed import InterferogramDataset

    labels = xr.DataArray(
        np.array([[2**53 + 1, 7], [4, 5]], dtype=np.uint64),
        dims=("y", "x"),
        coords={"y": [1, 0], "x": [0, 1]},
    )
    support = xr.DataArray(
        [[True, False], [True, True]], dims=labels.dims, coords=labels.coords
    )
    plain = xr.Dataset({"connected_components": labels}).rio.write_crs("EPSG:4326")
    dataset = InterferogramDataset.from_dataset(
        plain, supports={"connected_components": support}
    )
    path = tmp_path / "labels.tif"
    dataset.fis.to_cog(path=path)
    with rasterio.open(path) as raster:
        assert raster.dtypes == ("uint64",)
        assert raster.read(1)[0, 0] == 2**53 + 1
        assert not raster.read_masks(1)[0, 1]


def test_geocode_returns_geographic_type(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Geocoding returns the geographic class and aligned support lazily."""
    from faninsar.interferograms.readers import _geocode_views

    array = _scene_stack(tmp_path).scenes.default.amplitude.isel(dates=0)
    stack = array._faninsar_source._stack
    monkeypatch.setattr(stack, "_geocode_destination_grid", lambda grid: grid)
    monkeypatch.setattr(_geocode_views, "_qualification", lambda *_args: ())

    def build(
        view: InSARDataArray, *_args: object
    ) -> tuple[xr.DataArray, xr.DataArray]:
        output = xr.DataArray(
            view.data, dims=view.dims, coords=view.coords, name=view.name
        ).rio.write_crs("EPSG:4326")
        return output, view._faninsar_support

    monkeypatch.setattr(_geocode_views, "_build", build)
    result = array.geocode()
    assert type(result) is GeoDataArray
    assert result.data.name == array.data.name
    assert not hasattr(result, "geocode")


def test_geocode_dataset_retains_family_and_geographic_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Geocoding yields a geographic family view, not a burst radar view."""
    from affine import Affine

    from faninsar.interferograms.readers import _geocode_views
    from faninsar.interferograms.readers._indexed import GeoSceneDataset

    dataset = _scene_stack(tmp_path).scenes.default.isel(dates=0)
    stack = dataset._faninsar_source._stack
    monkeypatch.setattr(stack, "_geocode_destination_grid", lambda grid: grid)
    monkeypatch.setattr(_geocode_views, "_qualification", lambda *_args: ())

    def build(
        view: InSARDataArray, *_args: object
    ) -> tuple[xr.DataArray, xr.DataArray]:
        output = xr.DataArray(
            view.data,
            dims=view.dims,
            coords=view.coords,
            name=view.name,
            attrs=view.attrs,
        )
        output = output.rio.write_crs("EPSG:4326").rio.write_transform(
            Affine(1, 0, 0, 0, -1, 8)
        )
        return output, view._faninsar_support

    monkeypatch.setattr(_geocode_views, "_build", build)
    result = dataset.geocode()
    assert isinstance(result, GeoSceneDataset)
    assert result.geogrid.crs.to_epsg() == 4326
    assert not hasattr(type(result), "merge_bursts")
    assert not hasattr(type(result), "geocode")


def test_unbound_constructors_cannot_execute_science() -> None:
    """Constructing a subtype does not forge geometry or layout evidence."""
    unbound = BurstRadarDataArray(
        np.ones((2, 2)), dims=("y", "x"), coords={"y": [0, 1], "x": [0, 1]}
    )
    with pytest.raises(InvalidProcessingStateError):
        unbound.geocode()
    with pytest.raises(InvalidProcessingStateError):
        unbound.merge_bursts()
    plain = InSARDataArray(np.ones((2, 2)), dims=("y", "x"))
    with pytest.raises(InvalidProcessingStateError):
        RadarDataArray.geocode(plain)
    with pytest.raises(InvalidProcessingStateError):
        BurstMixin.merge_bursts(plain)


def test_empty_selection_loses_scientific_capability(tmp_path: Path) -> None:
    """Zero coverage or observation identity cannot authorize science."""
    array = _scene_stack(tmp_path).scenes.default.amplitude
    empty_views = (
        array.isel(dates=[]),
        array.isel(y=slice(0, 0)),
        array.drop_isel(bursts=[0, 1]),
        array.where(array.x < -100, drop=True),
    )
    for view in empty_views:
        assert type(view) is InSARDataArray
        assert not hasattr(view, "merge_bursts")
        assert not hasattr(view, "geocode")


def test_reset_coords_preserves_native_return_types(tmp_path: Path) -> None:
    """Resetting coordinates may produce either an array or a Dataset."""
    array = _scene_stack(tmp_path).scenes.default.amplitude.isel(dates=0)
    dropped = array.reset_coords("reference", drop=True)
    dataset = array.reset_coords("reference")
    assert type(dropped) is InSARDataArray
    assert isinstance(dataset, xr.Dataset)
    assert not hasattr(dropped, "merge_bursts")


@pytest.mark.parametrize("rotated", [False, True])
def test_committed_geographic_bursts_preserve_grid_and_export(
    tmp_path: Path, rotated: bool
) -> None:
    """Geographic burst views retain the committed affine through crop and COG."""
    import rasterio
    from affine import Affine

    from faninsar.interferograms.readers._indexed import BurstGeoDataArray
    from faninsar.io.storage.merge_layout import publish_merge_layout
    from faninsar.io.storage.scene_store import write_scene
    from faninsar.processing.mosaicking import (
        LayoutSourceWindow,
        MergeScope,
        build_merge_layout,
    )
    from tests.interferograms.test_indexed_burst_regressions import FIRST_ID, SECOND_ID
    from tests.interferograms.test_merge_views_p0074 import _physical_units
    from tests.interferograms.test_scene_collection import _stack_with_scenes
    from tests.support.scene_stores import coreg_dir

    stack = _stack_with_scenes(tmp_path)
    transform = Affine(
        4, 0.5 if rotated else 0, 361428, 0.25 if rotated else 0, -20, 5098660
    )
    common = {
        "reference_id": stack.reference,
        "domain": "geo",
        "grid_shape": (8, 16),
        "grid_identity": "a" * 64,
        "crs": "EPSG:32632",
        "transform": list(transform[:6]),
        "units": _physical_units(1.0, 2.0),
        "overwrite": True,
    }
    reference = write_scene(
        coreg_dir(stack.config.work_dir, stack.reference),
        date_id=stack.reference,
        **common,
    )
    for day in ("20240113", "20240125"):
        write_scene(
            coreg_dir(stack.config.work_dir, day),
            date_id=day,
            inputs={"reference": reference.write_id},
            **common,
        )
    scope = MergeScope(
        domain="geo",
        track_id="T000_A",
        channel="vv",
        reference_id=str(stack.reference),
        grid_identity=reference.grid_identity,
        polygon_identity="poly-0",
    )
    layout = build_merge_layout(
        (
            LayoutSourceWindow(FIRST_ID, (0, 8, 0, 8), np.ones((8, 8), bool), "IW1"),
            LayoutSourceWindow(SECOND_ID, (0, 8, 8, 16), np.ones((8, 8), bool), "IW2"),
        ),
        scope=scope,
    )
    publish_merge_layout(
        stack.config.work_dir / "layout" / str(stack.reference), layout, overwrite=True
    )
    from faninsar.interferograms.readers._indexed import (
        BurstGeoSceneDataset,
        GeoSceneDataset,
    )

    dataset = stack.scenes.default
    assert isinstance(dataset, BurstGeoSceneDataset)
    assert dataset.geogrid.crs.to_epsg() == 32632
    merged_dataset = dataset.merge_bursts()
    assert isinstance(merged_dataset, GeoSceneDataset)
    assert not hasattr(type(merged_dataset), "merge_bursts")
    assert merged_dataset.geogrid.crs.to_epsg() == 32632
    array = dataset.amplitude.isel(dates=0)
    assert isinstance(array, BurstGeoDataArray)
    assert array.rio.crs.to_epsg() == 32632
    assert array.rio.transform(recalc=False) == transform
    from faninsar.interferograms.readers._indexed import (
        BurstGeoInterferogramDataset,
        GeoInterferogramDataset,
    )
    from faninsar.io.storage.ifg_store import ifg_artifact_dir, write_ifg_artifact
    from tests.interferograms.test_indexed_burst_regressions import PAIR

    secondary = stack._scene_provider()["20240113"].store
    for burst_id, col, value in ((FIRST_ID, 0, 1), (SECOND_ID, 8, 2)):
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
            domain="geo",
            crs="EPSG:32632",
            transform=tuple(transform[:6]),
            grid_identity=reference.grid_identity,
            filter_name="none",
            filter_parameters={},
            source_manifest_digests={
                "primary": reference.write_id,
                "secondary": secondary.write_id,
            },
            complex_ifg=np.full((8, 8), value + 0j, dtype=np.complex64),
            valid_mask=np.ones((8, 8), dtype=bool),
            representation="burst",
            burst_id=burst_id,
            col_origin=col,
            grid_shape=(8, 16),
        )
    stack.config.coregistration_grid = "geo"
    ifgs = stack.interferograms.default
    assert isinstance(ifgs, BurstGeoInterferogramDataset)
    merged_ifgs = ifgs.merge_bursts()
    assert isinstance(merged_ifgs, GeoInterferogramDataset)
    assert not hasattr(type(merged_ifgs), "merge_bursts")
    assert merged_ifgs.geogrid.crs.to_epsg() == 32632
    merged_array = ifgs.complex.merge_bursts()
    assert isinstance(merged_array, GeoDataArray)
    assert not hasattr(type(merged_array), "merge_bursts")
    assert merged_array._faninsar_support.dtype == np.dtype(bool)
    np.testing.assert_allclose(merged_array.isel(pairs=0).values[:, :8], 1)
    np.testing.assert_allclose(merged_array.isel(pairs=0).values[:, 8:], 2)

    selected = (array * 2).merge_bursts().isel(y=slice(1, 5), x=slice(2, 10))
    assert selected.rio.crs.to_epsg() == 32632
    assert selected.rio.transform(recalc=False) == transform * Affine.translation(2, 1)
    destination = tmp_path / "selected.tif"
    selected.to_cog(destination)
    with rasterio.open(destination) as result:
        assert result.crs.to_epsg() == 32632
        assert result.transform == transform * Affine.translation(2, 1)
        np.testing.assert_allclose(result.read(1)[:, :6], 2)
        np.testing.assert_allclose(result.read(1)[:, 6:], 4)


def test_geographic_metadata_shares_eager_samples() -> None:
    """Adding grid metadata neither copies samples nor mutates the input."""
    from types import SimpleNamespace

    from faninsar.interferograms.readers._indexed import (
        _geographic_array_metadata,
        _SpatialFrame,
    )

    values = np.arange(6).reshape(2, 3)
    frame = _SpatialFrame((2, 3), "geo", "EPSG:4326", (1, 0, 0, 0, -1, 2))
    array = InSARDataArray(values, dims=("y", "x"), coords=frame.pixel_coords())
    original_attrs = dict(array.attrs)
    result = _geographic_array_metadata(array, SimpleNamespace(_frame=frame))
    assert result is not None
    assert np.shares_memory(result.data, values)
    assert array.attrs == original_attrs
    assert "spatial_ref" not in array.coords
    assert result.rio.crs is not None


def test_geocoded_irregular_selection_cannot_export(tmp_path: Path) -> None:
    """COG export checks coordinate centers before creating an output file."""
    import rasterio

    from tests.stack.test_geocode import stack as make_stack

    stack = make_stack.__wrapped__(tmp_path)
    array = stack.scenes.default.amplitude.isel(dates=0).geocode(
        grid=stack._geocode_destination_grid(None)
    )
    for dim, indices in (("x", [0, 2, 5]), ("x", [1, 1]), ("y", [0, 2, 5])):
        selected = array.isel({dim: indices})
        for accessor in (selected.to_cog, selected.fis.to_cog):
            target = tmp_path / f"invalid-{dim}.tif"
            with pytest.raises(InvalidProcessingStateError):
                accessor(target)
            assert not target.exists()
    forged = array.assign_coords(x=array.x + 5)
    for accessor in (forged.to_cog, forged.fis.to_cog):
        target = tmp_path / "forged.tif"
        with pytest.raises(InvalidProcessingStateError):
            accessor(target)
        assert not target.exists()
    for indices in ([0, 2, 4], [4, 2, 0]):
        selected = array.isel(x=indices)
        target = tmp_path / f"regular-{indices[0]}.tif"
        selected.to_cog(target)
        with rasterio.open(target) as output:
            centers = np.array([output.transform * (i + 0.5, 0.5) for i in range(3)])
            np.testing.assert_allclose(centers[:, 0], selected.x, rtol=0, atol=1e-8)
    for dim, indices in (("x", [0]), ("y", [0]), ("y", [0, 2, 4]), ("y", [4, 2, 0])):
        selected = array.isel({dim: indices})
        target = tmp_path / f"regular-{dim}-{len(indices)}-{indices[0]}.tif"
        selected.to_cog(target)
        with rasterio.open(target) as output:
            axis = 0 if dim == "x" else 1
            centers = [
                output.transform
                * ((index + 0.5, 0.5) if dim == "x" else (0.5, index + 0.5))
                for index in range(len(indices))
            ]
            np.testing.assert_allclose(
                np.asarray(centers)[:, axis], selected.coords[dim], rtol=0, atol=1e-8
            )


def test_plain_xarray_rotated_accessor_export(tmp_path: Path) -> None:
    """The legacy accessor retains explicitly supplied rotated georeferencing."""
    import rasterio
    from affine import Affine

    transform = Affine(4, 0.5, 361428, 0.25, -20, 5098660)
    array = xr.DataArray(np.ones((2, 3)), dims=("y", "x"), name="values")
    array = array.rio.write_crs("EPSG:32632").rio.write_transform(transform)
    path = tmp_path / "plain-rotated.tif"
    array.fis.to_cog(path)
    with rasterio.open(path) as result:
        assert result.transform == transform
        assert result.crs.to_epsg() == 32632
