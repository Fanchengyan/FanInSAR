"""Named snapshots retain qualified reference geometry and immutable DEM."""

from __future__ import annotations

import numpy as np
import pytest
from affine import Affine

from faninsar.processing.geometry import ConstantDEM, RasterDEM
from faninsar.processing.geometry.grids import GridSpec
from faninsar.processing.geometry.managed_dem import (
    DEMCoverageInsufficientError,
    wgs84_bounds,
)
from faninsar.stack.product_groups import ProductGroup
from tests.stack.test_geocode import _write_ifg, stack  # noqa: F401


def test_named_radar_geocode_reopens_with_frozen_reference_and_dem(stack):
    """A committed reference geometry serves source and named current values."""
    _write_ifg(stack)
    source = stack.interferograms.default.sel(looks=(1, 1))
    named = stack.add_interferograms("frozen", source)
    grid = stack._geocode_destination_grid(None)
    destination = grid
    expected = source.coherence.geocode(grid=destination)
    actual = named.coherence.geocode(grid=destination)
    np.testing.assert_allclose(actual.compute(), expected.compute(), equal_nan=True)
    np.testing.assert_array_equal(
        actual._faninsar_support.compute(), expected._faninsar_support.compute()
    )
    assert expected._faninsar_support.any().compute()
    frozen_expected = expected.compute()
    cropped_source = source.isel(y=slice(10, 54), x=slice(10, 110))
    cropped_named = stack.add_interferograms("cropped", cropped_source)
    current_source = (cropped_source.coherence * np.float32(2)).geocode(grid=grid)
    current_named = (cropped_named.coherence * np.float32(2)).geocode(grid=grid)
    np.testing.assert_array_equal(
        current_named._faninsar_support.compute(),
        current_source._faninsar_support.compute(),
    )
    assert current_source._faninsar_support.any().compute()
    np.testing.assert_allclose(
        current_named.compute(), current_source.compute(), equal_nan=True
    )
    fork = stack.add_interferograms("fork", named)
    np.testing.assert_allclose(
        fork.coherence.geocode(grid=grid).compute(), frozen_expected, equal_nan=True
    )
    reopened = ProductGroup(stack.interferograms._root, "interferograms", lambda: None)[
        "frozen"
    ]
    stack.config.dem = ConstantDEM(5000)
    result = reopened.coherence.geocode(grid=destination).compute()
    np.testing.assert_allclose(result, frozen_expected, equal_nan=True)
    assert hasattr(reopened, "geocode")


def test_unqualified_reference_does_not_acquire_geocode(stack, tmp_path):
    """Missing geometry evidence is not manufactured on insertion."""
    _write_ifg(stack)
    source = stack.interferograms.default.sel(looks=(1, 1))
    stack.config.dem = None
    named = stack.add_interferograms("without_dem", source)
    assert not hasattr(named, "geocode")
    # A destination with a valid DEM cannot supply missing source evidence.
    from tests.stack.test_geocode import stack as stack_fixture

    other_dir = tmp_path / "unqualified_other"
    other_dir.mkdir()
    other = stack_fixture.__wrapped__(other_dir)
    named._faninsar_source._pinned_pairs = None
    imported = other.add_interferograms("unknown", named)
    assert not hasattr(imported, "geocode")
    assert imported._faninsar_source._pinned_pairs is None


def test_raster_dem_is_pinned_and_rejects_outside_coverage(stack, tmp_path):
    """The captured raster remains stable and is never expanded by a named view."""
    _write_ifg(stack)
    grid = stack._geocode_destination_grid(None)
    west, south, east, north = wgs84_bounds(grid)
    dem_grid = GridSpec(
        "EPSG:4326",
        Affine(
            (east - west + 2) / 32, 0, west - 1, 0, -(north - south + 2) / 32, north + 1
        ),
        shape=(32, 32),
        validity=np.pad(np.ones((30, 30), dtype=bool), 1),
    )
    stack.config.dem = RasterDEM(np.zeros((32, 32), dtype=np.float32), dem_grid)
    source = stack.interferograms.default.sel(looks=(1, 1))
    named = stack.add_interferograms("raster", source)
    reopened = ProductGroup(stack.interferograms._root, "interferograms", lambda: None)[
        "raster"
    ]
    expected = source.coherence.geocode(grid=grid).compute()
    stack.config.dem = ConstantDEM(5000)
    from tests.stack.test_geocode import stack as stack_fixture

    other_dir = tmp_path / "raster_other"
    other_dir.mkdir()
    other = stack_fixture.__wrapped__(other_dir)
    other.config.dem = object()
    imported = other.add_interferograms("raster_cross", reopened)
    np.testing.assert_allclose(
        imported.coherence.geocode(grid=grid).compute(), expected, equal_nan=True
    )
    restored_dem = imported._faninsar_source._stack._geometry_dem()
    np.testing.assert_array_equal(restored_dem.array, np.zeros((32, 32)))
    np.testing.assert_array_equal(restored_dem.grid.validity, dem_grid.validity)
    assert restored_dem.grid == dem_grid
    outside = GridSpec(
        "EPSG:4326", Affine(0.1, 0, east + 10, 0, -0.1, north + 10), shape=(2, 2)
    )
    with pytest.raises(DEMCoverageInsufficientError):
        imported.coherence.geocode(grid=outside).compute()


def test_named_bursts_merge_then_geocode_with_current_support(stack):
    """Pinned layout and reference geometry compose for a masked current view."""
    from faninsar.io.storage.merge_layout import publish_merge_layout
    from faninsar.io.storage.scene_store import write_scene
    from faninsar.processing.geometry.record import radar_geometry_record
    from faninsar.processing.mosaicking import LayoutSourceWindow, build_merge_layout
    from tests.interferograms.test_merge_views_p0074 import _PHYSICAL_IDS, _merge_scope
    from tests.stack.test_geocode import RADAR_SHAPE, _toy_grid_and_orbit

    stack._sensor_registry_key = "sentinel1"
    units = [
        {
            "tag": f"f0_IW{index + 1}_b0",
            "payload": np.ones((64, 64), dtype=np.complex64),
            "row_origin": 0,
            "col_origin": index * 64,
            "burst_id": burst_id,
        }
        for index, burst_id in enumerate(_PHYSICAL_IDS)
    ]
    write_scene(
        stack.config.work_dir / "coreg" / stack.reference,
        date_id=stack.reference,
        reference_id=stack.reference,
        domain="radar",
        mission="sentinel1",
        grid_shape=RADAR_SHAPE,
        units=units,
        properties={
            "faninsar:radar_geometry": radar_geometry_record(*_toy_grid_and_orbit())
        },
        overwrite=True,
    )
    layout = build_merge_layout(
        tuple(
            LayoutSourceWindow(
                burst_id,
                (0, 64, index * 64, (index + 1) * 64),
                np.ones((64, 64), dtype=bool),
                f"IW{index + 1}",
            )
            for index, burst_id in enumerate(_PHYSICAL_IDS)
        ),
        scope=_merge_scope(stack),
    )
    publish_merge_layout(stack.config.work_dir / "layout" / stack.reference, layout)
    source = stack.scenes.default
    named = stack.add_scenes("burst_geo", source)
    grid = stack._geocode_destination_grid(None)
    current_source = (
        (source.amplitude * np.float32(2))
        .where(source.x < 64)
        .merge_bursts()
        .geocode(grid=grid)
    )
    current_named = (
        (named.amplitude * np.float32(2))
        .where(named.x < 64)
        .merge_bursts()
        .geocode(grid=grid)
    )
    source_mask = current_source._faninsar_support.compute()
    named_mask = current_named._faninsar_support.compute()
    assert source_mask.any()
    np.testing.assert_array_equal(named_mask, source_mask)
    np.testing.assert_allclose(
        current_named.compute(), current_source.compute(), equal_nan=True
    )


def test_cross_stack_fork_preserves_pinned_geometry_and_plan(stack, tmp_path):
    """A transfer uses the frozen source graph and never consults either Stack."""
    import shutil

    from tests.stack.test_geocode import stack as stack_fixture

    _write_ifg(stack)
    source = stack.interferograms.default.sel(looks=(1, 1)).isel(
        y=slice(8, 56), x=slice(8, 120)
    )
    saved = stack.add_interferograms("source", source)
    expected = {}
    for field in ("complex", "wrapped_phase", "coherence"):
        result = getattr(saved, field).where(saved.x < 80).geocode()
        expected[field] = (result.compute(), result._faninsar_support.compute())
        assert expected[field][1].any()
    pairs = saved._faninsar_source._pinned_pairs
    assert pairs == ["20240101_20240113"]
    geometry = saved._faninsar_source._stack.evidence["record"]
    availability = saved.available("coherence").values
    stack.config.dem = ConstantDEM(5000)
    shutil.rmtree(stack.config.work_dir / "coreg")
    shutil.rmtree(stack.config.work_dir / "ifg")
    other_dir = tmp_path / "other"
    other_dir.mkdir()
    other = stack_fixture.__wrapped__(other_dir)
    other.config.dem = ConstantDEM(10000)
    imported = other.add_interferograms("cross", saved)
    reopened = ProductGroup(other.interferograms._root, "interferograms", lambda: None)[
        "cross"
    ]
    assert reopened._faninsar_source._pinned_pairs == pairs
    assert reopened._faninsar_source._stack.evidence["record"] == geometry
    np.testing.assert_array_equal(reopened.available("coherence"), availability)
    for field, (values, support) in expected.items():
        actual = getattr(reopened, field).where(reopened.x < 80).geocode()
        np.testing.assert_array_equal(actual._faninsar_support.compute(), support)
        np.testing.assert_allclose(actual.compute(), values, equal_nan=True, atol=1e-6)


def test_manual_radar_scene_geocode_reopens_with_written_support(stack):
    """Manual samples and support compose with frozen source geometry."""
    from faninsar.interferograms.readers._indexed import SceneDataset
    from tests.stack.test_p0102_manual_binding import _fill

    _write_ifg(stack)
    source = stack.scenes.default
    values = source.slc.values * np.complex64(2)
    mask = source.slc._faninsar_support.values.copy()
    mask[..., :8, :8] = False
    with stack.add_scenes("manual_geo", like=source) as writer:
        _fill(writer, "slc", values)
        _fill(writer, "valid_mask", mask)
    saved = stack.scenes.manual_geo
    assert isinstance(saved, SceneDataset)
    assert saved.sizes == source.sizes
    assert saved.dates.values.tolist() == source.dates.values.tolist()
    np.testing.assert_array_equal(saved.slc._faninsar_support, mask)
    grid = stack._geocode_destination_grid(None)
    expected = (source.slc * np.complex64(2)).where(mask).geocode(grid=grid)
    values_expected = expected.compute()
    support_expected = expected._faninsar_support.compute()
    assert support_expected.any()
    reopened = ProductGroup(stack.scenes._root, "scenes", lambda: None)["manual_geo"]
    stack.config.dem = ConstantDEM(5000)
    actual = reopened.slc.geocode(grid=grid)
    assert isinstance(reopened, SceneDataset)
    assert reopened.sizes == source.sizes
    assert reopened.dates.values.tolist() == source.dates.values.tolist()
    np.testing.assert_array_equal(actual._faninsar_support.compute(), support_expected)
    np.testing.assert_allclose(actual.compute(), values_expected, equal_nan=True)
