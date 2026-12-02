"""Reference-bound geometry and LOS layers on Stack scenes (PROPOSAL-0066)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import numpy as np
import pytest

from faninsar.core.orbit import OrbitMetadata, OrbitStateVector
from faninsar.processing.errors import InvalidProcessingStateError
from faninsar.processing.geometry.coordinates import RadarGrid
from faninsar.processing.geometry.record import radar_geometry_record

if TYPE_CHECKING:
    from pathlib import Path

    from faninsar.missions.s1 import S1Stack

from tests.support.local_stack import LocalStack

_GRID_SHAPE = (8, 16)


def _geometry_record() -> dict[str, object]:
    """Return a strict-JSON radar-geometry record on the test scene grid."""
    epoch = datetime(2024, 1, 1, tzinfo=UTC)
    vectors = tuple(
        OrbitStateVector(
            time=epoch + timedelta(seconds=float(k)),
            position_m=(7000_000.0, 0.0, 100.0 * k),
            velocity_m_s=(0.0, 7500.0, 0.0),
        )
        for k in range(40)
    )
    orbit = OrbitMetadata(reference_frame="ECFT", source="test", vectors=vectors)
    rgrid = RadarGrid(
        shape=_GRID_SHAPE,
        starting_slant_range_m=800_000.0,
        range_spacing_m=2.3,
        sensing_start=epoch,
        azimuth_time_interval_s=0.002,
        wavelength_m=0.0555,
        look_direction="right",
    )
    return radar_geometry_record(rgrid, orbit)


def _units() -> list[dict[str, object]]:
    """Two bursts side by side covering the (8, 16) common grid."""
    return [
        {
            "tag": "f0_IW1_b0",
            "payload": np.ones((8, 8), np.complex64),
            "valid_mask": np.ones((8, 8), dtype=bool),
            "row_origin": 0,
            "col_origin": 0,
        },
        {
            "tag": "f0_IW2_b0",
            "payload": np.ones((8, 8), np.complex64),
            "valid_mask": np.ones((8, 8), dtype=bool),
            "row_origin": 0,
            "col_origin": 8,
        },
    ]


def _stack_with_geometry(tmp_path: Path) -> S1Stack:
    """Build a two-date Stack whose Reference carries a radar-geometry record."""
    from faninsar import Pairs
    from faninsar.io.storage.scene_store import write_scene
    from tests.support.scene_stores import coreg_dir

    dates = ("20240101", "20240113")
    paths = []
    for date_id in dates:
        path = tmp_path / f"S1A_IW_SLC__1SDV_{date_id}T000000.SAFE"
        path.mkdir()
        paths.append(path)
    stack = LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "out",
        pairs=Pairs.from_names(["20240101_20240113"]),
        multilook=(1, 1),
    )
    reference_root = coreg_dir(stack.config.work_dir, stack.reference)
    reference = write_scene(
        reference_root,
        date_id=stack.reference,
        reference_id=stack.reference,
        domain="radar",
        units=_units(),
        grid_shape=_GRID_SHAPE,
        properties={"faninsar:radar_geometry": _geometry_record()},
    )
    write_scene(
        coreg_dir(stack.config.work_dir, "20240113"),
        date_id="20240113",
        reference_id=stack.reference,
        domain="radar",
        units=_units(),
        grid_shape=_GRID_SHAPE,
        inputs={"reference": reference.write_id},
    )
    return stack


def _item(root: Path) -> dict[str, object]:
    """Return the parsed item.json of one scene product."""
    return json.loads((root / "item.json").read_text(encoding="utf-8"))


def test_geometry_layers_materialize_lazily_with_same_write_id(
    tmp_path: Path,
) -> None:
    """First .layers read commits the six assets on the Reference item."""
    stack = _stack_with_geometry(tmp_path)
    reference_root = stack.config.work_dir / "coreg" / stack.reference
    before = _item(reference_root)
    write_id = before["properties"]["faninsar:write_id"]
    assert "latitude" not in before["assets"]

    layer = stack._scene_provider().latitude
    assert layer.shape == _GRID_SHAPE
    values = layer.values
    assert values.shape == _GRID_SHAPE
    assert np.isfinite(values).all()

    after = _item(reference_root)
    for name in (
        "latitude",
        "longitude",
        "height",
        "incidence",
        "azimuth",
        "geom_flags",
    ):
        assert name in after["assets"]
    # The augmentation preserves the scene write_id so bound secondaries do
    # not go stale.
    assert after["properties"]["faninsar:write_id"] == write_id


def test_geometry_fields_read_committed_zarr(tmp_path: Path) -> None:
    """All six committed fields read dense float64/uint8 rasters."""
    stack = _stack_with_geometry(tmp_path)
    scenes = stack._scene_provider()
    assert scenes.longitude.values.shape == _GRID_SHAPE
    assert scenes.height.values.shape == _GRID_SHAPE
    assert scenes.incidence.values.dtype == np.float64
    assert scenes.azimuth.values.dtype == np.float64
    flags = scenes.geom_flags.values
    assert flags.dtype == np.uint8
    # The toy flat DEM yields no layover or shadow lanes.
    assert np.unique(flags).tolist() == [0]
    from faninsar.io.storage.scene_geometry import (
        SCENE_GEOMETRY_VALID_MASK_ASSET,
        read_scene_geometry_valid_mask,
    )

    reference = scenes[stack.reference].store
    support = read_scene_geometry_valid_mask(reference)
    assert support.dtype == np.dtype(bool)
    assert support.shape == _GRID_SHAPE
    assert support.all()
    item = _item(reference.root)
    assert item["assets"]["latitude"]["faninsar:valid_mask"] == (
        SCENE_GEOMETRY_VALID_MASK_ASSET
    )


def test_los_layers_are_virtual_unit_vectors(tmp_path: Path) -> None:
    """los_* derive ground-to-satellite unit vectors; no asset is persisted."""
    stack = _stack_with_geometry(tmp_path)
    reference_root = stack.config.work_dir / "coreg" / stack.reference
    east = stack._scene_provider().los_east
    north = stack._scene_provider().los_north
    up = stack._scene_provider().los_up
    assert east.path is None  # virtual layer: no payload
    e, n, u = east.values, north.values, up.values
    norm = np.sqrt(e**2 + n**2 + u**2)
    finite = np.isfinite(norm)
    assert np.allclose(norm[finite], 1.0, atol=1e-6)
    # No los_* asset is written on the item.
    assets = _item(reference_root)["assets"]
    assert not any(name.startswith("los_") for name in assets)


def test_secondary_geometry_layer_raises(tmp_path: Path) -> None:
    """A secondary's geometry layer fails fast: fields are Reference-bound."""
    stack = _stack_with_geometry(tmp_path)
    secondary = stack._scene_provider()["20240113"]
    assert not secondary.store.is_reference
    with pytest.raises(InvalidProcessingStateError, match="Reference"):
        _ = secondary.latitude
    with pytest.raises(InvalidProcessingStateError, match="Reference"):
        _ = secondary.los_up


def test_los_cache_drops_on_new_collection(tmp_path: Path) -> None:
    """A fresh private scene collection does not share the LOS cache."""
    stack = _stack_with_geometry(tmp_path)
    first = stack._scene_provider()
    first_layer = first.los_up
    assert first._los_cache  # populated
    second = stack._scene_provider()
    assert second._los_cache == {}  # fresh dict per collection
    assert second.los_up is not first_layer


def test_custom_mask_rejects_layers_with_different_final_grids(
    tmp_path: Path,
) -> None:
    """One custom mask cannot silently span a bbox layer and a full-grid layer."""
    stack = _stack_with_geometry(tmp_path)
    scenes = stack._scene_provider()
    _ = scenes.incidence.values  # materialize the Reference geometry assets
    view = scenes[stack.reference].sel(units=("f0_IW1_b0",))
    assert view.slc.shape == (8, 8)
    assert view.latitude.shape == _GRID_SHAPE
    destination = tmp_path / "scene-cogs"
    with pytest.raises(ValueError, match="mask"):
        view.to_cog(
            destination,
            layers=("slc", "latitude"),
            mask=np.ones((8, 8), dtype=bool),
        )
    assert not destination.exists()


def test_verify_catches_corrupted_geometry_asset(tmp_path: Path) -> None:
    """verify_product flags a missing geometry asset, not a payload hash."""
    import json
    import shutil

    import zarr

    stack = _stack_with_geometry(tmp_path)
    reference_root = stack.config.work_dir / "coreg" / stack.reference
    _ = stack._scene_provider().incidence.values  # materialize the six assets

    from faninsar.io.storage.product import ITEM_NAME, open_product, verify_product

    item = json.loads((reference_root / ITEM_NAME).read_text(encoding="utf-8"))
    assert "file:checksum" not in item["assets"]["incidence"]
    assert verify_product(reference_root) == []
    incidence_path = open_product(reference_root).asset_path("incidence")
    array = zarr.open_array(store=str(incidence_path), mode="a")
    array[0, 0] = -999.0
    assert verify_product(reference_root) == []
    shutil.rmtree(incidence_path)
    assert "incidence" in verify_product(reference_root)
