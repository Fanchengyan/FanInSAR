"""Physical burst inventory and footprint behavior for P0102."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import matplotlib.pyplot as plt
import pytest
from shapely.geometry import box

from faninsar.io.storage.scene_store import CoregisteredSceneStore
from faninsar.stack.bursts import BurstDataArray
from tests.interferograms.test_indexed_burst_regressions import (
    FIRST_ID,
    SECOND_ID,
    _scene_stack,
)

if TYPE_CHECKING:
    from pathlib import Path


def test_inventory_joins_exact_ids_and_plots_without_raster_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing footprint preserves its ID and selected labels are copyable."""
    stack = _scene_stack(tmp_path)
    from faninsar.interferograms.layers import ProductLayer

    def fail_read(*args: object, **kwargs: object) -> None:
        raise AssertionError("footprint discovery read a raster sample")

    monkeypatch.setattr(ProductLayer, "read", fail_read)
    footprints = gpd.GeoDataFrame(
        {"burst_id": [FIRST_ID], "geometry_method": ["rdr2geo_four_corners"]},
        geometry=[box(150, -34, 151, -33)],
        crs="EPSG:4326",
    )
    monkeypatch.setattr(
        CoregisteredSceneStore, "footprint", property(lambda _: footprints)
    )
    inventory = stack.bursts
    assert isinstance(inventory, BurstDataArray)
    assert inventory.bursts.values.tolist() == [FIRST_ID, SECOND_ID]
    assert inventory.sel(bursts=SECOND_ID).item() is None
    assert inventory.sel(bursts=[FIRST_ID]).item().equals(footprints.geometry.iloc[0])
    ax = inventory.plot()
    assert [text.get_text() for text in ax.texts] == [FIRST_ID]
    plt.close(ax.figure)
    assert stack.scenes.sel(bursts=FIRST_ID).bursts.item() == FIRST_ID


def test_unqualified_legacy_geometry_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Legacy unmarked geometry cannot be assumed to be source coverage."""
    stack = _scene_stack(tmp_path)
    footprints = gpd.GeoDataFrame(
        {"burst_id": [FIRST_ID]}, geometry=[box(0, 0, 1, 1)], crs="EPSG:4326"
    )
    monkeypatch.setattr(
        CoregisteredSceneStore, "footprint", property(lambda _: footprints)
    )
    assert stack.bursts.sel(bursts=FIRST_ID).item() is None


def test_corner_solves_persist_and_join_public_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real corner mapping and staging preserve IDs through public discovery."""
    from dataclasses import replace
    from types import SimpleNamespace

    import numpy as np
    from shapely.geometry import Polygon

    from faninsar.io.storage.scene_store import SceneWriter
    from faninsar.missions.s1.coregister import _stage_reference_footprint
    from faninsar.interferograms.layers import ProductLayer
    from tests.missions.s1.test_scene_burst_footprints import (
        QUAD_A,
        QUAD_B,
        _stub_rdr2geo,
        _swath,
    )
    from tests.interferograms.test_scene_collection import _stack_with_scenes
    from tests.support.scene_stores import coreg_dir

    stack = _stack_with_scenes(tmp_path)
    swath = _swath()
    units = {}
    for index, absolute_id in enumerate((111, 222)):
        tag = f"f0_IW1_b{index}"
        burst = replace(swath.bursts[index], absolute_burst_id=absolute_id)
        units[tag] = SimpleNamespace(
            tag=tag, swath="IW1", scene=SimpleNamespace(swath=swath, burst=burst)
        )
    calls = []
    stub = _stub_rdr2geo((QUAD_A, QUAD_B))

    def solve(
        model: object, azimuth: object, slant: object, dem: object, *, device: object
    ) -> object:
        calls.append(
            (np.asarray(azimuth).copy(), np.asarray(slant).copy(), dem, device)
        )
        return stub(model, azimuth, slant, dem, device=device)

    monkeypatch.setattr("faninsar.missions.s1.scene_bursts.run_rdr2geo", solve)
    with SceneWriter(
        coreg_dir(stack.config.work_dir, stack.reference),
        date_id=stack.reference,
        reference_id=stack.reference,
        domain="radar",
        grid_shape=(4, 8),
        mission="sentinel1",
        overwrite=True,
    ) as writer:
        for index, (tag, unit) in enumerate(units.items()):
            writer.add_unit(
                tag=tag,
                payload=np.ones((4, 4), dtype=np.complex64),
                row_origin=0,
                col_origin=index * 4,
                burst_id=f"IW1-{unit.scene.burst.absolute_burst_id}",
            )
        _stage_reference_footprint(writer, units)
        writer.commit()
    assert len(calls) == 1
    azimuth, slant, dem, device = calls[0]
    assert azimuth.shape == slant.shape == (8,)
    assert azimuth[0] != azimuth[4]
    assert slant[0] == slant[4] == 0
    assert dem is None and device == "cpu"

    def fail_read(*args: object, **kwargs: object) -> None:
        raise AssertionError("discovery read a raster sample")

    monkeypatch.setattr(ProductLayer, "read", fail_read)
    inventory = stack.bursts
    assert inventory.bursts.values.tolist() == ["IW1-111", "IW1-222"]
    assert inventory.sel(bursts="IW1-111").item().equals(Polygon(QUAD_A))
    assert inventory.sel(bursts="IW1-222").item().equals(Polygon(QUAD_B))
    assert inventory.sel(bursts=["IW1-222", "IW1-111"]).bursts.values.tolist() == [
        "IW1-222",
        "IW1-111",
    ]
