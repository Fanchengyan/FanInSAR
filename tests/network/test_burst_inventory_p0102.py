"""Physical burst inventory and footprint behavior for P0102."""

from __future__ import annotations

from typing import TYPE_CHECKING

import geopandas as gpd
import matplotlib.pyplot as plt
import pytest
from shapely.geometry import box

from faninsar.io.storage.scene_store import CoregisteredSceneStore
from faninsar.stack.bursts import BurstDataArray
from tests.network.test_indexed_burst_regressions import (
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
    from faninsar.network.layers import ProductLayer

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
