"""Canonical scene Zarr names and href-first reopen behavior."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np

from faninsar.io.storage.product import ITEM_NAME
from faninsar.io.storage.scene_store import CoregisteredSceneStore, write_scene

if TYPE_CHECKING:
    from pathlib import Path

SHAPE = (6, 8)
TAG = "f0_IW1_b0"


def _scene(tmp_path: Path, **kwargs: object) -> CoregisteredSceneStore:
    payload = np.ones(SHAPE, dtype=np.complex64)
    return write_scene(
        tmp_path / "coreg" / "20170110",
        date_id="20170110",
        reference_id="20170110",
        domain="radar",
        grid_shape=SHAPE,
        mission="sentinel1",
        units=[
            {
                "tag": TAG,
                "payload": payload,
                "row_origin": 0,
                "col_origin": 0,
                "phase_screen": np.zeros(SHAPE, dtype=np.float32),
                "valid_mask": np.ones(SHAPE, dtype=bool),
            }
        ],
        **kwargs,
    )


def test_new_scene_payload_names_are_self_describing(tmp_path: Path) -> None:
    """Every canonical payload and its recorded href share one stem rule."""
    store = _scene(tmp_path)
    item = json.loads((store.root / ITEM_NAME).read_text(encoding="utf-8"))
    assets = item["assets"]

    assert assets[TAG]["href"] == f"slc_20170110_{TAG}_radar.zarr"
    assert assets[f"{TAG}.phase"]["href"] == (f"phase_screen_20170110_{TAG}_radar.zarr")
    assert assets[f"{TAG}.valid"]["href"] == f"valid_20170110_{TAG}_radar.zarr"
    assert (store.root / assets[TAG]["href"]).is_dir()
    assert store.units[0].payload_path == store.root / assets[TAG]["href"]
    assert (
        store.units[0].phase_screen_path == store.root / assets[f"{TAG}.phase"]["href"]
    )
    assert store.units[0].valid_mask_path == store.root / assets[f"{TAG}.valid"]["href"]


def test_reopened_scene_keeps_mission_metadata_and_reads_new_names(
    tmp_path: Path,
) -> None:
    """A persisted mission survives reopen; coords/aliases do not need a session."""
    store = _scene(tmp_path)
    reopened = CoregisteredSceneStore.open(store.root)
    view = reopened.layers

    assert reopened.properties["faninsar:mission"] == "sentinel1"
    assert view.mission == "sentinel1"
    assert tuple(view.coords["swath"].values) == ("IW1",)
    assert view.attrs["aliases"] == ("bursts", "swaths")
    assert view.sel(bursts=(TAG,)).unit_tags == (TAG,)
    np.testing.assert_array_equal(reopened.read(TAG)[0], np.ones(SHAPE, np.complex64))
    np.testing.assert_array_equal(reopened.read_phase_screen(TAG), np.zeros(SHAPE))
    np.testing.assert_array_equal(reopened.read_valid_mask(TAG), np.ones(SHAPE, bool))


def test_legacy_short_names_still_read_through_recorded_hrefs(tmp_path: Path) -> None:
    """A product written with the old names remains readable and exportable."""
    store = _scene(tmp_path)
    item_path = store.root / ITEM_NAME
    item = json.loads(item_path.read_text(encoding="utf-8"))
    legacy = f"{TAG}.slc.zarr"
    (store.root / item["assets"][TAG]["href"]).rename(store.root / legacy)
    item["assets"][TAG]["href"] = legacy
    item_path.write_text(json.dumps(item), encoding="utf-8")

    reopened = CoregisteredSceneStore.open(store.root)
    np.testing.assert_array_equal(reopened.read(TAG)[0], np.ones(SHAPE, np.complex64))
    assert reopened.units[0].payload_path == reopened.root / legacy
    report = reopened.to_cog(layers="slc")
    assert report.items[0].status == "written"
