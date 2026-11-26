"""Readable titles for well-identified native STAC assets."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from faninsar.io.stac.render import LinkTargets, render_item
from tests.io.stac.test_catalog import _record

if TYPE_CHECKING:
    from pathlib import Path


def test_scene_unit_titles_preserve_existing_keys_hrefs_and_titles(
    tmp_path: Path,
) -> None:
    """Only qualified SLC and its named validity mask get inferred titles."""
    keys = ("f0_IW1_b0", "f0_IW1_b0.valid", "other.valid", "custom", "unknown")
    record = _record(tmp_path, "scene", assets={key: f"scene/{key}" for key in keys})
    item = record.as_item()
    assets = item["assets"]
    assets["f0_IW1_b0"]["faninsar:role"] = "slc"
    assets["f0_IW1_b0.valid"]["faninsar:role"] = "valid_mask"
    assets["other.valid"]["faninsar:role"] = "valid_mask"
    assets["custom"].update({"faninsar:role": "slc", "title": "Custom"})
    record = replace(record, item=item)
    targets = LinkTargets.for_http(base_url="http://example", view_path="/items/scene")
    rendered = render_item(record, targets)["assets"]
    assert set(rendered) == set(keys)
    assert rendered["f0_IW1_b0"]["title"] == "SLC (f0_IW1_b0)"
    assert rendered["f0_IW1_b0.valid"]["title"] == "Valid pixel mask (f0_IW1_b0)"
    assert rendered["custom"]["title"] == "Custom"
    assert "title" not in rendered["other.valid"]
    assert "title" not in rendered["unknown"]
    assert all(rendered[key]["href"] == targets.asset(record, key) for key in keys)
    assert "title" not in record.as_item()["assets"]["f0_IW1_b0"]


def test_ifg_mask_title_only_applies_to_unambiguous_asset(tmp_path: Path) -> None:
    """The IFG validity key is labeled; complex and coherence stay unchanged."""
    keys = ("valid_mask", "complex", "coherence")
    record = _record(
        tmp_path, "ifg", kind="ifg", assets={key: f"ifg/{key}" for key in keys}
    )
    targets = LinkTargets.for_http(base_url="http://example", view_path="/items/ifg")
    rendered = render_item(record, targets)["assets"]
    assert rendered["valid_mask"]["title"] == "Valid pixel mask"
    assert "title" not in rendered["complex"]
    assert "title" not in rendered["coherence"]
    assert all(rendered[key]["href"] == targets.asset(record, key) for key in keys)
