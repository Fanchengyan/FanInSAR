"""Incremental portable catalog publication and recovery (P0110)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from faninsar.io.stac import catalog

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

    from faninsar.io.stac.record import StacRecord
    from faninsar.io.stac.render import LinkTargets
from tests.io.stac.test_catalog import _index, _record


def _documents(work_dir: Path) -> dict[str, bytes]:
    paths = [work_dir / "catalog.json", *(work_dir / "stac").rglob("*.json")]
    return {
        str(path.relative_to(work_dir)): path.read_bytes()
        for path in paths
        if path.is_file()
    }


def test_delta_append_matches_full_export_and_preserves_unchanged_item(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Append only the changed Item and match a complete export."""
    first = _record(tmp_path, "one")
    second = _record(tmp_path, "two")
    previous = _index(tmp_path, [first])
    current = _index(tmp_path, [first, second], generation="generation-2")
    assert catalog.write_portable_catalog(previous, work_dir=tmp_path).persisted
    old_item = tmp_path / "stac/items/one.json"
    before = old_item.stat().st_mtime_ns
    rendered = []
    original = catalog.render_item

    def render(record: StacRecord, targets: LinkTargets) -> dict[str, Any]:
        rendered.append(record.public_id)
        return original(record, targets)

    monkeypatch.setattr(catalog, "render_item", render)
    report = catalog.publish_catalog_delta(
        previous, current, work_dir=tmp_path, changed_ids={"two"}
    )
    assert report.persisted, report.error
    assert rendered == ["two"]
    assert old_item.stat().st_mtime_ns == before
    incremental = _documents(tmp_path)
    assert catalog.write_portable_catalog(current, work_dir=tmp_path).persisted
    assert incremental == _documents(tmp_path)


def test_delta_retract_and_overwrite_match_full_export(tmp_path: Path) -> None:
    """Replace and retract obsolete Items."""
    first = _record(tmp_path, "one")
    second = _record(tmp_path, "two")
    previous = _index(tmp_path, [first, second])
    updated = _record(tmp_path, "one", write_id="new")
    current = _index(tmp_path, [updated], generation="generation-2")
    assert catalog.write_portable_catalog(previous, work_dir=tmp_path).persisted
    report = catalog.publish_catalog_delta(
        previous, current, work_dir=tmp_path, changed_ids={"one", "two"}
    )
    assert report.persisted, report.error
    assert not (tmp_path / "stac/items/two.json").exists()
    incremental = _documents(tmp_path)
    assert catalog.write_portable_catalog(current, work_dir=tmp_path).persisted
    assert incremental == _documents(tmp_path)


def test_missing_and_unowned_catalogs_are_never_created_or_adopted(
    tmp_path: Path,
) -> None:
    """Preserve missing and unowned destinations."""
    index = _index(tmp_path, [])
    result = catalog.publish_catalog_delta(
        None, index, work_dir=tmp_path, changed_ids=None
    )
    assert not result.requested
    assert result.error is None
    assert not list(tmp_path.iterdir())
    (tmp_path / "stac").mkdir()
    result = catalog.publish_catalog_delta(
        None, index, work_dir=tmp_path, changed_ids=None
    )
    assert not result.persisted
    assert result.error
    assert not (tmp_path / "catalog.json").exists()


def test_interrupted_delta_is_recovered_and_orphans_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reconcile after interruption and remove orphan files."""
    first = _record(tmp_path, "one")
    second = _record(tmp_path, "two")
    previous = _index(tmp_path, [first])
    current = _index(tmp_path, [first, second], generation="generation-2")
    assert catalog.write_portable_catalog(previous, work_dir=tmp_path).persisted
    original = catalog._atomic_document

    def fail_navigation(
        root: Path, path: Path, document: dict[str, Any], **kwargs: Any
    ) -> None:
        if path.name == "scenes.json":
            message = "simulated interruption"
            raise OSError(message)
        original(root, path, document, **kwargs)

    monkeypatch.setattr(catalog, "_atomic_document", fail_navigation)
    result = catalog.publish_catalog_delta(
        previous, current, work_dir=tmp_path, changed_ids={"two"}
    )
    assert not result.persisted
    assert result.error
    monkeypatch.setattr(catalog, "_atomic_document", original)
    orphan = tmp_path / "stac/items/orphan.json"
    orphan.write_text("{}")
    result = catalog.publish_catalog_delta(
        previous, current, work_dir=tmp_path, changed_ids=set()
    )
    assert result.persisted, result.error
    assert not orphan.exists()
    incremental = _documents(tmp_path)
    assert catalog.write_portable_catalog(current, work_dir=tmp_path).persisted
    assert incremental == _documents(tmp_path)


def test_symlinked_destination_is_rejected(tmp_path: Path) -> None:
    """Refuse a symlink to an external directory."""
    first = _record(tmp_path, "one")
    previous = _index(tmp_path, [first])
    assert catalog.write_portable_catalog(previous, work_dir=tmp_path).persisted
    outside = tmp_path / "outside"
    outside.mkdir()
    items = tmp_path / "stac/items"
    for path in items.iterdir():
        path.unlink()
    items.rmdir()
    items.symlink_to(outside, target_is_directory=True)
    result = catalog.publish_catalog_delta(
        previous, previous, work_dir=tmp_path, changed_ids={"one"}
    )
    assert not result.persisted
    assert result.error
    assert not list(outside.iterdir())


def test_unrelated_large_collection_is_not_rendered_on_scene_append(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Do not rebuild thousands of unrelated Collection member links."""
    from dataclasses import replace

    base = _record(
        tmp_path,
        "ifg-0",
        family="interferograms",
        kind="ifg",
        bbox=(0.0, 0.0, 1.0, 1.0),
    )
    records = [replace(base, public_id=f"ifg-{number}") for number in range(8110)]
    previous = _index(tmp_path, records)
    scene = _record(tmp_path, "scene")
    current = _index(tmp_path, [*records, scene], generation="generation-2")
    original_write = catalog._write_document

    def skip_leaves(path: Path, document: dict[str, Any]) -> None:
        if path.parent.name != "items":
            original_write(path, document)

    monkeypatch.setattr(catalog, "_write_document", skip_leaves)
    assert catalog.write_portable_catalog(previous, work_dir=tmp_path).persisted
    monkeypatch.setattr(catalog, "_write_document", original_write)
    seen: list[str] = []
    original_title = catalog.browse.item_title

    def count_title(record: StacRecord) -> str:
        seen.append(record.public_id)
        return original_title(record)

    monkeypatch.setattr(catalog.browse, "item_title", count_title)
    result = catalog.publish_catalog_delta(
        previous, current, work_dir=tmp_path, changed_ids={"scene"}
    )
    assert result.persisted, result.error
    assert not any(identifier.startswith("ifg-") for identifier in seen)


def test_coordinate_branch_transition_matches_full_export(tmp_path: Path) -> None:
    """Update unchanged families when their navigation parent changes."""
    from dataclasses import replace

    geo = _record(tmp_path, "geo", bbox=(0.0, 0.0, 1.0, 1.0))
    radar = _record(tmp_path, "radar", family="interferograms")
    radar_item = dict(radar.item)
    radar_item["properties"] = {**radar.item["properties"], "faninsar:domain": "radar"}
    radar = replace(radar, item=radar_item)
    previous = _index(tmp_path, [geo])
    current = _index(tmp_path, [geo, radar], generation="generation-2")
    assert catalog.write_portable_catalog(previous, work_dir=tmp_path).persisted
    result = catalog.publish_catalog_delta(
        previous, current, work_dir=tmp_path, changed_ids={"radar"}
    )
    assert result.persisted, result.error
    incremental = _documents(tmp_path)
    assert catalog.write_portable_catalog(current, work_dir=tmp_path).persisted
    assert incremental == _documents(tmp_path)
