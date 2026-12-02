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
