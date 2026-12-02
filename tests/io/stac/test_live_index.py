"""Recovery and incremental STAC publication tests (PROPOSAL-0110)."""

from __future__ import annotations

import json
import os
import stat

import pytest
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import sqlite3
    from collections.abc import Iterator
    from pathlib import Path


from faninsar.io.stac import live
from faninsar.io.stac.index import build_index


def _scene(root: Path, name: str, identity: int) -> None:
    """Write a small canonical Scene receipt."""
    path = root / name
    path.mkdir(parents=True)
    item = {
        "stac_version": "1.0.0",
        "type": "Feature",
        "id": name,
        "geometry": None,
        "properties": {
            "datetime": None,
            "faninsar:kind": "scene",
            "faninsar:date": "20200101",
            "faninsar:domain": "radar",
            "faninsar:write_id": f"{identity:026d}",
            "faninsar:inputs": {},
        },
        "assets": {},
        "links": [],
    }
    (path / "item.json").write_text(json.dumps(item), encoding="utf-8")


def test_incremental_append_matches_full_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A normal append publishes without discovering the entire tree."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "stack.json").write_text(
        json.dumps({"schema": "faninsar.stack.v1", "mission": "test", "science": {}}),
        encoding="utf-8",
    )
    _scene(root, "first", 1)
    baseline, revision = live.reconcile(root, _recover=False)
    assert revision is not None
    expected_before = build_index(root)
    assert baseline.generation == expected_before.generation
    with live.publication(root / "second"):
        _scene(root, "second", 2)
    result, next_revision = live.read_changes(root, baseline, revision)
    expected = build_index(root)
    assert result.generation == expected.generation
    assert [item.as_item() for item in result.records] == [
        item.as_item() for item in expected.records
    ]
    assert result.exclusions == expected.exclusions
    assert next_revision is not None
    assert next_revision > revision
    assert result.records[0] is baseline.records[0]


def test_publication_failure_does_not_fail_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An unavailable cache never turns a successful science write into a failure."""
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "stack.json").write_text(
        json.dumps({"schema": "faninsar.stack.v1", "mission": "test", "science": {}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    live.reconcile(root, _recover=False)

    def fail(*_args: Any, **_kwargs: Any) -> None:
        message = "unavailable"
        raise OSError(message)

    monkeypatch.setattr(live, "_append", fail)
    with live.publication(root / "second"):
        _scene(root, "second", 2)
    assert (root / "second" / "item.json").is_file()


def test_corrupt_cache_is_rebuilt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A corrupt cache is discarded and reconstructed from source metadata."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    cache = live._cache(root)
    (cache / "index.sqlite3").write_bytes(b"not sqlite")
    index, revision = live.reconcile(root, _recover=False)
    assert revision is not None
    assert index.generation == build_index(root).generation
    assert (cache / "index.sqlite3").read_bytes().startswith(b"SQLite format 3")


def test_append_does_not_discover_tree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ordinary append only reads its new receipt and cached dependencies."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "stack.json").write_text(
        json.dumps({"schema": "faninsar.stack.v1", "mission": "test", "science": {}}),
        encoding="utf-8",
    )
    _scene(root, "first", 1)
    baseline, revision = live.reconcile(root, _recover=False)
    assert revision is not None

    def fail_discovery(*_args: Any) -> None:
        message = "unexpected full discovery"
        raise AssertionError(message)

    with monkeypatch.context() as patch:
        patch.setattr(live, "_discover_snapshot", fail_discovery)
        with live.publication(root / "second"):
            _scene(root, "second", 2)
    updated, next_revision = live.read_changes(root, baseline, revision)
    assert next_revision != revision
    assert updated.generation == build_index(root).generation


def test_same_identity_rewrite_and_collision_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rewrites and duplicate identities match authoritative exclusions."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "stack.json").write_text(
        json.dumps({"schema": "faninsar.stack.v1", "mission": "test", "science": {}}),
        encoding="utf-8",
    )
    _scene(root, "first", 1)
    baseline, revision = live.reconcile(root, _recover=False)
    item_path = root / "first" / "item.json"
    with live.publication(root / "first"):
        item = json.loads(item_path.read_text(encoding="utf-8"))
        item["properties"]["faninsar:date"] = "20200102"
        item_path.write_text(json.dumps(item), encoding="utf-8")
    updated, revision = live.read_changes(root, baseline, revision)
    expected = build_index(root)
    assert updated.records[0].as_item() == expected.records[0].as_item()
    with live.publication(root / "second"):
        _scene(root, "second", 1)
    result, _ = live.read_changes(root, updated, revision)
    expected = build_index(root)
    assert result.records == expected.records
    assert result.exclusions == expected.exclusions


def test_unchanged_reconcile_preserves_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An idle reconciliation does not create a new generation or republish."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    first, revision = live.reconcile(root, _recover=False)

    def fail_publish(*_args: Any) -> None:
        message = "unchanged export was rewritten"
        raise AssertionError(message)

    monkeypatch.setattr(live, "_publish", fail_publish)
    second, next_revision = live.reconcile(root, _recover=False)
    assert next_revision == revision
    assert second is first


def test_root_discovery_rejects_unrelated_and_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only valid Stack roots are selected; nested tracks use the outer root."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    track = root / "tracks" / "track"
    track.mkdir(parents=True)
    marker = {"schema": "faninsar.stack.v1", "mission": "test", "science": {}}
    (root / "stack.json").write_text(json.dumps(marker), encoding="utf-8")
    (track / "stack.json").write_text(json.dumps(marker), encoding="utf-8")
    assert live._root(track / "scene") == root
    assert live._root(track / ".stage" / "scene") is None
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    (unrelated / "stack.json").write_text("{}", encoding="utf-8")
    assert live._root(unrelated / "scene") is None


def test_physical_asset_change_notifies_same_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed physical asset refreshes records despite stable write IDs."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    item_path = root / "first" / "item.json"
    item = json.loads(item_path.read_text(encoding="utf-8"))
    item["assets"]["data"] = {"href": "data.bin"}
    item_path.write_text(json.dumps(item), encoding="utf-8")
    asset = root / "first" / "data.bin"
    asset.write_bytes(b"old")
    first, revision = live.reconcile(root, _recover=False)
    asset.write_bytes(b"changed")
    _, new_revision = live.reconcile(root, _recover=False)
    updated, observed = live.read_changes(root, first, revision)
    assert new_revision == observed
    assert updated.generation == first.generation
    assert updated.records[0] is not first.records[0]


def test_idle_reconcile_and_read_skip_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Idle polls avoid normalization, record decoding, and database writes."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    first, revision = live.reconcile(root, _recover=False)

    def fail(*_args: Any, **_kwargs: Any) -> None:
        message = "unexpected rebuild or cache decode"
        raise AssertionError(message)

    with monkeypatch.context() as patch:
        patch.setattr(live, "_build_from_candidates", fail)
        patch.setattr(live, "_load", fail)
        current, current_revision = live.reconcile(root, _recover=False)
    assert current is first
    assert current_revision == revision
    with monkeypatch.context() as patch:
        patch.setattr(live, "_connect", fail)
        observed, observed_revision = live.read_changes(root, first, revision)
    assert observed is first
    assert observed_revision == revision


def test_owned_export_updates_when_host_cache_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A cache failure still publishes to the already-owned portable catalog."""
    from faninsar.io.stac.catalog import write_portable_catalog

    root = tmp_path / "workspace"
    root.mkdir()
    (root / "stack.json").write_text(
        json.dumps({"schema": "faninsar.stack.v1", "mission": "test", "science": {}}),
        encoding="utf-8",
    )
    _scene(root, "first", 1)
    report = write_portable_catalog(build_index(root), work_dir=root)
    assert report.persisted
    home = tmp_path / "home"
    home.mkdir()
    (home / ".cache").write_text("unavailable", encoding="utf-8")
    monkeypatch.setattr(live.Path, "home", lambda: home)
    with live.publication(root / "second"):
        _scene(root, "second", 2)
    expected = build_index(root)
    published = {path.stem for path in (root / "stac" / "items").glob("*.json")}
    assert published == {record.public_id for record in expected.records}


def test_nested_zarr_metadata_change_triggers_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nested group metadata changes are observed without reading chunks."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    item_path = root / "first" / "item.json"
    item = json.loads(item_path.read_text(encoding="utf-8"))
    item["assets"]["data"] = {"href": "data.zarr"}
    item_path.write_text(json.dumps(item), encoding="utf-8")
    store = root / "first" / "data.zarr"
    child = store / "nested"
    child.mkdir(parents=True)
    (store / ".zgroup").write_text('{"zarr_format": 2}', encoding="utf-8")
    metadata = child / ".zarray"
    metadata.write_text('{"zarr_format": 2}', encoding="utf-8")
    first, revision = live.reconcile(root, _recover=False)
    metadata.write_text('{"zarr_format": 2, "shape": [1]}', encoding="utf-8")
    _, current = live.reconcile(root, _recover=False)
    updated, observed = live.read_changes(root, first, revision)
    assert current == observed
    assert updated.generation == first.generation
    assert updated.records[0] is not first.records[0]


def test_reconcile_restores_aside_before_discovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovery restores a committed aside before building the generation."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    (root / "first").rename(root / ".first.aside-00000000000000000000000001")
    index, revision = live.reconcile(root)
    assert revision is not None
    assert (root / "first" / "item.json").is_file()
    assert index.generation == build_index(root).generation


def test_reconcile_retries_when_export_changes_during_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An intervening portable publication invalidates an older scan."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    tokens = iter(((None,), ((1, 1, 1),), ((1, 1, 1),), ((1, 1, 1),)))
    monkeypatch.setattr(live, "_export_token", lambda _root: next(tokens))
    result, revision = live.reconcile(root, _recover=False)
    assert revision is not None
    assert result.generation == build_index(root).generation


def test_reconciliation_updates_only_dirty_dependency_closure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A removed physical source retracts dependents and reuses unrelated rows."""
    import shutil

    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    _scene(root, "dependent", 2)
    _scene(root, "unrelated", 3)
    item_path = root / "dependent" / "item.json"
    item = json.loads(item_path.read_text(encoding="utf-8"))
    item["properties"]["faninsar:inputs"] = {"source": f"{1:026d}"}
    item_path.write_text(json.dumps(item), encoding="utf-8")
    first, revision = live.reconcile(root, _recover=False)
    unrelated = next(
        record for record in first.records if record.source_relative_path == "unrelated"
    )
    published: list[set[str] | None] = []
    monkeypatch.setattr(
        live, "_publish", lambda _root, _old, _new, changed: published.append(changed)
    )
    shutil.rmtree(root / "first")
    result, new_revision = live.reconcile(root, _recover=False)
    expected = build_index(root)
    assert result.generation == expected.generation
    assert result.exclusions == expected.exclusions
    assert result.records[0] is unrelated
    assert published == [
        {record.public_id for record in first.records if record is not unrelated}
    ]
    adopted, observed = live.read_changes(root, first, revision)
    assert observed == new_revision
    assert adopted.records[0] is unrelated


def test_idle_scan_reuses_unchanged_receipts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A warm pass does not reparse an unchanged canonical receipt."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    first, revision = live.reconcile(root, _recover=False)

    def fail(*_args: Any, **_kwargs: Any) -> None:
        message = "unchanged receipt was reparsed"
        raise AssertionError(message)

    monkeypatch.setattr(live, "_read_candidate", fail)
    again, next_revision = live.reconcile(root, _recover=False)
    assert again is first
    assert next_revision == revision


def test_failed_scan_does_not_publish_incomplete_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A directory access failure degrades health instead of deleting entries."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    live.reconcile(root, _recover=False)
    published: list[bool] = []
    monkeypatch.setattr(live, "_publish", lambda *_args: published.append(True))

    def fail(*_args: Any, **_kwargs: Any) -> None:
        message = "directory is unreadable"
        raise live._ScanError(message)

    monkeypatch.setattr(live, "_discover_snapshot", fail)
    _, revision = live.reconcile(root, _recover=False)
    assert revision is None
    assert not published


def test_change_feed_can_degrade_without_full_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fast request returns its prior index when the cache is missing."""
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    first = build_index(root)
    current, revision = live.read_changes(root, first, 123, fallback=False)
    assert current is first
    assert revision is None


def test_pending_scientific_intent_uses_sparse_export_delta(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A writer killed before portable work recovers with just its new Item."""
    from faninsar.io.stac.catalog import write_portable_catalog

    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    assert write_portable_catalog(build_index(root), work_dir=root).persisted
    original, _ = live.reconcile(root, _recover=False)
    with live._locked(root), live._connect(root) as db:
        db.execute("INSERT INTO intents VALUES (?)", ("second",))
    _scene(root, "second", 2)
    seen: list[set[str] | None] = []
    publish = live._publish

    def capture(_root: Path, previous: Any, index: Any, changed: Any) -> None:
        seen.append(changed)
        publish(_root, previous, index, changed)

    monkeypatch.setattr(live, "_publish", capture)
    result, revision = live.reconcile(root, _recover=False)
    assert revision is not None
    added = {record.public_id for record in result.records} - {
        record.public_id for record in original.records
    }
    assert seen == [added]
    assert {path.stem for path in (root / "stac" / "items").glob("*.json")} == {
        record.public_id for record in result.records
    }


def test_cached_zarr_inventory_tracks_nested_additions_and_removals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Cached membership detects new, changed, and removed nested metadata."""
    import shutil

    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    item_path = root / "first" / "item.json"
    item = json.loads(item_path.read_text(encoding="utf-8"))
    item["assets"]["data"] = {"href": "data.zarr"}
    item_path.write_text(json.dumps(item), encoding="utf-8")
    store = root / "first" / "data.zarr"
    group = store / "child"
    group.mkdir(parents=True)
    (store / ".zgroup").write_text('{"zarr_format": 2}', encoding="utf-8")
    first, first_revision = live.reconcile(root, _recover=False)
    unchanged, unchanged_revision = live.reconcile(root, _recover=False)
    assert unchanged is first
    assert unchanged_revision == first_revision
    marker = group / ".zarray"
    marker.write_text('{"zarr_format": 2}', encoding="utf-8")
    added, added_revision = live.reconcile(root, _recover=False)
    assert added_revision != first_revision
    marker.write_text('{"zarr_format": 2, "shape": [1]}', encoding="utf-8")
    changed, changed_revision = live.reconcile(root, _recover=False)
    assert changed_revision != added_revision
    shutil.rmtree(group)
    removed, removed_revision = live.reconcile(root, _recover=False)
    assert removed_revision != changed_revision
    assert (
        first.generation == added.generation == changed.generation == removed.generation
    )


def test_idle_scan_reuses_candidate_rows_at_unchanged_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A matching revision avoids rereading all cached SQLite rows."""
    from contextlib import contextmanager

    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    first, revision = live.reconcile(root, _recover=False)
    statements: list[str] = []
    connect = live._connect

    @contextmanager
    def traced(*args: Any, **kwargs: Any) -> Iterator[sqlite3.Connection]:
        with connect(*args, **kwargs) as db:
            db.set_trace_callback(statements.append)
            yield db

    monkeypatch.setattr(live, "_connect", traced)
    again, observed = live.reconcile(root, _recover=False)
    assert again is first
    assert observed == revision
    assert not any(
        "SELECT path,write_id,item,inputs FROM candidates" in sql for sql in statements
    )
    assert not any("SELECT path,value FROM signatures" in sql for sql in statements)


def test_replaced_database_invalidates_revision_keyed_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A replacement cache with the same revision is not trusted as the old file."""
    import shutil
    import sqlite3

    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    root = tmp_path / "workspace"
    root.mkdir()
    _scene(root, "first", 1)
    first, revision = live.reconcile(root, _recover=False)
    database = live._cache(root) / "index.sqlite3"
    replacement = database.with_name("replacement.sqlite3")
    shutil.copyfile(database, replacement)
    with sqlite3.connect(replacement) as db:
        db.execute("UPDATE candidates SET item=? WHERE path='first'", ('{"bad":true}',))
    replacement.replace(database)
    result, observed = live.reconcile(root, _recover=False)
    assert observed is not None
    assert revision is not None
    assert observed > revision
    assert result.generation == first.generation
    with sqlite3.connect(database) as db:
        item = json.loads(
            db.execute("SELECT item FROM candidates WHERE path='first'").fetchone()[0]
        )
    assert item["id"] == "first"


@pytest.mark.skipif(os.name == "nt", reason="POSIX permission bits are required")
@pytest.mark.parametrize("target", ["database", "directory", "parent"])
def test_read_only_cache_preserves_modes_and_recovers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, target: str
) -> None:
    """A user-removed write bit is never restored by cache initialization."""
    from faninsar.io.stac.catalog import write_portable_catalog

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(live.Path, "home", lambda: home)
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "stack.json").write_text(
        json.dumps({"schema": "faninsar.stack.v1", "mission": "test", "science": {}})
    )
    _scene(root, "first", 1)
    initial, revision = live.reconcile(root)
    assert revision is not None
    assert write_portable_catalog(initial, work_dir=root).persisted
    directory = live._cache(root)
    marked = {
        "database": directory / "index.sqlite3",
        "directory": directory,
        "parent": home / ".cache",
    }[target]
    readonly = 0o400 if target == "database" else 0o500
    restored = 0o600 if target == "database" else 0o700
    marked.chmod(readonly)
    try:
        with live.publication(root / "second"):
            _scene(root, "second", 2)
        fallback, degraded = live.reconcile(root, strict_fallback=True)
        assert degraded is None
        assert fallback.generation == build_index(root).generation
        assert stat.S_IMODE(marked.stat().st_mode) == readonly
        assert {p.stem for p in (root / "stac" / "items").glob("*.json")} == {
            item.public_id for item in fallback.records
        }
    finally:
        marked.chmod(restored)
    healthy, recovered_revision = live.reconcile(root, strict_fallback=True)
    assert recovered_revision is not None
    assert healthy.generation == build_index(root).generation
    assert stat.S_IMODE(marked.stat().st_mode) == restored


def test_cache_permission_tightening_does_not_add_owner_bits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing permissive cache files are made private without adding access."""
    if os.name == "nt":
        pytest.skip("POSIX permission bits are required")
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(live.Path, "home", lambda: home)
    root = tmp_path / "workspace"
    root.mkdir()
    live.reconcile(root)
    directory = live._cache(root)
    database = directory / "index.sqlite3"
    directory.chmod(0o755)
    database.chmod(0o644)
    _, revision = live.reconcile(root, strict_fallback=True)
    assert revision is not None
    assert stat.S_IMODE(directory.stat().st_mode) == 0o700
    assert stat.S_IMODE(database.stat().st_mode) == 0o600
