"""Recovery and incremental STAC publication tests (PROPOSAL-0110)."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

    import pytest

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
    (root / "stack.json").write_text("{}", encoding="utf-8")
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
    (root / "stack.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(live.Path, "home", lambda: tmp_path / "home")
    live.reconcile(root, _recover=False)

    def fail(*_args: Any, **_kwargs: Any) -> None:
        message = "unavailable"
        raise OSError(message)

    monkeypatch.setattr(live, "_append", fail)
    with live.publication(root / "second"):
        _scene(root, "second", 2)
    assert (root / "second" / "item.json").is_file()
