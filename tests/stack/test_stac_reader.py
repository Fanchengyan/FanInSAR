"""Lifetime-scoped STAC recovery for managed Stack readers (P0110)."""

from __future__ import annotations

import gc
import subprocess
import sys
import threading
import time
import weakref
from pathlib import Path
from typing import Any

import pytest

from faninsar.missions.s1 import S1Stack
from faninsar.stack import Stack
from faninsar.stack import _stac_reader as reader
from tests.stack.test_datatree_stack import _safe_paths


def _workspace(tmp_path: Path) -> Path:
    """Create a valid minimal persisted Stack identity."""
    root = tmp_path / "work"
    S1Stack.from_safes(_safe_paths(tmp_path), work_dir=root)
    return root


def _crash_after_commit(root: Path) -> None:
    """Commit a real product and terminate before its STAC publication."""
    script = """
import os
import sys
from pathlib import Path
from faninsar.io.stac import live
from faninsar.io.storage.product import publish_product

def die(*args, **kwargs):
    os._exit(23)

def write(path):
    (path / "data.bin").write_bytes(b"committed")
    return {"data": {"href": "data.bin", "type": "application/octet-stream"}}

live._append = die
publish_product(Path(sys.argv[1]) / "scenes" / "crashed", kind="scene",
                properties={"faninsar:date": "2024-01-04", "faninsar:domain": "radar"},
                write_payloads=write)
"""
    result = subprocess.run([sys.executable, "-c", script, str(root)], check=False)
    assert result.returncode == 23
    assert (root / "scenes" / "crashed" / "item.json").is_file()


def _wait_for(predicate: Any, timeout: float = 8.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.03)
    assert predicate()


def test_open_reader_recovers_dead_writer_with_owned_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A surviving reader repairs portable publication with no HTTP service."""
    root = _workspace(tmp_path)
    monkeypatch.setattr(reader, "_INTERVAL", 0.1)
    stack = Stack.open(root)
    service = stack.serve_stac(port=0, persist_catalog=True)
    service.stop()
    before = set((root / "stac" / "items").glob("*.json"))
    try:
        _crash_after_commit(root)
        _wait_for(
            lambda: len(set((root / "stac" / "items").glob("*.json")) - before) == 1
        )
    finally:
        stack.close()
    assert root.resolve() not in reader._readers


def test_open_reader_recovers_dead_writer_without_existing_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A virgin workspace gains an index after a missed first publication."""
    from faninsar.io.stac.index import build_index
    from faninsar.stack import _stac_service

    root = _workspace(tmp_path)
    monkeypatch.setattr(reader, "_INTERVAL", 0.1)
    monkeypatch.setattr(_stac_service._MetadataWatch, "start", lambda _root: None)
    stack = Stack.open(root)
    try:
        _crash_after_commit(root)
        worker = reader._readers[root.resolve()]
        _wait_for(lambda: worker.index is not None and len(worker.index.records) == 1)
        assert worker.index.generation == build_index(root).generation
        assert not (root / "catalog.json").exists()
    finally:
        stack.close()


def test_open_reader_workers_are_shared_and_gc_releases_them(tmp_path: Path) -> None:
    """Multiple opens share one worker, released by close or garbage collection."""
    root = _workspace(tmp_path)
    first = Stack.open(root)
    second = Stack.open(root)
    worker = reader._readers[root.resolve()]
    assert worker.count == 2
    first.close()
    assert worker.count == 1
    reference = weakref.ref(second)
    del second
    gc.collect()
    _wait_for(lambda: reference() is None)
    _wait_for(lambda: root.resolve() not in reader._readers)
    assert not worker.thread.is_alive()


def test_virgin_open_does_not_scan_synchronously(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An ordinary scientific open creates no STAC cache or initial scan."""
    from faninsar.io.stac import live

    root = _workspace(tmp_path)
    monkeypatch.setattr(reader, "_INTERVAL", 3600.0)
    calls = []
    original = live.reconcile

    def track(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(live, "reconcile", track)
    stack = Stack.open(root)
    try:
        assert not calls
        assert reader._readers[root.resolve()].index is None
        assert not (root / "catalog.json").exists()
    finally:
        stack.close()


def test_open_then_serve_reuses_watched_authoritative_baseline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A watched session avoids a second source traversal when serving."""
    pytest.importorskip("watchfiles")
    from faninsar.io.stac import live

    root = _workspace(tmp_path)
    live.reconcile(root)
    stack = Stack.open(root)
    try:
        assert reader.current(root) is not None
        calls = []
        original = live.reconcile

        def track(*args: Any, **kwargs: Any) -> Any:
            calls.append(1)
            return original(*args, **kwargs)

        monkeypatch.setattr(live, "reconcile", track)
        with stack.serve_stac(port=0, persist_catalog=False):
            assert not calls
    finally:
        stack.close()


def test_http_service_suppresses_duplicate_reader_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A live service handles periodic checks for all open Stack readers."""
    from faninsar.io.stac import live

    root = _workspace(tmp_path)
    monkeypatch.setattr(reader, "_INTERVAL", 0.15)
    stack = Stack.open(root)
    try:
        with stack.serve_stac(port=0, persist_catalog=False):
            calls = []
            original = live.reconcile

            def track(*args: Any, **kwargs: Any) -> Any:
                if threading.current_thread().name == "faninsar-stac-reader":
                    calls.append(1)
                return original(*args, **kwargs)

            monkeypatch.setattr(live, "reconcile", track)
            time.sleep(0.5)
            assert not calls
    finally:
        stack.close()


def test_reader_adopts_validated_fallback_when_cache_is_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A long-lived reader advances its in-memory index in cache degradation."""
    from faninsar.io.stac.index import build_index
    from faninsar.stack import _stac_service
    from tests.stack.test_stac_service import _publish_scene

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    monkeypatch.setattr(reader, "_INTERVAL", 0.1)
    monkeypatch.setattr(_stac_service._MetadataWatch, "start", lambda _root: None)
    root = _workspace(tmp_path)
    _publish_scene(root, "a", b"first")
    stack = Stack.open(root)
    try:
        worker = reader._readers[root.resolve()]
        assert worker.index is not None
        (home / ".cache").rename(home / ".cache.saved")
        (home / ".cache").write_text("unavailable")
        _publish_scene(root, "b", b"second")
        expected = build_index(root)
        _wait_for(lambda: worker.index.generation == expected.generation)
        assert worker.revision is None
    finally:
        stack.close()
