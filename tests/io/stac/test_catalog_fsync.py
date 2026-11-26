"""Portable catalog durability and rollback regression tests."""

from __future__ import annotations

import os
import stat
from typing import TYPE_CHECKING

import pytest

from faninsar.io.stac import catalog
from tests.io.stac.test_catalog import _index, _record

if TYPE_CHECKING:
    from pathlib import Path


def test_catalog_syncs_each_document_once_and_directories_bottom_up(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each file is synced once before its parent directory and publication."""
    index = _index(tmp_path, [_record(tmp_path, "scene-one")])
    real_fsync = os.fsync
    synced: list[tuple[int, int, int]] = []

    def record_fsync(fd: int) -> None:
        info = os.fstat(fd)
        synced.append((info.st_dev, info.st_ino, info.st_mode))
        real_fsync(fd)

    monkeypatch.setattr(catalog.os, "fsync", record_fsync)
    assert catalog.write_portable_catalog(index, work_dir=tmp_path).persisted
    paths = [tmp_path / "catalog.json", *(tmp_path / "stac").rglob("*")]
    files = [path for path in paths if path.is_file()]
    directories = [path for path in paths if path.is_dir()]
    synced_files = [(dev, ino) for dev, ino, mode in synced if stat.S_ISREG(mode)]
    assert len(synced_files) == len(files) == len(set(synced_files))
    assert set(synced_files) == {
        (path.stat().st_dev, path.stat().st_ino) for path in files
    }
    positions = {(dev, ino): i for i, (dev, ino, _) in enumerate(synced)}
    for path in directories:
        key = (path.stat().st_dev, path.stat().st_ino)
        for child in path.iterdir():
            child_key = (child.stat().st_dev, child.stat().st_ino)
            assert positions[child_key] < positions[key]


def test_catalog_sync_failure_preserves_previous_generation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A failed document fsync does not replace an existing catalog."""
    first = _index(tmp_path, [_record(tmp_path, "first")], generation="first")
    assert catalog.write_portable_catalog(first, work_dir=tmp_path).persisted
    root_before = (tmp_path / "catalog.json").read_bytes()
    marker_before = (tmp_path / "stac" / ".faninsar-stac.json").read_bytes()
    second = _index(tmp_path, [_record(tmp_path, "second")], generation="second")

    def fail_fsync(_fd: int) -> None:
        message = "injected fsync failure"
        raise OSError(message)

    monkeypatch.setattr(catalog.os, "fsync", fail_fsync)
    assert not catalog.write_portable_catalog(second, work_dir=tmp_path).persisted
    assert (tmp_path / "catalog.json").read_bytes() == root_before
    assert (tmp_path / "stac" / ".faninsar-stac.json").read_bytes() == marker_before
    assert not list(tmp_path.glob(".stac-staging-*"))


def test_tree_sync_rejects_symlink_and_non_file(tmp_path: Path) -> None:
    """The reduced-sync scan still rejects unsafe staged entries."""
    link = tmp_path / "link"
    link.symlink_to(tmp_path)
    with pytest.raises(OSError, match="symlink"):
        catalog._fsync_tree(tmp_path)
    link.unlink()
    os.mkfifo(tmp_path / "pipe")
    with pytest.raises(OSError, match="non-file"):
        catalog._fsync_tree(tmp_path)
