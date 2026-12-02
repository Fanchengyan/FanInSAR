"""Recoverable host-local publication of committed STAC metadata (P0110)."""

# ruff: noqa: TRY003, EM101, EM102, TRY301

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import stat
import threading
import time
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from faninsar.io.stac.index import (
    _PRUNED_DIRECTORY_NAMES,
    IndexExclusion,
    StacIndex,
    _asset_directory_names,
    _build_collections,
    _build_from_candidates,
    _Candidate,
    _generation,
    _read_candidate,
    _timestamp,
    build_index,
)
from faninsar.io.stac.normalize import normalize_product
from faninsar.io.stac.record import StacNormalizationError, StacRecord, TemporalCoverage
from faninsar.io.storage._locking import (
    file_lock,
    is_reparse_point,
    owned_by_current_user,
)
from faninsar.io.storage.product import ITEM_NAME, Product
from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

logger = setup_logger(__name__)
_sessions: set[Path] = set()
_indexes: dict[Path, tuple[StacIndex, int]] = {}
_session_lock = threading.RLock()
_receipts: dict[
    Path, dict[str, tuple[tuple[int, ...], _Candidate | IndexExclusion]]
] = {}


class _CacheVersionError(ValueError):
    """A disposable cache was created with an incompatible schema."""


class _ScanError(OSError):
    """An incomplete metadata scan must not be published as authoritative."""


def _cache(root: Path) -> Path:
    """Return a private, location-keyed cache directory."""
    cache_home = Path.home() / ".cache"
    if cache_home.is_symlink() or (
        cache_home.exists() and is_reparse_point(cache_home.lstat())
    ):
        raise OSError(f"refusing symlinked cache directory: {cache_home}")
    if (
        os.name != "nt"
        and cache_home.is_dir()
        and stat.S_IMODE(cache_home.stat().st_mode) & 0o700 != 0o700
    ):
        raise PermissionError(f"read-only STAC cache parent: {cache_home}")
    base = cache_home / "faninsar" / "stac-live"
    for directory in (base.parent, base):
        if directory.is_symlink():
            raise OSError(f"refusing symlinked STAC cache: {directory}")
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if (
            not directory.is_dir()
            or is_reparse_point(directory.lstat())
            or not owned_by_current_user(directory.stat())
        ):
            raise OSError(f"untrusted STAC cache: {directory}")
        if os.name != "nt":
            mode = stat.S_IMODE(directory.stat().st_mode)
            if mode & 0o700 != 0o700:
                raise PermissionError(f"read-only STAC cache directory: {directory}")
            if mode & 0o077:
                directory.chmod(mode & 0o700)
    key = hashlib.sha256(os.fsencode(str(root))).hexdigest()
    directory = base / key
    if directory.is_symlink():
        raise OSError(f"refusing symlinked STAC cache: {directory}")
    directory.mkdir(mode=0o700, exist_ok=True)
    if is_reparse_point(directory.lstat()) or not owned_by_current_user(
        directory.stat()
    ):
        raise OSError(f"untrusted STAC cache: {directory}")
    if os.name != "nt":
        mode = stat.S_IMODE(directory.stat().st_mode)
        if mode & 0o700 != 0o700:
            raise PermissionError(f"read-only STAC cache directory: {directory}")
        if mode & 0o077:
            directory.chmod(mode & 0o700)
    return directory


def _owned_export(root: Path) -> bool:
    """Identify a complete owned export before taking its workspace lock."""
    from faninsar.io.stac.catalog import _has_owner_marker

    catalog = root / "catalog.json"
    stac = root / "stac"
    marker = stac / ".faninsar-stac.json"
    return (
        not catalog.is_symlink()
        and catalog.is_file()
        and not stac.is_symlink()
        and stac.is_dir()
        and not marker.is_symlink()
        and marker.is_file()
        and _has_owner_marker(catalog)
        and _has_owner_marker(marker)
    )


def _export_token(root: Path) -> tuple[tuple[int, int, int] | None, ...]:
    """Return replace-sensitive identities for the owned export fence."""
    identities = []
    for path in (root / "catalog.json", root / "stac" / ".faninsar-stac.json"):
        try:
            info = path.lstat()
            identities.append((info.st_ino, info.st_size, info.st_mtime_ns))
        except FileNotFoundError:
            identities.append(None)
    return tuple(identities)


@contextmanager
def _export_lock(root: Path) -> Iterator[None]:
    """Serialize owned portable publication without relying on host cache."""
    from faninsar.io.storage._locking import target_lock

    with target_lock(root / ".stac-publication"):
        yield


@contextmanager
def _locked(root: Path) -> Iterator[None]:
    """Serialize publishers with one shared lock when an export is enabled."""
    with ExitStack() as stack:
        if _owned_export(root):
            stack.enter_context(_export_lock(root))
        stack.enter_context(file_lock(_cache(root) / "publisher.lock"))
        yield


@contextmanager
def _connect(root: Path) -> Iterator[sqlite3.Connection]:
    """Open the versioned disposable local cache."""
    path = _cache(root) / "index.sqlite3"
    if path.is_symlink():
        raise OSError(f"refusing symlinked STAC database: {path}")
    try:
        descriptor = os.open(
            path,
            os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
    except FileExistsError:
        pass
    else:
        os.close(descriptor)
    if os.name != "nt":
        mode = stat.S_IMODE(path.stat().st_mode)
        if mode & 0o600 != 0o600:
            raise PermissionError(f"read-only STAC cache database: {path}")
        if mode & 0o077:
            path.chmod(mode & 0o600)
    db = sqlite3.connect(path, timeout=30)
    try:
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version not in (0, 1):
            raise _CacheVersionError(f"unsupported STAC cache version: {version}")
        db.executescript("""
            CREATE TABLE IF NOT EXISTS metadata
                (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS candidates
                (path TEXT PRIMARY KEY, write_id TEXT, item TEXT, inputs TEXT);
            CREATE TABLE IF NOT EXISTS dependencies
                (path TEXT NOT NULL, write_id TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS signatures
                (path TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS dependency_write_id ON dependencies(write_id);
            CREATE INDEX IF NOT EXISTS candidate_write_id ON candidates(write_id);
            CREATE TABLE IF NOT EXISTS records
                (id TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS exclusions
                (path TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS changes
                (revision INTEGER NOT NULL, id TEXT NOT NULL, value TEXT,
                 PRIMARY KEY(revision, id));
            CREATE TABLE IF NOT EXISTS intents (path TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS revisions (revision INTEGER PRIMARY KEY);
            PRAGMA user_version=1;
        """)
    except BaseException:
        db.close()
        raise
    try:
        with db:
            yield db
    finally:
        db.close()


@contextmanager
def _connect_read_only(root: Path) -> Iterator[sqlite3.Connection]:
    """Open an existing cache without schema changes or workspace writes."""
    key = hashlib.sha256(os.fsencode(str(root))).hexdigest()
    path = Path.home() / ".cache" / "faninsar" / "stac-live" / key / "index.sqlite3"
    identity = path.lstat()
    if stat.S_ISLNK(identity.st_mode) or is_reparse_point(identity):
        raise OSError(f"refusing symlinked STAC database: {path}")
    if os.name != "nt" and not stat.S_IMODE(identity.st_mode) & 0o200:
        raise PermissionError(f"read-only STAC cache database: {path}")
    db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=30)
    try:
        if db.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise _CacheVersionError("unsupported STAC cache version")
        yield db
    finally:
        db.close()


def _pack(record: StacRecord) -> str:
    """Serialize a normalized record using strict JSON only."""
    return json.dumps(
        {
            "id": record.public_id,
            "write_id": record.write_id,
            "kind": record.kind,
            "family": record.family,
            "path": record.source_relative_path,
            "start": record.temporal.start.isoformat(),
            "end": record.temporal.end.isoformat(),
            "precision": record.temporal.precision,
            "bbox": record.bbox,
            "item": record.as_item(),
            "assets": {key: str(value) for key, value in record.asset_paths.items()},
        },
        allow_nan=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def _unpack(root: Path, value: str) -> StacRecord:
    """Restore a strict-JSON record, rejecting paths outside the workspace."""
    data = json.loads(value)
    product = root / data["path"]
    if product.resolve() != product or not product.is_relative_to(root):
        raise ValueError("unsafe cached product path")
    assets = {key: Path(path) for key, path in data["assets"].items()}
    if any(path.parent != product for path in assets.values()):
        raise ValueError("unsafe cached asset path")
    bbox = data["bbox"]
    return StacRecord(
        data["id"],
        data["write_id"],
        data["kind"],
        data["family"],
        product / "item.json",
        data["path"],
        None,
        TemporalCoverage(
            datetime.fromisoformat(data["start"]),
            datetime.fromisoformat(data["end"]),
            data["precision"],
        ),
        tuple(bbox) if bbox is not None else None,
        data["item"],
        assets,
    )


def _assemble(
    root: Path, records: list[StacRecord], exclusions: list[IndexExclusion]
) -> StacIndex:
    """Derive deterministic collections and generation from record values."""
    records.sort(key=lambda record: record.public_id)
    collections = _build_collections(records)
    families = {entry.family: entry.collection_id for entry in collections}
    records = [
        replace(record, collection_id=collection_id)
        if record.collection_id != collection_id
        else record
        for record in records
        for collection_id in [
            families.get(record.family) if record.bbox is not None else None
        ]
    ]
    exclusions.sort(
        key=lambda item: (item.source_relative_path, item.reason, item.detail)
    )
    return StacIndex(
        _generation(records),
        _timestamp(datetime.now(UTC)),
        root,
        tuple(records),
        collections,
        tuple(exclusions),
    )


def _load(root: Path, db: sqlite3.Connection) -> StacIndex:
    """Load one consistent cached generation."""
    records = [
        _unpack(root, value) for (value,) in db.execute("SELECT value FROM records")
    ]
    exclusions = [
        IndexExclusion(**json.loads(value))
        for (value,) in db.execute("SELECT value FROM exclusions")
    ]
    return _assemble(root, records, exclusions)


def _revision(db: sqlite3.Connection) -> int:
    row = db.execute("SELECT value FROM metadata WHERE key='revision'").fetchone()
    return int(row[0]) if row else 0


def _discover_snapshot(
    root: Path, *, recover: bool = False
) -> list[_Candidate | IndexExclusion]:
    """Discover receipts and recover interrupted switches in one metadata walk."""
    from faninsar.io.storage._locking import target_lock
    from faninsar.io.storage.product import _restore_aside_if_missing, is_write_id

    found: list[_Candidate | IndexExclusion] = []
    previous = _receipts.get(root, {})
    current: dict[str, tuple[tuple[int, ...], _Candidate | IndexExclusion]] = {}
    pending: list[tuple[Path, frozenset[str]]] = [(root, frozenset())]
    while pending:
        directory, pruned = pending.pop()
        try:
            with os.scandir(directory) as scan:
                entries = sorted(scan, key=lambda entry: entry.name)
        except OSError as error:
            raise _ScanError(f"cannot scan {directory}: {error}") from error
        restored = False
        if recover:
            for entry in entries:
                if not entry.name.startswith(".") or ".aside-" not in entry.name:
                    continue
                name, _, identity = entry.name[1:].rpartition(".aside-")
                if name and is_write_id(identity) and not entry.is_symlink():
                    target = directory / name
                    with target_lock(target):
                        missing = not target.exists() and not target.is_symlink()
                        _restore_aside_if_missing(target)
                        restored |= missing and target.exists()
        if restored:
            try:
                with os.scandir(directory) as scan:
                    entries = sorted(scan, key=lambda entry: entry.name)
            except OSError as error:
                raise _ScanError(f"cannot scan {directory}: {error}") from error
        for entry in entries:
            if (
                entry.name.startswith(".")
                or entry.name in _PRUNED_DIRECTORY_NAMES
                or entry.name in pruned
            ):
                continue
            try:
                if not entry.is_dir(follow_symlinks=False):
                    continue
            except OSError as error:
                raise _ScanError(f"cannot inspect {entry.path}: {error}") from error
            path = Path(entry.path)
            item_path = path / ITEM_NAME
            try:
                stat = item_path.lstat()
            except FileNotFoundError:
                pending.append((path, frozenset()))
                continue
            except OSError as error:
                raise _ScanError(f"cannot inspect {item_path}: {error}") from error
            identity = (
                stat.st_dev,
                stat.st_ino,
                stat.st_size,
                stat.st_mtime_ns,
                stat.st_ctime_ns,
                stat.st_mode,
            )
            relative = path.relative_to(root).as_posix()
            cached = previous.get(relative)
            if cached is not None and cached[0] == identity:
                candidate = cached[1]
            else:
                candidate = _read_candidate(path, root)
                try:
                    after = item_path.lstat()
                except OSError as error:
                    raise _ScanError(
                        f"receipt changed during scan: {item_path}"
                    ) from error
                if identity != (
                    after.st_dev,
                    after.st_ino,
                    after.st_size,
                    after.st_mtime_ns,
                    after.st_ctime_ns,
                    after.st_mode,
                ):
                    raise _ScanError(f"receipt changed during scan: {item_path}")
            current[relative] = (identity, candidate)
            found.append(candidate)
            if isinstance(candidate, IndexExclusion):
                names = _asset_directory_names(item_path)
            else:
                names = frozenset(
                    href
                    for asset in candidate.product.item["assets"].values()
                    if isinstance(asset, dict)
                    for href in [asset.get("href")]
                    if isinstance(href, str)
                    and href
                    and Path(href).name == href
                    and href not in {".", "..", ITEM_NAME}
                )
            pending.append((path, names))
    _receipts[root] = current
    return sorted(found, key=lambda candidate: candidate.source_relative_path)


_ZARR_MARKERS = ("zarr.json", ".zarray", ".zattrs", ".zgroup")


# Directory membership is reusable only while the directory identity is stable.
_zarr_nodes: dict[
    Path, tuple[tuple[int, ...], tuple[str, ...], tuple[str, ...], int]
] = {}
_zarr_types: dict[Path, tuple[tuple[int, ...], bool]] = {}


def _identity(info: os.stat_result) -> tuple[int, ...]:
    """Return a replacement- and mutation-sensitive filesystem identity."""
    return (
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
        info.st_mode,
    )


def _stat_metadata(path: Path) -> tuple[int, ...] | None:
    """Inspect metadata without following links or hiding access errors."""
    try:
        return _identity(path.lstat())
    except FileNotFoundError:
        return None
    except OSError as error:
        raise _ScanError(f"cannot inspect metadata {path}: {error}") from error


def _has_zarr_marker(path: Path, identity: tuple[int, ...]) -> bool:
    """Reuse group membership only while its directory identity is unchanged."""
    cached = _zarr_types.get(path)
    if cached is not None and cached[0] == identity:
        return cached[1]
    found = False
    for name in _ZARR_MARKERS:
        marker = _stat_metadata(path / name)
        found |= marker is not None and stat.S_ISREG(marker[-1])
    _zarr_types[path] = (identity, found)
    return found


def _zarr_metadata_paths(
    root: Path, identity: tuple[int, ...]
) -> list[tuple[str, tuple[int, ...] | None]]:
    """Fingerprint bounded Zarr metadata using identity-validated directory caches."""
    metadata: list[tuple[str, tuple[int, ...] | None]] = []
    pending = [(root, identity)]
    visited = 0
    entry_count = 0
    while pending:
        directory, directory_identity = pending.pop()
        visited += 1
        if visited > 100_000:
            raise _ScanError("Zarr metadata inventory exceeded 100000 directories")
        metadata.append((str(directory), directory_identity))
        cached = _zarr_nodes.get(directory)
        if cached is None or cached[0] != directory_identity:
            try:
                with os.scandir(directory) as scan:
                    entries = list(scan)
                markers = tuple(
                    sorted(
                        entry.name for entry in entries if entry.name in _ZARR_MARKERS
                    )
                )
                children = tuple(
                    sorted(
                        entry.name
                        for entry in entries
                        if not entry.name.startswith(".")
                        and entry.is_dir(follow_symlinks=False)
                    )
                )
            except OSError as error:
                raise _ScanError(
                    f"cannot scan Zarr metadata {directory}: {error}"
                ) from error
            if _stat_metadata(directory) != directory_identity:
                raise _ScanError(f"Zarr metadata changed during scan: {directory}")
            cached = (directory_identity, markers, children, len(entries))
            _zarr_nodes[directory] = cached
        entry_count += cached[3]
        if entry_count > 100_000:
            raise _ScanError("Zarr metadata inventory exceeded 100000 entries")
        for marker in cached[1]:
            path = directory / marker
            metadata.append((str(path), _stat_metadata(path)))
        for child_name in cached[2]:
            child = directory / child_name
            child_identity = _stat_metadata(child)
            metadata.append((str(child), child_identity))
            if (
                child_identity is not None
                and stat.S_ISDIR(child_identity[-1])
                and _has_zarr_marker(child, child_identity)
            ):
                pending.append((child, child_identity))
    return sorted(metadata)


def _signature(candidate: _Candidate | IndexExclusion, root: Path) -> str:
    """Fingerprint receipt and asset metadata without reading raster payloads."""
    path = root / candidate.source_relative_path
    item_path = path / ITEM_NAME
    cached_receipt = _receipts.get(root, {}).get(candidate.source_relative_path)
    item_identity = (
        cached_receipt[0]
        if cached_receipt and cached_receipt[1] is candidate
        else _stat_metadata(item_path)
    )
    entries: list[tuple[str, tuple[int, ...] | None]] = [
        (str(item_path), item_identity)
    ]
    if not isinstance(candidate, IndexExclusion):
        for asset in candidate.product.item.get("assets", {}).values():
            if not isinstance(asset, dict):
                continue
            href = asset.get("href")
            if not isinstance(href, str) or Path(href).name != href:
                continue
            asset_path = path / href
            asset_identity = _stat_metadata(asset_path)
            entries.append((str(asset_path), asset_identity))
            if (
                asset_identity is not None
                and stat.S_ISDIR(asset_identity[-1])
                and _has_zarr_marker(asset_path, asset_identity)
            ):
                entries.extend(_zarr_metadata_paths(asset_path, asset_identity))
    return hashlib.sha256(repr(entries).encode()).hexdigest()


_candidate_rows_cache: dict[
    Path,
    dict[
        str,
        tuple[_Candidate | IndexExclusion, tuple[str | None, str | None, str | None]],
    ],
] = {}


_source_snapshots: dict[
    Path,
    tuple[
        int,
        tuple[int, int],
        dict[str, tuple[str | None, str | None, str | None]],
        dict[str, str],
    ],
] = {}


def _candidate_rows(
    root: Path, candidates: list[_Candidate | IndexExclusion]
) -> dict[str, tuple[str | None, str | None, str | None]]:
    """Reuse serialized rows for unchanged, identity-validated receipts."""
    old = _candidate_rows_cache.get(root, {})
    updated = {}
    rows = {}
    for candidate in candidates:
        path = candidate.source_relative_path
        cached = old.get(path)
        if cached is not None and cached[0] is candidate:
            row = cached[1]
        elif isinstance(candidate, IndexExclusion):
            row = (None, None, None)
        else:
            row = (
                candidate.write_id,
                json.dumps(candidate.product.item, allow_nan=False),
                json.dumps(candidate.inputs),
            )
        updated[path] = (candidate, row)
        rows[path] = row
    _candidate_rows_cache[root] = updated
    return rows


def _affected_paths(
    old: dict[str, tuple[str | None, str | None, str | None]],
    new: dict[str, tuple[str | None, str | None, str | None]],
    old_signatures: dict[str, str],
    signatures: dict[str, str],
) -> set[str]:
    """Find changed candidates and their transitive physical dependents."""
    paths = old.keys() | new.keys()
    affected = {
        path
        for path in paths
        if old.get(path) != new.get(path)
        or old_signatures.get(path) != signatures.get(path)
    }
    owners: dict[str, set[str]] = {}
    dependents: dict[str, set[str]] = {}
    for rows in (old, new):
        for path, (write_id, _, inputs) in rows.items():
            if write_id:
                owners.setdefault(write_id, set()).add(path)
            if inputs:
                for identity in json.loads(inputs).values():
                    dependents.setdefault(identity, set()).add(path)
    pending = list(affected)
    while pending:
        path = pending.pop()
        for rows in (old, new):
            identity = rows.get(path, (None, None, None))[0]
            if identity is None:
                continue
            for related in owners.get(identity, set()) | dependents.get(
                identity, set()
            ):
                if related not in affected:
                    affected.add(related)
                    pending.append(related)
    return affected


def _changed_ids(
    previous: StacIndex | None, index: StacIndex, dirty: set[str]
) -> set[str] | None:
    """Identify changed public rows, including identical-identity source rewrites."""
    if previous is None:
        return None
    old = {record.public_id: record for record in previous.records}
    new = {record.public_id: record for record in index.records}
    return {
        key
        for key in old.keys() | new.keys()
        if key not in old
        or key not in new
        or old[key] != new[key]
        or new[key].source_relative_path in dirty
    }


def _store(
    db: sqlite3.Connection,
    index: StacIndex,
    *,
    candidates: list[_Candidate | IndexExclusion] | None = None,
    signatures: dict[str, str] | None = None,
    changed_ids: set[str] | None = None,
    dirty_paths: set[str] | None = None,
) -> int:
    """Store an authoritative generation and its change log."""
    new = {record.public_id: record for record in index.records}
    revision = max(_revision(db) + 1, time.time_ns())
    if changed_ids is None:
        changed_ids = set(new) | {
            key for (key,) in db.execute("SELECT id FROM records")
        }
    for key in changed_ids:
        record = new.get(key)
        value = _pack(record) if record is not None else None
        db.execute("INSERT INTO changes VALUES (?,?,?)", (revision, key, value))
        if value is None:
            db.execute("DELETE FROM records WHERE id=?", (key,))
        else:
            db.execute("INSERT OR REPLACE INTO records VALUES (?,?)", (key, value))
    db.execute("DELETE FROM exclusions")
    db.executemany(
        "INSERT INTO exclusions VALUES (?,?)",
        [
            (
                item.source_relative_path,
                json.dumps(
                    {
                        "source_relative_path": item.source_relative_path,
                        "reason": item.reason,
                        "detail": item.detail,
                    }
                ),
            )
            for item in index.exclusions
        ],
    )
    db.execute(
        "INSERT OR REPLACE INTO metadata VALUES ('revision',?)", (str(revision),)
    )
    db.execute("INSERT INTO revisions VALUES (?)", (revision,))
    if candidates is not None:
        by_path = {
            candidate.source_relative_path: candidate for candidate in candidates
        }
        paths = (
            set(by_path)
            | {path for (path,) in db.execute("SELECT path FROM candidates")}
            if dirty_paths is None
            else dirty_paths
        )
        for path in paths:
            db.execute("DELETE FROM candidates WHERE path=?", (path,))
            db.execute("DELETE FROM dependencies WHERE path=?", (path,))
            db.execute("DELETE FROM signatures WHERE path=?", (path,))
            candidate = by_path.get(path)
            if candidate is None:
                continue
            if signatures is not None:
                db.execute(
                    "INSERT INTO signatures VALUES (?,?)", (path, signatures[path])
                )
            if isinstance(candidate, IndexExclusion):
                db.execute(
                    "INSERT INTO candidates VALUES (?,?,?,?)", (path, None, None, None)
                )
            else:
                db.executemany(
                    "INSERT INTO dependencies VALUES (?,?)",
                    [(path, value) for value in candidate.inputs.values()],
                )
                db.execute(
                    "INSERT INTO candidates VALUES (?,?,?,?)",
                    (
                        path,
                        candidate.write_id,
                        json.dumps(candidate.product.item, allow_nan=False),
                        json.dumps(candidate.inputs),
                    ),
                )
    return revision


def _publish(
    root: Path, previous: StacIndex | None, index: StacIndex, changed: set[str] | None
) -> None:
    """Update a previously owned portable export, if present."""
    from faninsar.io.stac.catalog import publish_catalog_delta

    report = publish_catalog_delta(previous, index, work_dir=root, changed_ids=changed)
    if report.error:
        raise OSError(report.error)


def _degraded_index(root: Path, builder: Callable[[Path], StacIndex]) -> StacIndex:
    """Publish a validated owned export if the disposable cache is unavailable."""
    try:
        return _validated_degraded_index(root, builder, recover=False)
    except Exception as error:
        logger.warning("portable STAC fallback degraded for %s: %s", root, error)
        return builder(root)


def _validated_degraded_index(
    root: Path, builder: Callable[[Path], StacIndex], *, recover: bool
) -> StacIndex:
    """Build a stable metadata snapshot and publish it, or raise on failure."""
    if recover:
        # Recover target switches before the export lock to preserve lock order.
        _discover_snapshot(root, recover=True)
    with ExitStack() as stack:
        if _owned_export(root):
            stack.enter_context(_export_lock(root))
        first = _discover_snapshot(root)
        first_rows = _candidate_rows(root, first)
        first_signatures = {
            candidate.source_relative_path: _signature(candidate, root)
            for candidate in first
        }
        second = _discover_snapshot(root)
        second_rows = _candidate_rows(root, second)
        second_signatures = {
            candidate.source_relative_path: _signature(candidate, root)
            for candidate in second
        }
        first_exclusions = [item for item in first if isinstance(item, IndexExclusion)]
        second_exclusions = [
            item for item in second if isinstance(item, IndexExclusion)
        ]
        if (
            first_rows != second_rows
            or first_signatures != second_signatures
            or first_exclusions != second_exclusions
        ):
            raise _ScanError("canonical metadata changed during fallback scan")
        index = (
            _build_from_candidates(root, second)
            if builder is build_index
            else builder(root)
        )
        if _owned_export(root):
            _publish(root, None, index, None)
        return index


def reconcile(
    root: Path,
    *,
    builder: Callable[[Path], StacIndex] = build_index,
    _recover: bool = True,
    _repair: bool = True,
    strict_fallback: bool = False,
) -> tuple[StacIndex, int | None]:
    """Rebuild from canonical metadata and repair disposable publication state.

    Returns an authoritative in-memory index even if the local cache is unavailable.
    """
    root = Path(root).expanduser().resolve()
    try:
        for _attempt in range(4):
            with _locked(root), _connect(root) as db:
                before_revision = _revision(db)
                before_export = _export_token(root)
                before_intents = {
                    path for (path,) in db.execute("SELECT path FROM intents")
                }
            if _recover:
                from faninsar.io.storage._locking import target_lock

                for path in sorted(before_intents):
                    target = root / path
                    if target.parent.is_dir() and target.resolve().is_relative_to(root):
                        with target_lock(target):
                            pass
            candidates = _discover_snapshot(root, recover=_recover)
            candidate_rows = _candidate_rows(root, candidates)
            signatures = {
                candidate.source_relative_path: _signature(candidate, root)
                for candidate in candidates
            }
            with _locked(root), _connect(root) as db:
                current_intents = {
                    path for (path,) in db.execute("SELECT path FROM intents")
                }
                if (
                    _revision(db) != before_revision
                    or current_intents != before_intents
                    or _export_token(root) != before_export
                ):
                    continue
                revision = _revision(db)
                db_path = Path(db.execute("PRAGMA database_list").fetchone()[2])
                db_stat = db_path.lstat()
                db_identity = (db_stat.st_dev, db_stat.st_ino)
                source_snapshot = _source_snapshots.get(root)
                if (
                    source_snapshot is not None
                    and source_snapshot[0] == revision
                    and source_snapshot[1] == db_identity
                ):
                    stored_candidates, old_signatures = source_snapshot[2:]
                else:
                    stored_candidates = {
                        path: (write_id, item, inputs)
                        for path, write_id, item, inputs in db.execute(
                            "SELECT path,write_id,item,inputs FROM candidates"
                        )
                    }
                    old_signatures = dict(
                        db.execute("SELECT path,value FROM signatures")
                    )
                metadata_changed = signatures != old_signatures
                pending = db.execute("SELECT 1 FROM intents LIMIT 1").fetchone()
                portable_pending = (
                    root / "stac" / ".faninsar-stac-pending.json"
                ).exists()
                cached = _indexes.get(root)
                if (
                    builder is build_index
                    and cached
                    and cached[1] == revision
                    and not metadata_changed
                    and candidate_rows == stored_candidates
                    and not pending
                    and not portable_pending
                ):
                    return cached
                try:
                    previous = (
                        cached[0]
                        if cached and cached[1] == revision
                        else _load(root, db)
                        if revision
                        else None
                    )
                except (ValueError, TypeError, KeyError):
                    previous = None
                try:
                    dirty_paths = _affected_paths(
                        stored_candidates, candidate_rows, old_signatures, signatures
                    )
                except (TypeError, ValueError, AttributeError):
                    previous = None
                    dirty_paths = set(candidate_rows) | set(stored_candidates)
                index = (
                    _build_from_candidates(
                        root,
                        candidates,
                        previous=previous,
                        dirty_paths=dirty_paths if previous else None,
                    )
                    if builder is build_index
                    else builder(root)
                )
                unchanged = (
                    not metadata_changed
                    and previous is not None
                    and candidate_rows == stored_candidates
                    and previous.exclusions == index.exclusions
                    and [_pack(record) for record in previous.records]
                    == [_pack(record) for record in index.records]
                )
                if unchanged:
                    revision = _revision(db)
                    cached = _indexes.get(root)
                    index = cached[0] if cached and cached[1] == revision else previous
                    if portable_pending:
                        _publish(root, None, index, None)
                    if pending:
                        db.execute("DELETE FROM intents")
                else:
                    changed_ids = _changed_ids(previous, index, dirty_paths)
                    revision = _store(
                        db,
                        index,
                        candidates=candidates,
                        signatures=signatures,
                        changed_ids=changed_ids,
                        dirty_paths=dirty_paths if previous else None,
                    )
                    _publish(
                        root, previous, index, None if portable_pending else changed_ids
                    )
                    db.execute("DELETE FROM intents")
            with _session_lock:
                _sessions.add(root)
                _indexes[root] = (index, revision)
                _source_snapshots[root] = (
                    revision,
                    db_identity,
                    candidate_rows,
                    signatures,
                )
            return index, revision
        raise RuntimeError("STAC source changed during repeated reconciliation")
    except Exception as error:
        logger.warning("STAC reconciliation degraded for %s: %s", root, error)
        if isinstance(error, _ScanError):
            if strict_fallback:
                raise
            return builder(root), None
        code = getattr(error, "sqlite_errorcode", None)
        if _repair and (
            isinstance(error, _CacheVersionError)
            or code in {sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB}
        ):
            try:
                with _locked(root):
                    directory = _cache(root)
                    for name in (
                        "index.sqlite3",
                        "index.sqlite3-journal",
                        "index.sqlite3-wal",
                        "index.sqlite3-shm",
                    ):
                        path = directory / name
                        if path.is_symlink():
                            raise OSError("refusing symlinked STAC cache file")
                        path.unlink(missing_ok=True)
                return reconcile(
                    root,
                    builder=builder,
                    _recover=_recover,
                    _repair=False,
                    strict_fallback=strict_fallback,
                )
            except OSError as repair_error:
                logger.warning(
                    "STAC cache repair failed for %s: %s", root, repair_error
                )
        if strict_fallback:
            return _validated_degraded_index(root, builder, recover=_recover), None
        return _degraded_index(root, builder), None


def register(
    root: Path,
    *,
    builder: Callable[[Path], StacIndex] = build_index,
    strict_fallback: bool = False,
) -> tuple[StacIndex, int | None]:
    """Register an explicit service root and establish its authoritative baseline."""
    root = Path(root).expanduser().resolve()
    try:
        marker = _cache(root) / "registered"
        with file_lock(marker):
            pass
    except OSError as error:
        logger.warning("STAC root registration failed: %s", error)
    return reconcile(root, builder=builder, strict_fallback=strict_fallback)


def _root(target: Path) -> Path | None:
    """Locate the outermost Stack identity or an explicitly registered root."""
    from faninsar.io.stac.catalog import _has_owner_marker

    target = target.absolute()
    if target.name.startswith("."):
        return None
    stack_root = None
    registered_root = None
    for parent in (target, *target.parents):
        marker = parent / "stack.json"
        try:
            if (
                marker.is_file()
                and not marker.is_symlink()
                and marker.stat().st_size <= 4 * 1024 * 1024
            ):
                document = json.loads(marker.read_text(encoding="utf-8"))
                if (
                    isinstance(document, dict)
                    and document.get("schema") == "faninsar.stack.v1"
                    and "mission" in document
                    and "science" in document
                ):
                    stack_root = parent.resolve()
            if registered_root is None:
                catalog = parent / "catalog.json"
                if (
                    catalog.is_file()
                    and not catalog.is_symlink()
                    and _has_owner_marker(catalog)
                ):
                    registered_root = parent.resolve()
                key = hashlib.sha256(os.fsencode(str(parent.resolve()))).hexdigest()
                registered = (
                    Path.home()
                    / ".cache"
                    / "faninsar"
                    / "stac-live"
                    / key
                    / "registered"
                )
                if registered.is_file() and not registered.is_symlink():
                    registered_root = parent.resolve()
        except (OSError, ValueError, UnicodeDecodeError):
            continue
    root = stack_root or registered_root
    if root is not None and any(
        part.startswith(".") for part in target.relative_to(root).parts
    ):
        return None
    return root


def forget_index(root: Path, previous: StacIndex) -> None:
    """Discard a matching cached generation without disturbing newer writers."""
    root = Path(root).expanduser().resolve()
    with _session_lock:
        cached = _indexes.get(root)
        if cached is not None and cached[0] is previous:
            del _indexes[root]


def reconcile_if_initialized(
    root: Path, *, strict_fallback: bool = False
) -> tuple[StacIndex, int | None] | None:
    """Reconcile an existing local index or owned portable catalog, if present."""
    from faninsar.io.stac.catalog import _has_owner_marker

    root = Path(root).expanduser().resolve()
    key = hashlib.sha256(os.fsencode(str(root))).hexdigest()
    database = Path.home() / ".cache" / "faninsar" / "stac-live" / key / "index.sqlite3"
    catalog = root / "catalog.json"
    if (database.is_file() and not database.is_symlink()) or (
        catalog.is_file() and not catalog.is_symlink() and _has_owner_marker(catalog)
    ):
        return reconcile(root, strict_fallback=strict_fallback)
    return None


def ensure_session(target: Path) -> None:
    """Recover a new writer session before acquiring its target lock."""
    try:
        root = _root(Path(target))
        if root is None:
            return
        with _session_lock:
            needs_baseline = root not in _sessions
        if needs_baseline:
            reconcile(root)
    except Exception as error:
        logger.warning("STAC session recovery failed for %s: %s", target, error)


@contextmanager
def publication(target: Path) -> Iterator[None]:
    """Record an intent and publish a successful canonical mutation.

    Derived-state failures are logged independently of the scientific operation.
    """
    target = Path(target).absolute()
    try:
        root = _root(target)
    except Exception as error:
        logger.warning("STAC root discovery failed for %s: %s", target, error)
        root = None
    if root is None:
        yield
        return
    with _session_lock:
        needs_baseline = root not in _sessions
    if needs_baseline:
        reconcile(root, _recover=False)
    relative = target.relative_to(root).as_posix()
    try:
        with _locked(root), _connect(root) as db:
            db.execute("INSERT OR REPLACE INTO intents VALUES (?)", (relative,))
    except Exception as error:
        logger.warning("STAC publication intent failed for %s: %s", target, error)
    yield
    try:
        _append(root, target)
    except Exception as error:
        logger.warning("STAC publication failed for %s: %s", target, error)
        try:
            _degraded_index(root, build_index)
        except Exception as fallback_error:
            logger.warning("STAC fallback failed for %s: %s", target, fallback_error)


def _append(root: Path, target: Path) -> None:
    """Publish a safe append, falling back to a full authoritative rebuild."""
    fallback = False
    with _locked(root), _connect(root) as db:
        candidate = _read_candidate(target, root)
        relative = target.relative_to(root).as_posix()
        if (
            isinstance(candidate, IndexExclusion)
            or not _revision(db)
            or db.execute(
                "SELECT 1 FROM candidates WHERE path=? OR write_id=?",
                (relative, candidate.write_id),
            ).fetchone()
            or db.execute(
                "SELECT 1 FROM dependencies WHERE write_id=? LIMIT 1",
                (candidate.write_id,),
            ).fetchone()
        ):
            fallback = True
        else:
            cached = _indexes.get(root)
            if cached is None:
                previous = _load(root, db)
            elif cached[1] == _revision(db):
                previous = cached[0]
            else:
                previous, _ = _read_rows(root, db, *cached)
            dependencies: dict[str, Product] = {}
            pending = list(candidate.inputs.values())
            while pending:
                identity = pending.pop()
                if identity in dependencies:
                    continue
                rows = db.execute(
                    "SELECT path,item,inputs FROM candidates WHERE write_id=?",
                    (identity,),
                ).fetchall()
                if len(rows) != 1:
                    fallback = True
                    break
                path, item, inputs = rows[0]
                excluded = db.execute(
                    "SELECT json_extract(value, '$.reason') "
                    "FROM exclusions WHERE path=?",
                    (path,),
                ).fetchone()
                if excluded and excluded[0] in {"stale", "duplicate-write-id"}:
                    fallback = True
                    break
                dependencies[identity] = Product(root / path, json.loads(item))
                pending.extend(json.loads(inputs).values())
            if not fallback:
                try:
                    record = normalize_product(
                        candidate.product,
                        work_dir=root,
                        products_by_write_id=dependencies
                        | {candidate.write_id: candidate.product},
                    )
                except StacNormalizationError:
                    fallback = True
                else:
                    index = _assemble(
                        root, [*previous.records, record], list(previous.exclusions)
                    )
                    revision = max(_revision(db) + 1, time.time_ns())
                    encoded = _pack(record)
                    db.execute(
                        "INSERT INTO records VALUES (?,?)", (record.public_id, encoded)
                    )
                    db.execute(
                        "INSERT INTO changes VALUES (?,?,?)",
                        (revision, record.public_id, encoded),
                    )
                    db.execute(
                        "INSERT OR REPLACE INTO metadata VALUES ('revision',?)",
                        (str(revision),),
                    )
                    db.execute("INSERT INTO revisions VALUES (?)", (revision,))
                    db.execute(
                        "INSERT INTO candidates VALUES (?,?,?,?)",
                        (
                            relative,
                            candidate.write_id,
                            json.dumps(candidate.product.item, allow_nan=False),
                            json.dumps(candidate.inputs),
                        ),
                    )
                    db.execute(
                        "INSERT INTO signatures VALUES (?,?)",
                        (relative, _signature(candidate, root)),
                    )
                    db.executemany(
                        "INSERT INTO dependencies VALUES (?,?)",
                        [(relative, value) for value in candidate.inputs.values()],
                    )
                    _publish(root, previous, index, {record.public_id})
                    db.execute("DELETE FROM intents WHERE path=?", (relative,))
                    logger.debug("Published STAC revision %s", revision)
    if fallback:
        reconcile(root, _recover=False)
    else:
        with _session_lock:
            _indexes[root] = (index, revision)
            _source_snapshots.pop(root, None)


def _read_rows(
    root: Path, db: sqlite3.Connection, previous: StacIndex, revision: int
) -> tuple[StacIndex, int]:
    """Apply committed changes to an existing immutable generation."""
    current = _revision(db)
    if (
        not current
        or revision > current
        or not db.execute(
            "SELECT 1 FROM revisions WHERE revision=?", (revision,)
        ).fetchone()
    ):
        raise ValueError("STAC revision unavailable")
    if revision == current:
        return previous, current
    records = {record.public_id: record for record in previous.records}
    for key, value in db.execute(
        "SELECT id,value FROM changes WHERE revision>? ORDER BY revision", (revision,)
    ):
        if value is None:
            records.pop(key, None)
        else:
            records[key] = _unpack(root, value)
    exclusions = [
        IndexExclusion(**json.loads(value))
        for (value,) in db.execute("SELECT value FROM exclusions")
    ]
    return _assemble(root, list(records.values()), exclusions), current


def read_changes(
    root: Path, previous: StacIndex, revision: int | None, *, fallback: bool = True
) -> tuple[StacIndex, int | None]:
    """Adopt committed row changes while retaining unchanged record objects."""
    root = Path(root).expanduser().resolve()
    try:
        with _connect_read_only(root) as db:
            db.execute("BEGIN")
            if revision is None:
                raise ValueError("STAC revision unavailable")
            return _read_rows(root, db, previous, revision)
    except Exception as error:
        logger.warning("STAC change feed degraded for %s: %s", root, error)
        if not fallback:
            return previous, None
        return reconcile(root)
