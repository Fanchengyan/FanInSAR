"""Stage and atomically replace the portable derived STAC catalog (P0089).

Persistence is deliberately separate from scientific commit truth: it writes
only ``<work_dir>/catalog.json`` and ``<work_dir>/stac/``, protects unowned
artifacts, stages a complete generation, swaps the tree, and replaces the root
catalog last so a partial tree is never advertised.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn
from uuid import uuid4

from faninsar.io.stac import browse
from faninsar.io.stac.render import (
    LinkTargets,
    render_collection,
    render_item,
    render_root_catalog,
)
from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from collections.abc import Callable

    from faninsar.io.stac.index import StacIndex

__all__ = [
    "CatalogPersistenceReport",
    "write_portable_catalog",
]

logger = setup_logger(__name__)

_GENERATED_BY = "faninsar.stac_serve"
_MARKER_NAME = ".faninsar-stac.json"
_MAX_OWNER_BYTES = 4 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class CatalogPersistenceReport:
    """Outcome of one optional portable-catalog persistence attempt."""

    requested: bool
    persisted: bool
    generation: str
    catalog_path: Path | None
    error: str | None


def write_portable_catalog(
    index: StacIndex,
    *,
    work_dir: str | Path,
) -> CatalogPersistenceReport:
    """Write one complete portable catalog generation.

    The derived tree is ``<work_dir>/catalog.json`` and
    ``<work_dir>/stac/``. A complete generation is staged under
    ``<work_dir>/.stac-staging-<generation>/``, the ``stac/`` directory is
    swapped, and ``catalog.json`` is replaced last. Unowned or symlinked
    artifacts are never overwritten.

    Parameters
    ----------
    index : StacIndex
        In-memory generation to persist.
    work_dir : str or path-like
        Stack workspace root.

    Returns
    -------
    CatalogPersistenceReport
        Whether the write succeeded, the generation, and any refusal or error.

    """
    root = Path(work_dir).expanduser().resolve()
    catalog_path = root / "catalog.json"
    if not root.is_dir():
        return _failure(index, f"workspace is not a directory: {root}")
    try:
        _protect_unowned(root, catalog_path)
    except _UnownedArtifactError as error:
        return _failure(index, str(error))

    staging = root / f".stac-staging-{index.generation}"
    previous = root / f".stac-previous-{index.generation}"
    try:
        _clean_stale(root)
        _remove(staging)
        _remove(previous)
        staging.mkdir()
        root_document = _write_views(index, root, staging)
        _fsync_tree(staging)
        _swap(
            root=root,
            staging=staging,
            previous=previous,
            catalog_path=catalog_path,
            root_document=root_document,
        )
    except Exception as error:
        _remove(staging)
        _remove(previous)
        logger.warning("portable STAC catalog was not persisted: %s", error)
        return _failure(index, f"portable catalog write failed: {error}")
    return CatalogPersistenceReport(
        requested=True,
        persisted=True,
        generation=index.generation,
        catalog_path=catalog_path,
        error=None,
    )


def publish_catalog_delta(
    previous: StacIndex | None,
    index: StacIndex,
    *,
    work_dir: Path,
    changed_ids: set[str] | None,
) -> CatalogPersistenceReport:
    """Update an existing owned portable catalog after a committed mutation.

    The caller serializes publication across processes. A durable intent makes
    an interrupted sequence recoverable on the next call. When no export exists,
    this function does not create one.
    """
    root = Path(work_dir).expanduser().resolve()
    catalog = root / "catalog.json"
    stac = root / "stac"
    if not root.is_dir():
        return _failure(index, f"workspace is not a directory: {root}")
    if not (
        catalog.exists() or catalog.is_symlink() or stac.exists() or stac.is_symlink()
    ):
        return CatalogPersistenceReport(False, False, index.generation, None, None)
    try:
        _protect_unowned(root, catalog)
        if not catalog.is_file() or not stac.is_dir():
            _reject_unowned("incomplete catalog", catalog)
        _validate_components(index)
        if previous is not None:
            _validate_components(previous)
        marker = stac / _MARKER_NAME
        intent = stac / ".faninsar-stac-pending.json"
        _safe_path(stac, intent)
        marker_data = json.loads(marker.read_text(encoding="utf-8"))
        recovery = (
            previous is None
            or changed_ids is None
            or intent.exists()
            or marker_data.get("generation") != previous.generation
        )
        _atomic_document(stac, intent, {"generation": index.generation})
        affected_families: set[str] | None = None
        if not recovery:
            assert previous is not None
            affected_families = {
                record.family
                for snapshot in (previous, index)
                for record in snapshot.records
                if record.public_id in changed_ids
            }
            old_present = browse.populated(browse.members(previous))
            new_present = browse.populated(browse.members(index))
            if (len(old_present) > 1) != (len(new_present) > 1):
                affected_families = None
        documents: dict[Path, dict[str, Any]] = {}

        def collect(path: Path, document: dict[str, Any]) -> None:
            if path != marker:
                documents[path] = document

        root_doc = _write_views(
            index,
            root,
            stac,
            emit=collect,
            item_ids=None if recovery else changed_ids,
            navigation_families=affected_families,
        )

        def publication_order(path: Path) -> tuple[int, str]:
            if path.parent == stac / "items":
                return (0, str(path))
            if path.parent == stac / "collections":
                return (1, str(path))
            if path.name == "catalog.json":
                return (3, str(path))
            return (2, str(path))

        for path in sorted(documents, key=publication_order):
            _atomic_document(stac, path, documents[path], skip_identical=True)
        expected = _view_paths(index, stac)
        if recovery:
            obsolete = _recovery_files(stac) - expected - {marker, intent}
        else:
            assert previous is not None
            obsolete = _view_paths(previous, stac) - expected - {marker}
        _atomic_document(stac, marker, _marker_document(index))
        _atomic_document(root, catalog, root_doc, skip_identical=True)
        for path in sorted(obsolete):
            _safe_path(stac, path)
            if path.is_file():
                path.unlink()
                _fsync_directory(path.parent)
        intent.unlink()
        _fsync_directory(stac)
    except Exception as error:
        logger.warning("portable STAC delta was not persisted: %s", error)
        return _failure(index, f"portable catalog update failed: {error}")
    return CatalogPersistenceReport(True, True, index.generation, catalog, None)


def _view_paths(index: StacIndex, stac: Path) -> set[Path]:
    """Describe fixed generated paths without rendering their documents."""
    members = browse.members(index)
    present = browse.populated(members)
    paths = {stac / _MARKER_NAME}
    paths.update(
        stac / "items" / f"{record.public_id}.json" for record in index.records
    )
    paths.update(
        stac / "collections" / f"{collection.collection_id}.json"
        for collection in index.collections
    )
    for view in present + (["neutral"] if members["neutral"] else []):
        if len(present) > 1 and view != "neutral":
            paths.add(stac / "browse" / view / "catalog.json")
        for family in {record.family for record in members[view]}:
            if view == "neutral":
                paths.add(stac / "catalogs" / f"{family}.json")
            else:
                paths.add(stac / "browse" / view / "families" / f"{family}.json")
    return paths


def _validate_components(index: StacIndex) -> None:
    """Reject identifiers that can escape their fixed document directory."""
    values = [record.public_id for record in index.records]
    values += [collection.collection_id for collection in index.collections]
    values += [record.family for record in index.records]
    for value in values:
        if (
            not value
            or value in {".", ".."}
            or Path(value).name != value
            or "\\" in value
        ):
            message = f"unsafe portable catalog identifier: {value!r}"
            raise ValueError(message)


def _safe_path(root: Path, path: Path) -> None:
    """Reject symlinks and non-directory ancestors within the owned tree."""
    relative = path.relative_to(root)
    current = root
    if current.is_symlink() or not current.is_dir():
        message = f"unsafe catalog directory: {current}"
        raise OSError(message)
    for part in relative.parts:
        current = current / part
        if current.is_symlink():
            message = f"symlink in catalog path: {current}"
            raise OSError(message)
        if current != path and current.exists() and not current.is_dir():
            message = f"invalid catalog directory: {current}"
            raise OSError(message)


def _atomic_document(
    root: Path, path: Path, document: dict[str, Any], *, skip_identical: bool = False
) -> None:
    """Sync and atomically replace a document without following symlinks."""
    _safe_path(root, path)
    encoded = (
        json.dumps(
            document, allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True
        )
        + "\n"
    ).encode("utf-8")
    if skip_identical and path.is_file() and path.read_bytes() == encoded:
        return
    missing: list[Path] = []
    directory = path.parent
    while directory != root and not directory.exists():
        missing.append(directory)
        directory = directory.parent
    for directory in reversed(missing):
        directory.mkdir()
        _fsync_directory(directory.parent)
    _safe_path(root, path)
    temporary = path.parent / f".faninsar-stac-tmp-{uuid4().hex}"
    try:
        with temporary.open("xb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        _safe_path(root, path)
        temporary.replace(path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _recovery_files(stac: Path) -> set[Path]:
    """List owned generated documents during a recovery reconciliation."""
    files: set[Path] = set()
    for path in stac.rglob("*"):
        _safe_path(stac, path)
        if path.is_file() and (
            path.suffix == ".json" or path.name.startswith(".faninsar-stac-tmp-")
        ):
            files.add(path)
    return files


class _UnownedArtifactError(Exception):
    """Internal refusal to replace a catalog artifact this service does not own."""


def _reject_unowned(description: str, path: Path) -> NoReturn:
    """Raise an ownership refusal with a deterministic diagnostic."""
    message = f"refusing to overwrite unowned {description}: {path}"
    raise _UnownedArtifactError(message)


def _failure(index: StacIndex, error: str) -> CatalogPersistenceReport:
    """Return a non-persisted report."""
    return CatalogPersistenceReport(
        requested=True,
        persisted=False,
        generation=index.generation,
        catalog_path=None,
        error=error,
    )


def _protect_unowned(root: Path, catalog_path: Path) -> None:
    """Refuse to replace an unowned root catalog or ``stac`` directory."""
    if catalog_path.exists() or catalog_path.is_symlink():
        if catalog_path.is_symlink() or not catalog_path.is_file():
            _reject_unowned("catalog artifact", catalog_path)
        if not _has_owner_marker(catalog_path):
            _reject_unowned("catalog artifact", catalog_path)
    stac_dir = root / "stac"
    if stac_dir.exists() or stac_dir.is_symlink():
        if stac_dir.is_symlink() or not stac_dir.is_dir():
            _reject_unowned("stac directory", stac_dir)
        marker = stac_dir / _MARKER_NAME
        if marker.is_symlink() or not marker.is_file():
            _reject_unowned("stac directory", stac_dir)
        if not _has_owner_marker(marker):
            _reject_unowned("stac directory", stac_dir)


def _has_owner_marker(path: Path) -> bool:
    """Return whether a bounded JSON document carries our ownership marker."""
    try:
        if path.stat().st_size > _MAX_OWNER_BYTES:
            return False
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, ValueError):
        return False
    return (
        isinstance(document, dict)
        and document.get("faninsar:generated_by") == _GENERATED_BY
    )


def _clean_stale(root: Path) -> None:
    """Remove our own leftover staging, retirement, and root temp files."""
    try:
        entries = sorted(root.iterdir(), key=lambda path: path.name)
    except OSError as error:
        message = f"workspace cannot be listed: {error}"
        raise OSError(message) from error
    for entry in entries:
        name = entry.name
        if name.startswith((".stac-staging-", ".stac-previous-", ".stac-catalog-")):
            _remove(entry)


def _write_views(
    index: StacIndex,
    root: Path,
    staging: Path,
    *,
    emit: Callable[[Path, dict[str, Any]], None] | None = None,
    item_ids: set[str] | None = None,
    navigation_families: set[str] | None = None,
) -> dict[str, Any]:
    """Write portable coordinate views, Collections and canonical Items."""
    if emit is None:
        emit = _write_document
    root_path = root / "catalog.json"
    targets = LinkTargets.for_disk(work_dir=root, view_path=root_path)
    document = render_root_catalog(index, targets)
    document["faninsar:generated_by"] = _GENERATED_BY
    emit(staging / _MARKER_NAME, _marker_document(index))

    members = browse.members(index)
    present = browse.populated(members)
    names = browse.VIEW_TITLES

    def branch_path(view: str) -> Path:
        return root / "stac" / "browse" / view / "catalog.json"

    def family_path(view: str, family: str) -> Path:
        if view == "neutral":
            return root / "stac" / "catalogs" / f"{family}.json"
        return root / "stac" / "browse" / view / "families" / f"{family}.json"

    def family_target(view: str, family: str) -> Path:
        collection = browse.family_collection(index, view, family)
        if collection is not None:
            return root / "stac" / "collections" / f"{collection.collection_id}.json"
        return family_path(view, family)

    def href(source: Path, target: Path) -> str:
        return Path(os.path.relpath(target, source.parent)).as_posix()

    def link(rel: str, source: Path, target: Path, **extra: str) -> dict[str, str]:
        return {
            "rel": rel,
            "href": href(source, target),
            "type": "application/json",
            **extra,
        }

    document["links"] = [
        entry for entry in document["links"] if entry["rel"] != "child"
    ]
    for view in present + (["neutral"] if members["neutral"] else []):
        records = members[view]
        families = sorted({record.family for record in records})
        if len(present) > 1 and view != "neutral":
            path = branch_path(view)
            document["links"].append(link("child", root_path, path, title=names[view]))
            branch_links = [
                link("root", path, root_path),
                link("self", path, path),
                link("parent", path, root_path),
            ]
            branch_links.extend(
                link(
                    "child",
                    path,
                    family_target(view, family),
                    title=browse.family_title(view, family),
                )
                for family in families
            )
            emit(
                _staged(staging, root, path),
                {
                    "type": "Catalog",
                    "stac_version": "1.0.0",
                    "id": view,
                    "title": names[view],
                    "description": f"FanInSAR {names[view]}.",
                    "links": branch_links,
                },
            )
        for family in families:
            path = family_path(view, family)
            title = browse.family_title(view, family)
            if len(present) == 1 or view == "neutral":
                document["links"].append(
                    link("child", root_path, family_target(view, family), title=title)
                )
            if navigation_families is not None and family not in navigation_families:
                continue
            parent = (
                root_path
                if len(present) == 1 or view == "neutral"
                else branch_path(view)
            )
            links = [
                link("root", path, root_path),
                link("self", path, path),
                link("parent", path, parent),
            ]
            collections = [
                collection
                for collection in index.collections
                if view == "geo" and collection.family == family
            ]
            covered = {
                item_id for collection in collections for item_id in collection.item_ids
            }
            for collection in collections:
                links.append(  # noqa: PERF401
                    link(
                        "child",
                        path,
                        root
                        / "stac"
                        / "collections"
                        / f"{collection.collection_id}.json",
                        title=collection.collection_id,
                    )
                )
            for record in records:
                if record.family == family and record.public_id not in covered:
                    item_path = root / "stac" / "items" / f"{record.public_id}.json"
                    links.append(
                        {
                            "rel": "item",
                            "href": href(path, item_path),
                            "type": "application/geo+json",
                            "title": browse.item_title(record),
                        }
                    )
            emit(
                _staged(staging, root, path),
                {
                    "type": "Catalog",
                    "stac_version": "1.0.0",
                    "id": family if view == "neutral" else f"{view}-{family}",
                    "title": title,
                    "description": f"FanInSAR {title}.",
                    "links": links,
                },
            )
    for collection in index.collections:
        if (
            navigation_families is not None
            and collection.family not in navigation_families
        ):
            continue
        path = root / "stac" / "collections" / f"{collection.collection_id}.json"
        collection_doc = render_collection(
            collection, index, LinkTargets.for_disk(work_dir=root, view_path=path)
        )
        for entry in collection_doc["links"]:
            if entry["rel"] == "parent":
                if browse.family_collection(index, "geo", collection.family) is None:
                    parent = family_path("geo", collection.family)
                else:
                    parent = branch_path("geo") if len(present) > 1 else root_path
                entry["href"] = href(path, parent)
        emit(_staged(staging, root, path), collection_doc)
    for record in index.records:
        if item_ids is not None and record.public_id not in item_ids:
            continue
        path = root / "stac" / "items" / f"{record.public_id}.json"
        item = render_item(record, LinkTargets.for_disk(work_dir=root, view_path=path))
        parent = (
            root / "stac" / "collections" / f"{record.collection_id}.json"
            if record.collection_id
            else family_path(browse.coordinate_view(record), record.family)
        )
        for entry in item["links"]:
            if entry["rel"] == "parent":
                entry["href"] = href(path, parent)
        emit(_staged(staging, root, path), item)
    return document


def _marker_document(index: StacIndex) -> dict[str, Any]:
    """Return the ownership marker document for one generation."""
    return {
        "faninsar:generated_by": _GENERATED_BY,
        "generation": index.generation,
    }


def _staged(staging: Path, root: Path, final_path: Path) -> Path:
    """Map one final ``stac`` view path to its staging path."""
    return staging / final_path.relative_to(root / "stac")


def _write_document(path: Path, document: dict[str, Any]) -> None:
    """Write one strict-JSON document and flush it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = (
        json.dumps(
            document,
            allow_nan=False,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        + "\n"
    )
    with path.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())


def _fsync_tree(root: Path) -> None:
    """Validate staged entries and flush directories from leaves to root.

    Each document is already flushed and synced by ``_write_document``.
    """
    directories: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            message = f"staging tree contains a symlink: {path}"
            raise OSError(message)
        if path.is_dir():
            directories.append(path)
            continue
        if not path.is_file():
            message = f"staging tree contains a non-file: {path}"
            raise OSError(message)
    directories.append(root)
    for directory in sorted(
        directories,
        key=lambda path: len(path.parts),
        reverse=True,
    ):
        _fsync_directory(directory)


def _fsync_directory(path: Path) -> None:
    """Flush one directory entry."""
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _swap(
    *,
    root: Path,
    staging: Path,
    previous: Path,
    catalog_path: Path,
    root_document: dict[str, Any],
) -> None:
    """Swap the complete staged tree and replace the root catalog last."""
    stac_dir = root / "stac"
    previous_catalog: bytes | None = None
    if stac_dir.exists() or stac_dir.is_symlink():
        stac_dir.rename(previous)
    installed = False
    catalog_replaced = False
    try:
        staging.rename(stac_dir)
        installed = True
        if catalog_path.is_file() and not catalog_path.is_symlink():
            previous_catalog = catalog_path.read_bytes()
        generation = staging.name.removeprefix(".stac-staging-")
        temporary = root / f".stac-catalog-{generation}.json"
        _remove(temporary)
        _write_document(temporary, root_document)
        temporary.replace(catalog_path)
        catalog_replaced = True
        _fsync_directory(root)
    except BaseException:
        if catalog_replaced:
            _restore_catalog(root, catalog_path, previous_catalog)
        if installed:
            _remove(stac_dir)
        if previous.exists():
            previous.rename(stac_dir)
        raise
    try:
        _remove(previous)
    except OSError as error:
        logger.warning("could not remove previous derived catalog tree: %s", error)


def _restore_catalog(
    root: Path,
    catalog_path: Path,
    previous: bytes | None,
) -> None:
    """Best-effort restore of the previous root catalog bytes."""
    if previous is None:
        catalog_path.unlink(missing_ok=True)
        return
    temporary = root / ".stac-catalog-restore.json"
    with temporary.open("wb") as stream:
        stream.write(previous)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(catalog_path)


def _remove(path: Path) -> None:
    """Remove one path without following symlinks; ignore absence."""
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path)
