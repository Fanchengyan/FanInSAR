"""Reference-bound geometry raster assets on a scene product (PROPOSAL-0066).

The six radar-domain geometry fields solved in the same rdr2geo pass —
``latitude``, ``longitude``, ``height``, ``incidence``, ``azimuth``, and the
``geom_flags`` layover/shadow bitmask — are persisted as committed assets on
the Reference scene product (``coreg/<reference>/``). They share the scene's
``write_id`` and ``grid_identity`` because they are a property of the
Reference frame geometry already recorded on that item.

Assets are materialized lazily: the first ``SceneLayers.<name>`` read runs
the rdr2geo solve once over the full Reference grid and commits all six
payloads in one item.json rewrite. Reopen then reads them directly through
the usual ``Product.read``/``verify_product`` machinery, so
``Stack.status()``/``verify()`` pick them up with no extra wiring.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from faninsar.io.naming import date_token, zarr_name
from faninsar.io.storage._locking import target_lock
from faninsar.io.storage._validity import prepare_raster
from faninsar.io.storage._zarr_stac import (
    write_zarr_array,
)
from faninsar.io.storage.product import ITEM_NAME, open_product
from faninsar.io.storage.scene_store import (
    SCENE_KIND,
    CoregisteredSceneStore,
)
from faninsar.logging import setup_logger
from faninsar.processing.errors import reject_invalid_state

if TYPE_CHECKING:
    from faninsar.io.storage.product import Product

logger = setup_logger(__name__)

#: Ordered committed geometry asset names on the Reference scene item.
SCENE_GEOMETRY_ASSETS: tuple[str, ...] = (
    "latitude",
    "longitude",
    "height",
    "incidence",
    "azimuth",
    "geom_flags",
)

#: Shared authoritative support for every committed geometry field.  Geometry
#: values and diagnostics have distinct semantics, but this plane records the
#: common solved-coordinate domain and keeps valid zero-valued flags intact.
SCENE_GEOMETRY_VALID_MASK_ASSET = "geometry.valid"

#: Virtual LOS layers derived at read time from ``incidence``/``azimuth``;
#: they carry no asset and persist nothing.
VIRTUAL_LOS_LAYERS: tuple[str, ...] = ("los_east", "los_north", "los_up")


def _committed_assets(store: CoregisteredSceneStore) -> frozenset[str]:
    """Return the asset names committed on this scene product's item."""
    return frozenset(open_product(store.root, kind=SCENE_KIND).assets)


def missing_geometry_assets(store: CoregisteredSceneStore) -> tuple[str, ...]:
    """Return the committed geometry assets absent from this scene product."""
    committed = _committed_assets(store)
    return tuple(name for name in SCENE_GEOMETRY_ASSETS if name not in committed)


def _geometry_field_map(store: CoregisteredSceneStore) -> dict[str, np.ndarray]:
    """Solve the six geometry fields on the Reference grid via rdr2geo.

    Reuses the persisted ``faninsar:radar_geometry`` record and the same
    ``run_rdr2geo_chunked`` production machinery used by geocoding, so the
    committed rasters are byte-for-byte the solver's own outputs rather than
    a derived recompute.
    """
    from faninsar.processing.geometry.prepare_production import (
        run_rdr2geo_chunked,
    )
    from faninsar.processing.geometry.record import radar_geometry_from_record

    record = store.radar_geometry
    if record is None:
        reject_invalid_state(
            "Reference scene has no radar_geometry record; run "
            "coregister_scenes with coregistration_grid='radar' first"
        )
    model = radar_geometry_from_record(record)
    rows, cols = store.grid_shape
    az, rg = np.meshgrid(
        np.arange(rows, dtype=np.float64),
        np.arange(cols, dtype=np.float64),
        indexing="ij",
    )
    result = run_rdr2geo_chunked(
        model,
        az,
        rg,
        _geometry_dem_for(store),
        device=_geometry_device(store),
    )
    return {
        "latitude": np.asarray(result.latitude_deg, dtype=np.float64),
        "longitude": np.asarray(result.longitude_deg, dtype=np.float64),
        "height": np.asarray(result.height_m, dtype=np.float64),
        "incidence": np.asarray(result.incidence_deg, dtype=np.float64),
        "azimuth": np.asarray(result.look_azimuth_deg, dtype=np.float64),
        "geom_flags": np.asarray(result.geom_flags, dtype=np.uint8),
    }


def _geometry_valid_mask(fields: dict[str, np.ndarray]) -> np.ndarray:
    """Return shared finite support for one solved geometry field collection.

    The geometry solver emits NaN for unsolved coordinate lanes.  This
    adapter converts that solver result into the single persisted support
    plane; it does not derive support at read time from a stored payload.
    """
    floating = tuple(name for name in SCENE_GEOMETRY_ASSETS if name != "geom_flags")
    try:
        masks = [np.isfinite(np.asarray(fields[name])) for name in floating]
    except KeyError as error:
        reject_invalid_state(f"geometry solver omitted required field: {error}")
    support = np.asarray(masks[0], dtype=bool)
    if support.ndim != 2:
        reject_invalid_state("geometry support must be a two-dimensional array")
    for mask in masks[1:]:
        if mask.shape != support.shape:
            reject_invalid_state("geometry fields have inconsistent shapes")
        support &= mask
    return support


def _geometry_dem_for(store: CoregisteredSceneStore) -> object:
    """Return the Stack session's radar-geometry DEM, if a session is bound."""
    session = store._session
    dem = getattr(session, "_geometry_dem", None)
    return dem() if callable(dem) else None


def _geometry_device(store: CoregisteredSceneStore) -> object:
    """Return the Stack session's configured device, defaulting to ``cpu``."""
    session = store._session
    config = getattr(session, "config", None)
    return getattr(config, "device", "cpu") if config is not None else "cpu"


def _fsync_directory(path: Path) -> None:
    """Best-effort directory fsync so a rename survives a crash."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:  # pragma: no cover - platform dependent
        return
    try:
        os.fsync(descriptor)
    except OSError:  # pragma: no cover - platform dependent
        pass
    finally:
        os.close(descriptor)


def commit_scene_geometry(
    store: CoregisteredSceneStore,
) -> CoregisteredSceneStore:
    """Materialize the six geometry assets on the Reference scene product.

    The rdr2geo solve runs once over the full Reference grid; the six zarr
    payloads are written into the product directory and ``item.json`` is
    rewritten atomically, preserving the scene ``write_id`` and properties
    while adding the new asset entries (with ``roles: ["data"]``). Keeping
    the ``write_id`` intact is required by the
    flat layout: secondaries bound to this Reference must not go stale when
    its geometry fields are materialized.

    Parameters
    ----------
    store : CoregisteredSceneStore
        The Reference scene product. Must be the Stack Reference
        (``is_reference``), radar domain, and bound to a session that can
        supply the radar-geometry record.

    Returns
    -------
    CoregisteredSceneStore
        A reopened store whose item exposes the geometry assets.

    Raises
    ------
    InvalidProcessingStateError
        If the store is not the radar Reference, already carries the assets,
        or lacks the radar-geometry record.

    """
    from faninsar.io.stac.live import ensure_session

    ensure_session(Path(store.root))
    with target_lock(Path(store.root)):
        return _commit_scene_geometry_locked(store)


def _commit_scene_geometry_locked(
    store: CoregisteredSceneStore,
) -> CoregisteredSceneStore:
    """Materialize geometry while holding the product target lock."""
    if not store.is_reference:
        reject_invalid_state(
            "geometry layers are bound to the Stack Reference; "
            f"scene {store.date_id!r} is a secondary"
        )
    if store.domain != "radar":
        reject_invalid_state("geometry layers require a radar-domain Reference scene")
    committed = _committed_assets(store)
    missing = [name for name in SCENE_GEOMETRY_ASSETS if name not in committed]
    if not missing:
        return store
    fields = _geometry_field_map(store)
    valid_mask = _geometry_valid_mask(fields)

    root = Path(store.root)
    token = date_token(date=store.date_id)
    hrefs = {
        name: zarr_name(label=name, token=token, domain=store.domain)
        for name in missing
    }
    # Write the payloads first; item.json stays the commit signal, so a crash
    # before the rewrite leaves orphaned (unreferenced) zarr dirs, never a
    # product that names missing assets.
    for name, href in hrefs.items():
        payload, shared_mask = prepare_raster(
            fields[name], valid_mask, name=f"scene geometry {name}"
        )
        write_zarr_array(root / href, payload)
    valid_href = zarr_name(label="geometry_valid", token=token, domain=store.domain)
    write_zarr_array(root / valid_href, shared_mask)

    item_path = root / ITEM_NAME
    item = json.loads(item_path.read_text(encoding="utf-8"))
    assets = dict(item.get("assets", {}))
    for name, href in hrefs.items():
        assets[name] = {
            "href": href,
            "roles": ["data"],
            "faninsar:valid_mask": SCENE_GEOMETRY_VALID_MASK_ASSET,
        }
    assets[SCENE_GEOMETRY_VALID_MASK_ASSET] = {
        "href": valid_href,
        "roles": ["data"],
        "faninsar:role": "valid_mask",
    }
    item["assets"] = assets
    text = json.dumps(item, sort_keys=True, separators=(",", ":"))
    temp_path = root / f".{ITEM_NAME}.tmp"
    with temp_path.open("w", encoding="utf-8") as stream:
        stream.write(text)
        stream.flush()
        os.fsync(stream.fileno())
    from faninsar.io.stac.live import publication

    with publication(root):
        temp_path.replace(item_path)
        _fsync_directory(root)
    logger.info(
        "Committed %d geometry assets on Reference scene %s",
        len(missing),
        store.date_id,
    )
    return CoregisteredSceneStore.open(root)


def read_scene_geometry(store: CoregisteredSceneStore, name: str) -> np.ndarray:
    """Read one committed geometry asset, materializing it lazily if absent.

    On the first access the rdr2geo solve runs and all six payloads are
    committed; subsequent reads hit the persisted zarr directly.

    """
    if name not in SCENE_GEOMETRY_ASSETS:
        reject_invalid_state(f"unknown scene geometry layer {name!r}")
    if name not in _committed_assets(store):
        store = commit_scene_geometry(store)
    product = _current_geometry_product(store)
    return product.read(name)


def read_scene_geometry_valid_mask(store: CoregisteredSceneStore) -> np.ndarray:
    """Read the shared authoritative support for committed geometry fields."""
    if missing_geometry_assets(store):
        store = commit_scene_geometry(store)
    product = _current_geometry_product(store)
    asset = product.assets.get(SCENE_GEOMETRY_VALID_MASK_ASSET)
    if not isinstance(asset, dict) or asset.get("faninsar:role") != "valid_mask":
        reject_invalid_state(
            "scene geometry lacks authoritative valid_mask; "
            "regenerate with overwrite=True"
        )
    mask = product.read(SCENE_GEOMETRY_VALID_MASK_ASSET)
    if mask.shape != store.grid_shape or mask.dtype != np.bool_:
        reject_invalid_state("scene geometry valid_mask shape or dtype is invalid")
    return np.asarray(mask, dtype=bool)


def _current_geometry_product(store: CoregisteredSceneStore) -> Product:
    """Open a geometry product only while its scene write identity is current."""
    product = open_product(store.root, kind=SCENE_KIND)
    if product.write_id != store.write_id:
        reject_invalid_state(
            "scene geometry product was replaced while reading; reopen it before "
            "reading assets"
        )
    return product


def los_unit_vector(store: CoregisteredSceneStore, name: str) -> np.ndarray:
    """Derive one LOS unit-vector component from stored incidence/azimuth.

    The convention matches
    ``GeometryAssets.compute_los_unit_vectors``: the LOS unit vector points
    from ground to satellite, with ``incidence`` measured from the local
    ellipsoid normal and ``azimuth`` the clockwise-from-north look azimuth.

    """
    if name not in VIRTUAL_LOS_LAYERS:
        reject_invalid_state(f"unknown LOS layer {name!r}")
    incidence = np.deg2rad(read_scene_geometry(store, "incidence"))
    azimuth = np.deg2rad(read_scene_geometry(store, "azimuth"))
    if name == "los_east":
        return -np.sin(incidence) * np.sin(azimuth)
    if name == "los_north":
        return -np.sin(incidence) * np.cos(azimuth)
    return np.cos(incidence)


__all__ = [
    "SCENE_GEOMETRY_ASSETS",
    "SCENE_GEOMETRY_VALID_MASK_ASSET",
    "VIRTUAL_LOS_LAYERS",
    "commit_scene_geometry",
    "los_unit_vector",
    "missing_geometry_assets",
    "read_scene_geometry",
    "read_scene_geometry_valid_mask",
]
