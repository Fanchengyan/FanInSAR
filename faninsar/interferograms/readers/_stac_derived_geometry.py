"""Read-only pinned radar geometry for derived STAC raster windows."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from collections.abc import Callable

    from faninsar.processing.geometry import ConstantDEM, RadarGeometryModel
    from faninsar.processing.geometry.grids import GridSpec

logger = setup_logger(__name__)


def _plain_json(value: Any) -> Any:
    """Copy frozen record mappings and sequences to ordinary JSON values."""
    if isinstance(value, Mapping):
        return {key: _plain_json(child) for key, child in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain_json(child) for child in value]
    return value


@dataclass(frozen=True, slots=True)
class GeographicContext:
    """A read-only geometry snapshot and its externally pinned revision.

    The validator must fail if the reference receipt or captured configuration
    no longer matches. Only constant ellipsoidal DEMs are admitted here.
    """

    geometry: RadarGeometryModel
    dem: ConstantDEM
    grid: GridSpec
    full_shape: tuple[int, int]
    revision: str
    validate: Callable[[], bool]


def create_geographic_context(
    geometry_record: Mapping[str, Any],
    grid: GridSpec,
    *,
    constant_height: float,
    reference_receipt: str,
    validate: Callable[[], bool],
) -> GeographicContext:
    """Capture metadata-backed geometry without filesystem or network I/O.

    Parameters
    ----------
    geometry_record : mapping
        Reference product's receipt-validated radar grid and orbit record.
    grid : GridSpec
        Immutable destination grid captured from the owning Stack.
    constant_height : float
        Ellipsoidal height of the already selected constant DEM.
    reference_receipt : str
        Digest of the pinned Reference receipt, included in view identity.
    validate : callable
        Revalidates reference receipt and captured configuration on access.

    Returns
    -------
    GeographicContext
        A pinned and self-contained CPU geometry context.

    """
    from faninsar.processing.geometry import ConstantDEM
    from faninsar.processing.geometry.grids import GridSpec
    from faninsar.processing.geometry.record import radar_geometry_from_record

    if not reference_receipt or not callable(validate) or not validate():
        message = "reference receipt or geometry configuration is not current"
        logger.error(message)
        raise ValueError(message)
    if not np.isfinite(constant_height):
        message = "constant ellipsoidal DEM height must be finite"
        logger.error(message)
        raise ValueError(message)
    # Deep copy through strict JSON to sever mutable caller-owned metadata.
    record = json.loads(json.dumps(_plain_json(geometry_record), allow_nan=False))
    raw_shape = record.get("shape")
    if not isinstance(raw_shape, list) or len(raw_shape) != 2:
        message = "reference geometry is missing its radar shape"
        logger.error(message)
        raise ValueError(message)
    shape = tuple(raw_shape)
    if any(type(value) is not int or value <= 0 for value in shape):
        message = "reference geometry has an invalid radar shape"
        logger.error(message)
        raise ValueError(message)
    copied_grid = GridSpec(
        grid.crs,
        grid.transform,
        shape=(grid.height, grid.width),
        validity=grid.validity,
    )
    validity = (
        None
        if copied_grid.validity is None
        else hashlib.sha256(copied_grid.validity.tobytes()).hexdigest()
    )
    identity = {
        "geometry": record,
        "reference_receipt": reference_receipt,
        "height": float(constant_height),
        "grid": {
            "crs": str(copied_grid.crs),
            "transform": list(copied_grid.transform[:6]),
            "shape": [copied_grid.height, copied_grid.width],
            "validity": validity,
        },
    }
    revision = hashlib.sha256(
        json.dumps(
            identity, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    geometry = radar_geometry_from_record(record)
    return GeographicContext(
        geometry, ConstantDEM(constant_height), copied_grid, shape, revision, validate
    )


def context_for_reference(  # noqa: PLR0911 - reject each unqualified input early
    stack: Any,
    reference: Any,
    dependencies: tuple[Any, ...],
    receipt: Callable[[Any], str],
) -> GeographicContext | None:
    """Capture a read-only Stack context for prequalified input records.

    Parameters
    ----------
    stack : Stack
        Prepared Stack whose resolved grid and DEM are already available.
    reference : StacRecord
        Admitted Reference product holding the radar geometry record.
    dependencies : tuple of StacRecord
        All bound scene/IFG inputs to revalidate, including the Reference.
    receipt : callable
        Safe, metadata-only snapshot-aware receipt resolver.

    Returns
    -------
    GeographicContext or None
        Constant ellipsoidal DEM context, or None when not qualified.

    """
    from faninsar.processing.geometry import ConstantDEM
    from faninsar.processing.geometry.grids import GridSpec

    dem = stack.dem
    if not isinstance(dem, ConstantDEM) or dem.vertical_datum != "ellipsoidal":
        return None
    try:
        grid = stack.resolve_grid()
    except Exception:
        logger.warning("Cannot resolve the geographic destination grid")
        return None
    if not isinstance(grid, GridSpec) or grid.validity is not None:
        return None
    grid = GridSpec(grid.crs, grid.transform, shape=(grid.height, grid.width))
    properties = reference.item.get("properties", {})
    geometry = properties.get("faninsar:radar_geometry")
    if not isinstance(geometry, Mapping):
        return None
    records = {str(entry.write_id): entry for entry in (*dependencies, reference)}
    fingerprints = {key: receipt(entry) for key, entry in records.items()}
    if any(not value for value in fingerprints.values()):
        return None
    height = dem.height

    def validate() -> bool:
        try:
            return (
                all(
                    receipt(entry) == fingerprints[key]
                    for key, entry in records.items()
                )
                and stack.resolve_grid() == grid
                and isinstance(stack.dem, ConstantDEM)
                and stack.dem.vertical_datum == "ellipsoidal"
                and stack.dem.height == height
            )
        except Exception:
            return False

    # Include all endpoint receipts so an input replacement changes the URL.
    dependency_receipt = hashlib.sha256(
        json.dumps(fingerprints, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    try:
        return create_geographic_context(
            geometry,
            grid,
            constant_height=height,
            reference_receipt=dependency_receipt,
            validate=validate,
        )
    except (ValueError, TypeError, KeyError):
        logger.warning("Reference geographic context is unavailable")
        return None
