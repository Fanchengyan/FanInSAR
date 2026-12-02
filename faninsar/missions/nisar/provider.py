"""Chunked NISAR RSLC scene provider (PROPOSAL-0035).

An explicit ``nisar_window`` retains the bounded smoke path.  When the window
is omitted, the provider finds the common radar coverage and publishes it as
deterministic scene tiles.  Geographic production projects the same bounded
radar tiles into local windows of one caller-supplied geographic grid.  Stack
remains responsible for lifecycle, markers, alignment identity, and all
downstream interferometric products.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from dataclasses import dataclass, replace
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from faninsar.io.storage.scene_store import (
    NISAR_GEO_COVERAGE_POLICY,
    CoregisteredSceneStore,
    SceneWriter,
    scene_grid_identity,
)
from faninsar.io.storage.unit_checkpoint import (
    UnitCheckpointStore,
    UnitPayloads,
)
from faninsar.logging import setup_logger
from faninsar.processing.errors import (
    InvalidProcessingStateError,
    reject_invalid_state,
    reject_pair_configuration,
)
from faninsar.processing.geometry.coordinates import GeoGrid, RadarGrid
from faninsar.processing.slc import RadarSLC
from faninsar.stack.provider import (
    SourceHandle,
    UnsupportedStackCapabilityError,
)

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping

    from faninsar.io.storage.unit_checkpoint import UnitCheckpoint
    from faninsar.processing.geocoding.geocoder import Geocoder
    from faninsar.processing.geometry import DEM
    from faninsar.processing.slc.products import SLCProduct
    from faninsar.stack.provider import SceneProductionCallback

logger = setup_logger(__name__)


def _source_id(path: Path) -> str:
    """Return a canonical local path identity without reading file bytes."""
    return str(path.expanduser().resolve(strict=False))


def _dem_identity(dem: object) -> str:
    """Return a stable, human-readable identity for a geometry DEM."""
    qualified_name = f"{type(dem).__module__}.{type(dem).__qualname__}"
    height = getattr(dem, "height_m", getattr(dem, "height", None))
    if height is not None:
        datum = getattr(dem, "vertical_datum", None)
        suffix = "" if datum is None else f":datum={datum}"
        try:
            return f"{qualified_name}:height_m={float(height):.17g}{suffix}"
        except (TypeError, ValueError):
            return f"{qualified_name}:height_m={height!r}{suffix}"
    for name in ("content_digest", "source_digest", "sha256"):
        digest = getattr(dem, name, None)
        if isinstance(digest, str) and digest:
            return f"{qualified_name}:{name}={digest}"
    path = getattr(dem, "path", None)
    if path is not None:
        resolved = Path(path).expanduser().resolve(strict=False)
        try:
            stat = resolved.stat()
        except OSError:
            return f"{qualified_name}:path={resolved}"
        return (
            f"{qualified_name}:path={resolved}:size={stat.st_size}:"
            f"mtime_ns={stat.st_mtime_ns}"
        )
    return qualified_name


def _contiguous_geometry_input(value: object) -> object:
    """Materialize one geometry input as a contiguous one-dimensional lane.

    Geometry results may be views (for example, a one-pixel result produced by
    a broadcasted native output).  The public geometry validator intentionally
    rejects those views before native dispatch.  Keep this normalization at
    the NISAR provider seam so callers and the Sentinel-1 path retain their
    existing array contracts.

    Parameters
    ----------
    value : object
        NumPy array or Torch tensor returned by the geometry operation.

    Returns
    -------
    object
        A same-dtype, one-dimensional contiguous value.  Torch tensors remain
        on their original device.

    """
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value).reshape(-1)
    contiguous = getattr(value, "contiguous", None)
    if callable(contiguous):
        normalized = contiguous()
        reshape = getattr(normalized, "reshape", None)
        return reshape(-1) if callable(reshape) else normalized
    return np.ascontiguousarray(np.asarray(value)).reshape(-1)


@dataclass(frozen=True, slots=True)
class NisarPairState:
    """Minimal state consumed by :meth:`Stack.coregister_scenes`.

    The bounded provider does not estimate residual offsets.  Explicit zero
    values make that fact part of the state rather than leaving marker
    generation to infer missing fields.
    """

    pair_id: str
    range_shift_px: float = 0.0
    azimuth_shift_px: float = 0.0
    esd_azimuth_shift_px: float = 0.0
    amplitude_residual_rg_px: float = 0.0
    stage_timings_s: dict[str, float] | None = None
    coregistration_timings_s: dict[str, float] | None = None


@dataclass(frozen=True, slots=True)
class _DenseRadarMapping:
    """Secondary source coordinates for one Reference radar tile."""

    azimuth: np.ndarray
    range_index: np.ndarray
    valid: np.ndarray
    source_bounds: tuple[int, int, int, int] | None


def _apply_range_offset_flatten(
    secondary: np.ndarray,
    secondary_range_index: np.ndarray,
    *,
    primary_col_origin: int,
    range_spacing_m: float,
    wavelength_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply the NISAR ellipsoidal range-offset phase to one aligned tile.

    The NISAR RIFG convention removes the geometric screen from the complex
    interferogram.  Since scene stores retain the aligned secondary SLC and
    form ``reference * conj(secondary)`` later, the inverse-conjugate screen
    is applied to the secondary here.  The resulting interferogram therefore
    carries ``exp(-1j * phase)`` with the ISCE3 range-offset convention
    ``phase = 4*pi*range_spacing/wavelength*(secondary-reference)``.

    Parameters
    ----------
    secondary : numpy.ndarray
        Aligned secondary SLC tile.
    secondary_range_index : numpy.ndarray
        Secondary fractional range coordinates for each reference pixel.
    primary_col_origin : int
        Full-grid range origin of the reference tile.
    range_spacing_m, wavelength_m : float
        Radar range spacing and wavelength.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Flattened secondary tile and applied phase screen in radians.

    """
    if secondary.ndim != 2 or secondary_range_index.shape != secondary.shape:
        reject_invalid_state("range-offset flatten inputs must be matching 2-D tiles")
    primary_range = (
        primary_col_origin + np.arange(secondary.shape[1], dtype=np.float64)[None, :]
    )
    range_offset = np.asarray(secondary_range_index, dtype=np.float64) - primary_range
    phase = (4.0 * np.pi * range_spacing_m / wavelength_m) * range_offset
    flattened = np.asarray(secondary, dtype=np.complex64) * np.exp(1j * phase)
    return flattened.astype(np.complex64, copy=False), phase.astype(np.float32)


def _sanitize_phase_screen(phase: np.ndarray) -> np.ndarray:
    """Replace invalid phase-screen lanes with neutral finite phase.

    Parameters
    ----------
    phase : numpy.ndarray
        Phase-screen values in radians.

    Returns
    -------
    numpy.ndarray
        Finite ``float32`` phase-screen values, with invalid lanes set to
        zero radians.

    """
    return np.where(np.isfinite(phase), phase, 0.0).astype(np.float32, copy=False)


def _window(value: object, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Validate a row/column crop against one source shape."""
    if value is None:
        mission = "NISAR RSLC Stack"
        capability = "scene-production"
        reason = (
            "bounded scene production requires an explicit nisar_window; "
            "full-scene promotion is unsupported"
        )
        raise UnsupportedStackCapabilityError(
            mission,
            capability,
            reason,
        )
    if not isinstance(value, (tuple, list)) or len(value) != 4:
        reject_invalid_state(
            "NISAR provider window must be (row_start, row_stop, col_start, col_stop)"
        )
    try:
        row_start, row_stop, col_start, col_stop = (int(item) for item in value)
    except (TypeError, ValueError) as error:
        reject_invalid_state(f"NISAR provider window is not integral: {error}")
    if not (
        0 <= row_start < row_stop <= shape[0] and 0 <= col_start < col_stop <= shape[1]
    ):
        reject_invalid_state(
            f"NISAR provider window {(row_start, row_stop, col_start, col_stop)} "
            f"is outside source shape {shape}"
        )
    return row_start, row_stop, col_start, col_stop


def _tile_shape(value: object) -> tuple[int, int]:
    """Validate the full-scene tile shape."""
    if value is None:
        return (2048, 2048)
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        reject_invalid_state("NISAR tile shape must be (rows, cols)")
    try:
        rows, cols = (int(item) for item in value)
    except (TypeError, ValueError) as error:
        reject_invalid_state(f"NISAR tile shape is not integral: {error}")
    if rows < 1 or cols < 1:
        reject_invalid_state("NISAR tile dimensions must be positive")
    return rows, cols


def _iter_tiles(
    bounds: tuple[int, int, int, int],
    tile_shape: tuple[int, int],
) -> Iterator[tuple[int, int, int, int]]:
    """Yield deterministic row-major tiles within ``bounds``."""
    row_start, row_stop, col_start, col_stop = bounds
    tile_rows, tile_cols = tile_shape
    for tile_row_start in range(row_start, row_stop, tile_rows):
        for tile_col_start in range(col_start, col_stop, tile_cols):
            yield (
                tile_row_start,
                min(tile_row_start + tile_rows, row_stop),
                tile_col_start,
                min(tile_col_start + tile_cols, col_stop),
            )


def _full_primary_bounds(
    primary_product: SLCProduct,
    secondary_product: SLCProduct,
    *,
    device: str,
    dem: DEM | None,
    height_m: float | None,
) -> tuple[int, int, int, int]:
    """Return the full Primary grid; invalid Secondary coverage is masked."""
    if not isinstance(primary_product.grid, RadarGrid) or not isinstance(
        secondary_product.grid, RadarGrid
    ):
        reject_invalid_state("NISAR full-scene overlap requires radar products")
    _ = device, dem, height_m
    return (0, primary_product.grid.shape[0], 0, primary_product.grid.shape[1])


def _full_stack_reference_bounds(
    products: Mapping[str, SLCProduct],
    reference: str | None = None,
    *,
    device: str,
    dem: DEM | None,
    height_m: float | None,
) -> tuple[int, int, int, int]:
    """Intersect every acquisition onto one stable Reference radar grid."""
    primary_product = products[reference]
    if not isinstance(primary_product.grid, RadarGrid):
        reject_invalid_state("NISAR full Stack Reference must use a radar grid")
    _ = products, device, dem, height_m
    return (0, primary_product.grid.shape[0], 0, primary_product.grid.shape[1])


def _numpy_geometry(value: object, *, dtype: np.dtype[Any]) -> np.ndarray:
    """Move one geometry field to a contiguous NumPy array."""
    detach = getattr(value, "detach", None)
    if callable(detach):
        value = detach()
    cpu = getattr(value, "cpu", None)
    if callable(cpu):
        value = cpu()
    numpy = getattr(value, "numpy", None)
    if callable(numpy):
        value = numpy()
    return np.ascontiguousarray(np.asarray(value, dtype=dtype))


def _dense_secondary_mapping(
    primary_product: SLCProduct,
    secondary_product: SLCProduct,
    bounds: tuple[int, int, int, int],
    *,
    device: str,
    dem: DEM,
    lanczos_a: int = 4,
) -> _DenseRadarMapping:
    """Map every Reference tile pixel into the secondary radar grid."""
    from faninsar.processing.geometry import RadarGeometryModel
    from faninsar.processing.geometry.prepare_production import (
        run_geo2rdr,
        run_rdr2geo,
    )

    if not isinstance(primary_product.grid, RadarGrid) or not isinstance(
        secondary_product.grid, RadarGrid
    ):
        reject_invalid_state("NISAR dense coregistration requires radar products")
    row_start, row_stop, col_start, col_stop = bounds
    azimuth, range_index = np.meshgrid(
        np.arange(row_start, row_stop, dtype=np.float64),
        np.arange(col_start, col_stop, dtype=np.float64),
        indexing="ij",
    )
    primary_model = RadarGeometryModel.from_radar_grid(
        primary_product.grid, primary_product.orbit
    )
    secondary_model = RadarGeometryModel.from_radar_grid(
        secondary_product.grid, secondary_product.orbit
    )
    tile_shape = azimuth.shape
    ground = run_rdr2geo(
        primary_model,
        azimuth.reshape(-1),
        range_index.reshape(-1),
        dem,
        device=device,
        doppler_tol_hz=0.1,
    )
    ground_valid = _numpy_geometry(ground.converged, dtype=np.dtype(bool)).reshape(
        tile_shape
    )
    latitude = _numpy_geometry(ground.latitude_deg, dtype=np.dtype(np.float64)).reshape(
        tile_shape
    )
    longitude = _numpy_geometry(
        ground.longitude_deg, dtype=np.dtype(np.float64)
    ).reshape(tile_shape)
    height = _numpy_geometry(ground.height_m, dtype=np.dtype(np.float64)).reshape(
        tile_shape
    )
    ground_valid &= np.isfinite(latitude) & np.isfinite(longitude) & np.isfinite(height)
    mapped = run_geo2rdr(
        secondary_model,
        np.where(ground_valid, latitude, 0.0).reshape(-1),
        np.where(ground_valid, longitude, 0.0).reshape(-1),
        np.where(ground_valid, height, 0.0).reshape(-1),
        device=device,
        doppler_tol_hz=0.1,
    )
    secondary_azimuth = _numpy_geometry(
        mapped.azimuth_index, dtype=np.dtype(np.float64)
    ).reshape(tile_shape)
    secondary_range = _numpy_geometry(
        mapped.range_index, dtype=np.dtype(np.float64)
    ).reshape(tile_shape)
    valid = (
        ground_valid
        & _numpy_geometry(mapped.converged, dtype=np.dtype(bool)).reshape(tile_shape)
        & np.isfinite(secondary_azimuth)
        & np.isfinite(secondary_range)
        & (secondary_azimuth >= 0.0)
        & (secondary_azimuth <= secondary_product.grid.shape[0] - 1.0)
        & (secondary_range >= 0.0)
        & (secondary_range <= secondary_product.grid.shape[1] - 1.0)
    )
    if not np.any(valid):
        finite_latitude = latitude[np.isfinite(latitude)]
        finite_longitude = longitude[np.isfinite(longitude)]
        finite_azimuth = secondary_azimuth[np.isfinite(secondary_azimuth)]
        finite_range = secondary_range[np.isfinite(secondary_range)]
        logger.warning(
            "NISAR dense tile has no secondary coverage: "
            "primary_bounds=%s ground_valid_count=%d "
            "mapped_converged_count=%d "
            "latitude_range=%s longitude_range=%s "
            "mapped_azimuth_range=%s mapped_range_range=%s "
            "secondary_grid_shape=%s",
            bounds,
            int(np.count_nonzero(ground_valid)),
            int(
                np.count_nonzero(
                    _numpy_geometry(mapped.converged, dtype=np.dtype(bool))
                )
            ),
            None
            if finite_latitude.size == 0
            else (float(np.min(finite_latitude)), float(np.max(finite_latitude))),
            None
            if finite_longitude.size == 0
            else (
                float(np.min(finite_longitude)),
                float(np.max(finite_longitude)),
            ),
            None
            if finite_azimuth.size == 0
            else (float(np.min(finite_azimuth)), float(np.max(finite_azimuth))),
            None
            if finite_range.size == 0
            else (float(np.min(finite_range)), float(np.max(finite_range))),
            secondary_product.grid.shape,
        )
        return _DenseRadarMapping(
            azimuth=np.zeros_like(secondary_azimuth),
            range_index=np.zeros_like(secondary_range),
            valid=valid,
            source_bounds=None,
        )
    halo = int(lanczos_a) + 1
    source_row_start = max(0, int(np.floor(np.min(secondary_azimuth[valid]))) - halo)
    source_row_stop = min(
        secondary_product.grid.shape[0],
        int(np.ceil(np.max(secondary_azimuth[valid]))) + halo + 1,
    )
    source_col_start = max(0, int(np.floor(np.min(secondary_range[valid]))) - halo)
    source_col_stop = min(
        secondary_product.grid.shape[1],
        int(np.ceil(np.max(secondary_range[valid]))) + halo + 1,
    )
    return _DenseRadarMapping(
        azimuth=secondary_azimuth - source_row_start,
        range_index=secondary_range - source_col_start,
        valid=valid,
        source_bounds=(
            source_row_start,
            source_row_stop,
            source_col_start,
            source_col_stop,
        ),
    )


def _lanczos_source_coverage(
    samples: np.ndarray,
    azimuth: np.ndarray,
    range_index: np.ndarray,
    *,
    lanczos_a: int = 4,
) -> np.ndarray:
    """Return destinations whose complete Lanczos source support is valid."""
    from scipy.ndimage import map_coordinates, minimum_filter

    source_valid = (
        np.isfinite(samples.real) & np.isfinite(samples.imag) & (np.abs(samples) > 0.0)
    )
    support_width = 2 * int(lanczos_a) + 1
    full_support = minimum_filter(
        source_valid.astype(np.uint8),
        size=support_width,
        mode="constant",
        cval=0,
    )
    sampled = map_coordinates(
        full_support,
        [azimuth, range_index],
        order=0,
        mode="constant",
        cval=0,
    )
    return np.asarray(sampled, dtype=bool)


def _tile_geo_geocoder(
    primary_product: SLCProduct,
    target: GeoGrid,
    *,
    device: str,
    dem: DEM,
) -> Geocoder:
    """Build the forward-geocoding engine shared by one radar tile's layers.

    The engine owns exactly one Geo2Rdr LUT for the tile, so multi-layer
    flows (aligned pair, interferogram-stage phase screen) reuse one solve.

    """
    from faninsar.processing.geocoding.geocoder import Geocoder
    from faninsar.processing.geometry import RadarGeometryModel
    from faninsar.processing.mosaicking.grid import GeoGridSpec

    if not isinstance(primary_product.grid, RadarGrid):
        reject_invalid_state("NISAR Geo coregistration requires a radar product")
    a, b, c, d, e, f = target.transform
    if b != 0.0 or d != 0.0:
        reject_invalid_state("NISAR Geo coregistration requires a north-up grid")
    grid = GeoGridSpec(
        crs=target.crs,
        transform=(c, a, 0.0, f, 0.0, e),
        width=target.shape[1],
        height=target.shape[0],
        resolution_m=(abs(a), abs(e)),
    )
    geometry = RadarGeometryModel.from_radar_grid(
        primary_product.grid,
        primary_product.orbit,
    )
    return Geocoder(
        geometry,
        grid,
        dem=dem,
        full_radar_shape=primary_product.grid.shape,
        device=device,
    )


def _geocode_aligned_radar_tile(
    primary_product: SLCProduct,
    reference: np.ndarray,
    secondary: np.ndarray,
    radar_bounds: tuple[int, int, int, int],
    target: GeoGrid,
    *,
    device: str,
    dem: DEM,
    geocoder: Geocoder | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-geocode aligned complex tiles through Geo2Rdr + Lanczos.

    Parameters
    ----------
    primary_product : SLCProduct
        Reference product supplying the radar geometry and shape.
    reference : numpy.ndarray
        Aligned reference complex tile in the local radar frame.
    secondary : numpy.ndarray
        Aligned secondary complex tile in the local radar frame.
    radar_bounds : tuple[int, int, int, int]
        ``(row_start, row_stop, col_start, col_stop)`` of the radar tile;
        LUT coordinates are shifted into this local frame.
    target : GeoGrid
        Geographic target grid of the tile.
    device : str
        Execution device for the LUT solve and the Lanczos kernels.
    dem : DEM
        Per-pixel ellipsoidal height source for the LUT solve.
    geocoder : Geocoder, optional
        Engine whose LUT is reused across the tile's layers; built from
        ``primary_product``/``target`` when omitted.

    """
    from faninsar.processing.geocoding.geo_resample import sample

    if geocoder is None:
        geocoder = _tile_geo_geocoder(
            primary_product,
            target,
            device=device,
            dem=dem,
        )
    row_start, _row_stop, col_start, _col_stop = radar_bounds
    coordinates = geocoder.coordinates().to_layer_frame(
        origin=(row_start, col_start),
    )
    primary_geo, primary_valid = sample(
        reference,
        coordinates,
        kind="complex",
        device=device,
    )
    secondary_geo, secondary_valid = sample(
        secondary,
        coordinates,
        kind="complex",
        device=device,
    )
    primary_valid &= _lanczos_source_coverage(
        reference,
        coordinates.az,
        coordinates.rg,
    )
    secondary_valid &= _lanczos_source_coverage(
        secondary,
        coordinates.az,
        coordinates.rg,
    )
    primary_geo[~primary_valid] = np.complex64(np.nan + 1j * np.nan)
    secondary_geo[~secondary_valid] = np.complex64(np.nan + 1j * np.nan)
    return primary_geo, secondary_geo


def _geo_tile_for_radar_crop(
    product: SLCProduct,
    bounds: tuple[int, int, int, int],
    target: GeoGrid,
    *,
    device: str,
    dem: DEM,
) -> tuple[GeoGrid, int, int]:
    """Map radar-crop control points to a bounded target-grid window."""
    from faninsar.processing.geometry import RadarGeometryModel
    from faninsar.processing.geometry.prepare_production import run_rdr2geo

    if not isinstance(product.grid, RadarGrid):
        reject_invalid_state("NISAR Geo tiling requires a radar product")
    row_start, row_stop, col_start, col_stop = bounds
    azimuth_axis = np.linspace(row_start, row_stop - 1, num=3, dtype=np.float64)
    range_axis = np.linspace(col_start, col_stop - 1, num=3, dtype=np.float64)
    azimuth_grid, range_grid = np.meshgrid(
        azimuth_axis,
        range_axis,
        indexing="ij",
    )
    model = RadarGeometryModel.from_radar_grid(product.grid, product.orbit)
    ground = run_rdr2geo(
        model,
        azimuth_grid.reshape(-1),
        range_grid.reshape(-1),
        dem,
        device=device,
        doppler_tol_hz=0.1,
    )
    valid = np.asarray(ground.converged, dtype=bool)
    latitude = np.asarray(ground.latitude_deg, dtype=np.float64)
    longitude = np.asarray(ground.longitude_deg, dtype=np.float64)
    valid &= np.isfinite(latitude) & np.isfinite(longitude)
    if not np.any(valid):
        reject_invalid_state("NISAR radar tile has no converged geographic corners")
    a, b, c, d, e, f = target.transform
    if b != 0.0 or d != 0.0:
        reject_invalid_state("chunked NISAR Geo production requires a north-up grid")
    normalized_crs = target.crs.upper().replace(" ", "")
    if normalized_crs in {"EPSG:4326", "OGC:CRS84", "CRS84"}:
        x_coordinates = longitude[valid]
        y_coordinates = latitude[valid]
    else:
        try:
            from pyproj import Transformer

            transformer = Transformer.from_crs(
                "EPSG:4326",
                target.crs,
                always_xy=True,
            )
            x_coordinates, y_coordinates = transformer.transform(
                longitude[valid],
                latitude[valid],
            )
        except Exception as error:
            logger.exception("NISAR tile coordinates cannot be projected")
            reject_invalid_state(
                f"NISAR geo_grid CRS cannot project WGS84 coordinates: {error}"
            )
        x_coordinates = np.asarray(x_coordinates, dtype=np.float64)
        y_coordinates = np.asarray(y_coordinates, dtype=np.float64)
    finite = np.isfinite(x_coordinates) & np.isfinite(y_coordinates)
    if not np.any(finite):
        reject_invalid_state("NISAR radar tile has no finite projected coordinates")
    columns = (x_coordinates[finite] - c) / a
    rows = (y_coordinates[finite] - f) / e
    # Two pixels retain the nearest-neighbour support at tile boundaries.
    target_row_start = max(0, int(np.floor(np.min(rows))) - 2)
    target_row_stop = min(target.shape[0], int(np.ceil(np.max(rows))) + 3)
    target_col_start = max(0, int(np.floor(np.min(columns))) - 2)
    target_col_stop = min(target.shape[1], int(np.ceil(np.max(columns))) + 3)
    if target_row_start >= target_row_stop or target_col_start >= target_col_stop:
        reject_invalid_state("NISAR radar tile lies outside the configured geo_grid")
    local = GeoGrid(
        shape=(
            target_row_stop - target_row_start,
            target_col_stop - target_col_start,
        ),
        crs=target.crs,
        transform=(
            a,
            b,
            c + target_col_start * a + target_row_start * b,
            d,
            e,
            f + target_col_start * d + target_row_start * e,
        ),
    )
    return local, target_row_start, target_col_start


def _persisted_reference_tile(
    store: CoregisteredSceneStore,
    tag: str,
    shape: tuple[int, int],
) -> np.ndarray:
    """Return one tile of the already committed Reference scene product."""
    unit = store.unit_map().get(tag)
    if unit is None or unit.shape != tuple(shape):
        reject_invalid_state(
            f"persisted NISAR Reference has no tile {tag!r} of shape {shape}; "
            "recoregister with overwrite=True"
        )
    payload, _ = store.read(tag)
    return np.asarray(payload, dtype=np.complex64)


def _tile_resume_identity(payload: Mapping[str, object]) -> str:
    """Hash the scientific and tiling inputs for one resumable tile."""
    try:
        encoded = json.dumps(
            dict(payload),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    except (TypeError, ValueError) as error:
        reject_invalid_state(f"NISAR tile identity is not canonical: {error}")
    return hashlib.sha256(encoded).hexdigest()


def _require_checkpoint_policy(
    checkpoint_root: Path | None,
    verification: str,
    integrity_root: Path | None,
) -> None:
    """Validate the opt-in NISAR tile checkpoint policy."""
    if verification not in {"fast", "strict"}:
        reject_invalid_state(
            f"verification must be 'fast' or 'strict', got {verification!r}"
        )
    if verification == "strict" and (checkpoint_root is None or integrity_root is None):
        reject_invalid_state(
            "strict NISAR checkpoint verification requires both checkpoint_root "
            "and integrity_root"
        )


def _checkpoint_token(value: object) -> str:
    """Return a safe single-component checkpoint locator token."""
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value)).strip("._")
    return text or "unit"


def _tile_unit_locator(
    role: str,
    date_id: str,
    channel: tuple[str, str],
    window: tuple[int, int, int, int],
) -> str:
    """Return the stable locator for one absolute source window.

    The local tile index is deliberately absent: extending a request can shift
    that index while the physical source window stays unchanged.
    """
    row_start, row_stop, col_start, col_stop = window
    return _checkpoint_token(
        f"nisar-{role}-{date_id}-{channel[0]}{channel[1]}-"
        f"r{row_start}_{row_stop}-c{col_start}_{col_stop}"
    )


def _orbit_metadata_identity(orbit: object) -> dict[str, object] | None:
    """Return cheap orbit provenance for one source without payload hashing."""
    if orbit is None:
        return None
    vectors = tuple(getattr(orbit, "vectors", ()) or ())
    first = getattr(vectors[0], "time", None) if vectors else None
    last = getattr(vectors[-1], "time", None) if vectors else None
    return {
        "reference_frame": getattr(orbit, "reference_frame", None),
        "source": getattr(orbit, "source", None),
        "vector_count": len(vectors),
        "first_time": None if first is None else first.isoformat(),
        "last_time": None if last is None else last.isoformat(),
    }


def _tile_checkpoint_specification(
    *,
    role: str,
    date_id: str,
    reference_id: str,
    domain: str,
    tile_bounds: tuple[int, int, int, int],
    tile_output_shape: tuple[int, int],
    tile_shape: tuple[int, int] | None,
    grid_shape: tuple[int, int],
    grid_identity: str,
    channel: tuple[str, str],
    dem_identity: str,
    geometry: str,
    flatten_stage: str,
    source: str,
    admission: Mapping[str, object],
    orbit: Mapping[str, object] | None,
    reference_unit: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return the small scientific specification of one NISAR tile unit."""
    specification: dict[str, object] = {
        "schema": "nisar_scene_tile_checkpoint_v1",
        "role": role,
        "date": date_id,
        "reference_id": reference_id,
        "domain": domain,
        "tile_window": list(tile_bounds),
        "tile_output_shape": list(tile_output_shape),
        "tile_shape": None if tile_shape is None else list(tile_shape),
        "grid_shape": list(grid_shape),
        "grid_identity": grid_identity,
        "channel": list(channel),
        "dem_identity": dem_identity,
        "geometry": geometry,
        "source": source,
        "admission": dict(admission),
        "orbit": None if orbit is None else dict(orbit),
        "correction": {
            "range_offset_flatten": "nisar_ellipsoidal_v1",
            "flatten_stage": flatten_stage,
        },
    }
    if reference_unit is not None:
        specification["reference_unit"] = dict(reference_unit)
    return specification


def _specification_identity(payload: Mapping[str, object]) -> str:
    """Return the canonical small-metadata identity of one tile specification."""
    return _tile_resume_identity(payload)


def _checkpoint_lineage(entry: Mapping[str, object]) -> dict[str, str]:
    """Return one checkpoint lineage record with only string values."""
    lineage: dict[str, str] = {}
    for key, value in entry.items():
        if value is None:
            continue
        lineage[str(key)] = (
            value
            if isinstance(value, str)
            else json.dumps(value, sort_keys=True, separators=(",", ":"))
        )
    return lineage


def _load_reusable_checkpoint(
    store: UnitCheckpointStore,
    unit_id: str,
    specification: Mapping[str, object],
) -> UnitCheckpoint | None:
    """Load one committed tile, treating a structural rejection as a miss."""
    try:
        return store.load(unit_id, specification)
    except InvalidProcessingStateError as error:
        logger.warning(
            "%s: committed NISAR checkpoint is not reusable (%s); recomputing",
            unit_id,
            error,
        )
        return None


def _verify_committed_checkpoint(
    checkpoint: UnitCheckpoint,
    *,
    integrity_root: Path,
) -> bool:
    """Return whether strict bytes match this checkpoint's own baseline."""
    from faninsar.stack.integrity import verify_integrity

    verdict = verify_integrity(
        integrity_root,
        checkpoint.path,
        strict=True,
        write_id=checkpoint.write_id,
    )
    return verdict.status == "verified"


def _establish_committed_checkpoint(
    checkpoint: UnitCheckpoint,
    *,
    integrity_root: Path,
) -> None:
    """Record a strict baseline immediately after a new checkpoint commit."""
    from faninsar.stack.integrity import establish_integrity

    establish_integrity(integrity_root, checkpoint.path, write_id=checkpoint.write_id)


def _replay_tile_checkpoint(
    writer: SceneWriter,
    checkpoint: UnitCheckpoint,
    *,
    tag: str,
    row_origin: int,
    col_origin: int,
) -> None:
    """Replay committed NISAR arrays at the current scene placement."""
    phase_state = checkpoint.phase_state or {}
    phase_screen = (
        checkpoint.read_phase()
        if phase_state.get("flatten_stage") == "interferogram"
        else None
    )
    writer.add_unit(
        tag=tag,
        payload=checkpoint.read_slc(),
        row_origin=int(row_origin),
        col_origin=int(col_origin),
        scientific_lineage=checkpoint.scientific_lineage,
        phase_state=checkpoint.phase_state,
        phase_screen=phase_screen,
        valid_mask=checkpoint.read_valid(),
    )


def _finite_complex_support(samples: np.ndarray) -> np.ndarray:
    """Return native finite support without treating a zero echo as missing."""
    return np.asarray(np.isfinite(samples.real) & np.isfinite(samples.imag), dtype=bool)


def _read_padded_window(
    sensor: Any,
    handle: object,
    bounds: tuple[int, int, int, int],
    shape: tuple[int, int],
    *,
    channel: tuple[str, str],
) -> np.ndarray:
    """Read ``bounds`` clipped to ``shape``; samples outside it are NaN.

    The window is defined by the Reference, so it may extend past a
    secondary grid; those samples are invalid rather than zero.
    """
    row_start, row_stop, col_start, col_stop = bounds
    clipped = (
        max(row_start, 0),
        min(row_stop, shape[0]),
        max(col_start, 0),
        min(col_stop, shape[1]),
    )
    if clipped == bounds:
        return np.asarray(
            sensor.read_slc_window(
                handle,
                (slice(row_start, row_stop), slice(col_start, col_stop)),
                frequency=channel[0],
                polarization=channel[1],
            ),
            dtype=np.complex64,
        )
    output = np.full(
        (row_stop - row_start, col_stop - col_start),
        np.complex64(np.nan + 1j * np.nan),
    )
    if clipped[0] < clipped[1] and clipped[2] < clipped[3]:
        output[
            clipped[0] - row_start : clipped[1] - row_start,
            clipped[2] - col_start : clipped[3] - col_start,
        ] = sensor.read_slc_window(
            handle,
            (slice(clipped[0], clipped[1]), slice(clipped[2], clipped[3])),
            frequency=channel[0],
            polarization=channel[1],
        )
    return output


def _radar_crop(
    product: SLCProduct,
    array: np.ndarray,
    bounds: tuple[int, int, int, int],
) -> RadarSLC:
    """Attach one native crop to a matching radar product contract."""
    if not isinstance(product.grid, RadarGrid):
        reject_invalid_state("NISAR RSLC provider requires radar-grid products")
    row_start, row_stop, col_start, col_stop = bounds
    grid = replace(
        product.grid,
        shape=(row_stop - row_start, col_stop - col_start),
        starting_slant_range_m=(
            product.grid.starting_slant_range_m
            + col_start * product.grid.range_spacing_m
        ),
        sensing_start=product.grid.sensing_start
        + timedelta(seconds=row_start * product.grid.azimuth_time_interval_s),
    )
    descriptor = replace(product.samples, shape=grid.shape)
    return RadarSLC(
        product=replace(product, grid=grid, samples=descriptor),
        samples=np.asarray(array, dtype=np.complex64),
    )


def _shared_radar_window(
    reference: RadarGrid,
    secondary: RadarGrid,
    primary_bounds: tuple[int, int, int, int],
    *,
    primary_product: SLCProduct | None = None,
    secondary_product: SLCProduct | None = None,
    device: str = "cpu",
    dem: DEM | None = None,
    height_m: float | None = None,
) -> tuple[int, int, int, int]:
    """Map a reference crop onto the secondary radar grid physically.

    NISAR acquisitions can have different zero-Doppler starts and slant-range
    origins.  A common pixel index is therefore not a common physical target;
    this mapping keeps the target range/time and only then selects secondary
    indices.
    """
    row_start, row_stop, col_start, col_stop = primary_bounds
    target_time = reference.sensing_start + timedelta(
        seconds=row_start * reference.azimuth_time_interval_s
    )
    target_range = (
        reference.starting_slant_range_m + col_start * reference.range_spacing_m
    )
    secondary_row_start = round(
        (target_time - secondary.sensing_start).total_seconds()
        / secondary.azimuth_time_interval_s
    )
    secondary_col_start = round(
        (target_range - secondary.starting_slant_range_m) / secondary.range_spacing_m
    )
    rows = row_stop - row_start
    cols = col_stop - col_start
    secondary_bounds = (
        secondary_row_start,
        secondary_row_start + rows,
        secondary_col_start,
        secondary_col_start + cols,
    )
    if primary_product is None or secondary_product is None:
        # Explicit degraded mode for callers that only have grid metadata.
        # A normalized NISAR pair always supplies products and therefore uses
        # the physical geometry seam below, even when this seed is in bounds.
        _window(secondary_bounds, secondary.shape)
        return secondary_bounds
    return _geometry_shared_radar_window(
        primary_product,
        secondary_product,
        primary_bounds,
        device=device,
        dem=dem,
        height_m=height_m,
    )


def _geometry_shared_radar_window(
    primary_product: SLCProduct,
    secondary_product: SLCProduct,
    primary_bounds: tuple[int, int, int, int],
    *,
    device: str,
    dem: DEM | None = None,
    height_m: float | None = None,
) -> tuple[int, int, int, int]:
    """Map a bounded crop through the shared Radar→Geo→Radar geometry seam."""
    from faninsar.processing.geometry import ConstantDEM, RadarGeometryModel
    from faninsar.processing.geometry.prepare_production import (
        run_geo2rdr,
        run_rdr2geo,
    )

    if not isinstance(primary_product.grid, RadarGrid) or not isinstance(
        secondary_product.grid, RadarGrid
    ):
        reject_invalid_state("NISAR geometry crop mapping requires radar products")
    primary_bounds = _window(primary_bounds, primary_product.grid.shape)
    if dem is None and height_m is None:
        reject_invalid_state(
            "NISAR geometry crop mapping requires an explicit DEM or height"
        )
    if dem is not None and height_m is not None:
        reject_invalid_state(
            "NISAR geometry crop mapping cannot combine DEM and height inputs"
        )
    if height_m is not None:
        try:
            resolved_height = float(height_m)
        except (TypeError, ValueError) as error:
            reject_invalid_state(f"NISAR geometry mapping height is invalid: {error}")
        if not np.isfinite(resolved_height):
            reject_invalid_state("NISAR geometry mapping height must be finite")
        dem = ConstantDEM(resolved_height)
    row_start, row_stop, col_start, col_stop = primary_bounds
    center_row = np.array(
        [(row_start + row_stop - 1) / 2.0],
        dtype=np.float64,
    )
    center_col = np.array(
        [(col_start + col_stop - 1) / 2.0],
        dtype=np.float64,
    )
    primary_model = RadarGeometryModel.from_radar_grid(
        primary_product.grid,
        primary_product.orbit,
    )
    secondary_model = RadarGeometryModel.from_radar_grid(
        secondary_product.grid,
        secondary_product.orbit,
    )
    try:
        ground = run_rdr2geo(
            primary_model,
            center_row,
            center_col,
            dem,
            device=device,
            doppler_tol_hz=0.1,
        )
    except (RuntimeError, TypeError, ValueError) as error:
        logger.exception("NISAR reference crop geometry mapping failed")
        reject_invalid_state(f"NISAR reference crop rdr2geo failed: {error}")
    converged = getattr(ground, "converged", None)
    converged_values = (
        np.asarray(converged, dtype=bool).reshape(-1)
        if converged is not None
        else np.array([], dtype=bool)
    )
    if not converged_values.size or not bool(converged_values[0]):
        reject_invalid_state("NISAR reference crop target did not converge in rdr2geo")
    try:
        ground_latitude = _contiguous_geometry_input(ground.latitude_deg)
        ground_longitude = _contiguous_geometry_input(ground.longitude_deg)
        ground_height = _contiguous_geometry_input(ground.height_m)
    except AttributeError as error:
        reject_invalid_state(
            f"NISAR reference crop rdr2geo result is missing coordinates: {error}"
        )
    try:
        mapped = run_geo2rdr(
            secondary_model,
            ground_latitude,
            ground_longitude,
            ground_height,
            device=device,
            doppler_tol_hz=0.1,
        )
    except (RuntimeError, TypeError, ValueError) as error:
        logger.exception("NISAR secondary crop geometry mapping failed")
        reject_invalid_state(f"NISAR secondary crop geo2rdr failed: {error}")
    mapped_converged = getattr(mapped, "converged", None)
    mapped_converged_values = (
        np.asarray(mapped_converged, dtype=bool).reshape(-1)
        if mapped_converged is not None
        else np.array([], dtype=bool)
    )
    if not mapped_converged_values.size or not bool(mapped_converged_values[0]):
        reject_invalid_state("NISAR shared crop target did not converge in geo2rdr")
    mapped_azimuth = np.asarray(
        getattr(mapped, "azimuth_index", np.array([])), dtype=np.float64
    ).reshape(-1)
    mapped_range = np.asarray(
        getattr(mapped, "range_index", np.array([])), dtype=np.float64
    ).reshape(-1)
    if (
        mapped_azimuth.size == 0
        or mapped_range.size == 0
        or not np.isfinite(mapped_azimuth[0])
        or not np.isfinite(mapped_range[0])
    ):
        reject_invalid_state(
            "NISAR shared crop target returned non-finite radar indices in geo2rdr"
        )
    rows = row_stop - row_start
    cols = col_stop - col_start
    secondary_row_start = round(float(mapped_azimuth[0])) - rows // 2
    secondary_col_start = round(float(mapped_range[0])) - cols // 2
    secondary_bounds = (
        secondary_row_start,
        secondary_row_start + rows,
        secondary_col_start,
        secondary_col_start + cols,
    )
    rows_total, cols_total = secondary_product.grid.shape
    if (
        secondary_bounds[1] <= 0
        or secondary_bounds[0] >= rows_total
        or secondary_bounds[3] <= 0
        or secondary_bounds[2] >= cols_total
    ):
        reject_invalid_state(
            "NISAR mapped secondary radar crop lies outside the source grid"
        )
    return secondary_bounds


def _geo_target(value: object) -> GeoGrid:
    """Normalize a public ``GeoGrid`` or ``GeoGridSpec`` target."""
    if isinstance(value, GeoGrid):
        return value
    if value is None:
        reject_invalid_state(
            "NISAR geographic processing requires an explicit geo_grid target"
        )
    shape = getattr(value, "shape", None)
    if shape is None:
        shape = (getattr(value, "height", 0), getattr(value, "width", 0))
    crs = getattr(value, "crs", None)
    transform = getattr(value, "transform", None)
    if not crs or transform is None:
        reject_invalid_state("NISAR geo_grid must expose crs, transform, and shape")
    try:
        # Canonical ``GridSpec`` stores an affine in GDAL order while the
        # processing ``GeoGrid`` contract stores ``(dx, 0, x0, 0, dy, y0)``.
        from affine import Affine

        affine = Affine(*tuple(transform))
        x0, dx, y0, dy = affine.c, affine.a, affine.f, affine.e
        return GeoGrid(
            shape=(int(shape[0]), int(shape[1])),
            crs=str(crs),
            transform=(float(dx), 0.0, float(x0), 0.0, float(dy), float(y0)),
        )
    except (TypeError, ValueError, IndexError) as error:
        reject_invalid_state(f"invalid NISAR geo_grid target: {error}")


def _provider_window(options: Mapping[str, Any], configured: object) -> object:
    """Resolve the explicit NISAR crop option without changing Stack options."""
    for key in ("nisar_window", "rslc_window", "window"):
        if key in options:
            return options[key]
    return configured


def _geometry_inputs(
    options: Mapping[str, Any],
    *,
    configured_dem: DEM | None,
    configured_height: float | None,
) -> tuple[DEM | None, float | None]:
    """Resolve one DEM source by explicit-call then configured precedence."""
    option_dem = options.get("dem")
    if option_dem is not None:
        return option_dem, None
    option_height = options.get("height_m", options.get("height"))
    if option_height is not None:
        return None, option_height
    if configured_dem is not None:
        return configured_dem, None
    return None, configured_height


def make_nisar_scene_provider(
    *,
    sensor: Any,
    handles: Mapping[Path, Any],
    products: Mapping[str, SLCProduct],
    lineage: Mapping[str, str],
    reference: str,
    channel: tuple[str, str],
    configured_window: object = None,
    configured_tile_shape: object = None,
    configured_dem: DEM | None = None,
    configured_height: float | None = None,
    flatten_stage: str = "coregistration",
    admission_lineage: Mapping[str, Mapping[str, object]] | None = None,
    checkpoint_root: Path | None = None,
    integrity_root: Path | None = None,
    verification: str = "fast",
    **legacy: object,
) -> SceneProductionCallback:
    """Build a callback that publishes one bounded or full NISAR pair scene.

    Parameters
    ----------
    sensor : object
        Normalized sensor exposing ``read_slc_window``.
    handles : mapping of pathlib.Path to object
        Lazy reader handles opened during stack construction.
    products, lineage : mappings
        Date-keyed normalized products and source paths.
    reference : str
        Stack Reference date used in scene manifests.
    channel : tuple of str
        Admitted ``(frequency, polarization)`` pair.
    configured_window : sequence of int, optional
        Default crop as ``(row_start, row_stop, col_start, col_stop)``.
        Omitting it enables chunked full-scene production.
    configured_tile_shape : sequence of int, optional
        Full-scene tile dimensions. Defaults to ``(2048, 2048)``.
    configured_dem : DEM, optional
        Callback-level DEM used when a scene-production call omits ``dem``.
    configured_height : float, optional
        Callback-level constant height used when a scene-production call omits
        both ``dem`` and ``height``.
    flatten_stage : {"coregistration", "interferogram"}, optional
        Stage at which the NISAR range-offset phase screen is applied.
    admission_lineage : mapping, optional
        Date-keyed source identity and optional inventory metadata.  It is
        copied into the scene manifest so canonical source id, channel, and
        policy survive stack publication.  It is not a content snapshot.
    checkpoint_root : pathlib.Path, optional
        Local root of committed NISAR tile checkpoints. ``None`` keeps the
        previous recompute-only behavior.
    integrity_root : pathlib.Path, optional
        Strict integrity baselines owned by the Stack workspace. Required only
        when ``verification="strict"``.
    verification : {"fast", "strict"}, optional
        Checkpoint reuse policy. ``strict`` rereads committed tile payloads
        against their baselines and is never the default.
    **legacy : object
        Removed keyword arguments. The old ``master`` keyword is rejected with
        a migration error.

    Returns
    -------
    SceneProductionCallback
        Provider callback accepted by :class:`StackSceneProvider`.

    """
    if "master" in legacy:
        reject_pair_configuration(
            "make_nisar_scene_provider no longer accepts 'master'; use 'reference'"
        )
    if legacy:
        reject_invalid_state(f"unsupported NISAR provider options: {sorted(legacy)}")
    if reference is None:
        reject_invalid_state("NISAR provider Reference date is required")
    if flatten_stage not in {"coregistration", "interferogram"}:
        reject_invalid_state(
            "NISAR flatten_stage must be 'coregistration' or 'interferogram'"
        )
    _require_checkpoint_policy(
        None if checkpoint_root is None else Path(checkpoint_root),
        verification,
        None if integrity_root is None else Path(integrity_root),
    )
    checkpoint_store = (
        None if checkpoint_root is None else UnitCheckpointStore(Path(checkpoint_root))
    )

    path_dates = {Path(path): date_id for date_id, path in lineage.items()}
    admission_lineage = dict(admission_lineage or {})
    admitted_sources = {
        date_id: _source_id(Path(path)) for date_id, path in lineage.items()
    }

    def produce_pair(
        primary_path: SourceHandle,
        secondary_path: SourceHandle,
        *,
        output_dir: Path,
        options: Mapping[str, Any],
    ) -> NisarPairState:
        def one_path(
            value: SourceHandle | Path | tuple[Path, ...],
            label: str,
        ) -> Path:
            """Resolve one source path from a logical acquisition payload."""
            sources = SourceHandle._from_source(value)._resolve()
            if len(sources) != 1:
                reject_invalid_state(
                    f"NISAR provider requires one RSLC path for {label}"
                )
            return sources[0]

        primary_source = one_path(primary_path, "primary")
        secondary_source = one_path(secondary_path, "secondary")
        primary_date = path_dates.get(primary_source)
        secondary_date = path_dates.get(secondary_source)
        if primary_date is None or secondary_date is None:
            reject_invalid_state("NISAR provider received an unadmitted source path")
        primary_product = products[primary_date]
        secondary_product = products[secondary_date]
        requested_flatten_stage = str(options.get("flatten_stage", flatten_stage))
        if requested_flatten_stage != flatten_stage:
            reject_invalid_state(
                "NISAR provider flatten_stage differs from its admitted configuration"
            )
        mapping_dem, mapping_height = _geometry_inputs(
            options,
            configured_dem=configured_dem,
            configured_height=configured_height,
        )
        if not isinstance(primary_product.grid, RadarGrid) or not isinstance(
            secondary_product.grid, RadarGrid
        ):
            reject_invalid_state("NISAR provider requires normalized radar products")
        if primary_product.grid.wavelength_m != secondary_product.grid.wavelength_m:
            reject_invalid_state("NISAR pair radar wavelengths do not match")
        domain = str(options.get("coregistration_grid", "radar")).lower()
        if mapping_dem is None and mapping_height is None:
            reject_invalid_state(
                "NISAR geometry crop mapping requires an explicit DEM or height "
                "in provider options"
            )
        if mapping_dem is not None and mapping_height is not None:
            reject_invalid_state(
                "NISAR geometry crop mapping cannot combine DEM and height inputs"
            )
        if mapping_dem is None:
            from faninsar.processing.geometry import ConstantDEM

            mapping_dem = ConstantDEM(float(mapping_height))
        dem_identity = _dem_identity(mapping_dem)
        if domain not in {"radar", "geo"}:
            reject_invalid_state(
                f"NISAR provider does not support coordinate domain {domain!r}"
            )
        device = str(options.get("device", "cpu"))
        requested_window = _provider_window(options, configured_window)
        full_scene = requested_window is None
        if full_scene:
            resolved_tile_shape = _tile_shape(configured_tile_shape)
            if primary_date == reference:
                bounds = _full_stack_reference_bounds(
                    products,
                    reference,
                    device=device,
                    dem=mapping_dem,
                    height_m=mapping_height,
                )
            else:
                bounds = _full_primary_bounds(
                    primary_product,
                    secondary_product,
                    device=device,
                    dem=mapping_dem,
                    height_m=mapping_height,
                )
            tiles = tuple(_iter_tiles(bounds, resolved_tile_shape))
        else:
            resolved_tile_shape = None
            # The Reference alone defines the window so its product never
            # depends on which secondary is coregistered first.
            bounds = _window(requested_window, primary_product.grid.shape)
            tiles = (bounds,)
        if domain == "radar":
            grid_shape = (
                bounds[1] - bounds[0],
                bounds[3] - bounds[2],
            )
            grid_identity = scene_grid_identity("radar", grid_shape)
            target = None
        else:
            target = _geo_target(options.get("geo_grid"))
            grid_shape = target.shape
            grid_identity = scene_grid_identity(
                "geo",
                grid_shape,
                {"crs": target.crs, "transform": list(target.transform)},
            )
        scene_dir = Path(options.get("scene_dir") or output_dir)
        reference_dir = Path(
            options.get("reference_scene_dir") or scene_dir.parent / str(primary_date)
        )
        reference_store = (
            CoregisteredSceneStore.open(reference_dir)
            if (reference_dir / "item.json").is_file()
            else None
        )
        if reference_store is not None and (
            reference_store.reference_id != primary_date
            or not reference_store.is_reference
            or reference_store.domain != domain
            or reference_store.grid_shape != tuple(grid_shape)
            or reference_store.grid_identity != grid_identity
        ):
            reject_invalid_state(
                "persisted NISAR Reference scene does not match this request; "
                "recoregister with overwrite=True"
            )
        header: dict[str, object] = {
            "domain": domain,
            "grid_shape": tuple(grid_shape),
            "wavelength_m": float(primary_product.grid.wavelength_m),
            "grid_identity": grid_identity,
            "crs": str(target.crs) if domain == "geo" and target is not None else None,
            "transform": (
                tuple(float(value) for value in target.transform)
                if domain == "geo" and target is not None
                else None
            ),
        }
        reference_writer = (
            None
            if reference_store is not None
            else SceneWriter(
                reference_dir,
                date_id=primary_date,
                reference_id=primary_date,
                mission="nisar",
                overwrite=True,
                **header,  # type: ignore[arg-type]
            )
        )
        secondary_writer = SceneWriter(
            scene_dir,
            date_id=secondary_date,
            reference_id=primary_date,
            mission="nisar",
            overwrite=True,
            **header,  # type: ignore[arg-type]
        )
        reference_claimed = (
            np.zeros(grid_shape, dtype=bool) if domain == "geo" else None
        )
        pair_valid_pixels = 0
        geometry_method = (
            "per_pixel_rdr2geo_geo2rdr_lanczos4" if full_scene else "bounded_window"
        )
        reuse_checkpoints = checkpoint_store is not None and not bool(
            options.get("overwrite", False)
        )
        for tile_index, tile_bounds in enumerate(tiles):
            row_start, row_stop, col_start, col_stop = tile_bounds
            tag = "NISAR_b0" if not full_scene else f"NISAR_b{tile_index:06d}"
            if domain == "radar":
                local_target = None
                row_origin = row_start - bounds[0]
                col_origin = col_start - bounds[2]
                tile_output_shape = (row_stop - row_start, col_stop - col_start)
            else:
                assert target is not None
                if full_scene:
                    local_target, row_origin, col_origin = _geo_tile_for_radar_crop(
                        primary_product,
                        tile_bounds,
                        target,
                        device=device,
                        dem=mapping_dem,
                    )
                else:
                    local_target = target
                    row_origin = 0
                    col_origin = 0
                tile_output_shape = local_target.shape
            reference_locator = _tile_unit_locator(
                "reference", primary_date, channel, tile_bounds
            )
            secondary_locator = _tile_unit_locator(
                "secondary", secondary_date, channel, tile_bounds
            )
            reference_specification = _tile_checkpoint_specification(
                role="reference",
                date_id=primary_date,
                reference_id=reference,
                domain=domain,
                tile_bounds=tile_bounds,
                tile_output_shape=tile_output_shape,
                tile_shape=resolved_tile_shape,
                grid_shape=tuple(grid_shape),
                grid_identity=grid_identity,
                channel=channel,
                dem_identity=dem_identity,
                geometry=geometry_method,
                flatten_stage=requested_flatten_stage,
                source=admitted_sources[primary_date],
                admission=admission_lineage.get(primary_date, {}),
                orbit=_orbit_metadata_identity(primary_product.orbit),
            )
            secondary_specification = _tile_checkpoint_specification(
                role="secondary",
                date_id=secondary_date,
                reference_id=reference,
                domain=domain,
                tile_bounds=tile_bounds,
                tile_output_shape=tile_output_shape,
                tile_shape=resolved_tile_shape,
                grid_shape=tuple(grid_shape),
                grid_identity=grid_identity,
                channel=channel,
                dem_identity=dem_identity,
                geometry=geometry_method,
                flatten_stage=requested_flatten_stage,
                source=admitted_sources[secondary_date],
                admission=admission_lineage.get(secondary_date, {}),
                orbit=_orbit_metadata_identity(secondary_product.orbit),
                reference_unit={
                    "locator": reference_locator,
                    "specification_id": _specification_identity(
                        reference_specification
                    ),
                },
            )
            reference_checkpoint = None
            secondary_checkpoint = None
            if reuse_checkpoints:
                assert checkpoint_store is not None
                reference_checkpoint = _load_reusable_checkpoint(
                    checkpoint_store,
                    reference_locator,
                    reference_specification,
                )
                if (
                    reference_checkpoint is not None
                    and verification == "strict"
                    and not _verify_committed_checkpoint(
                        reference_checkpoint,
                        integrity_root=Path(integrity_root),  # type: ignore[arg-type]
                    )
                ):
                    logger.warning(
                        "%s: strict integrity did not verify the committed tile; "
                        "recomputing it",
                        reference_locator,
                    )
                    reference_checkpoint = None
                secondary_checkpoint = _load_reusable_checkpoint(
                    checkpoint_store,
                    secondary_locator,
                    secondary_specification,
                )
                if (
                    secondary_checkpoint is not None
                    and verification == "strict"
                    and not _verify_committed_checkpoint(
                        secondary_checkpoint,
                        integrity_root=Path(integrity_root),  # type: ignore[arg-type]
                    )
                ):
                    logger.warning(
                        "%s: strict integrity did not verify the committed tile; "
                        "recomputing it",
                        secondary_locator,
                    )
                    secondary_checkpoint = None
            if reference_checkpoint is not None and secondary_checkpoint is not None:
                primary_array = reference_checkpoint.read_slc()
                if reference_writer is not None:
                    _replay_tile_checkpoint(
                        reference_writer,
                        reference_checkpoint,
                        tag=tag,
                        row_origin=row_origin,
                        col_origin=col_origin,
                    )
                if domain == "geo":
                    assert reference_claimed is not None
                    row_slice = slice(row_origin, row_origin + tile_output_shape[0])
                    col_slice = slice(col_origin, col_origin + tile_output_shape[1])
                    reference_claimed[row_slice, col_slice] |= _finite_complex_support(
                        primary_array
                    )
                _replay_tile_checkpoint(
                    secondary_writer,
                    secondary_checkpoint,
                    tag=tag,
                    row_origin=row_origin,
                    col_origin=col_origin,
                )
                pair_valid_pixels += int(
                    np.sum(
                        _finite_complex_support(primary_array)
                        & _finite_complex_support(secondary_checkpoint.read_slc())
                    )
                )
                continue
            # A secondary unit is bound to the Reference unit it consumed, so
            # it is only replayed together with that Reference tile.  A
            # Reference recomputation recomputes this secondary locally.
            secondary_checkpoint = None
            dense_mapping: _DenseRadarMapping | None = None
            if full_scene:
                dense_mapping = _dense_secondary_mapping(
                    primary_product,
                    secondary_product,
                    tile_bounds,
                    device=device,
                    dem=mapping_dem,
                )
                secondary_bounds = dense_mapping.source_bounds
            else:
                secondary_bounds = _shared_radar_window(
                    primary_product.grid,
                    secondary_product.grid,
                    tile_bounds,
                    primary_product=primary_product,
                    secondary_product=secondary_product,
                    device=device,
                    dem=mapping_dem,
                    height_m=mapping_height,
                )
            if secondary_bounds is None:
                sec_row_start = sec_row_stop = sec_col_start = sec_col_stop = 0
            else:
                sec_row_start, sec_row_stop, sec_col_start, sec_col_stop = (
                    secondary_bounds
                )
            resume_payload = {
                "schema": "nisar_scene_tile_v2",
                "primary_date": primary_date,
                "secondary_date": secondary_date,
                "reference_id": reference,
                "domain": domain,
                "tag": tag,
                "tile_bounds": list(tile_bounds),
                "tile_shape": (
                    None if resolved_tile_shape is None else list(resolved_tile_shape)
                ),
                "grid_shape": list(grid_shape),
                "grid_identity": grid_identity,
                "channel": list(channel),
                "dem_identity": dem_identity,
                "device": device,
                "runtime": {
                    "python": ".".join(str(item) for item in sys.version_info[:3]),
                    "numpy": np.__version__,
                },
                "geometry": geometry_method,
                "secondary_source_bounds": (
                    None if secondary_bounds is None else list(secondary_bounds)
                ),
                "range_offset_flatten": "nisar_ellipsoidal_v1",
                "flatten_stage": requested_flatten_stage,
            }
            resume_identity = _tile_resume_identity(resume_payload)
            primary_window = (
                slice(row_start, row_stop),
                slice(col_start, col_stop),
            )
            reference_from_checkpoint = reference_checkpoint is not None
            # Geo still needs the Reference radar samples for its solve; the
            # committed Geo payload replaces the recomputed Geo pixels.
            needs_primary_samples = not reference_from_checkpoint or domain == "geo"
            try:
                if needs_primary_samples:
                    primary_samples = sensor.read_slc_window(
                        handles[primary_source],
                        primary_window,
                        frequency=channel[0],
                        polarization=channel[1],
                    )
                else:
                    primary_samples = None
                if secondary_bounds is not None:
                    secondary_samples = _read_padded_window(
                        sensor,
                        handles[secondary_source],
                        secondary_bounds,
                        secondary_product.grid.shape,
                        channel=channel,
                    )
                else:
                    secondary_samples = None
            except KeyError as error:
                reject_invalid_state(f"NISAR source handle is unavailable: {error}")
            if primary_samples is not None:
                primary_radar = _radar_crop(
                    primary_product, primary_samples, tile_bounds
                )
            else:
                assert reference_checkpoint is not None
                primary_radar = _radar_crop(
                    primary_product,
                    np.asarray(reference_checkpoint.read_slc(), dtype=np.complex64),
                    tile_bounds,
                )
            if full_scene:
                assert dense_mapping is not None
                if secondary_samples is None:
                    secondary_array = np.full(
                        primary_radar.samples.shape,
                        np.nan + 1j * np.nan,
                        dtype=np.complex64,
                    )
                    dense_valid = dense_mapping.valid
                else:
                    from faninsar.processing.geocoding.coordinates import (
                        RadarCoordinates,
                    )
                    from faninsar.processing.geocoding.geo_resample import sample

                    secondary_array, dense_valid = sample(
                        np.asarray(secondary_samples, dtype=np.complex64),
                        RadarCoordinates(
                            dense_mapping.azimuth,
                            dense_mapping.range_index,
                            dense_mapping.valid,
                        ),
                        kind="complex",
                        device=device,
                    )
                    dense_valid &= _lanczos_source_coverage(
                        np.asarray(secondary_samples, dtype=np.complex64),
                        dense_mapping.azimuth,
                        dense_mapping.range_index,
                    )
                    secondary_array[~dense_valid] = np.complex64(np.nan + 1j * np.nan)
                primary_own_valid = _finite_complex_support(primary_radar.samples)
                dense_valid &= primary_own_valid
                secondary_array[~dense_valid] = np.complex64(np.nan + 1j * np.nan)
                # The Reference keeps its own support; secondary coverage
                # never masks the payload shared by every Stack date.
                primary_array = np.where(
                    primary_own_valid,
                    primary_radar.samples,
                    np.complex64(np.nan + 1j * np.nan),
                ).astype(np.complex64, copy=False)
                aligned_product = replace(
                    secondary_product,
                    grid=primary_radar.grid,
                    orbit=primary_product.orbit,
                    samples=replace(
                        secondary_product.samples,
                        shape=primary_radar.grid.shape,
                    ),
                )
                secondary_radar = RadarSLC(
                    product=aligned_product,
                    samples=np.asarray(secondary_array, dtype=np.complex64),
                )
                primary_radar = RadarSLC(
                    product=primary_radar.product,
                    samples=np.asarray(primary_array, dtype=np.complex64),
                )
            else:
                assert secondary_samples is not None
                assert secondary_bounds is not None
                secondary_radar = _radar_crop(
                    secondary_product,
                    secondary_samples,
                    secondary_bounds,
                )
                primary_array = primary_radar.samples
                secondary_array = secondary_radar.samples
            if full_scene:
                assert dense_mapping is not None
                if secondary_bounds is None:
                    # A full-scene tile can lie outside the secondary swath.
                    # Keep the tile in the common manifest as an explicit
                    # all-NaN/no-overlap tile; do not invent a source window or
                    # feed zero-filled samples to the Lanczos resampler.
                    secondary_range_index = np.broadcast_to(
                        float(col_start)
                        + np.arange(secondary_array.shape[1], dtype=np.float64)[
                            None, :
                        ],
                        secondary_array.shape,
                    )
                else:
                    secondary_range_index = np.asarray(
                        dense_mapping.range_index, dtype=np.float64
                    ) + float(sec_col_start)
            else:
                secondary_range_index = np.broadcast_to(
                    float(sec_col_start)
                    + np.arange(secondary_array.shape[1], dtype=np.float64)[None, :],
                    secondary_array.shape,
                )
            raw_secondary_array = np.asarray(secondary_array, dtype=np.complex64)
            flattened_secondary, range_offset_phase = _apply_range_offset_flatten(
                raw_secondary_array,
                secondary_range_index,
                primary_col_origin=col_start,
                range_spacing_m=float(primary_product.grid.range_spacing_m),
                wavelength_m=float(primary_product.grid.wavelength_m),
            )
            if requested_flatten_stage == "interferogram" and domain == "radar":
                # Invalid dense-mapping lanes are represented by non-finite
                # source coordinates.  They remain excluded by the sample
                # mask below, but the persisted screen must still be a
                # finite float32 payload.  Zero is the neutral phase on
                # those lanes and matches the Geo path's policy.
                range_offset_phase = _sanitize_phase_screen(range_offset_phase)
            # Coregistration stores the inverse-conjugate screen on the
            # secondary.  Interferogram-stage flattening stores raw secondary
            # samples and persists the exact screen for the IFG boundary.
            secondary_array = (
                flattened_secondary
                if requested_flatten_stage == "coregistration"
                else raw_secondary_array
            )
            if domain == "radar":
                pass
            else:
                assert local_target is not None
                if full_scene:
                    # One Geo2Rdr LUT per tile, shared by the aligned pair and
                    # the interferogram-stage phase screen.
                    tile_geocoder = _tile_geo_geocoder(
                        primary_product,
                        local_target,
                        device=device,
                        dem=mapping_dem,
                    )
                    primary_array, secondary_array = _geocode_aligned_radar_tile(
                        primary_product,
                        np.asarray(primary_array, dtype=np.complex64),
                        np.asarray(secondary_array, dtype=np.complex64),
                        tile_bounds,
                        local_target,
                        device=device,
                        dem=mapping_dem,
                        geocoder=tile_geocoder,
                    )
                    if reference_from_checkpoint:
                        assert reference_checkpoint is not None
                        primary_array = np.asarray(
                            reference_checkpoint.read_slc(), dtype=np.complex64
                        )
                    if requested_flatten_stage == "interferogram":
                        phase_factor = np.exp(1j * range_offset_phase).astype(
                            np.complex64,
                            copy=False,
                        )
                        _, phase_geo = _geocode_aligned_radar_tile(
                            primary_product,
                            phase_factor,
                            phase_factor,
                            tile_bounds,
                            local_target,
                            device=device,
                            dem=mapping_dem,
                            geocoder=tile_geocoder,
                        )
                        range_offset_phase = np.angle(phase_geo).astype(
                            np.float32,
                            copy=False,
                        )
                        range_offset_phase = _sanitize_phase_screen(range_offset_phase)
                else:
                    if reference_from_checkpoint:
                        assert reference_checkpoint is not None
                        primary_array = np.asarray(
                            reference_checkpoint.read_slc(), dtype=np.complex64
                        )
                    else:
                        primary_array = primary_radar.rdr2geo(
                            device=device,
                            dem=mapping_dem,
                            geo_grid=local_target,
                            use_cache=False,
                        ).samples
                    secondary_array = secondary_radar.rdr2geo(
                        device=device,
                        dem=mapping_dem,
                        geo_grid=local_target,
                        use_cache=False,
                    ).samples
                    if requested_flatten_stage == "interferogram":
                        phase_radar = RadarSLC(
                            product=primary_radar.product,
                            samples=np.exp(1j * range_offset_phase).astype(
                                np.complex64,
                                copy=False,
                            ),
                        )
                        phase_geo = phase_radar.rdr2geo(
                            device=device,
                            dem=mapping_dem,
                            geo_grid=local_target,
                            use_cache=False,
                        ).samples
                        range_offset_phase = np.angle(phase_geo).astype(
                            np.float32,
                            copy=False,
                        )
                        range_offset_phase = _sanitize_phase_screen(range_offset_phase)
                assert reference_claimed is not None
                row_slice = slice(row_origin, row_origin + tile_output_shape[0])
                col_slice = slice(col_origin, col_origin + tile_output_shape[1])
                # Ownership is decided by the Reference alone, so its tiles are
                # identical for every secondary; the secondary follows them.
                if reference_store is not None and not reference_from_checkpoint:
                    primary_array = _persisted_reference_tile(
                        reference_store, tag, tile_output_shape
                    )
                    reference_owner = _finite_complex_support(primary_array)
                else:
                    reference_owner = (
                        _finite_complex_support(primary_array)
                        & ~reference_claimed[row_slice, col_slice]
                    )
                primary_array = np.where(
                    reference_owner,
                    primary_array,
                    np.complex64(np.nan + 1j * np.nan),
                )
                secondary_array = np.where(
                    reference_owner & _finite_complex_support(secondary_array),
                    secondary_array,
                    np.complex64(np.nan + 1j * np.nan),
                )
                reference_claimed[row_slice, col_slice] |= reference_owner
            if (
                domain == "radar"
                and reference_store is not None
                and not reference_from_checkpoint
            ):
                primary_array = _persisted_reference_tile(
                    reference_store, tag, tile_output_shape
                )
            primary_array = np.asarray(primary_array, dtype=np.complex64)
            secondary_array = np.asarray(secondary_array, dtype=np.complex64)
            primary_valid = _finite_complex_support(primary_array)
            secondary_valid = _finite_complex_support(secondary_array)
            coverage_policy = (
                NISAR_GEO_COVERAGE_POLICY if domain == "geo" else "nan_mask_v1"
            )
            tile_grid = (
                None
                if local_target is None
                else {
                    "crs": str(local_target.crs),
                    "transform": [float(value) for value in local_target.transform],
                }
            )
            reference_lineage = (
                _checkpoint_lineage(
                    {
                        "stage": (
                            "nisar_rslc_tile" if full_scene else "nisar_rslc_window"
                        ),
                        "source": str(primary_source),
                        "source_id": admitted_sources[primary_date],
                        "admission_policy": admission_lineage.get(primary_date, {}).get(
                            "policy"
                        ),
                        "channel": f"{channel[0]}/{channel[1]}",
                        "lineage": "primary",
                        "dem_identity": dem_identity,
                        "tile_grid": tile_grid,
                        "window": f"{row_start}:{row_stop},{col_start}:{col_stop}",
                    }
                ),
            )
            secondary_lineage = (
                _checkpoint_lineage(
                    {
                        "stage": (
                            "nisar_rslc_tile" if full_scene else "nisar_rslc_window"
                        ),
                        "source": str(secondary_source),
                        "source_id": admitted_sources[secondary_date],
                        "admission_policy": admission_lineage.get(
                            secondary_date, {}
                        ).get("policy"),
                        "channel": f"{channel[0]}/{channel[1]}",
                        "lineage": "secondary",
                        "dem_identity": dem_identity,
                        "tile_grid": tile_grid,
                        "range_offset_flatten": "nisar_ellipsoidal_v1",
                        "flatten_stage": requested_flatten_stage,
                        "window": (
                            "no_intersection"
                            if secondary_bounds is None
                            else (
                                f"{sec_row_start}:{sec_row_stop},"
                                f"{sec_col_start}:{sec_col_stop}"
                            )
                        ),
                    }
                ),
            )
            reference_phase_state = {
                "coverage_policy": coverage_policy,
                "geometry_method": resume_payload["geometry"],
                "flatten_stage": requested_flatten_stage,
                "valid_pixels": int(np.sum(_finite_complex_support(primary_array))),
            }
            secondary_phase_state = {
                "tile_identity": resume_identity,
                "coverage_policy": coverage_policy,
                "geometry_method": resume_payload["geometry"],
                "range_offset_flatten": "nisar_ellipsoidal_v1",
                "flatten_stage": requested_flatten_stage,
                "range_offset_phase_sign": "ifg_exp_minus_j_phase",
                "range_offset_phase_model": (
                    "phase=4*pi*range_spacing/wavelength*(secondary-reference)"
                ),
                "range_offset_phase_rms_rad": float(np.nanstd(range_offset_phase)),
                "valid_pixels": int(np.sum(_finite_complex_support(secondary_array))),
                "pair_valid_pixels": int(
                    np.sum(
                        _finite_complex_support(primary_array)
                        & _finite_complex_support(secondary_array)
                    )
                ),
            }
            if checkpoint_store is not None:
                if reference_checkpoint is None:
                    reference_checkpoint = checkpoint_store.commit(
                        reference_locator,
                        reference_specification,
                        payloads=UnitPayloads(
                            slc=primary_array,
                            row_origin=row_origin,
                            col_origin=col_origin,
                            valid=primary_valid,
                            scientific_lineage=reference_lineage,
                            phase_state=reference_phase_state,
                        ),
                        properties={"tag": tag},
                    )
                    if verification == "strict":
                        _establish_committed_checkpoint(
                            reference_checkpoint,
                            integrity_root=Path(integrity_root),  # type: ignore[arg-type]
                        )
                if reference_writer is not None:
                    _replay_tile_checkpoint(
                        reference_writer,
                        reference_checkpoint,
                        tag=tag,
                        row_origin=row_origin,
                        col_origin=col_origin,
                    )
                secondary_checkpoint = checkpoint_store.commit(
                    secondary_locator,
                    secondary_specification,
                    payloads=UnitPayloads(
                        slc=secondary_array,
                        row_origin=row_origin,
                        col_origin=col_origin,
                        valid=secondary_valid,
                        phase=(
                            np.asarray(range_offset_phase, dtype=np.float32)
                            if np.shape(range_offset_phase) == secondary_array.shape
                            else None
                        ),
                        scientific_lineage=secondary_lineage,
                        phase_state=secondary_phase_state,
                    ),
                    properties={
                        "tag": tag,
                        "secondary_source_bounds": (
                            None if secondary_bounds is None else list(secondary_bounds)
                        ),
                    },
                )
                if verification == "strict":
                    _establish_committed_checkpoint(
                        secondary_checkpoint,
                        integrity_root=Path(integrity_root),  # type: ignore[arg-type]
                    )
                _replay_tile_checkpoint(
                    secondary_writer,
                    secondary_checkpoint,
                    tag=tag,
                    row_origin=row_origin,
                    col_origin=col_origin,
                )
            else:
                if reference_writer is not None:
                    reference_writer.add_unit(
                        tag=tag,
                        payload=primary_array,
                        row_origin=row_origin,
                        col_origin=col_origin,
                        scientific_lineage=reference_lineage,
                        phase_state=reference_phase_state,
                        valid_mask=primary_valid,
                    )
                secondary_writer.add_unit(
                    tag=tag,
                    payload=secondary_array,
                    row_origin=row_origin,
                    col_origin=col_origin,
                    scientific_lineage=secondary_lineage,
                    phase_state=secondary_phase_state,
                    phase_screen=(
                        range_offset_phase
                        if requested_flatten_stage == "interferogram"
                        else None
                    ),
                    valid_mask=secondary_valid,
                )
            pair_valid_pixels += int(
                np.sum(
                    _finite_complex_support(primary_array)
                    & _finite_complex_support(secondary_array)
                )
            )
        if full_scene and pair_valid_pixels == 0:
            secondary_writer.abort()
            if reference_writer is not None:
                reference_writer.abort()
            reject_invalid_state(
                "NISAR full-scene pair has no physical secondary overlap; "
                "all dense radar-to-geo-to-radar lanes were invalid"
            )
        if reference_writer is not None:
            reference_store = reference_writer.commit()
        secondary_writer.commit(
            inputs={
                **dict(options.get("scene_inputs") or {}),
                "reference": reference_store.write_id,
            },
            properties=dict(options.get("scene_properties") or {}),
        )
        return NisarPairState(
            pair_id=f"{primary_date}_{secondary_date}",
            stage_timings_s={},
            coregistration_timings_s={},
        )

    return produce_pair


__all__ = ["NisarPairState", "make_nisar_scene_provider"]
