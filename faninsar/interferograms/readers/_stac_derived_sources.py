"""Source-qualified scientific raster views for the read-only STAC service."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import numpy as np

from faninsar.interferograms.readers._derived import (
    IFG_DERIVED,
    SCENE_DERIVED,
    derive_complex,
)
from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from faninsar.interferograms.readers._stac_derived_geometry import GeographicContext
    from faninsar.io.stac.record import StacRecord

logger = setup_logger(__name__)
Window: TypeAlias = tuple[int, int, int, int]
WindowReader: TypeAlias = Callable[[str, Window], np.ndarray]
_MAX_SOURCE_PIXELS = 4_194_304


@dataclass(frozen=True, slots=True)
class DerivedSource:
    """One metadata-qualified variable bound to an immutable product source."""

    public_id: str
    write_id: str
    source_key: str
    support_key: str | None
    variable: str
    shape: tuple[int, int]
    grid_domain: Literal["radar", "geographic"]
    crs: str | None
    transform: tuple[float, ...] | None
    origin: tuple[int, int]
    looks: tuple[int, int] = (1, 1)


def _array_info(  # noqa: PLR0911 - fail closed at each metadata boundary
    document: Any,
) -> tuple[tuple[int, int], str] | None:
    """Return validated rank-two Zarr metadata without accessing any pixels."""
    if not isinstance(document, Mapping):
        return None
    if document.get("zarr_format") != 3 or document.get("node_type") != "array":
        return None
    shape = document.get("shape")
    if not isinstance(shape, (tuple, list)) or len(shape) != 2:
        return None
    if any(type(n) is not int or n <= 0 for n in shape):
        return None
    dtype = document.get("data_type")
    if not isinstance(dtype, str):
        return None
    grid = document.get("chunk_grid")
    config = grid.get("configuration") if isinstance(grid, Mapping) else None
    chunks = config.get("chunk_shape") if isinstance(config, Mapping) else None
    if not isinstance(chunks, (tuple, list)) or len(chunks) != 2:
        return None
    if any(type(n) is not int or n <= 0 for n in chunks):
        return None
    return (shape[0], shape[1]), dtype


def discover_sources(
    record: StacRecord, metadata: Mapping[str, Mapping[str, Any]]
) -> tuple[DerivedSource, ...]:
    """Discover supported per-product variables from metadata alone.

    Parameters
    ----------
    record : StacRecord
        Version-pinned normalized product record.
    metadata : mapping
        Authorized per-asset Zarr metadata, already read by the service.

    Returns
    -------
    tuple of DerivedSource
        Admitted views. Unsupported, unqualified or absent sources are omitted.

    """
    item = record.item
    assets = item.get("assets", {})
    props = item.get("properties", {})
    if not isinstance(assets, Mapping) or not isinstance(props, Mapping):
        return ()
    domain = props.get("faninsar:domain")
    if domain == "radar":
        domain = "radar"
        crs = None
    elif item.get("geometry") is not None and isinstance(props.get("proj:code"), str):
        domain = "geographic"
        crs = props["proj:code"]
    else:
        return ()
    candidates: list[tuple[str, str | None, tuple[str, ...]]] = []
    if record.kind == "scene":
        for key, asset in assets.items():
            if (
                isinstance(key, str)
                and isinstance(asset, Mapping)
                and asset.get("faninsar:role") == "slc"
            ):
                candidates.append((key, f"{key}.valid", (*SCENE_DERIVED, "slc_iq")))
    elif record.kind == "ifg" and "complex" in assets:
        candidates.append(("complex", "valid_mask", (*IFG_DERIVED, "complex_iq")))
    result: list[DerivedSource] = []
    for key, support_key, variables in candidates:
        info = _array_info(metadata.get(key))
        if key not in record.asset_paths or info is None or info[1] != "complex64":
            continue
        shape = info[0]
        # Until other support semantics are qualified, require a committed mask.
        support = _array_info(metadata.get(support_key)) if support_key else None
        if (
            support_key not in record.asset_paths
            or support is None
            or support != (shape, "bool")
        ):
            continue
        asset = assets[key]
        if record.kind == "scene":
            looks = (1, 1)
            try:
                origin = (
                    int(asset["faninsar:row_origin"]),
                    int(asset["faninsar:col_origin"]),
                )
                declared = (int(asset["faninsar:rows"]), int(asset["faninsar:cols"]))
            except (KeyError, TypeError, ValueError):
                continue
            if min(origin) < 0 or declared != shape:
                continue
        else:
            az_looks = props.get("faninsar:azimuth_looks")
            rg_looks = props.get("faninsar:range_looks")
            look_origin = props.get("faninsar:look_origin", (0, 0))
            row_origin = props.get("faninsar:row_origin", 0)
            col_origin = props.get("faninsar:col_origin", 0)
            if (
                type(az_looks) is not int
                or type(rg_looks) is not int
                or min(az_looks, rg_looks) <= 0
                or not isinstance(look_origin, (tuple, list))
                or len(look_origin) != 2
                or any(type(value) is not int or value < 0 for value in look_origin)
                or type(row_origin) is not int
                or type(col_origin) is not int
                or min(row_origin, col_origin) < 0
            ):
                continue
            looks = (rg_looks, az_looks)
            origin = (
                row_origin + look_origin[0] * az_looks,
                col_origin + look_origin[1] * rg_looks,
            )
        transform = None
        if domain == "geographic":
            # The georef builder validates per-asset grid and origin consistency.
            from faninsar.io.stac.georef import (
                GeoreferencedZarrError,
                build_georeferenced_zarr_view,
            )

            try:
                view = build_georeferenced_zarr_view(record, key, metadata[key])
            except GeoreferencedZarrError:
                continue
            if view is None:
                continue
            transform = tuple(view.transform)
            crs = view.crs
        result.extend(
            DerivedSource(
                record.public_id,
                record.write_id,
                key,
                support_key,
                variable,
                shape,
                domain,
                crs,
                transform,
                origin,
                looks,
            )
            for variable in variables
        )
    return tuple(result)


def read_native_window(
    source: DerivedSource, window: Window, read: WindowReader
) -> tuple[np.ndarray, np.ndarray]:
    """Read a bounded scientific view through a version-pinned capability.

    Parameters
    ----------
    source : DerivedSource
        Qualified source and selected variable.
    window : tuple of int
        Half-open ``(row_start, row_stop, col_start, col_stop)`` source window.
    read : callable
        Version-pinned reader of a registered asset and its window.

    Returns
    -------
    values, valid : tuple of numpy.ndarray
        Float32 scalar values or I/Q bands, and their shared boolean support.

    """
    if len(window) != 4 or any(type(v) is not int for v in window):
        logger.error("Invalid derived window: %r", window)
        msg = "window must contain four integer bounds"
        raise ValueError(msg)
    r0, r1, c0, c1 = window
    if not (0 <= r0 < r1 <= source.shape[0] and 0 <= c0 < c1 <= source.shape[1]):
        logger.error("Derived window outside source: %r", window)
        msg = "window is outside the source shape"
        raise ValueError(msg)
    base = np.asarray(read(source.source_key, window))
    if source.support_key is None:
        logger.error("Derived source has no qualified support")
        msg = "derived source requires a support asset"
        raise ValueError(msg)
    valid = np.asarray(read(source.support_key, window))
    shape = (r1 - r0, c1 - c0)
    if (
        base.shape != shape
        or base.dtype != np.dtype("complex64")
        or valid.shape != shape
        or valid.dtype != np.bool_
    ):
        logger.error("Derived source returned invalid window or dtype")
        msg = "invalid source or support window"
        raise ValueError(msg)
    variable = source.variable
    if variable in {"slc_iq", "complex_iq"}:
        values = np.stack((base.real, base.imag)).astype(np.float32, copy=False)
        values[:, ~valid] = np.nan
    elif variable in {"amplitude", "intensity", "phase", "wrapped_phase"}:
        values = derive_complex(base, variable, np.dtype("float32"))
        values[~valid] = np.nan
    else:
        logger.error("Unsupported derived variable: %s", variable)
        msg = f"unsupported variable {variable!r}"
        raise ValueError(msg)
    return values, valid


def read_geographic_window(
    source: DerivedSource,
    window: Window,
    read: WindowReader,
    *,
    context: GeographicContext,
) -> tuple[np.ndarray, np.ndarray]:
    """Geocode one source-qualified destination window with bounded reads.

    Parameters
    ----------
    source : DerivedSource
        Radar source with qualified placement and support.
    window : tuple of int
        Half-open destination ``(row_start, row_stop, col_start, col_stop)``.
    read : callable
        Version-pinned reader for one registered asset window.
    context : GeographicContext
        Pinned read-only geometry, constant DEM and full destination grid.

    Returns
    -------
    values, valid : tuple of numpy.ndarray
        Geographic window and its effective support.

    """
    from affine import Affine

    from faninsar.processing.geocoding import Geocoder, RadarCoordinates, sample
    from faninsar.processing.geometry.grids import GridSpec

    if source.grid_domain != "radar":
        message = "geographic resampling requires a qualified radar source"
        logger.error(message)
        raise ValueError(message)
    if not context.validate():
        message = "geographic context is stale"
        logger.error(message)
        raise ValueError(message)
    az_looks, rg_looks = source.looks[1], source.looks[0]
    if (
        source.origin[0] + (source.shape[0] - 1) * az_looks >= context.full_shape[0]
        or source.origin[1] + (source.shape[1] - 1) * rg_looks >= context.full_shape[1]
    ):
        message = "source placement is outside the Reference radar geometry"
        logger.error(message)
        raise ValueError(message)
    grid = context.grid
    r0, r1, c0, c1 = window
    if not (0 <= r0 < r1 <= grid.height and 0 <= c0 < c1 <= grid.width):
        message = "destination window is outside the grid"
        logger.error(message)
        raise ValueError(message)
    transform = Affine(*grid.transform[:6]) * Affine.translation(c0, r0)
    validity = None if grid.validity is None else grid.validity[r0:r1, c0:c1]
    subgrid = GridSpec(grid.crs, transform, shape=(r1 - r0, c1 - c0), validity=validity)

    def run() -> tuple[np.ndarray, np.ndarray]:
        engine = Geocoder(
            context.geometry,
            subgrid,
            dem=context.dem,
            full_radar_shape=context.full_shape,
            device="cpu",
        )
        coordinates = engine.coordinates().to_layer_frame(
            origin=source.origin, looks=source.looks
        )
        good = (
            coordinates.valid
            & np.isfinite(coordinates.az)
            & np.isfinite(coordinates.rg)
        )
        complex_view = source.variable in {"slc_iq", "complex_iq"}
        phase = source.variable in {"phase", "wrapped_phase"}
        kind = "complex" if complex_view else "phase" if phase else "continuous"
        output_shape = (r1 - r0, c1 - c0)
        if not np.any(good):
            shape = (2, *output_shape) if complex_view else output_shape
            return np.full(shape, np.nan, dtype=np.float32), np.zeros(
                output_shape, dtype=bool
            )
        halo = 4 if kind in {"complex", "phase"} else 1
        ar = coordinates.az[good]
        rg = coordinates.rg[good]
        sr0 = max(0, int(np.floor(ar.min())) - halo)
        sr1 = min(source.shape[0], int(np.floor(ar.max())) + halo + 1)
        sc0 = max(0, int(np.floor(rg.min())) - halo)
        sc1 = min(source.shape[1], int(np.floor(rg.max())) + halo + 1)
        if sr0 >= sr1 or sc0 >= sc1:
            shape = (2, *output_shape) if complex_view else output_shape
            return np.full(shape, np.nan, dtype=np.float32), np.zeros(
                output_shape, dtype=bool
            )
        source_pixels = (sr1 - sr0) * (sc1 - sc0)
        if source_pixels > _MAX_SOURCE_PIXELS or (
            source_pixels == source.shape[0] * source.shape[1]
            and output_shape[0] * output_shape[1] < source_pixels
        ):
            message = "geographic window exceeds bounded source-read capability"
            logger.error(message)
            raise ValueError(message)
        source_window = (sr0, sr1, sc0, sc1)
        base = np.asarray(read(source.source_key, source_window))
        if source.support_key is None:
            message = "geocoding requires qualified source support"
            logger.error(message)
            raise ValueError(message)
        support = np.asarray(read(source.support_key, source_window))
        expected = (sr1 - sr0, sc1 - sc0)
        if (
            base.shape != expected
            or base.dtype != np.complex64
            or support.shape != expected
            or support.dtype != np.bool_
        ):
            message = "invalid source or support window"
            logger.error(message)
            raise ValueError(message)
        source_valid = support & np.isfinite(base)
        coords = RadarCoordinates(coordinates.az - sr0, coordinates.rg - sc0, good)
        mask_values, mask_valid = sample(source_valid, coords, kind="label")
        coords = RadarCoordinates(
            coords.az, coords.rg, coords.valid & mask_valid & mask_values
        )
        input_values = (
            base
            if complex_view
            else derive_complex(base, source.variable, np.dtype("float32"))
        )
        if source.variable == "intensity":
            source_valid &= input_values >= 0
            input_values = np.sqrt(np.where(source_valid, input_values, np.nan))
        else:
            input_values = np.where(source_valid, input_values, np.nan)
        sampled, valid = sample(
            input_values,
            coords,
            kind=kind,
            device="cpu",
            source_valid=source_valid,
        )
        if source.variable == "intensity":
            sampled = sampled**2
        valid &= np.isfinite(sampled)
        if subgrid.validity is not None:
            valid &= subgrid.validity
        if complex_view:
            result = np.stack((sampled.real, sampled.imag)).astype(np.float32)
            result[:, ~valid] = np.nan
        else:
            result = sampled.astype(np.float32, copy=False)
            result[~valid] = np.nan
        return result, valid

    result = run()
    if not context.validate():
        message = "geographic context changed during window computation"
        logger.error(message)
        raise ValueError(message)
    return result
