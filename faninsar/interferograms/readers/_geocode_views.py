"""Selection-aware, in-memory geocoding of indexed product views."""

from __future__ import annotations

from contextlib import suppress
from typing import TYPE_CHECKING, Any

import dask.array as da
import numpy as np
import rioxarray  # noqa: F401
import xarray as xr
from affine import Affine
from dask import delayed

from faninsar.core.variable_role import normalize_variable_role
from faninsar.interferograms.products import ASSET_KIND_GEOCODE_KERNELS, AssetKind
from faninsar.logging import setup_logger
from faninsar.processing.errors import reject_invalid_state

if TYPE_CHECKING:
    from faninsar.processing.geometry.grids import GridSpec

logger = setup_logger(__name__)

_KINDS = {
    "slc": AssetKind.SLC,
    "complex": AssetKind.COMPLEX_INTERFEROGRAM,
    "complex_ion": AssetKind.COMPLEX_INTERFEROGRAM,
    "phase": AssetKind.WRAPPED_PHASE,
    "wrapped_phase": AssetKind.WRAPPED_PHASE,
    "wrapped_ion": AssetKind.WRAPPED_PHASE,
    "unwrapped_phase": AssetKind.UNWRAPPED_PHASE,
    "unwrapped_ion": AssetKind.UNWRAPPED_PHASE,
    "amplitude": AssetKind.AMPLITUDE,
    "amplitude_ion": AssetKind.AMPLITUDE,
    "intensity": AssetKind.AMPLITUDE,
    "coherence": AssetKind.COHERENCE,
    "connected_components": AssetKind.LABEL,
    "connected_components_ion": AssetKind.LABEL,
    "valid_mask": AssetKind.LABEL,
    "geom_flags": AssetKind.LABEL,
}


def _qualification(
    array: xr.DataArray, source: Any
) -> tuple[str, tuple[int, int], tuple[int, int], tuple[int, int]]:
    """Validate a view without accessing its data or invoking the geocoder."""
    if source is None or source._stack is None:
        msg = "no verified Stack source"
        raise ValueError(msg)
    if source._frame.domain != "radar" or source._frame.crs is not None:
        msg = "source is not a radar grid"
        raise ValueError(msg)
    if "y" not in array.dims or "x" not in array.dims:
        msg = "both spatial dimensions are required"
        raise ValueError(msg)
    if any(dim not in (*source._obs_dims, "y", "x") for dim in array.dims):
        msg = "unsupported non-spatial dimensions"
        raise ValueError(msg)
    if "bursts" in array.dims:
        msg = "merge bursts before geocoding"
        raise ValueError(msg)
    name = str(array.name)
    asset = _KINDS.get(name)
    sources = source._sources.get(name)
    if asset is None and sources:
        kinds = {
            getattr(cell.layer, "asset_kind", None)
            for cell in sources.values()
            if cell is not None and cell.layer is not None
        }
        try:
            if len(kinds) == 1:
                asset = AssetKind(next(iter(kinds)))
        except (ValueError, TypeError):
            pass
    frozen = getattr(source._stack, "evidence", None)
    if asset is None and frozen is not None:
        with suppress(TypeError, ValueError):
            asset = AssetKind(frozen.get("kinds", {}).get(name))
    if asset is None and frozen is not None:
        role_kinds = {
            "complex": AssetKind.COMPLEX_INTERFEROGRAM,
            "circular_phase": AssetKind.WRAPPED_PHASE,
            "linear_phase": AssetKind.UNWRAPPED_PHASE,
            "amplitude": AssetKind.AMPLITUDE,
            "intensity": AssetKind.AMPLITUDE,
            "coherence": AssetKind.COHERENCE,
            "labels": AssetKind.LABEL,
            "mask": AssetKind.LABEL,
            "displacement": AssetKind.DISPLACEMENT,
        }
        asset = role_kinds.get(
            normalize_variable_role(array.attrs.get("faninsar:role"))
        )
    if asset is None or (not sources and frozen is None):
        msg = "unknown physical asset kind or missing source"
        raise ValueError(msg)
    kind = ASSET_KIND_GEOCODE_KERNELS[asset]
    dtype = array.dtype
    if (
        (kind == "complex" and not np.issubdtype(dtype, np.complexfloating))
        or (kind in {"phase", "continuous"} and not np.issubdtype(dtype, np.floating))
        or (
            kind == "label"
            and not (np.issubdtype(dtype, np.integer) or dtype == np.bool_)
        )
    ):
        msg = f"dtype {dtype} is incompatible with {kind} resampling"
        raise ValueError(msg)
    frame_coords = source._frame.pixel_coords()
    positions = []
    for dim in ("y", "x"):
        if dim not in array.coords or array.coords[dim].ndim != 1:
            msg = f"missing independent {dim} coordinate"
            raise ValueError(msg)
        full = np.asarray(frame_coords[dim])
        selected = np.asarray(array.coords[dim].values)
        if not selected.size:
            msg = f"{dim} coordinates do not match source grid"
            raise ValueError(msg)
        starts = np.flatnonzero(full == selected[0])
        if len(starts) != 1:
            msg = f"{dim} coordinates do not match source grid"
            raise ValueError(msg)
        start = int(starts[0])
        if not np.array_equal(full[start : start + len(selected)], selected):
            msg = f"{dim} selection must be contiguous and ordered"
            raise ValueError(msg)
        positions.append(start)
    cells = [cell for cell in (sources or {}).values() if cell is not None]
    layers = [
        cell.layer or cell.base
        for cell in cells
        if cell.layer is not None or cell.base is not None
    ]
    if not layers and frozen is None:
        msg = "no physical radar source"
        raise ValueError(msg)
    shapes = (
        {tuple(frozen["shape"])}
        if frozen is not None
        else {tuple(layer.full_radar_shape) for layer in layers}
    )
    if len(shapes) != 1:
        msg = "sources disagree on full radar shape"
        raise ValueError(msg)
    looks = tuple(source._frame.multilook)
    origin = (
        source._spatial_origin[0] + positions[0] * looks[1],
        source._spatial_origin[1] + positions[1] * looks[0],
    )
    return kind, next(iter(shapes)), looks, origin


def _sample_plane(
    values: np.ndarray,
    support: np.ndarray,
    stack: Any,
    grid: GridSpec,
    kind: str,
    full_shape: tuple[int, int],
    looks: tuple[int, int],
    origin: tuple[int, int],
    intensity: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Run one plane through the shared fractional-coordinate kernels."""
    from faninsar.processing.geocoding import Geocoder, RadarCoordinates, sample
    from faninsar.processing.geometry.managed_dem import wgs84_bounds

    bounds = stack._dem_request_bounds(wgs84_bounds(grid))
    stack._ensure_dem_covers_request(bounds)

    def run() -> tuple[np.ndarray, np.ndarray]:
        engine = Geocoder(
            stack._geocode_geometry(full_shape),
            grid,
            dem=stack._geometry_dem(),
            full_radar_shape=full_shape,
            device=stack.config.device,
        )
        coords = engine.coordinates().to_layer_frame(origin=origin, looks=looks)
        source_valid = np.asarray(support, dtype=bool) & np.isfinite(values)
        mask_values, mask_valid = sample(source_valid, coords, kind="label")
        coords = RadarCoordinates(
            coords.az, coords.rg, coords.valid & mask_valid & mask_values
        )
        input_values = np.asarray(values)
        if intensity:
            source_valid &= input_values >= 0
            input_values = np.sqrt(np.where(source_valid, input_values, np.nan))
        elif kind != "label":
            input_values = np.where(source_valid, input_values, np.nan)
        sampled, valid = sample(
            input_values,
            coords,
            kind=kind,
            device=stack.config.device,
            source_valid=source_valid,
        )
        if intensity:
            sampled = sampled**2
        valid &= np.isfinite(sampled)
        if grid.validity is not None:
            valid &= grid.validity
        if np.issubdtype(sampled.dtype, np.inexact):
            missing = complex(np.nan, np.nan) if np.iscomplexobj(sampled) else np.nan
            sampled = np.where(valid, sampled, missing)
        return sampled.astype(values.dtype, copy=False), valid

    return stack._call_with_dem_coverage(bounds, run)


def _build(
    array: xr.DataArray, source: Any, grid: GridSpec, qualification: tuple[Any, ...]
) -> tuple[xr.DataArray, xr.DataArray]:
    """Build a lazy graph over current values and selected effective support."""
    kind, full_shape, looks, origin = qualification
    support = getattr(array, "_faninsar_support", None)
    if support is None:
        reject_invalid_state(
            f"geocode {array.name!r} requires verified variable support"
        )
    support = support.broadcast_like(array).transpose(*array.dims)
    obs_dims = tuple(dim for dim in array.dims if dim not in ("y", "x"))
    ordered = array.transpose(*obs_dims, "y", "x")
    support = support.transpose(*obs_dims, "y", "x")
    shape = tuple(ordered.sizes[dim] for dim in obs_dims)
    planes = []
    masks = []
    for index in np.ndindex(shape):
        indexers = dict(zip(obs_dims, index, strict=True))
        result = delayed(_sample_plane)(
            ordered.isel(indexers).data,
            support.isel(indexers).data,
            source._stack,
            grid,
            kind,
            full_shape,
            looks,
            origin,
            array.name == "intensity"
            or array.attrs.get("faninsar:role") == "intensity",
        )
        planes.append(
            da.from_delayed(
                result[0], shape=(grid.height, grid.width), dtype=array.dtype
            )
        )
        masks.append(
            da.from_delayed(result[1], shape=(grid.height, grid.width), dtype=bool)
        )
    output_shape = (*shape, grid.height, grid.width)
    values = (
        da.stack(planes).reshape(output_shape)
        if planes
        else da.empty(output_shape, dtype=array.dtype)
    )
    valid = (
        da.stack(masks).reshape(output_shape)
        if masks
        else da.empty(output_shape, dtype=bool)
    )
    a, _, c, _, e, f = grid.transform[:6]
    coords = {
        name: coord
        for name, coord in array.coords.items()
        if not ({"y", "x"} & set(coord.dims)) and name not in {"y", "x", "spatial_ref"}
    }
    coords.update(
        x=c + (np.arange(grid.width) + 0.5) * a,
        y=f + (np.arange(grid.height) + 0.5) * e,
    )
    dims = (*obs_dims, "y", "x")
    output = xr.DataArray(
        values, dims=dims, coords=coords, name=array.name, attrs=dict(array.attrs)
    )
    output = output.rio.write_crs(grid.crs).rio.write_transform(
        Affine(*grid.transform[:6])
    )
    mask = xr.DataArray(valid, dims=dims, coords=coords, name="valid_mask")
    return output, mask


def geocode_array(array: xr.DataArray, *, grid: GridSpec | None = None) -> xr.DataArray:
    """Geocode current selected values to a lazy typed geographic array.

    Parameters
    ----------
    array : xarray.DataArray
        Qualified radar view with its effective support.
    grid : GridSpec, optional
        Destination grid, defaulting to the Stack grid.

    Returns
    -------
    xarray.DataArray
        Geographic typed view with per-variable validity.

    """
    from faninsar.interferograms.readers._indexed import (
        InSARDataArray,
        _qualified_labels,
    )

    source = getattr(array, "_faninsar_source", None)
    if source is None or not _qualified_labels(array, source):
        reject_invalid_state("geocode requires qualified source labels and support")
    try:
        qualified = _qualification(array, source)
    except ValueError as error:
        logger.exception("Cannot geocode %r", array.name)
        reject_invalid_state(f"cannot geocode {array.name!r}: {error}")
    destination = source._stack._geocode_destination_grid(grid)
    output, support = _build(array, source, destination, qualified)
    return InSARDataArray.from_array(
        output, source=None, support=support, _already_decoded=True
    )


def geocode_dataset(dataset: xr.Dataset, *, grid: GridSpec | None = None) -> xr.Dataset:
    """Geocode every selected spatial variable after a complete preflight.

    Parameters
    ----------
    dataset : xarray.Dataset
        Qualified radar variables and observation metadata.
    grid : GridSpec, optional
        Destination grid, defaulting to the Stack grid.

    Returns
    -------
    xarray.Dataset
        Geographic typed Dataset.

    """
    from faninsar.interferograms.readers._indexed import (
        InterferogramDataset,
        SceneDataset,
        _qualified_labels,
        _source_view,
    )

    source = getattr(dataset, "_faninsar_source", None) or _source_view(dataset)
    labels_valid = source is not None and _qualified_labels(dataset, source)
    qualifications = {}
    errors = {}
    for name in dataset.data_vars:
        array = xr.Dataset.__getitem__(dataset, name)
        if not ({"y", "x"} & set(array.dims)):
            continue
        try:
            qualifications[name] = _qualification(array, source)
        except ValueError as error:
            errors[name] = str(error)
        if not labels_valid:
            errors[name] = "; ".join(
                filter(None, (errors.get(name), "unqualified source labels"))
            )
        typed = dataset[name]
        if getattr(typed, "_faninsar_support", None) is None:
            errors[name] = "; ".join(
                filter(None, (errors.get(name), "missing verified variable support"))
            )
    if errors:
        message = "cannot geocode selected spatial variables: " + "; ".join(
            f"{name}: {reason}" for name, reason in errors.items()
        )
        logger.error(message)
        reject_invalid_state(message)
    if not qualifications:
        reject_invalid_state("geocode requires at least one spatial variable")
    arrays = {name: dataset[name] for name in qualifications}
    destination = source._stack._geocode_destination_grid(grid)
    variables = {}
    supports = {}
    for name, qualified in qualifications.items():
        variables[name], supports[name] = _build(
            arrays[name], source, destination, qualified
        )
    variables.update(
        {
            name: array
            for name, array in dataset.data_vars.items()
            if name not in qualifications
        }
    )
    attrs = dict(dataset.attrs)
    attrs["domain"] = "geo"
    attrs["_faninsar_detached_geocoded"] = True
    result = xr.Dataset(variables, attrs=attrs)
    family = SceneDataset if isinstance(dataset, SceneDataset) else InterferogramDataset
    return family.from_dataset(result, source=None, supports=supports)
