"""SBAS inversion and the time-series product (PROPOSAL-0059).

A time-series product is a directory with one ``timeseries.zarr`` group and
an ``item.json`` (kind ``timeseries``) written through
:mod:`faninsar.io.storage.product`. Its inputs are the ``write_id`` of every
unwrap (or ionosphere-corrected unwrap) product it consumed, keyed by Pair.
"""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from faninsar.io.storage._validity import (
    STORAGE_PROFILE,
    STORAGE_PROFILE_KEY,
    prepare_raster,
)
from faninsar.io.storage.product import open_product, publish_product
from faninsar.logging import setup_logger
from faninsar.processing.errors import reject_invalid_state
from faninsar.timeseries.results import SpatialMetadata, TimeSeries

if TYPE_CHECKING:
    from collections.abc import Mapping

logger = setup_logger(__name__)

TIMESERIES_KIND = "timeseries"
_ZARR_NAME = "timeseries.zarr"
_ARRAY_FIELDS = {
    "increments": "phase_increments_rad",
    "cumulative": "phase_cumulative_rad",
    "residual_pairs": "residual_phase_pairs_rad",
    "displacement_increments_m": "displacement_increments_m",
    "displacement_cumulative_m": "displacement_cumulative_m",
    "valid_pixel_mask": "valid_pixel_mask",
    "residual_valid_mask": "residual_valid_mask",
}

_SOLUTION_ARRAYS = (
    "increments",
    "cumulative",
    "displacement_increments_m",
    "displacement_cumulative_m",
)


def _json_safe_metadata(value: Any) -> Any:
    """Return metadata with NumPy scalar values converted for JSON."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return _json_safe_metadata(value.tolist())
    if isinstance(value, dict):
        return {str(key): _json_safe_metadata(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe_metadata(item) for item in value]
    try:
        json.dumps(value)
    except TypeError:
        return str(value)
    return value


def timeseries_properties(result: TimeSeries) -> dict[str, Any]:
    """Return the STAC properties describing one time series.

    Parameters
    ----------
    result : TimeSeries
        Scientific result.

    Returns
    -------
    dict
        Temporal extent, Pair and date axes, metadata, and spatial grid.

    """
    properties: dict[str, Any] = {
        "start_datetime": f"{result.dates[0][:4]}-{result.dates[0][4:6]}-"
        f"{result.dates[0][6:]}T00:00:00Z",
        "end_datetime": f"{result.dates[-1][:4]}-{result.dates[-1][4:6]}-"
        f"{result.dates[-1][6:]}T00:00:00Z",
        "faninsar:pair_ids": list(result.pair_ids),
        "faninsar:dates": list(result.dates),
    }
    metadata = _json_safe_metadata(dict(result.metadata))
    if (
        result.displacement_cumulative_m is not None
        or result.displacement_increments_m is not None
    ):
        metadata["displacement_unit"] = "metre"
    if metadata:
        properties["faninsar:metadata"] = metadata
    if result.spatial is not None:
        spatial = _json_safe_metadata(result.spatial.to_dict())
        properties["faninsar:domain"] = spatial["domain"]
        properties["faninsar:shape"] = spatial["shape"]
        properties["faninsar:grid_identity"] = spatial["grid_identity"]
        for key in ("crs", "transform", "radar_coordinates"):
            if key in spatial:
                properties[f"faninsar:{key}"] = spatial[key]
    return properties


def _solve_connected_pixels(
    observations: np.ndarray,
    design_matrix: np.ndarray,
    *,
    device: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve only pixels whose finite pair subnetwork has full column rank.

    Parameters
    ----------
    observations : numpy.ndarray
        Pair phase matrix with shape ``(n_pairs, n_pixels)``.
    design_matrix : numpy.ndarray
        SBAS design matrix with shape ``(n_pairs, n_dates - 1)``.
    device : str or None
        Torch execution device.

    Returns
    -------
    increments : numpy.ndarray
        Phase increments with shape ``(n_dates - 1, n_pixels)``.
    residual : numpy.ndarray
        Pair residuals with shape ``(n_pairs, n_pixels)``.
    valid_pixel_mask : numpy.ndarray
        Boolean mask identifying pixels with a connected finite subnetwork.

    """
    import torch

    from faninsar.processing.runtime.device import parse_device

    n_pairs, n_pixels = observations.shape
    n_increments = design_matrix.shape[1]
    increments = np.full((n_increments, n_pixels), np.nan, dtype=np.float64)
    residual = np.full((n_pairs, n_pixels), np.nan, dtype=np.float64)
    valid_pixel_mask = np.zeros(n_pixels, dtype=bool)
    finite_by_pixel = np.isfinite(observations).T
    unique_masks, inverse = np.unique(finite_by_pixel, axis=0, return_inverse=True)
    torch_device = parse_device(device)

    for mask_index, finite_pairs in enumerate(unique_masks):
        pixel_indices = np.flatnonzero(inverse == mask_index)
        if pixel_indices.size == 0 or np.count_nonzero(finite_pairs) < n_increments:
            continue
        local_design = design_matrix[finite_pairs]
        if np.linalg.matrix_rank(local_design) != n_increments:
            continue

        local_observations = observations[finite_pairs][:, pixel_indices]
        design_tensor = torch.as_tensor(
            local_design,
            dtype=torch.float64,
            device=torch_device,
        )
        observation_tensor = torch.as_tensor(
            local_observations,
            dtype=torch.float64,
            device=torch_device,
        )
        solution = torch.linalg.lstsq(design_tensor, observation_tensor).solution
        local_increments = solution.detach().cpu().numpy()
        increments[:, pixel_indices] = local_increments
        predicted = local_design @ local_increments
        residual[np.ix_(finite_pairs, pixel_indices)] = local_observations - predicted
        valid_pixel_mask[pixel_indices] = True

    return increments, residual, valid_pixel_mask


def invert_unwrapped_pairs(
    pair_phases: dict[str, np.ndarray],
    *,
    device: str | None = "cpu",
    gamma: float = 1e-4,
    wavelength_m: float | None = None,
) -> TimeSeries:
    """Invert a redundant unwrapped pair network with SBAS (no model term).

    Parameters
    ----------
    pair_phases : dict[str, numpy.ndarray]
        Mapping of pair id ``YYYYMMDD_YYYYMMDD`` to unwrapped phase arrays on a
        common grid.
    device : str, optional
        Torch device for :class:`~faninsar.timeseries.solver.NSBASSolver`.
    gamma : float, optional
        Unused for pure SBAS (model is ``None``); retained for API stability.
    wavelength_m : float, optional
        Radar wavelength in metres. When supplied, phase is converted to LOS
        displacement using ``-wavelength_m / (4 * pi)`` for the
        ``primary * conj(secondary)`` interferogram convention.

    Returns
    -------
    TimeSeries
        Incremental and cumulative phase, plus optional LOS displacement, on
        the pair grid. Pixels without a connected finite pair subnetwork are
        masked with ``NaN`` in every time-series epoch.

    """
    _ = gamma
    if not pair_phases:
        reject_invalid_state("pair_phases must not be empty")
    if wavelength_m is not None and (
        not np.isfinite(wavelength_m) or wavelength_m <= 0.0
    ):
        reject_invalid_state("wavelength_m must be finite and positive")
    pair_ids = tuple(sorted(pair_phases))
    shapes = {array.shape for array in pair_phases.values()}
    if len(shapes) != 1:
        reject_invalid_state("all pair phases must share the same grid shape")
    if len(next(iter(shapes))) != 2:
        reject_invalid_state("pair phase arrays must be two-dimensional")
    height, width = next(iter(shapes))
    n_pixels = height * width

    from faninsar import Pairs

    pairs = Pairs.from_names(list(pair_ids))
    unw = np.stack(
        [
            np.asarray(pair_phases[pid], dtype=np.float64).reshape(-1)
            for pid in pair_ids
        ],
        axis=0,
    )
    if unw.shape != (len(pair_ids), n_pixels):
        reject_invalid_state("failed to stack pair phases into (n_pair, n_pixel)")
    design_matrix = np.asarray(pairs.sbas_matrix(), dtype=np.float64)
    n_increments = len(pairs.dates) - 1
    if design_matrix.shape != (len(pair_ids), n_increments):
        reject_invalid_state("SBAS design matrix has an unexpected shape")
    if np.linalg.matrix_rank(design_matrix) != n_increments:
        reject_invalid_state("pair network is disconnected or rank deficient")

    solved_increments, solved_residual, valid_pixels = _solve_connected_pixels(
        unw,
        design_matrix,
        device=device,
    )
    increments = solved_increments.astype(np.float32).reshape(-1, height, width)
    residual = solved_residual.astype(np.float32).reshape(
        len(pair_ids),
        height,
        width,
    )
    cumulative = np.concatenate(
        [np.zeros((1, height, width), dtype=np.float32), np.cumsum(increments, axis=0)],
        axis=0,
    )
    cumulative.reshape(len(pairs.dates), -1)[:, ~valid_pixels] = np.nan
    displacement_increments = None
    displacement_cumulative = None
    if wavelength_m is not None:
        phase_to_displacement = -float(wavelength_m) / (4.0 * np.pi)
        displacement_increments = increments * phase_to_displacement
        displacement_cumulative = cumulative * phase_to_displacement
    dates = tuple(str(d.date()).replace("-", "") for d in pairs.dates)
    logger.info(
        "Inverted %s pairs over %sx%s grid (%s dates, %s/%s valid pixels)",
        len(pair_ids),
        height,
        width,
        len(dates),
        int(np.count_nonzero(valid_pixels)),
        n_pixels,
    )
    return TimeSeries(
        pair_ids=pair_ids,
        dates=dates,
        phase_increments_rad=increments,
        residual_phase_pairs_rad=residual,
        phase_cumulative_rad=cumulative,
        metadata={
            "method": "sbas",
            "device": str(device),
            "n_pairs": len(pair_ids),
            "n_dates": len(dates),
            "n_valid_pixels": int(np.count_nonzero(valid_pixels)),
            "n_total_pixels": n_pixels,
            "phase_unit": "radian",
            "interferogram_convention": "primary_times_conjugate_secondary",
            "wavelength_m": wavelength_m,
            "displacement_unit": "metre" if wavelength_m is not None else None,
            "phase_to_displacement_sign": -1 if wavelength_m is not None else None,
        },
        displacement_increments_m=displacement_increments,
        displacement_cumulative_m=displacement_cumulative,
        valid_pixel_mask=valid_pixels.reshape(height, width),
        residual_valid_mask=np.isfinite(residual),
    )


def write_timeseries_product(
    result: TimeSeries,
    path: str | Path,
    *,
    inputs: Mapping[str, str] | None = None,
    properties: Mapping[str, Any] | None = None,
    overwrite: bool = False,
) -> Path:
    """Commit one time-series product.

    Parameters
    ----------
    result : TimeSeries
        Scientific result to persist.
    path : str or pathlib.Path
        Product directory; it holds ``timeseries.zarr`` and ``item.json``.
    inputs : mapping[str, str], optional
        Pair id to the ``write_id`` of the unwrap product it consumed.
    properties : mapping, optional
        Extra ``faninsar:`` Item properties (for example the phase source).
    overwrite : bool, optional
        Replace an existing product.

    Returns
    -------
    pathlib.Path
        The product directory.

    Raises
    ------
    InvalidProcessingStateError
        If the product exists and ``overwrite`` is false.

    """
    import zarr

    source_arrays = {
        name: np.asarray(getattr(result, field))
        for name, field in _ARRAY_FIELDS.items()
        if name not in {"valid_pixel_mask", "residual_valid_mask"}
        and getattr(result, field) is not None
    }
    cumulative = source_arrays.get("cumulative")
    residual = source_arrays.get("residual_pairs")
    if cumulative is None or residual is None:
        reject_invalid_state("time-series result is missing phase or residual arrays")
    if cumulative.ndim < 2 or residual.ndim != cumulative.ndim:
        reject_invalid_state("time-series arrays must have temporal and spatial axes")
    spatial_shape = cumulative.shape[1:]
    if any(array.shape[1:] != spatial_shape for array in source_arrays.values()):
        reject_invalid_state("time-series arrays must share one spatial shape")
    if result.valid_pixel_mask is None:
        solution_support = np.all(np.isfinite(cumulative), axis=0)
    else:
        solution_support = np.asarray(result.valid_pixel_mask)
    if solution_support.shape != spatial_shape or solution_support.dtype.kind != "b":
        reject_invalid_state("time-series valid_pixel_mask shape or dtype is invalid")
    if result.residual_valid_mask is None or (
        result.valid_pixel_mask is None
        and np.asarray(result.residual_valid_mask).shape != residual.shape
    ):
        residual_support = np.isfinite(residual)
    else:
        residual_support = np.asarray(result.residual_valid_mask)
    if residual_support.shape != residual.shape or residual_support.dtype.kind != "b":
        reject_invalid_state(
            "time-series residual_valid_mask shape or dtype is invalid"
        )
    arrays: dict[str, np.ndarray] = {
        "valid_pixel_mask": solution_support,
        "residual_valid_mask": residual_support,
    }
    for name, values in source_arrays.items():
        support = residual_support if name == "residual_pairs" else solution_support
        prepared_values, _ = prepare_raster(
            values,
            np.broadcast_to(support, values.shape),
            name=f"timeseries {name}",
        )
        arrays[name] = prepared_values
    metadata = dict(result.metadata)
    if (
        result.displacement_cumulative_m is not None
        or result.displacement_increments_m is not None
    ):
        metadata["displacement_unit"] = "metre"
    attrs: dict[str, Any] = {
        "pair_ids": list(result.pair_ids),
        "dates": list(result.dates),
        "metadata": _json_safe_metadata(metadata),
    }
    if result.spatial is not None:
        attrs["spatial"] = result.spatial.to_dict()

    def write(staging: Path) -> dict[str, dict[str, Any]]:
        group = zarr.open_group(str(staging / _ZARR_NAME), mode="w")
        for name, array in arrays.items():
            if array.ndim == 3:
                chunks = (1, *(min(512, max(1, size)) for size in array.shape[1:]))
            elif array.ndim == 2 and name != "valid_pixel_mask":
                chunks = (1, min(512 * 512, max(1, array.shape[1])))
            else:
                chunks = tuple(max(1, min(512, size)) for size in array.shape)
            group.create_array(name, data=array, chunks=chunks)
        group.attrs.update(attrs)
        return {"timeseries": {"href": _ZARR_NAME, "type": "application/vnd+zarr"}}

    product = publish_product(
        path,
        kind=TIMESERIES_KIND,
        properties={
            **timeseries_properties(result),
            **dict(properties or {}),
            STORAGE_PROFILE_KEY: STORAGE_PROFILE,
        },
        write_payloads=write,
        inputs=dict(inputs or {}),
        overwrite=overwrite,
    )
    logger.info("Committed time-series product %s", product.path)
    return product.path


def read_timeseries(path: str | Path, *, trusted_legacy_m: bool = False) -> TimeSeries:
    """Read one committed time-series product.

    Parameters
    ----------
    path : str or pathlib.Path
        Product directory written by :func:`write_timeseries_product`.
    trusted_legacy_m : bool, optional
        Explicitly trust unitless legacy canonical ``_m`` arrays as metres.
        Use only for products whose FanInSAR provenance is independently known.

    Returns
    -------
    TimeSeries
        The persisted result with ``canonical_path`` set to ``path``.

    Raises
    ------
    InvalidProcessingStateError
        If the product is missing or its arrays are incomplete.

    """
    return _read_timeseries(path, trusted_legacy_m=trusted_legacy_m, lazy=False)


def read_timeseries_lazy(
    path: str | Path, *, trusted_legacy_m: bool = False
) -> TimeSeries:
    """Open a committed time series without eagerly loading raster values.

    Parameters
    ----------
    path : str or pathlib.Path
        Committed local product directory.
    trusted_legacy_m : bool, optional
        Trust unitless historical canonical metre-valued displacement fields.

    Returns
    -------
    TimeSeries
        Result whose raster fields are lazily read Dask arrays.

    Notes
    -----
    Older products can contain one chunk for the entire cube; selecting a
    frame then decodes that complete chunk on first access. Encoded chunks may
    use up to the larger of 16 MiB or twice the declared decoded chunk size
    plus 1 MiB. Large chunks may require substantial memory. Opening inventories
    physical chunks without reading pixel payloads, at a cost proportional to
    their number. Chunks absent at open retain the Zarr fill value if still
    absent; chunks removed, changed, or newly created after open fail closed.
    Chunk and product, group, and array metadata identities are checked using
    filesystem metadata, not content hashes. A replaced product invalidates the
    handle on its next read.

    """
    return _read_timeseries(path, trusted_legacy_m=trusted_legacy_m, lazy=True)


class _CommittedArray:
    """Read one pinned product array with per-read containment and identity."""

    def __init__(
        self,
        product: Any,
        name: str,
        array: Any,
        metadata_identities: dict[str, tuple[int, ...] | None],
        item_identity: tuple[int, ...] | None,
    ) -> None:
        self.path = product.path
        self.write_id = product.write_id
        self.name = name
        self.item_identity = item_identity
        self.shape = array.shape
        self.dtype = np.dtype(array.dtype)
        self.ndim = len(self.shape)
        self.metadata_identities = {
            key: identity
            for key, identity in metadata_identities.items()
            if "/" not in key or key.startswith(f"{name}/")
        }
        self.legacy_whole_chunk = self.ndim >= 2 and array.chunks == array.shape
        self.chunk_identities = _pin_chunk_identities(
            product.asset_path("timeseries"), name
        )
        self.encoded_limit = max(
            16 * 1024 * 1024,
            math.prod(array.chunks) * self.dtype.itemsize * 2 + 1024 * 1024,
        )

    def __getitem__(self, key: Any) -> np.ndarray:
        """Read the selected window while checking the committed identity."""
        import zarr

        if _metadata_identity(self.path, "item.json") != self.item_identity:
            reject_invalid_state("time-series product metadata changed after opening")
        product = open_product(self.path, kind=TIMESERIES_KIND)
        if product.write_id != self.write_id:
            reject_invalid_state("time-series product write_id changed before read")
        asset = product.asset_path("timeseries")
        _verify_metadata_identities(asset, self.metadata_identities)
        store = _pinned_contained_store(
            asset, self.name, self.chunk_identities, self.encoded_limit
        )
        group = zarr.open_group(store, mode="r")
        values = np.asarray(group[self.name][key])
        _verify_metadata_identities(asset, self.metadata_identities)
        if _metadata_identity(self.path, "item.json") != self.item_identity:
            reject_invalid_state("time-series product metadata changed during read")
        if open_product(self.path, kind=TIMESERIES_KIND).write_id != self.write_id:
            reject_invalid_state("time-series product write_id changed during read")
        return values


def _file_identity(info: Any) -> tuple[int, int, int, int, int]:
    """Return inexpensive change indicators, not a content hash."""
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


def _metadata_identity(root: Path, key: str) -> tuple[int, ...] | None:
    """Read one metadata identity via the contained no-follow opener."""
    from faninsar.io.storage._contained_zarr import _open_contained

    try:
        descriptor = _open_contained(root, key)
    except FileNotFoundError:
        return None
    try:
        return _file_identity(os.fstat(descriptor))
    finally:
        os.close(descriptor)


def _pin_metadata_identities(root: Path) -> dict[str, tuple[int, ...] | None]:
    """Pin v2 and v3 root and array metadata, including absent alternatives."""
    from faninsar.io.storage._contained_zarr import METADATA_KEYS

    keys = [*METADATA_KEYS]
    keys.extend(f"{name}/{key}" for name in _ARRAY_FIELDS for key in METADATA_KEYS)
    return {key: _metadata_identity(root, key) for key in keys}


def _verify_metadata_identities(
    root: Path, identities: dict[str, tuple[int, ...] | None]
) -> None:
    """Reject changed or newly introduced decode metadata."""
    if any(_metadata_identity(root, key) != value for key, value in identities.items()):
        reject_invalid_state("time-series metadata changed after opening")


def _pin_chunk_identities(root: Path, name: str) -> dict[str, tuple[int, ...]]:
    """Inventory existing chunk identities once, without reading their payloads."""
    from faninsar.io.storage._contained_zarr import METADATA_KEYS, _open_contained

    result: dict[str, tuple[int, ...]] = {}
    directory = root / name
    if directory.is_symlink() or not directory.is_dir():
        reject_invalid_state("time-series chunk directory changed while opening")

    def reject_walk_error(error: OSError) -> None:
        reject_invalid_state(f"cannot inventory time-series chunks: {error}")

    for current, directories, files in os.walk(
        directory, followlinks=False, onerror=reject_walk_error
    ):
        for entry in directories:
            if (Path(current) / entry).is_symlink():
                reject_invalid_state("unsafe symlink in time-series chunk directory")
        for entry in files:
            if entry in METADATA_KEYS:
                continue
            key = (Path(current) / entry).relative_to(root).as_posix()
            try:
                descriptor = _open_contained(root, key)
            except FileNotFoundError:
                reject_invalid_state("time-series chunk changed while opening")
            try:
                result[key] = _file_identity(os.fstat(descriptor))
            finally:
                os.close(descriptor)
    return result


def _pinned_contained_store(
    path: Path, array_name: str, identities: dict[str, tuple[int, ...]], limit: int
) -> Any:
    """Read pinned keys through no-follow descriptors with a bounded buffer."""
    from zarr.abc.store import OffsetByteRequest, RangeByteRequest, SuffixByteRequest
    from zarr.core.buffer import default_buffer_prototype

    from faninsar.io.storage._contained_zarr import (
        METADATA_KEYS,
        ContainedLocalStore,
        _open_contained,
    )

    def read_chunk(root: Path, key: str, prototype: Any, byte_range: Any) -> Any:
        expected = identities.get(key)
        try:
            descriptor = _open_contained(root, key)
        except FileNotFoundError:
            if expected is not None:
                reject_invalid_state("time-series chunk missing after opening")
            return None
        with os.fdopen(descriptor, "rb") as source:
            before = _file_identity(os.fstat(source.fileno()))
            if expected is None or before != expected:
                reject_invalid_state("time-series chunk changed after opening")
            size = before[2]
            if size > limit:
                reject_invalid_state(
                    "time-series encoded chunk exceeds safe size limit"
                )
            length = size
            if isinstance(byte_range, RangeByteRequest):
                length = byte_range.end - byte_range.start
                if byte_range.start < 0 or length < 0:
                    reject_invalid_state("invalid time-series Zarr byte range")
                source.seek(byte_range.start)
                length = min(length, size)
            elif isinstance(byte_range, OffsetByteRequest):
                source.seek(byte_range.offset)
            elif isinstance(byte_range, SuffixByteRequest):
                source.seek(max(0, size - byte_range.suffix))
            elif byte_range is not None:
                reject_invalid_state("unsupported time-series Zarr byte range")
            data = source.read(length)
            if _file_identity(os.fstat(source.fileno())) != expected:
                reject_invalid_state("time-series chunk changed during read")
        try:
            after_fd = _open_contained(root, key)
        except FileNotFoundError:
            reject_invalid_state("time-series chunk missing after read")
        try:
            if _file_identity(os.fstat(after_fd)) != expected:
                reject_invalid_state("time-series chunk changed during read")
        finally:
            os.close(after_fd)
        return prototype.buffer.from_bytes(data)

    class PinnedStore(ContainedLocalStore):
        """Confine and pin each chunk while preserving sparse fill semantics."""

        async def get(
            self, key: str, prototype: Any = None, byte_range: Any = None
        ) -> Any:
            """Check chunk identities around each bounded read."""
            if (
                not key.startswith(f"{array_name}/")
                or key.rsplit("/", 1)[-1] in METADATA_KEYS
            ):
                return await super().get(key, prototype, byte_range)
            if prototype is None:
                prototype = default_buffer_prototype()
            return await asyncio.to_thread(
                read_chunk, self.root, key, prototype, byte_range
            )

    return PinnedStore(path)


def _read_timeseries(
    path: str | Path, *, trusted_legacy_m: bool, lazy: bool
) -> TimeSeries:
    """Open canonical metadata and load arrays eagerly or through guarded reads."""
    import zarr

    from faninsar.io.storage._contained_zarr import ContainedLocalStore

    item_identity = _metadata_identity(Path(path), "item.json") if lazy else None
    product = open_product(path, kind=TIMESERIES_KIND)
    if product.properties.get(STORAGE_PROFILE_KEY) != STORAGE_PROFILE:
        reject_invalid_state("time-series product has an incompatible storage profile")
    asset = product.asset_path("timeseries")
    metadata_identities = _pin_metadata_identities(asset) if lazy else {}
    store = ContainedLocalStore(asset) if lazy else str(asset)
    group = zarr.open_group(store, mode="r")
    attrs = dict(group.attrs)
    values: dict[str, np.ndarray] = {}
    for name, field in _ARRAY_FIELDS.items():
        if name in group:
            if lazy:
                import dask.array as da

                array = group[name]
                legacy_whole_chunk = array.ndim >= 2 and array.chunks == array.shape
                if legacy_whole_chunk:
                    chunks = array.chunks
                    logger.warning(
                        "Legacy time-series array %s uses one whole-array chunk; "
                        "selected reads decode the whole array "
                        "and may use large memory",
                        name,
                    )
                elif array.ndim == 3:
                    chunks = (
                        1,
                        *(min(512, max(1, size)) for size in array.shape[1:]),
                    )
                elif array.ndim == 2 and name != "valid_pixel_mask":
                    chunks = (1, min(512 * 512, max(1, array.shape[1])))
                else:
                    chunks = tuple(max(1, min(512, size)) for size in array.shape)
                values[field] = da.from_array(
                    _CommittedArray(
                        product, name, array, metadata_identities, item_identity
                    ),
                    chunks=chunks,
                    meta=np.empty((0,) * array.ndim, dtype=array.dtype),
                    fancy=False,
                    name=False,
                )
            else:
                values[field] = np.asarray(group[name][...])
    if lazy:
        _verify_metadata_identities(asset, metadata_identities)
        if _metadata_identity(product.path, "item.json") != item_identity:
            reject_invalid_state("time-series product metadata changed while opening")
    missing = [
        field
        for field in (
            "phase_increments_rad",
            "phase_cumulative_rad",
            "residual_phase_pairs_rad",
        )
        if field not in values
    ]
    if missing:
        reject_invalid_state(f"time-series product is missing arrays: {missing}")
    solution_support = values.get("valid_pixel_mask")
    residual_support = values.get("residual_valid_mask")
    if (
        solution_support is None
        or solution_support.dtype.kind != "b"
        or solution_support.shape != values["phase_cumulative_rad"].shape[1:]
    ):
        reject_invalid_state("time-series solution support shape or dtype is invalid")
    if (
        residual_support is None
        or residual_support.dtype.kind != "b"
        or residual_support.shape != values["residual_phase_pairs_rad"].shape
    ):
        reject_invalid_state("time-series residual support shape or dtype is invalid")
    for name in _SOLUTION_ARRAYS:
        field = _ARRAY_FIELDS[name]
        if field in values:
            if values[field].shape[1:] != solution_support.shape:
                reject_invalid_state("time-series solution array shape is incompatible")
            if lazy:
                import dask.array as da

                support = solution_support.rechunk(values[field].chunks[1:])
                values[field] = da.where(support, values[field], np.nan)
            else:
                values[field] = np.where(solution_support, values[field], np.nan)
    if lazy:
        import dask.array as da

        residual_support = residual_support.rechunk(
            values["residual_phase_pairs_rad"].chunks
        )
        values["residual_phase_pairs_rad"] = da.where(
            residual_support,
            values["residual_phase_pairs_rad"],
            np.nan,
        )
    else:
        values["residual_phase_pairs_rad"] = np.where(
            residual_support,
            values["residual_phase_pairs_rad"],
            np.nan,
        )
    metadata = dict(attrs.get("metadata", {}))
    unit = metadata.get("displacement_unit")
    has_displacement = any(
        name in group
        for name in ("displacement_increments_m", "displacement_cumulative_m")
    )
    if has_displacement and unit is None and not trusted_legacy_m:
        reject_invalid_state(
            "unitless legacy displacement requires explicit trusted_legacy_m=True"
        )
    if has_displacement and unit not in (None, "m", "metre", "meter"):
        reject_invalid_state("canonical displacement _m arrays have conflicting units")
    spatial = attrs.get("spatial")
    if not lazy:
        product._require_current_write_identity()
    return TimeSeries(
        pair_ids=tuple(str(value) for value in attrs.get("pair_ids", [])),
        dates=tuple(str(value) for value in attrs.get("dates", [])),
        metadata=metadata,
        spatial=(
            None
            if spatial is None
            else SpatialMetadata(
                domain=spatial["domain"],
                shape=tuple(int(size) for size in spatial["shape"]),
                grid_identity=spatial["grid_identity"],
                crs=spatial.get("crs"),
                transform=(
                    None
                    if spatial.get("transform") is None
                    else tuple(float(value) for value in spatial["transform"])
                ),
                radar_coordinates=spatial.get("radar_coordinates"),
            )
        ),
        canonical_path=product.path,
        **values,
    )


__all__ = [
    "TIMESERIES_KIND",
    "invert_unwrapped_pairs",
    "read_timeseries",
    "read_timeseries_lazy",
    "timeseries_properties",
    "write_timeseries_product",
]
