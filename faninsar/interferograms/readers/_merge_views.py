"""Selection-aware current-value burst merging under P0074 and P0099."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
import xarray as xr
from dask import delayed

from faninsar.io.storage.merge_layout import LAYOUT_KIND, _read_seams, _read_window
from faninsar.io.storage.product import open_product
from faninsar.processing.errors import reject_invalid_state
from faninsar.processing.mosaicking.merge import _apply_precomputed_seams, _owner_passes
from faninsar.processing.mosaicking.windows import intersect_windows

if TYPE_CHECKING:
    from faninsar.interferograms.readers._indexed import _ProductDataArray
    from faninsar.io.storage.product import Product


def _layout_pixels(
    product: Product, rows: list[int], cols: list[int], source_ids: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray]:
    """Read selected layout pixels, reconstructing compact radar cuts locally."""
    if open_product(product.path, kind=LAYOUT_KIND).write_id != product.write_id:
        reject_invalid_state("merge layout was replaced before the selected read")
    properties = product.properties
    window = _read_window(properties.get("faninsar:window"), name="window")
    request = (min(rows), max(rows) + 1, min(cols), max(cols) + 1)
    overlap = intersect_windows(window, request)
    owner = np.zeros((len(rows), len(cols)), dtype=np.uint16)
    support = np.zeros(owner.shape, dtype=bool)
    if overlap is None:
        return owner, support
    local = (
        overlap[0] - window[0],
        overlap[1] - window[0],
        overlap[2] - window[2],
        overlap[3] - window[2],
    )
    scientific = np.asarray(product.read("scientific_support", window=local), bool)
    if "owner" in product.assets:
        labels = np.asarray(product.read("owner", window=local), dtype=np.uint16)
    else:
        records = properties.get("faninsar:source_windows")
        if not isinstance(records, list) or len(records) != len(source_ids):
            reject_invalid_state("compact merge layout has invalid source windows")
        shape = scientific.shape
        supports: dict[str, np.ndarray] = {}
        for index, (record, burst_id) in enumerate(
            zip(records, source_ids, strict=True)
        ):
            if not isinstance(record, dict) or record.get("burst_id") != burst_id:
                reject_invalid_state(
                    "compact merge layout has invalid source identities"
                )
            source_window = _read_window(record.get("window"), name="source window")
            intersection = intersect_windows(source_window, overlap)
            painted = np.zeros(shape, dtype=bool)
            if intersection is not None:
                source_slice = (
                    intersection[0] - source_window[0],
                    intersection[1] - source_window[0],
                    intersection[2] - source_window[2],
                    intersection[3] - source_window[2],
                )
                destination = (
                    slice(intersection[0] - overlap[0], intersection[1] - overlap[0]),
                    slice(intersection[2] - overlap[2], intersection[3] - overlap[2]),
                )
                painted[destination] = product.read(
                    f"support-{index}", window=source_slice
                )
            supports[burst_id] = painted
        coverage = np.zeros(shape, dtype=np.uint16)
        labels = np.zeros(shape, dtype=np.uint16)
        for index, burst_id in enumerate(source_ids):
            covered = supports[burst_id]
            coverage += covered.astype(np.uint16)
            labels = np.where(covered, np.uint16(index + 1), labels)
        labels = np.where(coverage == 1, labels, np.uint16(0))
        labels = _apply_precomputed_seams(
            labels,
            supports,
            {key: i for i, key in enumerate(source_ids)},
            _read_seams(properties.get("faninsar:seams")),
            overlap,
        )
        labels = np.where(scientific, labels, np.uint16(0))
    row_indices = np.asarray(rows) - overlap[0]
    col_indices = np.asarray(cols) - overlap[2]
    inside_rows = (row_indices >= 0) & (row_indices < scientific.shape[0])
    inside_cols = (col_indices >= 0) & (col_indices < scientific.shape[1])
    target = np.ix_(inside_rows, inside_cols)
    origin = np.ix_(row_indices[inside_rows], col_indices[inside_cols])
    owner[target] = labels[origin]
    support[target] = scientific[origin]
    return owner, support


def merge_current_array(array: _ProductDataArray) -> _ProductDataArray:
    """Merge current samples using the selected physical bursts and support.

    Parameters
    ----------
    array : _ProductDataArray
        Qualified burst view with aligned effective support.

    Returns
    -------
    _ProductDataArray
        Lazy merged samples with a merged source binding and effective support.

    """
    from faninsar.interferograms.readers._indexed import (
        _qualified_labels,
        _spatial_selection,
    )

    source = getattr(array, "_faninsar_source", None)
    support = getattr(array, "_faninsar_support", None)
    if source is None or support is None or not _qualified_labels(array, source):
        reject_invalid_state("burst merge requires qualified source and support")
    if source._burst_axis_size() == 0:
        return array
    if "y" not in array.dims or "x" not in array.dims:
        reject_invalid_state("burst merge requires both spatial dimensions")
    if source._layout_generation is None:
        reject_invalid_state("burst merge requires a committed merge layout")
    source._validate_merge_sources()
    pinned = getattr(source, "_pinned_layout", None)
    if pinned is None:
        product = open_product(source._layout_generation[0], kind=LAYOUT_KIND)
        ids_property = product.properties.get("faninsar:source_ids")
        if not isinstance(ids_property, list) or not ids_property:
            reject_invalid_state("merge layout source_ids are missing")
        source_ids = tuple(str(item) for item in ids_property)
    else:
        source_ids = pinned[2]
    rows, cols, _ = _spatial_selection(source)

    def windows(dim: str, size: int) -> list[tuple[int, int]]:
        """Split source chunks into bounded layout reads."""
        chunks = (
            array.data.chunks[array.get_axis_num(dim)]
            if isinstance(array.data, da.Array)
            else (size,)
        )
        result = []
        offset = 0
        for chunk in chunks:
            end = offset + chunk
            result.extend(
                (start, min(start + 256, end)) for start in range(offset, end, 256)
            )
            offset = end
        return result

    coords = {dim: array.coords[dim] for dim in ("y", "x")}
    if pinned is not None:
        owners = pinned[0].sel(coords)
        scientific_support = pinned[1].sel(coords)
    else:
        owner_blocks = []
        support_blocks = []
        for row_start, row_end in windows("y", len(rows)):
            owner_row = []
            support_row = []
            for col_start, col_end in windows("x", len(cols)):
                shape = (row_end - row_start, col_end - col_start)
                pixels = delayed(_layout_pixels)(
                    product,
                    rows[row_start:row_end],
                    cols[col_start:col_end],
                    source_ids,
                )
                owner_row.append(
                    da.from_delayed(pixels[0], shape=shape, dtype=np.uint16)
                )
                support_row.append(da.from_delayed(pixels[1], shape=shape, dtype=bool))
            owner_blocks.append(owner_row)
            support_blocks.append(support_row)
        owners = xr.DataArray(da.block(owner_blocks), dims=("y", "x"), coords=coords)
        scientific_support = xr.DataArray(
            da.block(support_blocks), dims=("y", "x"), coords=coords
        )

    burst_position = source._obs_dims.index("bursts")
    physical = list(dict.fromkeys(key[burst_position] for key in source._obs_keys))
    ids = [item[1] if isinstance(item, tuple) else item for item in physical]
    if len(ids) != len(set(ids)) or any(item not in source_ids for item in ids):
        reject_invalid_state("selected physical bursts do not match the merge layout")
    axis = next((name for name in ("bursts", "burst_id") if name in array.dims), None)
    if axis is None and len(ids) != 1:
        reject_invalid_state("burst axis does not match physical identities")
    if axis is not None and array.sizes[axis] != len(ids):
        reject_invalid_state("burst axis does not match physical identities")

    def selected(value: xr.DataArray, index: int) -> xr.DataArray:
        """Remove the burst axis while retaining the remaining labels."""
        return value.isel({axis: index}, drop=True) if axis in value.dims else value

    first = selected(array, 0)
    values = xr.zeros_like(first)
    valid = xr.zeros_like(selected(support, 0), dtype=bool)
    positions = {item: index for index, item in enumerate(ids)}
    for index, preferred in _owner_passes(len(source_ids)):
        position = positions.get(source_ids[index])
        if position is None:
            continue
        candidate = selected(array, position)
        mask = selected(support, position) & scientific_support
        if preferred:
            mask = mask & (owners == index + 1)
        values = xr.where(mask, candidate, values)
        valid = valid | mask
    if np.issubdtype(values.dtype, np.inexact):
        values = xr.where(valid, values, np.asarray(np.nan, dtype=values.dtype))
    values.name = array.name
    values.attrs = dict(array.attrs)
    values.attrs["representation"] = "merged"
    merged_source = source.merge_bursts()
    for name, coord in merged_source._dataset.coords.items():
        if name.startswith("available") and set(coord.dims).issubset(values.dims):
            values = values.assign_coords({name: coord})
    source._validate_merge_sources()
    return type(array).from_array(values, source=merged_source, support=valid)
