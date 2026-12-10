"""Persist and reconstruct evidence for immutable named product views."""

from __future__ import annotations

import copy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import dask.array as da
import numpy as np
import xarray as xr
from dask import delayed

from faninsar.core.baseline import Baselines
from faninsar.interferograms.readers._indexed import (
    IndexedCollection,
    _qualified_labels,
    _source_view,
    _spatial_selection,
    _SpatialFrame,
)
from faninsar.interferograms.readers._merge_views import _layout_pixels
from faninsar.io.storage.merge_layout import LAYOUT_KIND
from faninsar.io.storage.product import open_product
from faninsar.processing.errors import reject_invalid_state

OWNER = "__faninsar_layout_owner"
SUPPORT = "__faninsar_layout_support"


def _validate_owner_block(values: np.ndarray, *, count: int) -> np.ndarray:
    """Reject corrupt layout labels while loading each bounded asset block."""
    if np.any(values > count):
        reject_invalid_state("stored layout contains an invalid owner label")
    return values


class PinnedCollection(IndexedCollection):
    """Physical metadata attached to immutable named raster assets."""

    def _view(self, dataset: xr.Dataset) -> PinnedCollection:
        result = super()._view(dataset)
        result._pinned_layout = self._pinned_layout
        result._pinned_lineage = self._pinned_lineage
        result._pinned_pairs = self._pinned_pairs
        result._pinned_ifg_versions = self._pinned_ifg_versions
        result._pinned_dataset = self._pinned_dataset
        result._pinned_supports = self._pinned_supports
        return result

    def _from_selected(
        self, selected: xr.Dataset, probe: xr.Dataset
    ) -> PinnedCollection:
        result = super()._from_selected(selected, probe)
        result._pinned_layout = self._pinned_layout
        result._pinned_lineage = self._pinned_lineage
        result._pinned_pairs = self._pinned_pairs
        result._pinned_ifg_versions = self._pinned_ifg_versions
        result._pinned_dataset = self._pinned_dataset
        result._pinned_supports = self._pinned_supports
        return result

    def _validate_merge_sources(self) -> None:
        """Layout assets are pinned to this immutable product version."""

    def merge_bursts(self) -> PinnedCollection:
        """Describe the merged output without rereading original source pixels."""
        result = copy.copy(self)
        if "bursts" in result._dataset.dims:
            result._dataset = result._dataset.isel(bursts=0, drop=True)
        for name in ("bursts", "subswath", "burst_id"):
            if name in result._dataset.coords:
                result._dataset = result._dataset.drop_vars(name)
        position = result._obs_dims.index("bursts")
        result._obs_dims = tuple(dim for dim in result._obs_dims if dim != "bursts")
        result._obs_keys = list(
            dict.fromkeys(
                key[:position] + key[position + 1 :] for key in result._obs_keys
            )
        )
        result._layout_generation = None
        result._pinned_layout = None
        return result


def _capture_ifg_versions(source: IndexedCollection) -> list[dict[str, Any]]:
    """Capture committed IFG identities for a selected immutable view."""
    if source._family != "interferogram" or "pairs" not in source._obs_dims:
        return []
    pair_position = source._obs_dims.index("pairs")
    labels = list(dict.fromkeys(str(key[pair_position]) for key in source._obs_keys))
    retained = getattr(source, "_pinned_ifg_versions", {})
    if retained:
        records = [dict(retained[label]) for label in labels if label in retained]
        return records if len(records) == len(labels) else []
    records: dict[str, dict[str, Any]] = {}
    for key in source._obs_keys:
        label = str(key[pair_position])
        product = (
            source._products.get(key)
            or source._products.get((label,))
            or source._products.get(label)
        )
        if product is None:
            return []
        record = {
            "pair": label,
            "write_id": product.write_id,
            "inputs": product.inputs,
            "phase_convention": product.properties.get("faninsar:phase_convention"),
        }
        previous = records.setdefault(label, record)
        if previous != record:
            return []
    return list(records.values())


def _restore_ifg_versions(evidence: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Validate persisted IFG identities without resolving mutable products."""
    records = evidence.get("ifg_versions")
    if records is None:
        return {}
    if evidence["family"] != "interferogram" or not isinstance(records, list):
        reject_invalid_state("invalid stored IFG version evidence")
    from faninsar.io.storage.product import is_write_id

    restored: dict[str, dict[str, Any]] = {}
    for record in records:
        if (
            not isinstance(record, dict)
            or set(record) != {"pair", "write_id", "inputs", "phase_convention"}
            or not isinstance(record["pair"], str)
            or not record["pair"]
            or not is_write_id(record["write_id"])
            or not isinstance(record["inputs"], dict)
            or record["phase_convention"]
            not in {
                None,
                "primary_minus_secondary",
                "secondary_minus_primary",
            }
            or any(
                not isinstance(name, str) or not is_write_id(write_id)
                for name, write_id in record["inputs"].items()
            )
            or record["pair"] in restored
        ):
            reject_invalid_state("invalid stored IFG version evidence")
        restored[record["pair"]] = {
            "pair": record["pair"],
            "write_id": record["write_id"],
            "inputs": dict(record["inputs"]),
            "phase_convention": record["phase_convention"],
        }
    return restored


def capture(
    dataset: xr.Dataset,
) -> tuple[dict[str, xr.DataArray], dict[str, Any] | None]:
    """Capture physical geometry and measured baselines from a qualified leaf."""
    source = getattr(dataset, "_faninsar_source", None) or _source_view(dataset)
    if source is None or not _qualified_labels(dataset, source):
        return {}, None
    frame = source._frame
    evidence: dict[str, Any] = {
        "family": source._family,
        "obs_dims": list(source._obs_dims),
        "obs_keys": source._obs_keys,
        "shape": list(frame.shape),
        "domain": frame.domain,
        "crs": frame.crs,
        "transform": frame.transform,
        "grid_identity": frame.grid_identity,
        "multilook": list(frame.multilook),
        "spatial_origin": list(source._spatial_origin),
    }
    evidence["availability"] = {
        name: [[list(key), value is not None] for key, value in mapping.items()]
        for name, mapping in source._availability.items()
    }
    from faninsar.stack.product_groups import _source_attributes

    if dataset.data_vars:
        attributes = _source_attributes(dataset[next(iter(dataset.data_vars))])
        evidence["lineage"] = attributes.get("faninsar:lineage")
        evidence["source_pairs"] = attributes.get("faninsar:source_pairs")
    provider = source._provider
    if source._family == "interferogram" and provider is not None:
        try:
            baseline = dataset.baseline
        except (ValueError, AttributeError, RuntimeError):
            pass
        else:
            evidence["baseline"] = {
                "dates": baseline.dates.strftime("%Y-%m-%d").tolist(),
                "values": [
                    float(value) if np.isfinite(value) else None
                    for value in baseline.values
                ],
                "kind": baseline.kind,
                "units": baseline.units,
                "reference_date": (
                    None
                    if baseline.reference_date is None
                    else baseline.reference_date.isoformat()
                ),
            }
    if ifg_versions := _capture_ifg_versions(source):
        evidence["ifg_versions"] = ifg_versions
    from faninsar.interferograms.readers._pinned_geocode import (
        capture as capture_geocode,
    )

    assets, geocode = capture_geocode(source)
    if geocode is not None:
        evidence["geocode"] = geocode
    if source._burst_axis_size() and source._layout_generation is not None:
        source._validate_merge_sources()
        pinned = getattr(source, "_pinned_layout", None)
        if pinned is not None:
            coords = {axis: dataset.coords[axis] for axis in ("y", "x")}
            evidence["layout_ids"] = list(pinned[2])
            evidence["layout_write_id"] = source._layout_generation[1]
            assets.update(
                {
                    OWNER: pinned[0].sel(coords),
                    SUPPORT: pinned[1].sel(coords),
                }
            )
            return assets, evidence
        product = open_product(source._layout_generation[0], kind=LAYOUT_KIND)
        ids = product.properties.get("faninsar:source_ids")
        if not isinstance(ids, list) or not ids or len(ids) != len(set(ids)):
            reject_invalid_state("invalid physical layout source identities")
        rows, cols, _ = _spatial_selection(source)
        blocks = [[], []]
        for start_y in range(0, len(rows), 256):
            strips = [[], []]
            for start_x in range(0, len(cols), 256):
                row = rows[start_y : start_y + 256]
                col = cols[start_x : start_x + 256]
                result = delayed(_layout_pixels)(product, row, col, tuple(ids))
                for index, dtype in enumerate((np.uint16, bool)):
                    strips[index].append(
                        da.from_delayed(
                            result[index], shape=(len(row), len(col)), dtype=dtype
                        )
                    )
            for index in range(2):
                blocks[index].append(strips[index])
        coords = {axis: dataset.coords[axis] for axis in ("y", "x")}
        assets.update(
            {
                OWNER: xr.DataArray(
                    da.block(blocks[0]), dims=("y", "x"), coords=coords
                ),
                SUPPORT: xr.DataArray(
                    da.block(blocks[1]), dims=("y", "x"), coords=coords
                ),
            }
        )
        evidence["layout_ids"] = ids
        evidence["layout_write_id"] = product.write_id
    return assets, evidence


def restore(
    dataset: xr.Dataset, raw: xr.Dataset, evidence: Any
) -> IndexedCollection | None:
    """Rebuild a source from stored evidence without mutable provider lookups."""
    if evidence is None:
        return None
    if not isinstance(evidence, dict):
        reject_invalid_state("invalid stored physical evidence")
    try:
        frame = _SpatialFrame(
            shape=tuple(evidence["shape"]),
            domain=evidence["domain"],
            crs=evidence["crs"],
            transform=tuple(evidence["transform"])
            if evidence["transform"] is not None
            else None,
            grid_identity=evidence["grid_identity"],
            multilook=tuple(evidence["multilook"]),
        )
        obs_dims = tuple(evidence["obs_dims"])
        keys = [
            tuple(tuple(value) if isinstance(value, list) else value for value in row)
            for row in evidence["obs_keys"]
        ]
        if (
            evidence["family"] not in {"scene", "interferogram"}
            or len(frame.shape) != 2
            or any(type(value) is not int or value <= 0 for value in frame.shape)
            or frame.domain not in {"radar", "geo"}
            or len(frame.multilook) != 2
            or any(type(value) is not int or value <= 0 for value in frame.multilook)
            or any(dim not in {"dates", "pairs", "bursts"} for dim in obs_dims)
            or any(len(key) != len(obs_dims) for key in keys)
        ):
            reject_invalid_state("invalid stored physical frame or observations")
        availability = {}
        for name, entries in evidence.get("availability", {}).items():
            if not isinstance(name, str) or not isinstance(entries, list):
                reject_invalid_state("invalid stored availability")
            availability[name] = {}
            for key, present in entries:
                if type(present) is not bool or len(key) not in {0, len(obs_dims)}:
                    reject_invalid_state("invalid stored availability")
                normalized = tuple(
                    tuple(value) if isinstance(value, list) else value for value in key
                )
                availability[name][normalized] = True if present else None
        for name in dataset.data_vars:
            if name not in availability:
                availability[name] = dict.fromkeys(keys, True)
        provider = None
        if "baseline" in evidence:
            baseline = evidence["baseline"]
            from faninsar.core.pair import Pairs

            pair_graph = None
            if "pairs" in obs_dims:
                pair_axis = obs_dims.index("pairs")
                pair_graph = Pairs.from_names(
                    list(dict.fromkeys(str(key[pair_axis]) for key in keys))
                )
            provider = SimpleNamespace(
                baseline=Baselines(
                    baseline["dates"],
                    np.array(
                        [
                            np.nan if value is None else value
                            for value in baseline["values"]
                        ]
                    ),
                    pairs=pair_graph,
                    kind=baseline.get("kind"),
                    units=baseline.get("units"),
                    reference_date=baseline.get("reference_date"),
                )
            )
        layout = None
        layout_identity = None
        if "layout_ids" in evidence:
            ids = evidence["layout_ids"]
            if (
                not isinstance(ids, list)
                or not ids
                or len(ids) != len(set(ids))
                or OWNER not in raw
                or SUPPORT not in raw
                or raw[OWNER].dims != ("y", "x")
                or raw[SUPPORT].dims != ("y", "x")
                or raw[SUPPORT].dtype.kind != "b"
                or raw[OWNER].dtype != np.dtype("uint16")
            ):
                reject_invalid_state("invalid stored physical layout")
            owner = raw[OWNER].copy(deep=False)
            owner.data = da.map_blocks(
                _validate_owner_block, owner.data, count=len(ids), dtype=owner.dtype
            )
            layout = (owner, raw[SUPPORT], tuple(ids))
            layout_identity = (Path(), evidence["layout_write_id"])
        stack = None
        if "geocode" in evidence:
            from faninsar.interferograms.readers._pinned_geocode import FrozenGeocode

            geo = evidence["geocode"]
            stack = FrozenGeocode(geo, raw)
        result = PinnedCollection(
            dataset,
            family=evidence["family"],
            obs_dims=obs_dims,
            obs_keys=keys,
            sources={},
            stack=stack,
            availability=availability,
            specs={},
            frame=frame,
            attrs=dict(dataset.attrs),
            provider=provider,
            spatial_origin=tuple(evidence["spatial_origin"]),
            layout_generation=layout_identity,
        )
        result._pinned_layout = layout
        result._pinned_lineage = evidence.get("lineage")
        result._pinned_pairs = evidence.get("source_pairs")
        result._pinned_ifg_versions = _restore_ifg_versions(evidence)
        from faninsar.stack.product_groups import _unpack_supports

        result._pinned_dataset = dataset
        _, result._pinned_supports = _unpack_supports(raw)
    except (KeyError, TypeError, ValueError) as error:
        reject_invalid_state(f"invalid stored physical evidence: {error}")
    else:
        return result
