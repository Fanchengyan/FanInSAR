"""Metadata-only inventory and bounded virtual Zarr raster views for STAC."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import numpy as np
import zarr

from faninsar.logging import setup_logger
from faninsar.stack._stac_derived_store import CapabilityStore

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping

logger = setup_logger(__name__)

_CHUNK = 32
_GEOGRAPHIC_SCENE_CHUNK = 256


@dataclass(frozen=True, slots=True)
class DerivedView:
    """One identity-bound virtual raster and its source descriptor."""

    source: Any
    identity: str
    receipt: str
    dtype: str
    chunk: tuple[int, int]
    generation: str
    context: Any = None

    @property
    def shape(self) -> tuple[int, int]:
        """Return this representation's output dimensions."""
        if self.context is not None:
            return (self.context.grid.height, self.context.grid.width)
        return self.source.shape


def _encoded_key(source_key: str, variable: str, geographic: bool = False) -> str:
    """Keep source and variable readable while escaping the separator."""
    source = quote(source_key, safe="").replace(".", "%2E")
    name = quote(variable, safe="").replace(".", "%2E")
    suffix = ".lazy_geo" if geographic else ""
    return f"{source}.{name}{suffix}"


def _asset_title(variable: str, source_key: str, geographic: bool) -> str:
    """Describe the variable and identify its source and coordinate view."""
    labels = {
        "amplitude": "Amplitude",
        "intensity": "Intensity",
        "phase": "Phase (radians)",
        "wrapped_phase": "Wrapped phase (radians)",
        "slc_iq": "SLC I/Q (real, imaginary)",
        "complex_iq": "Complex I/Q (real, imaginary)",
        "valid_mask": "Valid mask",
    }
    label = labels.get(variable, variable.replace("_", " ").capitalize())
    if source_key == "complex" and variable == "amplitude":
        label = "Interferogram amplitude"
    view = ", geographic" if geographic else ""
    return f"{label} ({source_key}{view})"


def inventory(
    record: Any,
    generation: str,
    open_metadata: Callable,
    receipt: Callable,
    geographic_context: Any = None,
    asset_identities: Mapping[str, str] | None = None,
) -> tuple[DerivedView, ...]:
    """Resolve metadata-only registered scientific sources for one Item."""
    from faninsar.interferograms.readers._stac_derived_sources import discover_sources

    fingerprint = receipt(record)
    if not fingerprint:
        return ()
    metadata = {}
    for key in record.asset_paths:
        document, _modified = open_metadata(record, key)
        if document is not None:
            metadata[key] = document
    sources = discover_sources(record, metadata)
    if receipt(record) != fingerprint:
        return ()
    result = []
    for source in sources:
        if (
            asset_identities is None
            or source.source_key not in asset_identities
            or source.support_key not in asset_identities
        ):
            continue
        if source.grid_domain == "geographic":
            transform = source.transform
            if (
                transform is None
                or len(transform) != 6
                or transform[1] != 0
                or transform[3] != 0
            ):
                continue
        data_type = metadata[source.source_key].get("data_type")
        if data_type not in {"complex64", "complex128"}:
            continue
        chunk = (_CHUNK, _CHUNK)
        identity_fields = {
            "source": asdict(source),
            "receipt": fingerprint,
            "generation": generation,
            "version": 2,
            "source_inventory": asset_identities[source.source_key],
            "support_inventory": asset_identities[source.support_key],
        }
        if record.kind == "scene" and source.grid_domain == "geographic":
            chunk = tuple(min(_GEOGRAPHIC_SCENE_CHUNK, size) for size in source.shape)
            identity_fields["chunk_layout"] = {"version": 1, "shape": chunk}
        payload = json.dumps(
            identity_fields,
            sort_keys=True,
            separators=(",", ":"),
        )
        identity = hashlib.sha256(payload.encode()).hexdigest()
        result.append(
            DerivedView(
                source,
                identity,
                fingerprint,
                "float32" if data_type == "complex64" else "float64",
                chunk,
                generation,
            )
        )
        if geographic_context is not None and source.grid_domain == "radar":
            geo_payload = json.dumps(
                {"native": identity, "geographic": geographic_context.revision},
                sort_keys=True,
            )
            result.append(
                DerivedView(
                    source,
                    hashlib.sha256(geo_payload.encode()).hexdigest(),
                    fingerprint,
                    "float32",
                    (_CHUNK, _CHUNK),
                    generation,
                    geographic_context,
                )
            )
    return tuple(result)


def view_path(public_id: str, identity: str) -> str:
    """Return a versioned same-origin URL path for a virtual view."""
    return f"/derived/{quote(public_id, safe='')}/{identity}/"


def augment_item(
    record: Any,
    item: dict[str, Any],
    generation: str,
    base_url: str,
    open_metadata: Callable,
    receipt: Callable,
    geographic_context: Any = None,
    asset_identities: Mapping[str, str] | None = None,
    unavailable: Callable[[str], bool] | None = None,
) -> None:
    """Advertise only sources admitted by the common scientific inventory."""
    assets = item.get("assets")
    if not isinstance(assets, dict):
        return
    for view in inventory(
        record, generation, open_metadata, receipt, geographic_context, asset_identities
    ):
        source = view.source
        if unavailable is not None and unavailable(view.identity):
            item.setdefault("properties", {}).setdefault(
                "faninsar:derived_errors", []
            ).append(
                {
                    "source_asset": source.source_key,
                    "variable": source.variable,
                    "coordinate_view": "geographic"
                    if view.context is not None
                    else source.grid_domain,
                    "reason": "view-unavailable",
                }
            )
            continue
        key = _encoded_key(source.source_key, source.variable, view.context is not None)
        candidate = key
        suffix = 0
        while candidate in assets:
            suffix += 1
            candidate = f"{key}_{suffix}"
        key = candidate
        href = base_url.rstrip("/") + view_path(str(record.public_id), view.identity)
        assets[key] = {
            "href": href,
            "type": "application/vnd+zarr",
            "title": _asset_title(
                source.variable, source.source_key, view.context is not None
            ),
            "roles": ["data"],
            "faninsar:dataset_variable": source.variable,
            "faninsar:source_asset": source.source_key,
            "faninsar:coordinate_view": "geographic"
            if view.context is not None
            else source.grid_domain,
            "faninsar:gdal_uri": f'ZARR:"/vsicurl/{href}":/values',
        }
        source_asset = record.item.get("assets", {}).get(source.source_key, {})
        for field in (
            "faninsar:burst_id",
            "faninsar:absolute_burst_id",
            "faninsar:subswath",
        ):
            if field in source_asset:
                assets[key][field] = source_asset[field]


def metadata(view: DerivedView) -> dict[str, dict[str, Any]]:
    """Build Zarr v3 array and coordinate metadata without reading pixels."""
    source = view.source
    iq = source.variable.endswith("_iq")
    shape = list(view.shape)
    chunk = list(view.chunk)
    dimensions = ["y", "x"]
    if iq:
        shape.insert(0, 2)
        chunk.insert(0, 1)
        dimensions.insert(0, "band")
    attrs: dict[str, Any] = {
        "faninsar:source_asset": source.source_key,
        "faninsar:dataset_variable": source.variable,
    }
    if iq:
        attrs["band_names"] = ["I", "Q"]
    crs = str(view.context.grid.crs) if view.context is not None else source.crs
    if crs:
        attrs["_CRS"] = (
            {"url": f"http://www.opengis.net/def/crs/EPSG/0/{crs.split(':')[-1]}"}
            if crs.upper().startswith("EPSG:")
            else {"wkt": crs}
        )
    values = _array(shape, chunk, view.dtype, "NaN", dimensions, attrs)
    valid = _array(
        list(view.shape),
        list(view.chunk),
        "uint8",
        0,
        ["y", "x"],
        {"long_name": "effective validity"},
    )
    x = _array(
        [view.shape[1]],
        [min(view.chunk[1], view.shape[1])],
        "float64",
        0.0,
        ["x"],
        {"axis": "X"},
    )
    y = _array(
        [view.shape[0]],
        [min(view.chunk[0], view.shape[0])],
        "float64",
        0.0,
        ["y"],
        {"axis": "Y"},
    )
    children = {"values": values, "validity": valid, "x": x, "y": y}
    root = {
        "attributes": {},
        "zarr_format": 3,
        "node_type": "group",
        "consolidated_metadata": {
            "kind": "inline",
            "must_understand": False,
            "metadata": children,
        },
    }
    return {
        "zarr.json": root,
        **{f"{name}/zarr.json": value for name, value in children.items()},
    }


def _array(
    shape: list[int],
    chunk: list[int],
    dtype: str,
    fill: Any,
    dims: list[str],
    attrs: dict[str, Any],
) -> dict[str, Any]:
    return {
        "shape": shape,
        "data_type": dtype,
        "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": chunk}},
        "chunk_key_encoding": {"name": "default", "configuration": {"separator": "/"}},
        "fill_value": fill,
        "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
        "attributes": attrs,
        "dimension_names": dims,
        "zarr_format": 3,
        "node_type": "array",
        "storage_transformers": [],
    }


def read_source_window(
    record: Any,
    view: DerivedView,
    key: str,
    window: tuple[int, int, int, int],
    read_key: Callable,
) -> np.ndarray:
    """Read a source window only through a receipt-pinned key capability."""
    if key not in {view.source.source_key, view.source.support_key}:
        message = "source key is not authorized"
        logger.error(message)
        raise PermissionError(message)
    store = CapabilityStore(
        lambda relative: read_key(record, key, relative, view.receipt)
    )
    array = zarr.open_array(store, mode="r")
    r0, r1, c0, c1 = window
    return np.asarray(array[r0:r1, c0:c1])


def coordinate_chunk(view: DerivedView, axis: str, index: int) -> bytes | None:
    """Generate one bounded pixel-centre coordinate chunk."""
    source = view.source
    dimension = 1 if axis == "x" else 0
    length = view.shape[dimension]
    size = min(view.chunk[dimension], length)
    start = index * size
    if index < 0 or start >= length:
        return None
    values = np.zeros(size, dtype="<f8")
    positions = np.arange(start, min(start + size, length), dtype="float64")
    transform = (
        view.context.grid.transform if view.context is not None else source.transform
    )
    if transform is None:
        values[: len(positions)] = positions + source.origin[dimension]
    else:
        a, _b, c, _d, e, f = transform[:6]
        values[: len(positions)] = (
            (c + a * (positions + 0.5)) if axis == "x" else (f + e * (positions + 0.5))
        )
    return values.tobytes()


def parse_chunk(
    view: DerivedView, relative: str
) -> tuple[str, int | None, int, int] | None:
    """Parse canonical chunk paths and reject all out-of-bounds indices."""
    parts = relative.split("/")
    iq = view.source.variable.endswith("_iq")
    if (
        not parts
        or parts[0] not in {"values", "validity"}
        or len(parts) != (5 if parts[0] == "values" and iq else 4)
        or parts[1] != "c"
    ):
        return None
    raw = parts[2:]
    if any(
        not value.isascii()
        or not value.isdigit()
        or (len(value) > 1 and value[0] == "0")
        for value in raw
    ):
        return None
    indices = [int(value) for value in raw]
    band = indices.pop(0) if len(indices) == 3 else None
    row, col = indices
    if (
        (band is not None and band >= 2)
        or row * view.chunk[0] >= view.shape[0]
        or col * view.chunk[1] >= view.shape[1]
    ):
        return None
    return parts[0], band, row, col


def read_chunk(
    record: Any,
    view: DerivedView,
    parsed: tuple[str, int | None, int, int],
    read_key: Callable,
) -> bytes:
    """Compute one destination chunk with shared effective support."""
    from faninsar.interferograms.readers._stac_derived_sources import (
        read_geographic_window,
        read_native_window,
    )

    name, band, row, col = parsed
    h, w = view.chunk
    r0, c0 = row * h, col * w
    window = (
        r0,
        min(r0 + h, view.shape[0]),
        c0,
        min(c0 + w, view.shape[1]),
    )

    def read(key: str, selected: tuple[int, int, int, int]) -> np.ndarray:
        return read_source_window(record, view, key, selected, read_key)

    if view.context is None:
        values, valid = read_native_window(view.source, window, read)
    else:
        values, valid = read_geographic_window(
            view.source, window, read, context=view.context
        )
    if band is not None:
        values = values[band]
    height, width = window[1] - r0, window[3] - c0
    if name == "validity":
        output = np.zeros((h, w), dtype="u1")
        output[:height, :width] = valid
    else:
        output = np.full((h, w), np.nan, dtype=np.dtype(view.dtype).newbyteorder("<"))
        output[:height, :width] = np.where(valid, values, np.nan)
    return output.tobytes()
