"""Indexed xarray datasets over committed scene and interferogram products.

The public :attr:`Stack.scenes` and :attr:`Stack.interferograms` views compose a
real :class:`xarray.Dataset`: acquisition dates or canonical pairs live on
dimensions, scientific quantities are data variables, and mission-native burst
organization uses complete physical burst IDs.  The existing collection
classes remain private providers that own complete product semantics; this
module only binds their lazy layers into one indexed view.

Values are read through a dedicated backend array.  Building the dataset,
rendering it, and slicing it never read a sample: a backend ``__getitem__``
maps the requested observation and pixel window onto bounded
:meth:`~faninsar.interferograms.layers.ProductLayer.read` calls when xarray actually
computes the selection.
"""

from __future__ import annotations

import copy
import itertools
import operator
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    Self,
    cast,
    overload,
)

import numpy as np
import pandas as pd
import xarray as xr

from faninsar.core.sar_tools import coerce_looks
from faninsar.core.variable_role import (
    VariableRole,
    normalize_variable_role,
    validate_variable_role,
)
from faninsar.interferograms.products import AssetKind
from faninsar.interferograms.readers._derived import (
    IFG_DERIVED,
    SCENE_DERIVED,
    derive_complex,
)
from faninsar.interferograms.readers._product_indexes import (
    BoundLooks,
    BoundPairs,
    decode_product_indexes,
)
from faninsar.interferograms.registry import ReaderRegistry
from faninsar.logging import reject, setup_logger
from faninsar.plotting.render._xarray_display import (
    FanInSARDisplayMixin,
    display_model,
    html_from_model,
)
from faninsar.plotting.render.formatting import render_text
from faninsar.plotting.viewer.accessor import (
    DatasetViewerMixin,
    remember_view,
    trusted_full_view,
)
from faninsar.plotting.viewer.managed import (
    ArrayViewerMixin,
    bind_array,
    propagate_selection,
)
from faninsar.processing.errors import reject_invalid_state

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from faninsar.core import Look, Looks
    from faninsar.core.acquisition import Acquisitions
    from faninsar.data._adapters.xarray import FanInSARDatasetAccessor
    from faninsar.interferograms.layers import ProductLayer
    from faninsar.interferograms.readers.stack import StackInterferogramCollection
    from faninsar.io.cog import CogExportReport
    from faninsar.io.storage.product import Product
    from faninsar.processing.geometry.grids import GridSpec
    from faninsar.stack.session import Stack

__all__ = [
    "BurstDataset",
    "BurstGeoDataArray",
    "BurstGeoInterferogramDataset",
    "BurstGeoSceneDataset",
    "BurstMixin",
    "BurstRadarDataArray",
    "BurstRadarInterferogramDataset",
    "BurstRadarSceneDataset",
    "GeoDataArray",
    "GeoDataset",
    "GeoInterferogramDataset",
    "GeoSceneDataset",
    "InSARDataArray",
    "IndexedCollection",
    "IndexedInterferogramCollection",
    "IndexedSceneCollection",
    "InterferogramDataset",
    "RadarDataArray",
    "RadarDataset",
    "RadarInterferogramDataset",
    "RadarSceneDataset",
    "SceneDataset",
]

logger = setup_logger(__name__)

#: Half-open raster window ``(r0, r1, c0, c1)`` in the shared frame.
Window = tuple[int, int, int, int]

#: Observation key: one label per observation axis.  A burst axis holds the
#: ``(subswath, burst_id)`` physical identity tuple.
ObservationKey = tuple[Any, ...]

_DATE_AXIS = "dates"
_PAIR_AXIS = "pairs"
_BURST_AXIS = "bursts"
_RETIRED_ALIASES = {
    "date": _DATE_AXIS,
    "pair": _PAIR_AXIS,
    "burst": _BURST_AXIS,
}

_DEFAULT_IFG_FLOAT_DTYPE = np.dtype(np.float32)
_DEFAULT_IFG_COMPLEX_DTYPE = np.dtype(np.complex64)
_DEFAULT_IFG_LABEL_DTYPE = np.dtype(np.uint32)


def _finite_support(values: np.ndarray) -> np.ndarray:
    """Return the finiteness fallback support of one sample array."""
    if np.iscomplexobj(values):
        return np.asarray(np.isfinite(values.real) & np.isfinite(values.imag))
    return np.asarray(np.isfinite(values))


def _datetime64(date_id: str) -> np.datetime64:
    """Return one ``YYYYMMDD`` acquisition id as a UTC midnight timestamp."""
    stamp = pd.to_datetime(str(date_id), format="%Y%m%d", utc=True)
    return np.datetime64(stamp.tz_convert(None).to_datetime64(), "ns")


def _date_id(value: Any) -> str:
    """Return the canonical ``YYYYMMDD`` id of one datetime-like label."""
    if isinstance(value, str):
        try:
            return pd.to_datetime(value).strftime("%Y%m%d")
        except ValueError:
            return value
    stamp = pd.Timestamp(value)
    return stamp.strftime("%Y%m%d")


def _normalized_sensing_date(value: Any) -> str:
    """Return the UTC calendar date of one sensing time as ``YYYYMMDD``."""
    stamp = pd.Timestamp(value)
    if stamp.tzinfo is None:
        stamp = stamp.tz_localize("UTC")
    else:
        stamp = stamp.tz_convert("UTC")
    return stamp.strftime("%Y%m%d")


def _reject_retired_aliases(indexers: Mapping[str, Any]) -> None:
    """Reject the retired singular public axis names."""
    retired = [name for name in indexers if name in _RETIRED_ALIASES]
    if not retired:
        return
    names = ", ".join(
        f"{name!r} (use {_RETIRED_ALIASES[name]!r})" for name in sorted(retired)
    )
    reject_invalid_state(f"indexed collection axes are plural; {names}")


def _mission_name(sensor: type[Any] | None) -> str | None:
    """Return the registered ``Sensor.name``, never a guessed filename token."""
    if sensor is None:
        return None
    name = getattr(sensor, "name", None)
    return name if isinstance(name, str) and name else None


def _pin_physical_acquisitions(stack: Stack) -> tuple[Any, ...] | None:
    """Snapshot physical acquisition records from resolved inputs.

    The snapshot is taken at collection construction.  Later mutation of
    ``Stack.acquisitions`` must not change an already-built view.  A legacy
    date-only :class:`~faninsar.core.acquisition.Acquisition` is not physical.
    """
    inputs = getattr(stack, "_inputs_state", None)
    if inputs is None:
        return None
    value = getattr(inputs, "acquisitions", None)
    from faninsar.core.acquisition import Acquisition, AcquisitionRecord, Acquisitions

    if isinstance(value, Acquisitions):
        records = tuple(value)
    elif isinstance(value, AcquisitionRecord | Acquisition):
        records = (value,)
    else:
        return None
    pinned: list[Any] = []
    for record in records:
        try:
            key = record.key
        except AttributeError:
            return None
        if key is None:
            return None
        if isinstance(record, AcquisitionRecord):
            pinned.append(record)
            continue
        if isinstance(record, Acquisition):
            pinned.append(Acquisition(key, record.sensing_time))
            continue
        return None
    return tuple(pinned)


def _collection_title(family: str) -> str:
    """Return the public FanInSAR collection title."""
    if family == "scene":
        return "FanInSAR SceneCollection"
    return "FanInSAR InterferogramCollection"


def _public_dataset_attrs(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Return Dataset attrs without the private registration reference."""
    return {key: value for key, value in attrs.items() if key != "reference"}


def _ifg_mission(stack: Stack) -> str | None:
    """Return the bound IFG mission name from the registered Sensor."""
    return _mission_name(_sensor_for(stack, {}))


def _axis_positions(indexer: Any, size: int) -> tuple[list[int], bool]:
    """Return selected positions and whether the axis is scalar."""
    if isinstance(indexer, int | np.integer):
        position = int(indexer)
        if position < 0:
            position += size
        return [position], True
    if isinstance(indexer, slice):
        return list(range(*indexer.indices(size))), False
    array = np.asarray(indexer)
    if array.dtype.kind not in "iu":
        message = (
            "indexed collection supports basic and integer-array indexing; "
            f"got {array.dtype}"
        )
        reject_invalid_state(message)
    positions = [
        int(value) + (size if int(value) < 0 else 0) for value in array.ravel()
    ]
    return positions, False


@dataclass(frozen=True, slots=True)
class _SpatialFrame:
    """Common spatial frame of one indexed collection."""

    shape: tuple[int, int]
    domain: str
    crs: str | None = None
    transform: tuple[float, ...] | None = None
    grid_identity: str | None = None
    multilook: tuple[int, int] = (1, 1)

    def pixel_coords(self) -> dict[str, Any]:
        """Return ``y``/``x`` coordinates for the actual pixel centers.

        A non-rotated affine gives true one-dimensional projected pixel-center
        labels.  A rotated affine cannot be represented by separable 1-D
        coordinates, so neutral pixel indices are used and the affine/CRS stay
        available on the Dataset attrs.
        """
        height, width = self.shape
        transform = self.transform
        rotated = transform is not None and (
            abs(float(transform[1])) > 0.0 or abs(float(transform[3])) > 0.0
        )
        if self.crs is None or transform is None or rotated:
            return {
                "y": np.arange(height, dtype=np.int64),
                "x": np.arange(width, dtype=np.int64),
            }
        a, _b, c, _d, e, f = (float(value) for value in transform)  # type: ignore[misc]
        x = c + (np.arange(width, dtype=np.float64) + 0.5) * a
        y = f + (np.arange(height, dtype=np.float64) + 0.5) * e
        return {"y": y, "x": x}


@dataclass(slots=True)
class _VariableSpec:
    """Dtype, invalid fill, dims, and descriptive attrs of one data variable."""

    dtype: np.dtype[Any]
    fill: Any
    attrs: dict[str, Any] = field(default_factory=dict)
    dims: tuple[str, ...] | None = None


@dataclass(slots=True)
class _ObservationSource:
    """Lazy layers bound to one observation and one data variable.

    ``layer`` holds a persisted or derived variable; ``base`` holds the complex
    source used to derive amplitude/phase/intensity; ``support_layer`` holds the
    authoritative persisted support when the product has one.
    """

    layer: ProductLayer | None
    base: ProductLayer | None = None
    support_layer: ProductLayer | None = None
    support_base: ProductLayer | None = None
    product: Product | None = None
    shape: tuple[int, int] = (0, 0)
    origin: tuple[int, int] = (0, 0)
    crs: str | None = None
    transform: tuple[float, ...] | None = None
    unit: str | None = None

    def _read(
        self,
        layer: ProductLayer | None,
        window: Window,
        *,
        fill: Any = None,
    ) -> np.ndarray | None:
        """Read one layer window, placing its local samples on the request.

        A burst product stores only its own local rectangle.  Its footprint is
        intersected with the requested common-frame window, only that local
        window is read, and the result is composed into the requested frame
        with ``fill`` outside the footprint.  No full-frame array is built.
        """
        if layer is None:
            return None
        rows, cols = (int(size) for size in layer.shape)
        row0, col0 = self.origin
        box = (row0, row0 + rows, col0, col0 + cols)
        overlap = (
            max(window[0], box[0]),
            min(window[1], box[1]),
            max(window[2], box[2]),
            min(window[3], box[3]),
        )
        if overlap[0] >= overlap[1] or overlap[2] >= overlap[3]:
            return None
        local = (
            overlap[0] - row0,
            overlap[1] - row0,
            overlap[2] - col0,
            overlap[3] - col0,
        )
        values = np.asarray(layer.read(local))
        if overlap == window:
            return values
        dtype = values.dtype if fill is None else np.result_type(values.dtype, fill)
        out = np.full(_window_shape(window), 0 if fill is None else fill, dtype=dtype)
        out[
            overlap[0] - window[0] : overlap[1] - window[0],
            overlap[2] - window[2] : overlap[3] - window[2],
        ] = values
        return out

    def support(self, window: Window) -> np.ndarray:
        """Return authoritative support, falling back to the source footprint."""
        if self.support_layer is not None:
            explicit = self._read(self.support_layer, window, fill=False)
            if explicit is None:
                return np.zeros(_window_shape(window), dtype=bool)
            if explicit.dtype != np.bool_:
                reject_invalid_state(
                    "explicit native support layer must have boolean dtype"
                )
            return explicit
        # Without a support asset, preserve every sample inside the source footprint.
        layer = self.support_base or self.base or self.layer
        result = np.zeros(_window_shape(window), dtype=bool)
        if layer is None:
            return result
        row0, col0 = self.origin
        row1, col1 = row0 + layer.shape[0], col0 + layer.shape[1]
        top, bottom = max(window[0], row0), min(window[1], row1)
        left, right = max(window[2], col0), min(window[3], col1)
        if top < bottom and left < right:
            result[
                top - window[0] : bottom - window[0],
                left - window[2] : right - window[2],
            ] = True
        return result

    def values(self, window: Window) -> np.ndarray | None:
        """Read the persisted or derived value layer of this source."""
        return self._read(self.layer, window, fill=0)

    def base_values(self, window: Window) -> np.ndarray | None:
        """Read the complex source used for amplitude/phase derivations."""
        return self._read(self.base, window, fill=0)


def _window_shape(window: Window) -> tuple[int, int]:
    """Return the shape of one half-open window."""
    return max(0, window[1] - window[0]), max(0, window[3] - window[2])


class _VariableArray:
    """Array protocol adapter used by :func:`dask.array.from_array`."""

    def __init__(self, collection: IndexedCollection, name: str) -> None:
        """Bind one variable name and declare its logical shape and dtype."""
        self._collection = collection
        self._name = name
        self.shape = collection._variable_shape(name)
        self.dtype = collection._specs[name].dtype
        self.ndim = len(self.shape)

    def __getitem__(self, key: Any) -> np.ndarray:
        """Read only the requested observation and pixel window."""
        return self._collection._read_variable(self._name, getattr(key, "tuple", key))


def _merge_indexers(
    indexers: Mapping[str, Any] | None, kwargs: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge an optional positional mapping with keyword indexers."""
    if indexers is None:
        return dict(kwargs)
    if not isinstance(indexers, Mapping):
        message = (
            "indexers must be a mapping of dimension names to labels; "
            f"got {type(indexers).__name__}"
        )
        raise TypeError(message)
    merged = dict(indexers)
    overlap = set(merged) & set(kwargs)
    if overlap:
        message = f"indexers given twice: {sorted(overlap)!r}"
        raise TypeError(message)
    merged.update(kwargs)
    return merged


class IndexedCollection:
    """One composed lazy :class:`xarray.Dataset` over committed products.

    Parameters
    ----------
    dataset : xarray.Dataset
        Genuine Dataset whose data variables are backed by
        :class:`_VariableBackend`.
    family : {"scene", "interferogram"}
        Scientific collection family, which selects source semantics and
        ``merge_bursts`` behavior.
    obs_dims : tuple of str
        Observation dimension names (``dates`` or ``pairs`` and optionally
        ``bursts``).
    obs_keys : list of tuple
        One label per observation axis for every element of ``obs_dims``.
    sources : dict
        ``variable -> {observation key: _ObservationSource}``.  A ``None``
        source is a known missing optional observation.
    specs : dict
        ``variable -> _VariableSpec`` for the variables currently present.
    frame : _SpatialFrame
        Common spatial frame of every observation.
    attrs : dict
        Detached Dataset attributes.
    stack : Stack or None
        Owning Stack, retained for private provider operations.
    provider : object or None
        Existing complete collection provider used to rebuild merged views.
    products : dict
        ``observation key -> Product`` for export defaults and preflight.
    selected_dates, selected_pairs : tuple
        Observation labels retained by the current view.
    spatial_origin : tuple of int
        Source pixel origin of a cropped spatial selection.

    """

    def __init__(
        self,
        dataset: xr.Dataset,
        *,
        family: Literal["scene", "interferogram"],
        obs_dims: tuple[str, ...],
        obs_keys: list[ObservationKey],
        sources: dict[str, dict[ObservationKey, _ObservationSource | None]],
        specs: dict[str, _VariableSpec],
        frame: _SpatialFrame,
        attrs: dict[str, Any],
        stack: Stack | None = None,
        provider: Any = None,
        products: dict[ObservationKey, Product] | None = None,
        spatial_origin: tuple[int, int] = (0, 0),
        provenance_records: dict[ObservationKey, dict[str, str]] | None = None,
        pinned_acquisitions: tuple[Any, ...] | None = None,
        layout_generation: tuple[Path, str | None] | None = None,
        availability: dict[str, dict[ObservationKey, _ObservationSource | None]]
        | None = None,
    ) -> None:
        self._dataset = dataset
        self._family = family
        self._obs_dims = tuple(obs_dims)
        self._obs_keys = list(obs_keys)
        self._sources = sources
        self._availability = sources if availability is None else availability
        self._specs = specs
        self._frame = frame
        self._attrs = dict(attrs)
        self._stack = stack
        self._provider = provider
        self._products = dict(products or {})
        self._spatial_origin = (int(spatial_origin[0]), int(spatial_origin[1]))
        self._provenance_records = {
            key: dict(record) for key, record in (provenance_records or {}).items()
        }
        self._pinned_acquisitions = pinned_acquisitions
        self._layout_generation = layout_generation
        for name, variable in dataset.data_vars.items():
            adapter = _indexed_array(variable.data, str(name))
            if adapter is not None and adapter._collection._owner is None:
                adapter._collection._owner = self

    # ---- native xarray surface -----------------------------------------

    @property
    def dims(self) -> Mapping[str, int]:
        """Return the genuine Dataset dimension sizes."""
        return self._dataset.dims

    @property
    def sizes(self) -> Mapping[str, int]:
        """Return the genuine Dataset dimension sizes."""
        return self._dataset.sizes

    @property
    def coords(self) -> xr.Coordinates:
        """Return the genuine Dataset coordinates."""
        return self._dataset.coords

    @property
    def indexes(self) -> Mapping[str, pd.Index]:
        """Return the genuine pandas indexes of the Dataset."""
        return self._dataset.indexes

    @property
    def data_vars(self) -> xr.core.dataset.DataVariables:
        """Return only the scientific data variables of the Dataset."""
        return self._dataset.data_vars

    @property
    def attrs(self) -> dict[str, Any]:
        """Return the detached descriptive Dataset attributes."""
        return dict(self._dataset.attrs)

    def to_xarray(self) -> xr.Dataset:
        """Return a detached standard :class:`xarray.Dataset`.

        The shallow copy isolates attrs/coordinates from later caller edits;
        variable data stays shared and lazy.  It no longer carries this
        facade's source bindings, so domain COG export stays on the bound view.
        """
        return self._dataset.copy(deep=False)

    def as_dataset(self) -> SceneDataset | InterferogramDataset:
        """Return the typed native Dataset for this committed source view."""
        cls = SceneDataset if self._family == "scene" else InterferogramDataset
        dataset = self._dataset
        if "valid_mask" in dataset.data_vars:
            mask = dataset["valid_mask"]
            dataset = dataset.drop_vars("valid_mask")
            if _has_common_explicit_support(self) or self._attrs.get(
                "_faninsar_common_merged_support", False
            ):
                from faninsar.core.xarray_support import spatial_valid_region

                region = spatial_valid_region(mask.variable)
                if region is not None:
                    dataset = dataset.assign_coords(valid_region=region)
        return cls.from_dataset(dataset, source=self)

    def __getitem__(self, key: Any) -> Any:
        """Return a native DataArray for one name or a same-family view.

        A string selects one data variable and returns a real lazy
        :class:`xarray.DataArray`.  A list/tuple selects variables and keeps
        the indexed domain view.
        """
        if isinstance(key, str):
            return self._dataset[key]
        if isinstance(key, list | tuple):
            selected = self._dataset[list(key)]
            return self._view(selected)
        message = (
            "indexed collection brackets accept a data-variable name or a "
            f"list of names; got {type(key).__name__}"
        )
        raise TypeError(message)

    def __getattr__(self, name: str) -> Any:
        """Return a data variable or coordinate DataArray, like xarray.

        Existing methods and properties win.  Unknown names raise
        :class:`AttributeError` instead of forwarding arbitrary Dataset methods.
        """
        if name.startswith("_"):
            raise AttributeError(name)
        dataset = self.__dict__.get("_dataset")
        if dataset is not None and (
            name in dataset.data_vars or name in dataset.coords
        ):
            return dataset[name]
        raise AttributeError(name)

    def sel(
        self,
        indexers: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> IndexedCollection:
        """Select labels with exact xarray semantics.

        Scalar label selection removes the selected dimension and keeps the
        scalar coordinate unless ``drop=True``.  A one-element list keeps the
        axis.  Source bindings follow the selected labels, their order, and a
        reduced MultiIndex level.
        """
        normalized = _merge_indexers(indexers, kwargs)
        drop = bool(normalized.pop("drop", False))
        method = normalized.pop("method", None)
        tolerance = normalized.pop("tolerance", None)
        _reject_retired_aliases(normalized)
        # ``drop=False`` yields a selection probe that still names every
        # selected label, so bindings survive an explicit ``drop=True``.
        probe = self._dataset.sel(
            normalized, method=method, tolerance=tolerance, drop=False
        )
        selected = self._dataset.sel(
            normalized, method=method, tolerance=tolerance, drop=drop
        )
        return self._from_selected(selected, probe)

    def isel(
        self,
        indexers: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> IndexedCollection:
        """Select positions with exact xarray semantics, including strides."""
        normalized = _merge_indexers(indexers, kwargs)
        drop = bool(normalized.pop("drop", False))
        _reject_retired_aliases(normalized)
        probe = self._dataset.isel(normalized, drop=False)
        selected = self._dataset.isel(normalized, drop=drop)
        return self._from_selected(selected, probe)

    def _view(self, dataset: xr.Dataset) -> IndexedCollection:
        """Return a same-family view over one already-selected Dataset."""
        return type(self)(
            dataset,
            family=self._family,
            obs_dims=self._obs_dims,
            obs_keys=list(self._obs_keys),
            sources={
                name: {
                    key: source
                    for key, source in mapping.items()
                    if name in dataset.data_vars or name == "valid_mask"
                }
                for name, mapping in self._sources.items()
            },
            specs={
                name: spec
                for name, spec in self._specs.items()
                if name in dataset.data_vars or name == "valid_mask"
            },
            frame=self._frame,
            attrs=self._attrs,
            stack=self._stack,
            provider=self._provider,
            products=self._products,
            spatial_origin=self._spatial_origin,
            provenance_records=self._provenance_records,
            pinned_acquisitions=self._pinned_acquisitions,
            layout_generation=self._layout_generation,
            availability=self._availability,
        )

    def _from_selected(
        self, selected: xr.Dataset, probe: xr.Dataset
    ) -> IndexedCollection:
        """Return a same-family view with bindings reordered to the selection."""
        keys = self._resolve_selection_keys(probe)
        selected_keys = set(keys)
        pair_keys = (
            {key[self._obs_dims.index(_PAIR_AXIS)] for key in keys}
            if _PAIR_AXIS in self._obs_dims
            else set()
        )
        return type(self)(
            selected,
            family=self._family,
            obs_dims=self._obs_dims,
            obs_keys=keys,
            sources={
                name: {key: mapping[key] for key in keys if key in mapping}
                for name, mapping in self._sources.items()
                if name in selected.data_vars or name == "valid_mask"
            },
            specs={
                name: spec
                for name, spec in self._specs.items()
                if name in selected.data_vars or name == "valid_mask"
            },
            frame=self._frame,
            attrs=self._attrs,
            stack=self._stack,
            provider=self._provider,
            products={
                key: product
                for key, product in self._products.items()
                if key in selected_keys
                or (isinstance(key, str) and key in pair_keys)
                or (isinstance(key, tuple) and len(key) == 1 and key[0] in pair_keys)
            },
            spatial_origin=self._spatial_origin,
            provenance_records={
                key: dict(record)
                for key, record in self._provenance_records.items()
                if key in keys
            },
            pinned_acquisitions=self._pinned_acquisitions,
            layout_generation=self._layout_generation,
            availability=self._availability,
        )

    def _resolve_selection_keys(self, dataset: xr.Dataset) -> list[ObservationKey]:
        """Recover selected observation keys, falling back to the bound keys.

        A ``drop=True`` scalar selection removes the axis coordinate entirely,
        so the probe cannot name it.  The binding list already records exactly
        which observation that axis held; only axes whose labels are missing
        use that fallback.
        """
        labels: list[list[Any] | None] = [None] * len(self._obs_dims)
        for position, axis in enumerate(self._obs_dims):
            labels[position] = self._dataset_axis_labels(dataset, axis)
        for position, _axis in enumerate(self._obs_dims):
            if labels[position] is None:
                labels[position] = list(
                    dict.fromkeys(key[position] for key in self._obs_keys)
                )
        resolved = [list(values or ()) for values in labels]
        if any(not values for values in resolved):
            return []
        return [tuple(combination) for combination in itertools.product(*resolved)]

    @staticmethod
    def _dataset_axis_labels(  # noqa: PLR0911
        dataset: xr.Dataset, axis: str
    ) -> list[Any] | None:
        """Return one observation axis's selected labels, or ``None``."""
        coordinates = dataset.coords
        if axis == _DATE_AXIS:
            if _DATE_AXIS not in coordinates:
                return None
            values = np.atleast_1d(np.asarray(coordinates[_DATE_AXIS].values))
            return [_date_id(value) for value in values]
        if axis == _PAIR_AXIS:
            if _PAIR_AXIS not in coordinates:
                return None
            values = np.atleast_1d(np.asarray(coordinates[_PAIR_AXIS].values))
            return [str(value) for value in values]
        if axis == _BURST_AXIS:
            burst_index = dataset.indexes.get(_BURST_AXIS)
            if isinstance(burst_index, pd.MultiIndex):
                return [tuple(value) for value in burst_index.tolist()]
            if _BURST_AXIS in coordinates:
                values = np.atleast_1d(np.asarray(coordinates[_BURST_AXIS].values))
                swath = coordinates.get("subswath")
                if swath is None:
                    return [(None, str(value)) for value in values]
                swaths = np.atleast_1d(np.asarray(swath.values))
                if len(swaths) != len(values):
                    reject_invalid_state("burst subswath and ID axes do not align")
                return [(str(a), str(b)) for a, b in zip(swaths, values, strict=True)]
        return None

    # ---- lazy value reads ----------------------------------------------

    def _variable_shape(self, name: str) -> tuple[int, ...]:
        """Return one variable's logical shape without reading a sample."""
        spec = self._specs[name]
        if spec.dims is not None:
            axis = {"y": 0, "x": 1}
            return tuple(self._frame.shape[axis[dim]] for dim in spec.dims)
        sizes = [
            len(dict.fromkeys(key[position] for key in self._obs_keys))
            for position in range(len(self._obs_dims))
        ]
        return tuple(sizes) + self._frame.shape

    def _read_variable(self, name: str, key: tuple[Any, ...]) -> np.ndarray:
        """Read one requested variable window from its observation sources."""
        spec = self._specs[name]
        shape = self._variable_shape(name)
        if len(key) != len(shape):
            reject_invalid_state("indexed backend key rank differs from its shape")
        positions = [
            _axis_positions(indexer, size)
            for indexer, size in zip(key, shape, strict=True)
        ]
        out_shape = tuple(len(values) for values, scalar in positions if not scalar)
        out = np.full(out_shape, spec.fill, dtype=spec.dtype)
        (rows, row_scalar), (cols, col_scalar) = positions[-2:]
        if not rows or not cols:
            return out
        row0, row1 = min(rows), max(rows) + 1
        col0, col1 = min(cols), max(cols) + 1
        window = (row0, row1, col0, col1)
        local_rows = np.asarray(rows, dtype=np.intp) - row0
        local_cols = np.asarray(cols, dtype=np.intp) - col0
        obs_positions = positions[:-2]
        axis_labels = [
            list(dict.fromkeys(key[axis] for key in self._obs_keys))
            for axis in range(len(self._obs_dims))
        ]
        for combination in itertools.product(
            *(list(enumerate(values)) for values, _ in obs_positions)
        ):
            selected_indices = tuple(
                selected_index for selected_index, _ in combination
            )
            obs_key = tuple(
                axis_labels[axis][source_index]
                for axis, (_selected, source_index) in enumerate(combination)
            )
            source = self._sources[name].get(obs_key)
            if source is None:
                continue
            block = self._source_values(name, source, window, spec)
            cropped = block[np.ix_(local_rows, local_cols)]
            if row_scalar and col_scalar:
                value: np.ndarray | np.generic = cropped[0, 0]
            elif row_scalar:
                value = cropped[0, :]
            elif col_scalar:
                value = cropped[:, 0]
            else:
                value = cropped
            placement = tuple(
                selected_index
                for selected_index, (values, scalar) in zip(
                    selected_indices, obs_positions, strict=True
                )
                if not scalar
            )
            out[placement] = value
        return out

    def _source_values(  # noqa: PLR0911
        self,
        name: str,
        source: _ObservationSource,
        window: Window,
        spec: _VariableSpec,
        *,
        apply_support: bool = True,
    ) -> np.ndarray:
        """Read one observation source, optionally masking invalid samples."""
        if name == "valid_mask":
            return source.support(window).astype(bool)
        if name in {
            "slc",
            "complex",
            "complex_ion",
        }:
            values = source.values(window)
            if values is None:
                return np.full(_window_shape(window), spec.fill, dtype=spec.dtype)
            block = np.array(values, copy=True)
            if apply_support:
                block[~source.support(window)] = spec.fill
            return block
        if name in {
            "amplitude",
            "intensity",
            "phase",
            "wrapped_phase",
            "amplitude_ion",
            "wrapped_ion",
        }:
            base = source.base_values(window)
            if base is None:
                return np.full(_window_shape(window), spec.fill, dtype=spec.dtype)
            block = np.array(base, copy=True)
            if apply_support:
                block[~source.support(window)] = np.nan
            return derive_complex(block, name, spec.dtype)
        if name in {
            "coherence",
            "unwrapped_phase",
            "unwrapped_ion",
        }:
            values = source.values(window)
            if values is None:
                return np.full(_window_shape(window), spec.fill, dtype=spec.dtype)
            block = np.array(values, copy=True)
            if apply_support:
                block[~source.support(window)] = spec.fill
            return block.astype(spec.dtype, copy=False)
        if name in {"connected_components", "connected_components_ion"}:
            values = source.values(window)
            if values is None:
                return np.full(_window_shape(window), spec.fill, dtype=spec.dtype)
            block = np.array(values, copy=True)
            if apply_support:
                block[~source.support(window)] = spec.fill
            return block.astype(spec.dtype, copy=False)
        values = source.values(window)
        if values is not None:
            return values.astype(spec.dtype, copy=False)
        message = f"unknown indexed data variable: {name!r}"
        raise FileNotFoundError(message)

    # ---- display --------------------------------------------------------

    def _repr_html_(self) -> str:
        """Return an owned sample-free collection HTML representation."""
        model, settings = display_model(
            self, self._dataset, suffix=" backed by xarray.Dataset"
        )
        return html_from_model(model, replace(settings, default_indexes=True))

    def __repr__(self) -> str:
        """Return an owned sample-free collection text representation."""
        model, settings = display_model(
            self, self._dataset, suffix=" backed by xarray.Dataset"
        )
        return render_text(model, settings)

    @property
    def provenance(self) -> xr.Dataset:
        """Return selection-aligned source metadata without runtime handles.

        The diagnostic Dataset follows the current observation bindings,
        including scalar ``drop=True`` selections and reduced MultiIndex
        levels.  It never carries product objects or export operations.
        """
        return self._provenance_dataset()

    def _selected_date_ids(self) -> list[str]:
        """Return selected date labels, preserving duplicate coordinate order."""
        coordinates = self._dataset.coords
        if _DATE_AXIS in coordinates:
            values = np.atleast_1d(np.asarray(coordinates[_DATE_AXIS].values))
            return [_date_id(value) for value in values]
        if not self._obs_keys:
            return []
        return [_date_id(self._obs_keys[0][0])]

    def _provenance_dataset(self) -> xr.Dataset:
        """Materialize the detached provenance Dataset for the current view."""
        keys = list(self._obs_keys)
        records = self._provenance_records
        attrs = {"description": "selection-aligned source metadata"}
        if not self._obs_dims:
            return xr.Dataset(attrs=attrs).copy(deep=True)
        labels_per_axis: list[list[Any]] = []
        for position, axis in enumerate(self._obs_dims):
            labels = self._dataset_axis_labels(self._dataset, axis)
            if labels is None:
                seen: list[Any] = []
                for key in keys:
                    if position >= len(key):
                        continue
                    value = key[position]
                    if value not in seen:
                        seen.append(value)
                labels = seen
            labels_per_axis.append(labels)
        coords: dict[str, Any] = {}
        for axis, labels in zip(self._obs_dims, labels_per_axis, strict=True):
            if axis == _DATE_AXIS:
                coords[axis] = (
                    _DATE_AXIS,
                    np.asarray(
                        [_datetime64(str(value)) for value in labels],
                        dtype="datetime64[ns]",
                    ),
                )
            elif axis == _PAIR_AXIS:
                coords[axis] = (_PAIR_AXIS, [str(value) for value in labels])
            elif axis == _BURST_AXIS:
                coords[axis] = (_BURST_AXIS, [str(item[1]) for item in labels])
                coords["subswath"] = (_BURST_AXIS, [str(item[0]) for item in labels])
        include_local = any("local_tag" in record for record in records.values())
        names = ["source_write_id"] + (["local_tag"] if include_local else [])
        shape = tuple(len(labels) for labels in labels_per_axis)
        variables: dict[str, Any] = {}
        for name in names:
            array = np.full(shape, "", dtype=object)
            axis_ranges = [range(len(labels)) for labels in labels_per_axis]
            for positions in itertools.product(*axis_ranges):
                key = tuple(
                    labels_per_axis[axis][positions[axis]]
                    for axis in range(len(self._obs_dims))
                )
                array[positions] = str(records.get(key, {}).get(name, "") or "")
            variables[name] = (tuple(self._obs_dims), np.array(array, copy=True))
        return xr.Dataset(variables, coords=coords, attrs=attrs).copy(deep=True)

    # ---- scientific operations -----------------------------------------

    def _burst_axis_size(self) -> int:
        """Return the number of physical bursts in the view, including scalars."""
        for axis in (_BURST_AXIS, "burst_id"):
            if axis in self._dataset.dims:
                return int(self._dataset.sizes[axis])
        if _BURST_AXIS in self._obs_dims:
            position = self._obs_dims.index(_BURST_AXIS)
            return len({key[position] for key in self._obs_keys})
        return 0

    def _validate_merge_sources(self) -> None:
        """Verify pinned source commits before rebuilding a merged view."""
        if self._layout_generation is not None:
            path, write_id = self._layout_generation
            if _layout_write_id(path) != write_id:
                reject_invalid_state(
                    "selected bursts belong to a replaced merge layout; "
                    "obtain a fresh view from the Stack"
                )
        seen: set[tuple[tuple[Path, str], ...]] = set()
        for observations in self._sources.values():
            for observation in observations.values():
                if observation is None:
                    continue
                for layer in (
                    observation.layer,
                    observation.base,
                    observation.support_layer,
                ):
                    if layer is None:
                        continue
                    products = (layer.source, *layer._upstream, *layer._burst_products)
                    if layer._layout_product is not None:
                        products = (*products, layer._layout_product)
                    identity = tuple(
                        (product.path, product.write_id) for product in products
                    )
                    if identity not in seen:
                        layer.validate_source()
                        seen.add(identity)

    def merge_bursts(self) -> IndexedCollection:
        """Return a per-observation merged view through the committed layout.

        An already merged dataset is returned unchanged.  Otherwise the
        existing provider's bounded merge kernel is used; dates and pairs are
        never merged together and no averaging is introduced.
        """
        raise NotImplementedError

    def to_cog(
        self,
        path: str | Path | None = None,
        *,
        mask: np.ndarray | None = None,
        overwrite: bool = False,
    ) -> CogExportReport:
        """Export the selected variable/date or pair cells as COG files."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Scene builder
# ---------------------------------------------------------------------------


def _layout_write_id(path: Path) -> str | None:
    """Read the committed layout generation without opening raster values."""
    from faninsar.io.storage.merge_layout import LAYOUT_KIND
    from faninsar.io.storage.product import open_product

    if not (path / "item.json").is_file():
        return None
    return open_product(path, kind=LAYOUT_KIND).write_id


def _pin_layout(stack: Stack, polygon: int | None = None) -> tuple[Path, str | None]:
    """Pin the canonical layout location and generation for merge-on-read."""
    from faninsar.interferograms.readers.stack import _merge_layout_dir

    path = _merge_layout_dir(stack, polygon=polygon)
    return path, _layout_write_id(path)


def _scene_unit_identity(
    store: Any, sensor: type[Any] | None
) -> dict[str, tuple[str, Any]] | None:
    """Return burst identity per unit tag, or ``None`` without trustworthy ids."""
    units = store.units
    if not units:
        return None
    metadata: dict[str, tuple[Any, ...]] = {}
    hook = None if sensor is None else getattr(sensor, "scene_unit_metadata", None)
    if callable(hook):
        metadata = dict(hook(units))
    swaths = metadata.get("swath")
    identities: dict[str, tuple[str, Any]] = {}
    for index, unit in enumerate(units):
        raw = unit.burst_id
        if not raw:
            return None
        if swaths is None or index >= len(swaths) or not swaths[index]:
            return None
        identities[unit.tag] = (str(swaths[index]), str(raw))
    return identities


def _sensor_for(stack: Stack, stores: Mapping[str, Any]) -> type[Any] | None:
    """Return the bound mission adapter, never guessing from tag spelling."""
    from faninsar.missions.base import get_mission

    name = None
    for store in stores.values():
        raw = store.properties.get("faninsar:mission")
        if isinstance(raw, str) and raw:
            name = raw
            break
    if name is None:
        name = getattr(stack, "_sensor_registry_key", None)
    if not isinstance(name, str) or not name:
        return None
    try:
        return get_mission(name)
    except KeyError:
        return None


def _scene_selected_unit_tags(
    store: Any,
    sensor: type[Any] | None,
    selected: set[tuple[str, Any]],
) -> tuple[str, ...]:
    """Return local unit tags whose physical identity is selected.

    Physical burst identities are the trustworthy source keys; local tags are
    only the product's own labels and are never matched by prefix or position.
    """
    identities = _scene_unit_identity(store, sensor)
    if identities is None:
        reject_invalid_state(
            "scene burst identity is unavailable; a selected burst subset "
            "cannot be merged safely"
        )
    return tuple(
        unit.tag for unit in store.units if identities.get(unit.tag) in selected
    )


def _assign_builtin_roles(specs: dict[str, _VariableSpec]) -> None:
    """Record roles only for variables defined by the committed reader."""
    roles = {
        "slc": VariableRole.COMPLEX,
        "complex": VariableRole.COMPLEX,
        "complex_ion": VariableRole.COMPLEX,
        "phase": VariableRole.CIRCULAR_PHASE,
        "wrapped_phase": VariableRole.CIRCULAR_PHASE,
        "wrapped_ion": VariableRole.CIRCULAR_PHASE,
        "unwrapped_phase": VariableRole.LINEAR_PHASE,
        "unwrapped_ion": VariableRole.LINEAR_PHASE,
        "amplitude": VariableRole.AMPLITUDE,
        "amplitude_ion": VariableRole.AMPLITUDE,
        "intensity": VariableRole.INTENSITY,
        "coherence": VariableRole.COHERENCE,
        "connected_components": VariableRole.LABELS,
        "connected_components_ion": VariableRole.LABELS,
        "valid_mask": VariableRole.MASK,
    }
    for name, spec in specs.items():
        if name in roles:
            spec.attrs["faninsar:role"] = roles[name].value


def _scene_specs() -> dict[str, _VariableSpec]:
    """Return the public scene variable vocabulary and validity fills."""
    specs = {
        "slc": _VariableSpec(
            np.dtype(np.complex64),
            np.complex64(np.nan + 1j * np.nan),
            {"long_name": "Complex SLC", "units": "1"},
        ),
        "amplitude": _VariableSpec(
            np.dtype(np.float32),
            np.float32(np.nan),
            {
                "long_name": "SLC amplitude",
                "units": "1",
                "description": "|slc|",
            },
        ),
        "intensity": _VariableSpec(
            np.dtype(np.float32),
            np.float32(np.nan),
            {
                "long_name": "SLC intensity",
                "units": "1",
                "description": "|slc|^2",
            },
        ),
        "phase": _VariableSpec(
            np.dtype(np.float32),
            np.float32(np.nan),
            {
                "long_name": "SLC phase",
                "units": "rad",
                "description": "arg(slc)",
            },
        ),
        "valid_mask": _VariableSpec(
            np.dtype(np.bool_), False, {"long_name": "Valid pixel mask"}
        ),
    }

    _assign_builtin_roles(specs)
    return specs


def _scene_source(
    view: Any,
    *,
    tags: Sequence[str] | None,
    product: Product,
    unit: str | None = None,
) -> tuple[_ObservationSource, _ObservationSource, _ObservationSource]:
    """Return (slc, derived, support) sources for one scene observation."""
    if tags is not None:
        view = view.sel(units=tuple(tags))
    slc_layer = view._layer("slc", AssetKind.SLC, _full_grid=True)
    support_layer = view._layer("valid_mask", AssetKind.LABEL, _full_grid=True)
    store = view._store
    common = {
        "product": product,
        "shape": store.grid_shape,
        "origin": (0, 0),
        "crs": store.crs,
        "transform": store.transform,
        "unit": unit,
    }
    slc = _ObservationSource(
        layer=slc_layer,
        base=slc_layer,
        support_layer=support_layer,
        support_base=slc_layer,
        **common,
    )
    derived = _ObservationSource(
        layer=None,
        base=slc_layer,
        support_layer=support_layer,
        support_base=slc_layer,
        **common,
    )
    support = _ObservationSource(
        layer=support_layer,
        support_layer=support_layer,
        **common,
    )
    return slc, derived, support


def _scene_sources_for_view(
    view: Any, *, tags: Sequence[str] | None, product: Product, unit: str | None
) -> dict[str, _ObservationSource]:
    """Return the five public scene variable sources for one observation."""
    slc, derived, support = _scene_source(view, tags=tags, product=product, unit=unit)
    return {
        "slc": slc,
        **dict.fromkeys(SCENE_DERIVED, derived),
        "valid_mask": support,
    }


_SCENE_GEOMETRY_NAMES = (
    "latitude",
    "longitude",
    "height",
    "incidence",
    "azimuth",
    "geom_flags",
    "los_east",
    "los_north",
    "los_up",
)


def _scene_geometry_sources(
    stack: Stack, provider: Any, frame: _SpatialFrame
) -> tuple[dict[str, _ObservationSource], dict[str, _VariableSpec]]:
    """Return committed Reference geometry and LOS sources without materializing."""
    from faninsar.io.storage.product import open_product
    from faninsar.io.storage.scene_geometry import SCENE_GEOMETRY_VALID_MASK_ASSET
    from faninsar.io.storage.scene_store import SCENE_KIND

    reference = stack.reference_scene
    if reference is None:
        return {}, {}
    view = provider._bound(reference)
    committed = set(view.layers)
    product = open_product(reference.root, kind=SCENE_KIND)
    support_layer = (
        view._layer(SCENE_GEOMETRY_VALID_MASK_ASSET, AssetKind.LABEL, _full_grid=True)
        if SCENE_GEOMETRY_VALID_MASK_ASSET in product.assets
        else None
    )
    sources: dict[str, _ObservationSource] = {}
    specs: dict[str, _VariableSpec] = {}
    for name in _SCENE_GEOMETRY_NAMES:
        if name not in committed:
            continue
        asset_kind = AssetKind.LABEL if name == "geom_flags" else AssetKind.LOS
        layer = view._layer(name, asset_kind, _full_grid=True)
        dtype = np.dtype(np.uint8) if name == "geom_flags" else np.dtype(np.float64)
        fill = dtype.type(0) if name == "geom_flags" else dtype.type(np.nan)
        sources[name] = _ObservationSource(
            layer=layer,
            support_layer=support_layer,
            product=product,
            shape=frame.shape,
            origin=(0, 0),
            crs=frame.crs,
            transform=frame.transform,
        )
        specs[name] = _VariableSpec(
            dtype,
            fill,
            {
                "long_name": name,
                "reference_bound": True,
            },
            dims=("y", "x"),
        )
    return sources, specs


def build_scene_collection(
    stack: Stack,
    provider: Any,
    *,
    dates: Sequence[str] | None = None,
    force_merged: bool = False,
    unit_tags: Mapping[str, Sequence[str]] | None = None,
) -> IndexedSceneCollection:
    """Build the public indexed Dataset over one Stack scene provider.

    ``unit_tags`` optionally narrows merged-per-date reads to the selected
    physical source units; an empty tuple marks a date where none of the
    selected bursts is present.
    """
    from faninsar.io.storage.product import open_product
    from faninsar.io.storage.scene_store import SCENE_KIND

    stores = provider._raw_stores()
    if not stores:
        return _empty_collection(stack, provider, "scene", _DATE_AXIS)
    if dates is not None:
        wanted = {str(date) for date in dates}
        stores = {date: store for date, store in stores.items() if date in wanted}
    if not stores:
        reject_invalid_state("Stack has no committed scene products")
    ordered = dict(sorted(stores.items()))
    first = next(iter(ordered.values()))
    for store in ordered.values():
        if (
            store.grid_shape != first.grid_shape
            or store.grid_identity != first.grid_identity
            or store.domain != first.domain
            or store.crs != first.crs
            or tuple(store.transform or ()) != tuple(first.transform or ())
        ):
            reject_invalid_state(
                "committed scene products use different coordinate grids or "
                "affines; select one Reference/grid/track/channel scope first"
            )
    sensor = _sensor_for(stack, ordered)
    unit_kind = getattr(sensor, "scene_unit_kind", None)
    identities = {
        date: _scene_unit_identity(store, sensor) for date, store in ordered.items()
    }
    genuine_burst = (
        not force_merged
        and unit_kind == "burst"
        and all(identity is not None for identity in identities.values())
        and all(store.representation != "merged" for store in ordered.values())
    )
    frame = _SpatialFrame(
        shape=tuple(first.grid_shape),
        domain=first.domain,
        crs=first.crs,
        transform=first.transform,
        grid_identity=first.grid_identity,
    )
    private_attrs = {
        "mission": _mission_name(sensor),
        "domain": first.domain,
        "reference": _date_id(stack.reference),
        "grid_shape": tuple(first.grid_shape),
        "grid_identity": first.grid_identity,
        "crs": first.crs,
        "transform": None if first.transform is None else tuple(first.transform),
        "timezone": "UTC",
    }
    products = {
        (date,): open_product(store.root, kind=SCENE_KIND)
        for date, store in ordered.items()
    }
    provenance_records: dict[ObservationKey, dict[str, str]] = {}
    pinned = _pin_physical_acquisitions(stack)
    if genuine_burst:
        burst_keys: list[tuple[str, Any]] = []
        for identity in identities.values():
            for value in identity.values():
                if value not in burst_keys:
                    burst_keys.append(value)
        burst_keys.sort(key=lambda item: (str(item[0]), str(item[1])))
        obs_keys: list[ObservationKey] = []
        sources: dict[str, dict[ObservationKey, _ObservationSource | None]] = {
            name: {} for name in _scene_specs()
        }
        for date, store in ordered.items():
            view = provider._bound(store)
            identity = identities[date]
            unit_map: dict[tuple[str, str], list[str]] = {}
            for unit in store.units:
                unit_map.setdefault(identity[unit.tag], []).append(unit.tag)
            product = products[(date,)]
            for burst_key in burst_keys:
                tags = unit_map.get(burst_key)
                obs_key: ObservationKey = (date, burst_key)
                obs_keys.append(obs_key)
                provenance_records[obs_key] = {
                    "source_write_id": product.write_id,
                    "local_tag": "" if tags is None else ",".join(tags),
                }
                if tags is None:
                    for mapping in sources.values():
                        mapping[obs_key] = None
                    continue
                unit_text = str(burst_key[1])
                for name, source in _scene_sources_for_view(
                    view, tags=tags, product=product, unit=unit_text
                ).items():
                    sources[name][obs_key] = source
        dims = (_DATE_AXIS, _BURST_AXIS, "y", "x")
        coords = _scene_burst_coords(ordered, burst_keys, private_attrs, frame)
        private_attrs.update(
            {
                "representation": "burst",
                "capability": "native-burst",
            }
        )
        obs_dims = (_DATE_AXIS, _BURST_AXIS)
    else:
        dims = (_DATE_AXIS, "y", "x")
        obs_keys = [(date,) for date in ordered]
        sources = {name: {} for name in _scene_specs()}
        for date, store in ordered.items():
            tags = None if unit_tags is None else tuple(unit_tags.get(date, ()))
            product = products[(date,)]
            provenance_records[(date,)] = {"source_write_id": product.write_id}
            if tags == ():
                # The selected physical burst is absent on this date; keep the
                # observation explicitly missing rather than reading another
                # committed unit from the same product.
                for name in sources:
                    sources[name][(date,)] = None
                continue
            view = provider._bound(store)
            for name, source in _scene_sources_for_view(
                view, tags=tags, product=product, unit=None
            ).items():
                sources[name][(date,)] = source
        coords = _scene_merged_coords(ordered, private_attrs, frame)
        private_attrs.update(
            {
                "representation": "merged" if force_merged else "collapsed",
                "capability": "merged" if force_merged else "common-frame-mosaic",
            }
        )
        if not force_merged:
            private_attrs["capability_reason"] = (
                "no trustworthy mission-native burst identity is persisted; "
                "the view is a common-frame mosaic rather than a fabricated "
                "burst dimension"
            )
        obs_dims = (_DATE_AXIS,)
    dataset_attrs = _public_dataset_attrs(private_attrs)
    geometry_sources, geometry_specs = _scene_geometry_sources(stack, provider, frame)
    for name, source in geometry_sources.items():
        sources[name] = {(): source}
    all_specs = {**_scene_specs(), **geometry_specs}
    collection = IndexedSceneCollection.__new__(IndexedSceneCollection)
    IndexedCollection.__init__(
        collection,
        _compose_dataset(
            dims, coords, sources, all_specs, dataset_attrs, frame, obs_keys
        ),
        family="scene",
        obs_dims=obs_dims,
        obs_keys=obs_keys,
        sources=sources,
        specs=all_specs,
        frame=frame,
        attrs=private_attrs,
        stack=stack,
        provider=provider,
        products=products,
        provenance_records=provenance_records,
        pinned_acquisitions=pinned,
        layout_generation=_pin_layout(stack) if genuine_burst else None,
    )
    return collection


def _validate_burst_keys(keys: list[tuple[str, Any]]) -> None:
    """Reject ambiguous physical IDs before constructing a public index."""
    ids = [str(item[1]) for item in keys]
    if len(ids) != len(set(ids)):
        reject_invalid_state("duplicate physical burst IDs in the committed inventory")


def _scene_burst_coords(
    ordered: Mapping[str, Any],
    burst_keys: list[tuple[str, Any]],
    attrs: dict[str, Any],
    frame: _SpatialFrame,
) -> dict[str, Any]:
    """Return scene coordinates with unique physical burst labels."""
    dates = [_datetime64(date) for date in ordered]
    _validate_burst_keys(burst_keys)
    index = [str(burst_id) for _, burst_id in burst_keys]
    return {
        _DATE_AXIS: (_DATE_AXIS, np.asarray(dates, dtype="datetime64[ns]")),
        _BURST_AXIS: (_BURST_AXIS, index),
        "subswath": (_BURST_AXIS, [str(swath) for swath, _ in burst_keys]),
        **{name: (name, values) for name, values in frame.pixel_coords().items()},
        "reference": _datetime64(attrs["reference"]),
    }


def _scene_merged_coords(
    ordered: Mapping[str, Any],
    attrs: dict[str, Any],
    frame: _SpatialFrame,
) -> dict[str, Any]:
    """Return scene coordinates without a fabricated burst dimension."""
    dates = [_datetime64(date) for date in ordered]
    return {
        _DATE_AXIS: (_DATE_AXIS, np.asarray(dates, dtype="datetime64[ns]")),
        **{name: (name, values) for name, values in frame.pixel_coords().items()},
        "reference": _datetime64(attrs["reference"]),
    }


def _compose_dataset(
    dims: tuple[str, ...],
    coords: dict[str, Any],
    sources: Mapping[str, Mapping[ObservationKey, Any]],
    specs: Mapping[str, _VariableSpec],
    attrs: dict[str, Any],
    frame: _SpatialFrame,
    obs_keys: Sequence[ObservationKey],
) -> xr.Dataset:
    """Compose one lazy Dataset from backend arrays and plain coordinates."""
    # A temporary holder is enough for the backend to resolve shapes; the
    # backend is rebound to the final view below.
    holder = IndexedCollection.__new__(IndexedCollection)
    holder._obs_dims = tuple(
        axis for axis in dims if axis in {_DATE_AXIS, _PAIR_AXIS, _BURST_AXIS}
    )
    holder._obs_keys = list(obs_keys)
    holder._frame = frame
    holder._specs = dict(specs)
    holder._sources = dict(sources)
    holder._owner = None
    import dask.array as da

    spatial_chunks = tuple(min(512, int(size)) for size in frame.shape)

    def _chunks(spec: _VariableSpec) -> tuple[int, ...]:
        if spec.dims is not None:
            return spatial_chunks
        return tuple(1 for _ in holder._obs_dims) + spatial_chunks

    variable_arrays = {
        name: xr.DataArray(
            da.from_array(
                _VariableArray(holder, name),
                chunks=_chunks(spec),
                fancy=False,
                name=f"indexed-{name}-{id(holder)}",
            ),
            dims=spec.dims or dims,
            name=name,
            attrs=spec.attrs,
        )
        for name, spec in specs.items()
        if name in sources
    }
    return xr.Dataset(variable_arrays, coords=coords, attrs=attrs)


def _carry_selection(
    source: IndexedCollection, merged: IndexedCollection
) -> IndexedCollection:
    """Apply the source view's observation, spatial, and variable selection.

    Observation axes keep their selected label order. A scalar selection that
    kept its axis retains its coordinate; a ``drop=True`` scalar remains
    coordinate-free in the merged view.
    """
    result = merged
    observation: dict[str, Any] = {}
    for axis in (_DATE_AXIS, _PAIR_AXIS):
        if axis not in source._obs_dims:
            continue
        if axis not in result._dataset.dims and axis not in result._dataset.coords:
            continue
        if axis in source._dataset.dims or axis in source._dataset.coords:
            observation[axis] = np.asarray(source._dataset[axis].values)
            continue
        labels = list(
            dict.fromkeys(
                _date_id(key[0]) if axis == _DATE_AXIS else str(key[0])
                for key in source._obs_keys
            )
        )
        if len(labels) == 1:
            observation[axis] = labels[0]
    if observation:
        drop_observation = all(
            axis not in source._dataset.coords for axis in observation
        )
        result = result.sel(observation, drop=drop_observation)
    spatial: dict[str, Any] = {}
    for axis in ("y", "x"):
        if axis in source._dataset.dims or axis in source._dataset.coords:
            spatial[axis] = np.asarray(source._dataset[axis].values)
    if spatial:
        result = result.sel(spatial)
    variables = [name for name in source._dataset.data_vars if name in result._dataset]
    common_support = _has_common_explicit_support(source)
    if (
        common_support
        and "valid_mask" in result._dataset.data_vars
        and "valid_mask" not in variables
    ):
        variables.append("valid_mask")
    if variables:
        result = result[variables]
    if common_support:
        result._attrs["_faninsar_common_merged_support"] = True
    result._pinned_acquisitions = source._pinned_acquisitions
    return result


def _empty_collection(
    stack: Stack, provider: Any, family: str, axis: str
) -> IndexedCollection:
    """Return a native empty Dataset view when no products are committed."""
    cls = (
        IndexedSceneCollection if family == "scene" else IndexedInterferogramCollection
    )
    collection = cls.__new__(cls)
    IndexedCollection.__init__(
        collection,
        xr.Dataset(attrs={"representation": "empty"}),
        family=family,  # type: ignore[arg-type]
        obs_dims=(axis,),
        obs_keys=[],
        sources={},
        specs={},
        frame=_SpatialFrame((0, 0), "radar"),
        attrs={"representation": "empty"},
        stack=stack,
        provider=provider,
        pinned_acquisitions=_pin_physical_acquisitions(stack),
    )
    return collection


class IndexedSceneCollection(IndexedCollection):
    """Indexed scene Dataset over committed Stack scene products."""

    @property
    def acquisitions(self) -> Any:
        """Return pinned physical :class:`~faninsar.core.acquisition.Acquisitions`.

        Records come from the construction-time Stack resolved inputs, never
        from inventing :class:`~faninsar.interferograms.products.AcquisitionKey`
        values out of ``.dates``.  An empty selection returns an empty
        collection.  Legacy date-only inputs raise.  Duplicate selected
        labels and same-day ambiguous records fail closed.

        Returns
        -------
        Acquisitions
            Selected physical records in the current date order.

        Raises
        ------
        InvalidProcessingStateError
            If physical records are missing, ambiguous, or cannot represent
            duplicate labels.

        """
        from faninsar.core.acquisition import Acquisitions

        labels = self._selected_date_ids()
        if not labels:
            return Acquisitions()
        pinned = self._pinned_acquisitions
        if pinned is None:
            reject_invalid_state(
                "physical acquisition records are unavailable for this view; "
                "native .dates remains the observation coordinate and keys "
                "are not invented from dates"
            )
        if len(labels) != len(set(labels)):
            reject_invalid_state(
                "duplicate date labels cannot be represented as unique "
                "Acquisitions keys"
            )
        groups: dict[str, list[Any]] = {}
        for record in pinned:
            day = _normalized_sensing_date(record.sensing_time)
            groups.setdefault(day, []).append(record)
        selected: list[Any] = []
        for day in labels:
            matches = groups.get(day, [])
            if len(matches) > 1:
                reject_invalid_state(
                    f"physical acquisition records for {day} are ambiguous; "
                    "same-day records are not disambiguated by choosing the first"
                )
            if not matches:
                reject_invalid_state(
                    f"no physical acquisition record is pinned for {day}; "
                    "native .dates remains the observation coordinate"
                )
            selected.append(matches[0])
        return Acquisitions(tuple(selected))

    def merge_bursts(self) -> IndexedCollection:
        """Return a per-date merged scene view through the committed layout."""
        if not self._obs_keys or self._burst_axis_size() == 0:
            return self
        _require_spatial_labels(self._dataset)
        self._validate_merge_sources()
        raw_stores = self._provider._raw_stores()
        provider = self._provider.merge_bursts()
        selected = {
            key[1] for key in self._obs_keys if len(key) > 1 and key[1] is not None
        }
        dates: list[str] = []
        for key in self._obs_keys:
            date = _date_id(key[0])
            if date not in dates:
                dates.append(date)
        sensor = _sensor_for(self._stack, raw_stores)
        unit_tags = {
            date: _scene_selected_unit_tags(raw_stores[date], sensor, selected)
            for date in dates
            if date in raw_stores
        }
        merged = build_scene_collection(
            self._stack,
            provider,
            dates=dates,
            force_merged=True,
            unit_tags=unit_tags,
        )
        self._validate_merge_sources()
        return _carry_selection(self, merged)

    def to_cog(
        self,
        path: str | Path | None = None,
        *,
        mask: np.ndarray | None = None,
        overwrite: bool = False,
    ) -> CogExportReport:
        """Export selected scene cells as one COG file per date and variable."""
        return _export_selected(self, path=path, mask=mask, overwrite=overwrite)


# ---------------------------------------------------------------------------
# Interferogram builder
# ---------------------------------------------------------------------------


def _ifg_specs(
    available: Iterable[str],
    *,
    float_dtype: np.dtype[Any] = _DEFAULT_IFG_FLOAT_DTYPE,
    complex_dtype: np.dtype[Any] = _DEFAULT_IFG_COMPLEX_DTYPE,
    label_dtype: np.dtype[Any] = _DEFAULT_IFG_LABEL_DTYPE,
) -> dict[str, _VariableSpec]:
    """Return IFG variable specs present in the committed union."""
    available = set(available)
    specs = {
        "complex": _VariableSpec(
            complex_dtype,
            complex_dtype.type(np.nan + 1j * np.nan),
            {"long_name": "Complex interferogram", "units": "1"},
        ),
        "wrapped_phase": _VariableSpec(
            float_dtype,
            float_dtype.type(np.nan),
            {"long_name": "Wrapped phase", "units": "rad"},
        ),
        "amplitude": _VariableSpec(
            float_dtype,
            float_dtype.type(np.nan),
            {
                "long_name": "Interferogram amplitude",
                "units": "1",
                "description": "|complex|",
            },
        ),
        "valid_mask": _VariableSpec(
            np.dtype(np.bool_), False, {"long_name": "Valid pixel mask"}
        ),
    }
    if float_dtype.kind != "f" or complex_dtype.kind != "c":
        reject_invalid_state("IFG collection dtypes must be floating and complex")
    if label_dtype.kind not in "iu":
        reject_invalid_state("connected-component collection dtype must be integer")
    optional = {
        "coherence": (float_dtype, float_dtype.type(np.nan), {"units": "1"}),
        "unwrapped_phase": (float_dtype, float_dtype.type(np.nan), {"units": "rad"}),
        "connected_components": (
            label_dtype,
            label_dtype.type(0),
            {"long_name": "connected component labels"},
        ),
        "complex_ion": (
            complex_dtype,
            complex_dtype.type(np.nan + 1j * np.nan),
            {"units": "1"},
        ),
        "wrapped_ion": (float_dtype, float_dtype.type(np.nan), {"units": "rad"}),
        "amplitude_ion": (float_dtype, float_dtype.type(np.nan), {"units": "1"}),
        "unwrapped_ion": (float_dtype, float_dtype.type(np.nan), {"units": "rad"}),
        "connected_components_ion": (
            label_dtype,
            label_dtype.type(0),
            {"long_name": "ion connected component labels"},
        ),
    }
    for name, (dtype, fill, attrs) in optional.items():
        if name in available:
            specs[name] = _VariableSpec(dtype, fill, attrs)
    _assign_builtin_roles(specs)
    return specs


def _source_label_dtype(
    sources: Mapping[str, Mapping[ObservationKey, _ObservationSource | None]],
) -> np.dtype[Any]:
    """Return the widest label dtype declared by the selected native assets."""
    widest = _DEFAULT_IFG_LABEL_DTYPE
    for name in ("connected_components", "connected_components_ion"):
        for source in sources.get(name, {}).values():
            if source is None or source.layer is None:
                continue
            asset = source.layer._product.assets.get(source.layer.name)
            if not isinstance(asset, Mapping):
                reject_invalid_state(f"native {name} asset metadata is invalid")
            declared = asset.get("faninsar:dtype")
            try:
                if declared is None:
                    from faninsar.io.storage._zarr_stac import (
                        inspect_zarr_array_metadata,
                    )

                    _, dtype = inspect_zarr_array_metadata(
                        source.layer._product.asset_path(source.layer.name)
                    )
                else:
                    dtype = np.dtype(declared)
            except (TypeError, ValueError):
                reject_invalid_state(f"native {name} asset declares an invalid dtype")
            if dtype.kind not in "iu":
                reject_invalid_state(f"native {name} asset dtype must be integer")
            promoted = np.promote_types(widest, dtype)
            if promoted.kind == "f":
                reject_invalid_state(
                    "connected-component dtypes have no exact common integer dtype"
                )
            widest = promoted
    return widest


def _source_value_dtypes(
    sources: Mapping[str, Mapping[ObservationKey, _ObservationSource | None]],
) -> tuple[np.dtype[Any], np.dtype[Any]]:
    """Return collection dtypes without narrowing declared native assets."""
    float_dtype = _DEFAULT_IFG_FLOAT_DTYPE
    complex_dtype = _DEFAULT_IFG_COMPLEX_DTYPE
    for name, source_map in sources.items():
        if name in {"valid_mask", "connected_components", "connected_components_ion"}:
            continue
        for source in source_map.values():
            if source is None:
                continue
            layer = source.layer or source.base
            if layer is None:
                continue
            asset = layer._product.assets.get(layer.name)
            if not isinstance(asset, Mapping):
                continue
            declared = asset.get("faninsar:dtype")
            if declared is None:
                continue
            try:
                dtype = np.dtype(declared)
            except TypeError:
                reject_invalid_state(f"native {name} asset declares an invalid dtype")
            if dtype.kind == "c":
                complex_dtype = np.promote_types(complex_dtype, dtype)
                candidate = np.empty((), dtype=dtype).real.dtype
                float_dtype = np.promote_types(float_dtype, candidate)
            elif dtype.kind == "f":
                float_dtype = np.promote_types(float_dtype, dtype)
    return np.dtype(float_dtype), np.dtype(complex_dtype)


def _product_support_layer(
    product: Product,
    *,
    name: str = "valid_mask",
    shape: tuple[int, int],
    origin: tuple[int, int],
    crs: str | None,
    multilook: Any,
    upstream: tuple[Product, ...] = (),
) -> ProductLayer | None:
    """Return one product's own committed support layer, if present.

    The mask belongs to the product that owns the variable, never the parent
    IFG or a sibling correction product.  Support dtype validation happens
    when the layer is read because ``ProductLayer`` intentionally admits
    integer label categories as well as boolean masks.
    """
    if name not in product.assets:
        return None
    from faninsar.interferograms.layers import ProductLayer

    return ProductLayer(
        product,
        name,
        AssetKind.LABEL,
        shape,
        multilook,
        origin=origin,
        crs=crs,
        _upstream=upstream,
    )


def _ifg_source(
    layers: Any,
    *,
    product: Product,
    shape: tuple[int, int],
    origin: tuple[int, int],
    crs: str | None,
    transform: tuple[float, ...] | None,
    unwrap_product: Product | None = None,
    unwrap_admitted: bool = False,
) -> dict[str, _ObservationSource]:
    """Return variable sources for one committed interferogram product."""
    complex_layer = layers.complex
    support_layer = None
    if "valid_mask" in product.assets:
        support_layer = layers._layer("valid_mask", AssetKind.LABEL)
    if unwrap_admitted:
        available = {"amplitude", "complex", "wrapped_phase"}
        if "coherence" in product.assets:
            available.add("coherence")
    else:
        available = set(layers.layers)
    common = {
        "product": product,
        "shape": shape,
        "origin": origin,
        "crs": crs,
        "transform": transform,
    }
    sources: dict[str, _ObservationSource | None] = {
        "complex": _ObservationSource(
            layer=complex_layer,
            base=complex_layer,
            support_layer=support_layer,
            support_base=complex_layer,
            **common,
        ),
        **{
            name: _ObservationSource(
                layer=None,
                base=complex_layer,
                support_layer=support_layer,
                support_base=complex_layer,
                **common,
            )
            for name in IFG_DERIVED
        },
        "valid_mask": _ObservationSource(
            layer=support_layer,
            support_layer=support_layer,
            support_base=complex_layer,
            **common,
        ),
        "coherence": None,
        "unwrapped_phase": None,
        "connected_components": None,
        "complex_ion": None,
        "wrapped_ion": None,
        "amplitude_ion": None,
        "unwrapped_ion": None,
        "connected_components_ion": None,
    }
    if "coherence" in available:
        coherence_asset = product.assets.get("coherence", {})
        coherence_mask = (
            coherence_asset.get("faninsar:valid_mask", "valid_mask")
            if isinstance(coherence_asset, Mapping)
            else "valid_mask"
        )
        if not isinstance(coherence_mask, str):
            reject_invalid_state("coherence support binding must name a mask asset")
        if (
            coherence_mask == "valid_mask"
            and support_layer is not None
            and not support_layer._merge_on_read
            and support_layer._product is product
            and support_layer.name in product.assets
            and support_layer.origin == origin
            and support_layer.shape == shape
        ):
            coherence_support = support_layer
        else:
            coherence_support = _product_support_layer(
                product,
                name=coherence_mask,
                shape=shape,
                origin=origin,
                crs=crs,
                multilook=layers.multilook,
            )
        if coherence_support is None and "faninsar:valid_mask" in coherence_asset:
            reject_invalid_state("coherence support binding names a missing asset")
        sources["coherence"] = _ObservationSource(
            layer=layers.coherence,
            base=complex_layer,
            support_layer=coherence_support,
            support_base=complex_layer,
            **common,
        )
    if unwrap_admitted:
        if unwrap_product is not None:
            unwrap_layer = layers._unwrap_layer_from_product(
                unwrap_product, "unwrapped_phase", AssetKind.UNWRAPPED_PHASE
            )
            label_layer = layers._unwrap_layer_from_product(
                unwrap_product, "connected_components", AssetKind.LABEL
            )
        else:
            unwrap_layer = None
            label_layer = None
    elif "unwrapped_phase" in available:
        unwrap_layer = layers.unwrapped_phase
        label_layer = layers.connected_components
    else:
        unwrap_layer = None
        label_layer = None
    if unwrap_layer is not None and label_layer is not None:
        unwrap_support = _product_support_layer(
            unwrap_layer._product,
            shape=shape,
            origin=origin,
            crs=crs,
            multilook=layers.multilook,
            upstream=(product,),
        )
        sources["unwrapped_phase"] = _ObservationSource(
            layer=unwrap_layer,
            support_layer=unwrap_support,
            support_base=complex_layer,
            **{**common, "product": unwrap_layer._product},
        )
        sources["connected_components"] = _ObservationSource(
            layer=label_layer,
            support_layer=unwrap_support,
            support_base=complex_layer,
            **{**common, "product": label_layer._product},
        )
    from faninsar.io.storage.ifg_store import (
        complex_ion_root,
        unwrap_ion_root,
    )

    if (complex_ion_root(product.path) / "item.json").is_file():
        ion_complex = layers.complex_ion
        ion_product = ion_complex._product
        ion_support = _product_support_layer(
            ion_product,
            shape=shape,
            origin=origin,
            crs=crs,
            multilook=layers.multilook,
            upstream=(product,),
        )
        sources["complex_ion"] = _ObservationSource(
            layer=ion_complex,
            base=ion_complex,
            support_layer=ion_support,
            support_base=ion_complex,
            **{**common, "product": ion_product},
        )
        sources["wrapped_ion"] = _ObservationSource(
            layer=None,
            base=ion_complex,
            support_layer=ion_support,
            support_base=ion_complex,
            **{**common, "product": ion_product},
        )
        sources["amplitude_ion"] = _ObservationSource(
            layer=None,
            base=ion_complex,
            support_layer=ion_support,
            support_base=ion_complex,
            **{**common, "product": ion_product},
        )
        if (unwrap_ion_root(product.path) / "item.json").is_file():
            ion_unwrap = layers.unwrapped_ion
            ion_labels = layers.connected_components_ion
            ion_unwrap_support = _product_support_layer(
                ion_unwrap._product,
                shape=shape,
                origin=origin,
                crs=crs,
                multilook=layers.multilook,
                upstream=(ion_product, product),
            )
            sources["unwrapped_ion"] = _ObservationSource(
                layer=ion_unwrap,
                support_layer=ion_unwrap_support,
                support_base=ion_complex,
                **{**common, "product": ion_unwrap._product},
            )
            sources["connected_components_ion"] = _ObservationSource(
                layer=ion_labels,
                support_layer=ion_unwrap_support,
                support_base=ion_complex,
                **{**common, "product": ion_labels._product},
            )
    return {name: source for name, source in sources.items() if source is not None}


def _ifg_pair_coords(
    pairs: list[tuple[str, str]],
    reference: str,
    frame: _SpatialFrame,
) -> dict[str, Any]:
    """Return pair endpoint, Reference, and presence coordinates."""
    labels = [f"{primary}_{secondary}" for primary, secondary in pairs]
    coords: dict[str, Any] = {
        _PAIR_AXIS: (_PAIR_AXIS, labels),
        **{name: (name, values) for name, values in frame.pixel_coords().items()},
        "primary": (_PAIR_AXIS, np.asarray([_datetime64(p) for p, _ in pairs])),
        "secondary": (_PAIR_AXIS, np.asarray([_datetime64(s) for _, s in pairs])),
        "reference": _datetime64(reference),
    }
    return coords


def _ifg_burst_lookup(stack: Stack) -> dict[str, tuple[str, str]]:
    """Return physical burst id -> ``(subswath, burst_id)`` from Reference units."""
    reference = stack.reference_scene
    if reference is None:
        reject_invalid_state(
            "the Reference scene is missing; burst IFG identity cannot be resolved"
        )
    sensor = _sensor_for(stack, {reference.date_id: reference})
    identities = _scene_unit_identity(reference, sensor)
    if identities is None:
        reject_invalid_state(
            "Reference scene units do not persist trustworthy physical burst identity"
        )
    lookup: dict[str, tuple[str, str]] = {}
    for identity in identities.values():
        key = str(identity[1])
        if key in lookup:
            reject_invalid_state(f"duplicate physical burst ID {key!r} in Reference")
        lookup[key] = (str(identity[0]), key)
    return lookup


def _require_ifg_burst_store(
    provider: Any, pair_id: str, burst_id: str
) -> tuple[Any, Any, Product]:
    """Return validated burst layers, store, and product for one pair/burst.

    The collection's existing burst representation selects exactly one
    persisted product; its own validation checks the Reference grid, looks,
    and current endpoint sources.
    """
    from faninsar.io.storage.ifg_store import IFG_KIND
    from faninsar.io.storage.product import open_product

    view = provider.sel(representation="burst", burst=(str(burst_id),))
    store = view._pair_store(pair_id)
    if store.representation != "burst" or store.burst_id != str(burst_id):
        reject_invalid_state(
            f"burst IFG product {store.root} does not declare burst_id {burst_id!r}"
        )
    layers = view._load_layers(pair_id)
    return layers, store, open_product(store.root, kind=IFG_KIND)


def _build_burst_interferogram_collection(
    stack: Stack,
    provider: Any,
    pair_ids: Sequence[str],
) -> IndexedInterferogramCollection:
    """Build a genuine ``(pair, burst, y, x)`` view from burst IFG products."""
    lookup = _ifg_burst_lookup(stack)
    from faninsar.io.storage.ifg_store import InterferogramArtifactStore

    records: list[tuple[str, tuple[str, str], Any, Product]] = []
    pair_labels: list[str] = []
    pair_products: dict[str, tuple[Any, Any]] = {}
    for pair_id in pair_ids:
        for path in provider._burst_product_dirs(str(pair_id)):
            store = InterferogramArtifactStore.open(path)
            burst_id = store.burst_id
            if store.representation != "burst" or burst_id is None:
                reject_invalid_state(f"burst IFG {path} lacks burst representation")
            if burst_id not in lookup:
                reject_invalid_state(
                    f"burst IFG {path} burst_id {burst_id!r} has no physical "
                    "Reference identity"
                )
            burst_key = lookup[burst_id]
            label = f"{store.pair[0]}_{store.pair[1]}"
            if label not in pair_labels:
                pair_labels.append(label)
            pair_products[label] = (store, None)
            records.append((label, burst_key, store, path))
    burst_keys = sorted(
        {burst_key for _label, burst_key, _store, _path in records},
        key=lambda item: (str(item[0]), str(item[1])),
    )
    first_store = records[0][2]
    grid_shape = (
        (int(first_store.grid_shape[0]), int(first_store.grid_shape[1]))
        if first_store.grid_shape
        else tuple(first_store.shape)
    )
    for _label, _key, store, path in records:
        shape = (
            (int(store.grid_shape[0]), int(store.grid_shape[1]))
            if store.grid_shape
            else tuple(store.shape)
        )
        if (
            shape != grid_shape
            or store.domain != first_store.domain
            or store.grid_identity != first_store.grid_identity
            or store.crs != first_store.crs
            or tuple(store.transform or ()) != tuple(first_store.transform or ())
            or (store.looks.range, store.looks.azimuth)
            != (first_store.looks.range, first_store.looks.azimuth)
        ):
            reject_invalid_state(
                f"burst IFG {path} uses a different grid, affine, or looks"
            )
    pair_indices = {label: index for index, label in enumerate(pair_labels)}
    burst_indices = {key: index for index, key in enumerate(burst_keys)}
    present: dict[str, np.ndarray] = {}
    sources: dict[str, dict[ObservationKey, _ObservationSource | None]] = {}
    products: dict[ObservationKey, Product] = {}
    write_ids = np.full((len(pair_labels), len(burst_keys)), "", dtype=object)
    for label, burst_key, _store, _path in records:
        layers, burst_store, product = _require_ifg_burst_store(
            provider, label, burst_key[1]
        )
        origin = (int(burst_store.row_origin), int(burst_store.col_origin))
        pair_sources = _ifg_source(
            layers,
            product=product,
            shape=tuple(burst_store.shape),
            origin=origin,
            crs=burst_store.crs,
            transform=burst_store.transform,
        )
        obs_key: ObservationKey = (label, burst_key)
        for name in pair_sources:
            sources.setdefault(name, {})
            present.setdefault(
                name, np.zeros((len(pair_labels), len(burst_keys)), dtype=bool)
            )
        for name, source in pair_sources.items():
            sources[name][obs_key] = source
            present[name][pair_indices[label], burst_indices[burst_key]] = True
        products[obs_key] = product
        write_ids[pair_indices[label], burst_indices[burst_key]] = product.write_id
    for mapping in sources.values():
        for label in pair_labels:
            for burst_key in burst_keys:
                mapping.setdefault((label, burst_key), None)
    _validate_burst_keys(burst_keys)
    index = [str(burst_id) for _, burst_id in burst_keys]
    frame = _SpatialFrame(
        shape=grid_shape,
        domain=first_store.domain,
        crs=first_store.crs,
        transform=first_store.transform,
        grid_identity=first_store.grid_identity,
        multilook=(first_store.looks.range, first_store.looks.azimuth),
    )
    primary = []
    secondary = []
    for label in pair_labels:
        store = pair_products[label][0]
        primary.append(_datetime64(store.pair[0]))
        secondary.append(_datetime64(store.pair[1]))
    coords: dict[str, Any] = {
        _PAIR_AXIS: (_PAIR_AXIS, pair_labels),
        _BURST_AXIS: (_BURST_AXIS, index),
        "subswath": (_BURST_AXIS, [str(swath) for swath, _ in burst_keys]),
        **{name: (name, values) for name, values in frame.pixel_coords().items()},
        "primary": (_PAIR_AXIS, np.asarray(primary)),
        "secondary": (_PAIR_AXIS, np.asarray(secondary)),
        "reference": _datetime64(stack.reference),
    }
    private_attrs = {
        "mission": _ifg_mission(stack),
        "domain": first_store.domain,
        "reference": _date_id(stack.reference),
        "grid_shape": tuple(grid_shape),
        "grid_identity": first_store.grid_identity,
        "crs": first_store.crs,
        "transform": (
            None if first_store.transform is None else tuple(first_store.transform)
        ),
        "looks": (first_store.looks.range, first_store.looks.azimuth),
        "representation": "burst",
        "timezone": "UTC",
    }
    provenance_records = {
        (label, burst_key): {
            "source_write_id": str(
                write_ids[pair_indices[label], burst_indices[burst_key]]
            )
        }
        for label in pair_labels
        for burst_key in burst_keys
    }
    float_dtype, complex_dtype = _source_value_dtypes(sources)
    specs = _ifg_specs(
        present,
        float_dtype=float_dtype,
        complex_dtype=complex_dtype,
        label_dtype=_source_label_dtype(sources),
    )
    obs_keys = [(label, burst_key) for label in pair_labels for burst_key in burst_keys]
    collection = IndexedInterferogramCollection.__new__(IndexedInterferogramCollection)
    IndexedCollection.__init__(
        collection,
        _compose_dataset(
            (_PAIR_AXIS, _BURST_AXIS, "y", "x"),
            coords,
            sources,
            specs,
            _public_dataset_attrs(private_attrs),
            frame,
            obs_keys,
        ),
        family="interferogram",
        obs_dims=(_PAIR_AXIS, _BURST_AXIS),
        obs_keys=obs_keys,
        sources=sources,
        specs=specs,
        frame=frame,
        attrs=private_attrs,
        stack=stack,
        provider=provider,
        products=products,
        provenance_records=provenance_records,
        pinned_acquisitions=_pin_physical_acquisitions(stack),
        layout_generation=_pin_layout(stack, polygon=provider._selection.polygon),
    )
    return collection


def _build_merged_interferogram_collection(
    stack: Stack,
    provider: Any,
    pair_ids: Sequence[str],
    *,
    selection: IndexedCollection | None = None,
) -> IndexedInterferogramCollection:
    """Build a ``(pair, y, x)`` view by merging committed burst IFGs lazily."""
    labels: list[str] = []
    pairs: list[tuple[str, str]] = []
    sources: dict[str, dict[ObservationKey, _ObservationSource | None]] = {}
    products: dict[ObservationKey, Product] = {}
    presence: dict[str, list[bool]] = {}
    first: Any = None
    burst_ids_by_pair: dict[str, list[str]] = {}
    if selection is not None:
        for key in selection._obs_keys:
            if key in selection._products:
                burst_ids_by_pair.setdefault(str(key[0]), []).append(str(key[1][1]))
    for index, pair_id in enumerate(pair_ids):
        pair_provider = provider
        if selection is not None:
            burst_ids = tuple(dict.fromkeys(burst_ids_by_pair.get(pair_id, ())))
            if not burst_ids:
                primary, secondary = str(pair_id).split("_", 1)
                labels.append(str(pair_id))
                pairs.append((primary, secondary))
                continue
            pair_provider = type(provider)(
                stack, replace(provider._selection, burst_ids=burst_ids)
            )
        layers = pair_provider._load_layers(str(pair_id))
        handle = layers._product
        raw_pair = handle.properties.get("faninsar:pair")
        if not isinstance(raw_pair, list | tuple) or len(raw_pair) != 2:
            reject_invalid_state("burst IFG pair metadata is invalid")
        label = f"{raw_pair[0]}_{raw_pair[1]}"
        grid = handle.properties.get(
            "faninsar:grid_shape", handle.properties["faninsar:shape"]
        )
        shape = (int(grid[0]), int(grid[1]))
        if first is None:
            first = (shape, handle.properties.get("faninsar:domain"), handle)
        else:
            first_shape, first_domain, first_handle = first
            if (
                shape != first_shape
                or handle.properties.get("faninsar:domain") != first_domain
                or handle.properties.get("faninsar:grid_identity")
                != first_handle.properties.get("faninsar:grid_identity")
                or _ifg_looks(handle) != _ifg_looks(first_handle)
            ):
                reject_invalid_state("burst IFG products use different grids or looks")
        pair_sources = _ifg_source(
            layers,
            product=handle,
            shape=shape,
            origin=(0, 0),
            crs=handle.properties.get("proj:code"),
            transform=handle.properties.get("proj:transform"),
        )
        labels.append(label)
        pairs.append((str(raw_pair[0]), str(raw_pair[1])))
        for name in pair_sources:
            sources.setdefault(name, {})
            presence.setdefault(name, [False] * len(pair_ids))
        for name, source in pair_sources.items():
            sources[name][(label,)] = source
            presence[name][index] = True
        products[(label,)] = handle
    if selection is not None:
        for name in selection._specs:
            sources.setdefault(name, {})
            presence.setdefault(name, [False] * len(pair_ids))
    for mapping in sources.values():
        for label in labels:
            mapping.setdefault((label,), None)
    if first is None:
        frame = selection._frame
    else:
        shape, domain, handle = first
        frame = _SpatialFrame(
            shape=shape,
            domain=str(domain),
            crs=handle.properties.get("proj:code"),
            transform=handle.properties.get("proj:transform"),
            grid_identity=handle.properties.get("faninsar:grid_identity"),
            multilook=_ifg_looks(handle),
        )
    private_attrs = {
        "mission": _ifg_mission(stack),
        "domain": frame.domain,
        "reference": _date_id(stack.reference),
        "grid_shape": frame.shape,
        "grid_identity": frame.grid_identity,
        "crs": frame.crs,
        "transform": None if frame.transform is None else tuple(frame.transform),
        "looks": frame.multilook,
        "representation": "merged",
        "timezone": "UTC",
    }
    float_dtype, complex_dtype = _source_value_dtypes(sources)
    specs = _ifg_specs(
        presence,
        float_dtype=float_dtype,
        complex_dtype=complex_dtype,
        label_dtype=_source_label_dtype(sources),
    )
    coords = _ifg_pair_coords(pairs, stack.reference, frame)
    provenance_records = {
        key: {"source_write_id": product.write_id} for key, product in products.items()
    }
    collection = IndexedInterferogramCollection.__new__(IndexedInterferogramCollection)
    IndexedCollection.__init__(
        collection,
        _compose_dataset(
            (_PAIR_AXIS, "y", "x"),
            coords,
            sources,
            specs,
            _public_dataset_attrs(private_attrs),
            frame,
            [(label,) for label in labels],
        ),
        family="interferogram",
        obs_dims=(_PAIR_AXIS,),
        obs_keys=[(label,) for label in labels],
        sources=sources,
        specs=specs,
        frame=frame,
        attrs=private_attrs,
        stack=stack,
        provider=provider,
        products=products,
        provenance_records=provenance_records,
        pinned_acquisitions=_pin_physical_acquisitions(stack),
    )
    return collection


def _ifg_looks(product: Product) -> tuple[int, int]:
    """Return one IFG product's persisted range/azimuth looks."""
    raw = product.properties.get("faninsar:looks")
    if isinstance(raw, list | tuple) and len(raw) == 2:
        return (int(raw[0]), int(raw[1]))
    return (
        int(product.properties["faninsar:range_looks"]),
        int(product.properties["faninsar:azimuth_looks"]),
    )


def build_interferogram_collection(
    stack: Stack,
    provider: Any,
    *,
    pairs: Sequence[str] | None = None,
    force_merged: bool = False,
) -> IndexedInterferogramCollection:
    """Build the public indexed Dataset over one Stack IFG provider."""
    from faninsar.io.storage.ifg_store import IFG_KIND, InterferogramArtifactStore
    from faninsar.io.storage.product import open_product

    if getattr(stack, "_inputs_state", None) is None:
        return _empty_collection(stack, provider, "interferogram", _PAIR_AXIS)
    planned = provider.pairs.to_names().tolist()
    if pairs is not None:
        wanted = {str(pair) for pair in pairs}
        planned = [pair for pair in planned if pair in wanted]
    merged_pairs = [
        pair
        for pair in planned
        if (provider._pair_dir(str(pair)) / "item.json").is_file()
    ]
    if not merged_pairs:
        burst_pairs = [
            pair for pair in planned if provider._burst_product_dirs(str(pair))
        ]
        if burst_pairs:
            if force_merged:
                return _build_merged_interferogram_collection(
                    stack, provider, burst_pairs
                )
            return _build_burst_interferogram_collection(stack, provider, burst_pairs)
        return _empty_collection(stack, provider, "interferogram", _PAIR_AXIS)
    planned = merged_pairs
    products = {
        str(pair): open_product(provider._pair_dir(str(pair)), kind=IFG_KIND)
        for pair in planned
    }
    stores = []
    for pair in planned:
        pair_id = str(pair)
        store = InterferogramArtifactStore._from_product(products[pair_id])
        provider._validate_pair_store(pair_id, store)
        stores.append(store)
    first = stores[0]
    for store in stores:
        if (
            store.shape != first.shape
            or store.grid_identity != first.grid_identity
            or store.domain != first.domain
            or store.crs != first.crs
            or tuple(store.transform or ()) != tuple(first.transform or ())
            or (store.looks.range, store.looks.azimuth)
            != (first.looks.range, first.looks.azimuth)
        ):
            reject_invalid_state(
                "IFG products use different coordinate grids, affines, or looks"
            )
    labels = [f"{store.pair[0]}_{store.pair[1]}" for store in stores]
    admissions = provider._admit_indexed_layers(stores, products)
    sources: dict[str, dict[ObservationKey, _ObservationSource | None]] = {}
    presence: dict[str, list[bool]] = {}
    for index, (label, store) in enumerate(zip(labels, stores, strict=True)):
        layers = provider._load_layers(label, admission=admissions[label])
        product = products[label]
        origin = (int(store.row_origin), int(store.col_origin))
        shape = (
            (int(store.grid_shape[0]), int(store.grid_shape[1]))
            if store.grid_shape
            else store.shape
        )
        pair_sources = _ifg_source(
            layers,
            product=product,
            shape=shape,
            origin=origin,
            crs=store.crs,
            transform=store.transform,
            unwrap_product=admissions[label].unwrap,
            unwrap_admitted=True,
        )
        for name, source in pair_sources.items():
            if name not in sources:
                sources[name] = {(other_label,): None for other_label in labels}
                presence[name] = [False] * len(labels)
            sources[name][(label,)] = source
            presence[name][index] = True
    float_dtype, complex_dtype = _source_value_dtypes(sources)
    specs = _ifg_specs(
        presence,
        float_dtype=float_dtype,
        complex_dtype=complex_dtype,
        label_dtype=_source_label_dtype(sources),
    )
    frame = _SpatialFrame(
        shape=tuple(first.shape),
        domain=first.domain,
        crs=first.crs,
        transform=first.transform,
        grid_identity=first.grid_identity,
        multilook=(first.looks.range, first.looks.azimuth),
    )
    private_attrs = {
        "mission": _ifg_mission(stack),
        "domain": first.domain,
        "reference": _date_id(stack.reference),
        "grid_shape": tuple(first.shape),
        "grid_identity": first.grid_identity,
        "crs": first.crs,
        "transform": None if first.transform is None else tuple(first.transform),
        "looks": (first.looks.range, first.looks.azimuth),
        "representation": "merged",
        "timezone": "UTC",
    }
    coords = _ifg_pair_coords(
        [store.pair for store in stores],
        stack.reference,
        frame,
    )
    provenance_records = {
        (label,): {"source_write_id": products[label].write_id} for label in labels
    }
    collection = IndexedInterferogramCollection.__new__(IndexedInterferogramCollection)
    IndexedCollection.__init__(
        collection,
        _compose_dataset(
            (_PAIR_AXIS, "y", "x"),
            coords,
            sources,
            specs,
            _public_dataset_attrs(private_attrs),
            frame,
            [(label,) for label in labels],
        ),
        family="interferogram",
        obs_dims=(_PAIR_AXIS,),
        obs_keys=[(label,) for label in labels],
        sources=sources,
        specs=specs,
        frame=frame,
        attrs=private_attrs,
        stack=stack,
        provider=provider,
        products=products,
        provenance_records=provenance_records,
        pinned_acquisitions=_pin_physical_acquisitions(stack),
    )
    return collection


class IndexedInterferogramCollection(IndexedCollection):
    """Indexed interferogram Dataset over committed Stack pair products."""

    def merge_bursts(self) -> IndexedCollection:
        """Return a merged view; an already merged dataset is unchanged."""
        if not self._obs_keys or self._burst_axis_size() == 0:
            return self
        _require_spatial_labels(self._dataset)
        self._validate_merge_sources()
        provider = self._provider.merge_bursts()
        pairs = list(dict.fromkeys(str(key[0]) for key in self._obs_keys))
        merged = _build_merged_interferogram_collection(
            self._stack, provider, pairs, selection=self
        )
        self._validate_merge_sources()
        return _carry_selection(self, merged)

    def to_cog(
        self,
        path: str | Path | None = None,
        *,
        mask: np.ndarray | None = None,
        overwrite: bool = False,
    ) -> CogExportReport:
        """Export selected IFG cells as one COG file per pair and variable."""
        return _export_selected(self, path=path, mask=mask, overwrite=overwrite)


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


class _ExportLayer:
    """Two-dimensional raw layer facade over one selected Dataset cell.

    Export reads the committed raw values plus authoritative support, never the
    presentation-masked DataArray, so finite invalid samples and supported zero
    values keep their committed bytes and the COG mask records validity.
    """

    def __init__(
        self,
        collection: IndexedCollection,
        name: str,
        obs_key: ObservationKey,
    ) -> None:
        self._collection = collection
        self._name = name
        self._obs_key = obs_key
        self._cache: np.ndarray | None = None
        self._support_cache: np.ndarray | None = None

    def _cell(self) -> np.ndarray:
        """Read the raw selected cell, including invalid finite samples."""
        if self._cache is None:
            source = self._collection._sources.get(self._name, {}).get(self._obs_key)
            rows, cols, window = _spatial_selection(self._collection)
            if source is None:
                self._cache = np.full(
                    (len(rows), len(cols)),
                    self._collection._specs[self._name].fill,
                    dtype=self._collection._specs[self._name].dtype,
                )
                return self._cache
            block = self._collection._source_values(
                self._name,
                source,
                window,
                self._collection._specs[self._name],
                apply_support=False,
            )
            self._cache = block[
                np.ix_(np.asarray(rows) - window[0], np.asarray(cols) - window[2])
            ]
        return self._cache

    @property
    def shape(self) -> tuple[int, int]:
        """Return the final 2-D raster shape without reading samples."""
        selected = self._collection._dataset[self._name]
        return tuple(
            int(size)
            for size in selected.isel(
                _obs_indexers(self._collection, self._obs_key)
            ).shape
        )

    @property
    def source(self) -> Product | None:
        """Return this variable's committed product for destination preflight."""
        return self._product

    @property
    def _product(self) -> Product | None:
        return _product_for_variable(self._collection, self._name, self._obs_key)

    @property
    def _layout_product(self) -> None:
        return None

    @property
    def _upstream(self) -> tuple[Product, ...]:
        return ()

    @property
    def _burst_products(self) -> tuple[Product, ...]:
        return ()

    def read(self) -> np.ndarray:
        """Return raw committed values for the selected cell."""
        return self._cell()

    @property
    def valid_mask(self) -> np.ndarray:
        """Return authoritative support for the selected cell, never inferred."""
        if self._support_cache is None:
            source = self._collection._sources.get(self._name, {}).get(self._obs_key)
            rows, cols, window = _spatial_selection(self._collection)
            if source is None:
                self._support_cache = np.zeros((len(rows), len(cols)), dtype=bool)
            else:
                support = source.support(window)
                self._support_cache = support[
                    np.ix_(
                        np.asarray(rows) - window[0],
                        np.asarray(cols) - window[2],
                    )
                ]
        return self._support_cache


def _spatial_selection(
    collection: IndexedCollection,
) -> tuple[list[int], list[int], Window]:
    """Return selected row/column frame positions and their bounding window."""
    full_y, full_x = (
        np.asarray(collection._frame.pixel_coords()[name]) for name in ("y", "x")
    )
    selected_y = (
        np.atleast_1d(np.asarray(collection._dataset["y"].values))
        if "y" in collection._dataset.coords
        else full_y
    )
    selected_x = (
        np.atleast_1d(np.asarray(collection._dataset["x"].values))
        if "x" in collection._dataset.coords
        else full_x
    )
    rows = [_first_index(full_y, value) for value in selected_y]
    cols = [_first_index(full_x, value) for value in selected_x]
    window = (min(rows), max(rows) + 1, min(cols), max(cols) + 1)
    return rows, cols, window


def _product_for_variable(
    collection: IndexedCollection, name: str, obs_key: ObservationKey
) -> Product | None:
    """Return the committed product that owns one selected variable cell."""
    source = collection._sources.get(name, {}).get(obs_key)
    if source is not None and source.product is not None:
        return source.product
    return _product_for(collection, obs_key)


def _first_index(labels: np.ndarray, value: Any) -> int:
    """Return the exact index of one pixel-center label on the full frame."""
    matches = np.flatnonzero(np.isclose(labels, value, rtol=0.0, atol=1e-9))
    if matches.size != 1:
        reject_invalid_state(
            f"selected pixel coordinate {value!r} is not on the common frame"
        )
    return int(matches[0])


def _export_grid(collection: IndexedCollection) -> Any:
    """Return the selected view's destination grid, or ``None`` for radar."""
    if collection._frame.crs is None or collection._frame.transform is None:
        return None
    from affine import Affine

    from faninsar.data.datasets.geogrid import GeoGrid

    full_y, full_x = (
        np.asarray(collection._frame.pixel_coords()[name]) for name in ("y", "x")
    )
    selected_y = np.atleast_1d(np.asarray(collection._dataset["y"].values))
    selected_x = np.atleast_1d(np.asarray(collection._dataset["x"].values))
    if selected_y.size == 0 or selected_x.size == 0:
        reject_invalid_state("COG export requires a non-empty spatial selection")
    rows = [_first_index(full_y, value) for value in selected_y]
    cols = [_first_index(full_x, value) for value in selected_x]
    if rows != list(range(rows[0], rows[0] + len(rows))) or cols != list(
        range(cols[0], cols[0] + len(cols))
    ):
        reject_invalid_state(
            "COG export requires a contiguous, un-strided spatial selection"
        )
    row0, col0 = rows[0], cols[0]
    base = Affine(*[float(value) for value in collection._frame.transform])
    shifted = base * Affine.translation(col0, row0)
    return GeoGrid(
        shape=(int(selected_y.size), int(selected_x.size)),
        transform=shifted,
        crs=collection._frame.crs,
    )


def _export_selected(
    collection: IndexedCollection,
    *,
    path: str | Path | None,
    mask: np.ndarray | None,
    overwrite: bool,
) -> CogExportReport:
    """Export one selected Dataset view with one file per observation/variable."""
    from faninsar.io.cog import (
        ExportRequest,
        _preflight_one,
        export_label,
        export_layer,
        finalize_report,
        preflight_destinations,
        validate_mask_parameter,
    )
    from faninsar.io.naming import date_token

    variables = [
        name for name in collection._dataset.data_vars if name in collection._sources
    ]
    if not variables and not collection._obs_keys:
        from faninsar.io.cog import CogExportReport

        root = None if path is None else Path(path)
        return CogExportReport(requested=(), items=(), root=root)
    if not variables:
        reject_invalid_state("COG export requires at least one selected variable")
    if collection._burst_axis_size() > 1:
        reject_invalid_state(
            "COG export requires one selected burst or an explicit merge_bursts(); "
            f"the view still has {collection._burst_axis_size()} bursts"
        )
    shapes = {
        tuple(collection._dataset[name].isel(_obs_indexers(collection, obs_key)).shape)
        for obs_key in collection._obs_keys
        for name in variables
    }
    if len(shapes) != 1:
        reject_invalid_state("selected export cells do not share one raster shape")
    final_shape = next(iter(shapes))
    if len(final_shape) != 2:
        message = (
            "COG export requires a two-dimensional spatial selection; "
            f"the selected cells have shape {final_shape}"
        )
        raise ValueError(message)
    validate_mask_parameter(mask, final_shape)

    explicit_file = path is not None and Path(path).suffix.lower() in {".tif", ".tiff"}
    targets = len(collection._obs_keys) * len(variables)
    if explicit_file and targets != 1:
        reject_invalid_state(
            "an exact .tif destination requires exactly one selected "
            f"date/pair and one variable; this view has {targets} targets"
        )
    requests: list[tuple[ExportRequest, Path, Path, ObservationKey]] = []
    layers: list[_ExportLayer] = []
    for obs_key in collection._obs_keys:
        for name in variables:
            product = _product_for_variable(collection, name, obs_key)
            if product is None:
                reject_invalid_state(
                    f"no committed source product is bound to {name!r} at {obs_key!r}"
                )
            properties = dict(product.properties or {})
            domain = str(properties.get("faninsar:domain", collection._frame.domain))
            raw_pair = properties.get("faninsar:pair")
            if isinstance(raw_pair, list | tuple) and len(raw_pair) == 2:
                token = date_token(pair=(str(raw_pair[0]), str(raw_pair[1])))
            elif properties.get("faninsar:date"):
                token = date_token(date=str(properties["faninsar:date"]))
            elif collection._family == "scene":
                token = date_token(date=str(obs_key[0]))
            else:
                primary, secondary = str(obs_key[0]).split("_", 1)
                token = date_token(pair=(primary, secondary))
            source = collection._sources.get(name, {}).get(obs_key)
            asset_key = (
                source.layer.name
                if source is not None and source.layer is not None
                else name
            )
            label = export_label(
                asset_key, product_kind=str(properties.get("faninsar:kind", ""))
            )
            unit = None
            if (
                collection._family == "interferogram"
                and _BURST_AXIS in collection._obs_dims
            ):
                burst = obs_key[-1]
                # Persisted physical burst identity already carries its own
                # mission vocabulary; do not duplicate a subswath prefix into
                # the export unit name.
                unit = (
                    str(burst[1])
                    if isinstance(burst, tuple) and len(burst) == 2
                    else str(burst)
                )
            looks = collection._frame.multilook
            request = ExportRequest(
                label=label,
                asset_key=asset_key,
                domain=domain if domain in {"radar", "geo"} else "radar",
                looks=(int(looks[0]), int(looks[1])),
                date_token=token,
                unit=unit,
                default_root=str(product.path),
            )
            if path is None:
                root = Path(request.default_root)
                target = root / request.filename
            elif explicit_file:
                root = Path(path).parent
                target = Path(path)
            else:
                root = Path(path) / request.group_id
                target = root / request.filename
            requests.append((request, root, target, obs_key))
            layers.append(_ExportLayer(collection, name, obs_key))
    if path is not None and not explicit_file:
        preflight_destinations(Path(path), [item[2] for item in requests])
    elif path is not None:
        preflight_destinations(Path(path).parent, [item[2] for item in requests])
    else:
        for root in {item[1] for item in requests}:
            preflight_destinations(
                root, [item[2] for item in requests if item[1] == root]
            )
    for (_request, root, target, _obs), layer in zip(requests, layers, strict=True):
        _preflight_one(root, target, layer)
    grid = _export_grid(collection)
    outcomes = {}
    report_root = None
    if path is not None and not explicit_file:
        report_root = Path(path)
    for (request, root, target, _obs), layer in zip(requests, layers, strict=True):
        outcomes[request.stem] = export_layer(
            layer,
            request,
            root=root,
            target=target,
            mask=mask,
            grid=grid,
            overwrite=overwrite,
        )
    return finalize_report(
        [request.stem for request, _root, _target, _obs in requests],
        outcomes,
        report_root,
    )


def _product_for(
    collection: IndexedCollection, obs_key: ObservationKey
) -> Product | None:
    """Return the complete committed product behind one observation key."""
    product = collection._products.get(obs_key)
    if product is not None:
        return product
    if obs_key:
        return collection._products.get((obs_key[0],))
    return None


def _obs_indexers(
    collection: IndexedCollection, obs_key: ObservationKey
) -> dict[str, int]:
    """Return one positional indexer per observation dimension."""
    indexers: dict[str, int] = {}
    for position, axis in enumerate(collection._obs_dims):
        if axis not in collection._dataset.dims:
            continue
        labels = list(dict.fromkeys(key[position] for key in collection._obs_keys))
        try:
            indexers[axis] = labels.index(obs_key[position])
        except ValueError:
            reject_invalid_state(
                f"observation {obs_key!r} is not part of the current selection"
            )
    return indexers


def _indexed_arrays(data: Any) -> Iterable[_VariableArray]:
    """Yield value readers present in a lazy graph's source layers."""
    graph = getattr(data, "dask", None)
    if graph is None or not hasattr(graph, "layers"):
        return
    for key, layer in graph.layers.items():
        if isinstance(key, str) and key.startswith("original-indexed-"):
            adapter = layer.get(key)
            if isinstance(adapter, _VariableArray):
                yield adapter


def _indexed_array(data: Any, name: str) -> _VariableArray | None:
    """Find the reader for one variable in a lazy graph."""
    return next((array for array in _indexed_arrays(data) if array._name == name), None)


def _plain_dataset(dataset: xr.Dataset, *, deep: bool = True) -> xr.Dataset:
    """Return a base Dataset over the native variables and indexes."""
    copied = dataset.copy(deep=deep)
    return xr.Dataset._construct_direct(
        copied._variables,
        copied._coord_names,
        copied._dims,
        copied._attrs,
        copied._indexes,
        copied._encoding,
    )


def _same_graph(left: Any, right: Any) -> bool:
    """Compare lazy value identity without evaluating either variable."""
    if left is right:
        return True
    return (
        getattr(left, "name", None) is not None
        and left.name == getattr(right, "name", None)
        and left.shape == right.shape
    )


def _matches_view(source: xr.Dataset, candidate: xr.Dataset) -> bool:
    """Check value identity and all reader-owned selection coordinates."""
    for name in candidate.data_vars:
        if name not in source.data_vars:
            return False
        current, expected = candidate.variables[name], source.variables[name]
        if current.dims != expected.dims or not _same_graph(
            current.data, expected.data
        ):
            return False
    for name in (_DATE_AXIS, _PAIR_AXIS, _BURST_AXIS, "subswath", "burst_id", "y", "x"):
        left, right = source.coords.get(name), candidate.coords.get(name)
        if left is None and right is None:
            continue
        if left is None or right is None or not left.variable.equals(right.variable):
            return False
    return True


def _axis_indexer(
    original: xr.Dataset, selected: xr.Dataset, axis: str
) -> slice | int | np.ndarray | None:
    """Resolve native axis labels to the original reader's exact positions."""
    before = original.coords.get(axis)
    after = selected.coords.get(axis)
    if before is None or after is None or after.dims not in ((), (axis,)):
        return None
    if before.variable.equals(after.variable):
        return slice(None)
    index = original.indexes.get(axis)
    if index is None:
        return None
    labels = [after.values.item()] if after.ndim == 0 else after.values.tolist()
    if isinstance(index, pd.DatetimeIndex):
        labels = np.atleast_1d(after.values)
    try:
        positions = index.get_indexer(labels)
    except (TypeError, ValueError):
        return None
    if np.any(positions < 0):
        return None
    return int(positions[0]) if after.ndim == 0 else positions


def _project_source(
    origin: IndexedCollection, dataset: xr.Dataset
) -> IndexedCollection | None:
    """Prove that the current variables represent a selection of a reader."""
    original = origin._dataset
    if _matches_view(original, dataset):
        return origin._view(_plain_dataset(dataset))
    for probe in _coordinate_selections(original, dataset):
        if _matches_view(probe, dataset):
            return origin._from_selected(_plain_dataset(dataset), probe)
    return None


def _coordinate_selections(
    original: xr.Dataset, dataset: xr.Dataset
) -> Iterable[xr.Dataset]:
    """Replay possible label projections without reading any source values."""
    # The ordinary xarray Dataset path retains scalar labels. Native operations
    # that discard them cannot always reconstruct source-bound domain selections.
    bases = [original]
    if _BURST_AXIS in original.dims and _BURST_AXIS not in dataset.coords:
        swath = dataset.coords.get("subswath")
        burst_id = dataset.coords.get("burst_id")
        if swath is not None and swath.ndim == 0 and burst_id is not None:
            bases = [original.sel(subswath=swath.item())]
    for base in bases:
        yield from _replay_positions(base, dataset)


def _replay_positions(
    original: xr.Dataset, dataset: xr.Dataset
) -> Iterable[xr.Dataset]:
    """Try the equivalent fancy or slice indexers for each axis."""
    indexers: dict[str, list[slice | int | np.ndarray]] = {}
    for axis in original.dims:
        positions = _axis_indexer(original, dataset, axis)
        if positions is None:
            return
        if isinstance(positions, slice):
            continue
        options: list[slice | int | np.ndarray] = [positions]
        if isinstance(positions, np.ndarray):
            equivalent = _equivalent_slice(positions)
            if equivalent is not None:
                options.append(equivalent)
        indexers[axis] = options
    for choice in itertools.product(*indexers.values()):
        yield original.isel(dict(zip(indexers, choice, strict=True)))


def _equivalent_slice(positions: np.ndarray) -> slice | None:
    """Return a slice for an evenly spaced integer selection."""
    if positions.size == 0:
        return slice(0, 0)
    start = int(positions[0])
    if positions.size == 1:
        return slice(start, start + 1)
    steps = np.diff(positions)
    step = int(steps[0])
    if step == 0 or np.any(steps != step):
        return None
    stop = int(positions[-1]) + step
    return slice(start, stop if stop >= 0 else None, step)


def _source_view(dataset: xr.Dataset) -> IndexedCollection | None:
    """Recover a reader binding from native values, not Dataset attributes."""
    if dataset.attrs.get("_faninsar_detached_geocoded"):
        return None
    bound = getattr(dataset, "_faninsar_source", None)
    if isinstance(bound, IndexedCollection) and _matches_view(bound._dataset, dataset):
        return bound
    for name in dataset.data_vars:
        adapter = _indexed_array(dataset.variables[name].data, str(name))
        if adapter is not None and adapter._collection._owner is not None:
            return _project_source(adapter._collection._owner, dataset)
    return None


def _require_source(dataset: xr.Dataset) -> IndexedCollection:
    """Return the proven selection or reject a source-dependent operation."""
    source = _source_view(dataset)
    if source is None:
        reject_invalid_state(
            "operation requires an unmodified FanInSAR source selection; "
            "select from the Stack and retain its observation labels"
        )
    return source


def _require_spatial_labels(dataset: xr.Dataset) -> None:
    """Reject burst merge when a scalar selection discarded its pixel label."""
    if any(axis not in dataset.coords for axis in ("y", "x")):
        reject_invalid_state("burst merge requires both spatial coordinates")


def _orthogonal_selection(dataset: xr.Dataset) -> bool:
    """Check that source labels still describe independent observation axes."""
    burst_dimensions = {_BURST_AXIS, "burst_id", "subswath"}
    for name in (_DATE_AXIS, _PAIR_AXIS, "y", "x", *burst_dimensions):
        coord = dataset.coords.get(name)
        if coord is None or not coord.dims:
            continue
        valid_dimensions = burst_dimensions if name in burst_dimensions else {name}
        if coord.ndim != 1 or coord.dims[0] not in valid_dimensions:
            return False
    return True


def _layer_for_array(array: xr.DataArray) -> ProductLayer:
    """Resolve one unmodified full raster to its qualified source layer."""
    name = str(array.name)
    view = _require_source(array.to_dataset(name=name))
    if len(view._obs_keys) != 1 or array.dims != ("y", "x"):
        reject_invalid_state("select one full raster before accessing its source layer")
    source = view._sources.get(name, {}).get(view._obs_keys[0])
    if source is None:
        reject_invalid_state(f"no source layer is present for {name!r}")
    layer = source.layer
    if layer is None and source.base is not None:
        kinds = {
            "amplitude": ("amplitude", AssetKind.AMPLITUDE),
            "amplitude_ion": ("amplitude", AssetKind.AMPLITUDE),
            "intensity": ("intensity", AssetKind.AMPLITUDE),
            "phase": ("phase", AssetKind.WRAPPED_PHASE),
            "wrapped_ion": ("wrapped_phase", AssetKind.WRAPPED_PHASE),
            "wrapped_phase": ("wrapped_phase", AssetKind.WRAPPED_PHASE),
        }
        if name in kinds:
            asset_name, kind = kinds[name]
            layer = replace(source.base, name=asset_name, asset_kind=kind)
    if layer is None or tuple(array.shape) != layer.shape or source.origin != (0, 0):
        reject_invalid_state("source layer access requires one complete raster")
    layer.validate_source()
    return layer


def _ancestor_selection(
    adapter: _VariableArray, array: xr.DataArray
) -> IndexedCollection | None:
    """Find a source raster that contributed to the currently labeled array."""
    owner = adapter._collection._owner
    if owner is None:
        return None
    dataset = array.to_dataset()
    for probe in _coordinate_selections(owner._dataset, dataset):
        ancestral = probe.variables[adapter._name]
        if (
            ancestral.dims == array.dims
            and ancestral.data.name in array.data.dask.layers
        ):
            selection = owner._from_selected(probe, probe)
            return selection if len(selection._obs_keys) == 1 else None
    return None


def _export_native_array(
    array: xr.DataArray,
    path: str | Path | None,
    *,
    mask: np.ndarray | None,
    support: xr.DataArray | None = None,
    overwrite: bool,
) -> CogExportReport:
    """Write current array values and validated support to an explicit file."""
    from faninsar.data.datasets.geogrid import GeoGrid
    from faninsar.io.cog import (
        CogExportItem,
        CogExportReport,
        _preflight_one,
        validate_mask_parameter,
    )
    from faninsar.io.raster import write_cog

    if path is None or Path(path).suffix.lower() not in {".tif", ".tiff"}:
        reject_invalid_state("array export requires an explicit .tif destination")
    target = Path(path)
    x_dim, y_dim = "x", "y"
    if array.rio.crs is not None:
        x_dim, y_dim = array.rio.x_dim, array.rio.y_dim
    if array.ndim != 2 or set(array.dims) != {y_dim, x_dim}:
        reject_invalid_state("COG export requires one two-dimensional spatial array")
    geographic_grid = None
    if (
        isinstance(array, InSARDataArray)
        and array.rio.crs is not None
        and getattr(array, "_faninsar_source", None) is None
        and support is None
    ):
        reject_invalid_state("array export requires qualified validity support")
    if array.rio.crs is not None:
        from affine import Affine

        source = getattr(array, "_faninsar_source", None)
        if source is not None and _qualified_labels(array, source):
            safe = _geographic_array_metadata(array, source)
            if safe is None:
                reject_invalid_state("COG export requires an affine spatial selection")
            transform = safe.rio.transform(recalc=False)
        else:
            transform = array.rio.transform(recalc=True)
            if isinstance(array, InSARDataArray):
                if transform.b != 0 or transform.d != 0:
                    reject_invalid_state(
                        "COG export requires verified rotated-grid selection evidence"
                    )
                for dim, origin, resolution in (
                    ("x", transform.c, transform.a),
                    ("y", transform.f, transform.e),
                ):
                    if dim not in array.coords:
                        reject_invalid_state(
                            "COG export requires spatial coordinate labels"
                        )
                    actual = np.asarray(array.coords[dim].values)
                    expected = origin + (np.arange(actual.size) + 0.5) * resolution
                    if resolution == 0 or not np.allclose(
                        actual, expected, rtol=0, atol=1e-8
                    ):
                        reject_invalid_state(
                            "COG export requires evenly spaced spatial labels"
                        )
        geographic_grid = GeoGrid(
            (array.sizes[y_dim], array.sizes[x_dim]),
            Affine(*transform[:6]),
            array.rio.crs,
        )
    array = array.transpose(y_dim, x_dim)
    validate_mask_parameter(mask, array.shape)
    ancestors = list(_indexed_arrays(array.data))
    for adapter in ancestors:
        owner = adapter._collection._owner
        if owner is not None:
            for layer in owner._sources[adapter._name].values():
                if layer is not None:
                    _preflight_one(target.parent, target, layer.layer or layer.base)
    _preflight_one(target.parent, target, array)
    if target.is_file() and not overwrite:
        item = CogExportItem(str(array.name), target, "skipped")
        return CogExportReport(
            requested=(item.target,), items=(item,), root=target.parent
        )
    source_rasters = [
        (adapter, source)
        for adapter in ancestors
        if (source := _ancestor_selection(adapter, array)) is not None
    ]
    if len(source_rasters) != len(ancestors) and support is None and mask is None:
        reject_invalid_state(
            "indexed array support cannot be recovered; supply an explicit mask"
        )
    grid = None
    if geographic_grid is not None:
        grid = geographic_grid
    elif source_rasters:
        frame = source_rasters[0][1]._frame
        if any(source._frame != frame for _, source in source_rasters[1:]):
            reject_invalid_state(
                "array sources have different grids; supply a spatial reference"
            )
        grid = _export_grid(source_rasters[0][1])
    elif array.attrs.get("domain") == "geo" or any(
        adapter._collection._frame.crs is not None for adapter in ancestors
    ):
        reject_invalid_state(
            "geographic array export requires an explicit spatial reference"
        )
    values = np.asarray(array.values)
    valid = _finite_support(values)
    for adapter, source in source_rasters:
        valid &= _ExportLayer(source, adapter._name, source._obs_keys[0]).valid_mask
    if support is not None:
        if (
            support.ndim != 2
            or set(support.dims) != set(array.dims)
            or support.dtype != np.bool_
        ):
            reject_invalid_state(
                "array support must be a matching boolean spatial raster"
            )
        _, support = xr.align(array, support.transpose(*array.dims), join="exact")
        valid &= np.asarray(support.values)
    if mask is not None:
        valid &= mask
    label = str(array.name)
    written, _ = write_cog(
        values,
        target,
        grid,
        nodata=None,
        mask=valid,
        band_descriptions=[label],
        overwrite=overwrite,
    )
    item = CogExportItem(label, written, "written")
    return CogExportReport(requested=(item.target,), items=(item,), root=target.parent)


def _export_native_dataset(
    dataset: xr.Dataset,
    path: str | Path | None,
    *,
    mask: np.ndarray | None,
    overwrite: bool,
) -> CogExportReport:
    """Export source bytes only for a proven source selection."""
    source = _source_view(dataset)
    if source is not None and not getattr(dataset, "_faninsar_supports", {}):
        return source.to_cog(path=path, mask=mask, overwrite=overwrite)
    if not dataset.data_vars:
        from faninsar.io.cog import CogExportReport

        return CogExportReport(
            requested=(), items=(), root=None if path is None else Path(path)
        )
    names = [name for name in dataset.data_vars if name != "valid_mask"]
    if not names and "valid_mask" in dataset.data_vars:
        names = ["valid_mask"]
    if len(names) != 1:
        reject_invalid_state(
            "select one spatial variable before exporting transformed values"
        )
    name = names[0]
    array = dataset[name]
    support = getattr(array, "_faninsar_support", None)
    if support is None and name != "valid_mask":
        reference = array.attrs.get("faninsar:valid_mask")
        if isinstance(reference, str) and reference:
            support = dataset.coords.get(reference)
        elif reference is None:
            support = _shared_dataset_support(dataset, array)
    if support is not None and set(support.dims).issubset(array.dims):
        support = support.broadcast_like(array)
    return _export_native_array(
        array,
        path,
        mask=mask,
        support=support,
        overwrite=overwrite,
    )


def _has_common_explicit_support(source: IndexedCollection) -> bool:
    """Prove that observed raster variables share the committed mask.

    Footprint fallbacks and separately owned support layers do not prove a
    common region. This check uses metadata only and never reads raster data.
    """
    masks = source._sources.get("valid_mask", {})
    found = False
    for key, canonical in masks.items():
        if canonical is None:
            continue
        layer = canonical.support_layer
        if layer is None or layer._merge_on_read:
            return False
        if source._family == "scene":
            selection = layer._scene_selection
            units = [
                name
                for name, asset in layer._product.assets.items()
                if asset.get("faninsar:role") == "slc"
                and (selection is None or name in selection)
            ]
            if not units or any(
                f"{name}.valid" not in layer._product.assets for name in units
            ):
                return False
        elif layer.name != "valid_mask" or "valid_mask" not in layer._product.assets:
            return False
        for name, observations in source._sources.items():
            if name == "valid_mask" or name not in source._specs:
                continue
            if source._specs[name].dims is not None:
                continue
            observation = observations.get(key)
            if observation is None or observation.support_layer is layer:
                continue
            separate = observation.support_layer
            coherence = canonical.product.assets.get("coherence", {})
            native_coherence = (
                source._family == "interferogram"
                and name == "coherence"
                and separate is not None
                and separate._product is layer._product
                and separate.name == "coherence_valid_mask"
                and isinstance(coherence, Mapping)
                and coherence.get("faninsar:valid_mask") == separate.name
            )
            native_unwrap = (
                source._family == "interferogram"
                and name in {"unwrapped_phase", "connected_components"}
                and separate is not None
                and separate.name == "valid_mask"
                and observation.layer is not None
                and separate._product is observation.layer._product
                and separate._product.properties.get("faninsar:source") == "complex"
                and separate._product.inputs.get("ifg") == layer._product.write_id
            )
            if not (native_coherence or native_unwrap):
                return False
        found = True
    return found


def _support_signature(source: _ObservationSource | None) -> tuple[Any, ...]:
    """Identify support using only pinned source and footprint metadata."""
    if source is None:
        return ("missing",)
    layer = source.support_layer
    if layer is not None:
        return ("explicit", id(layer), source.origin)
    layer = source.support_base or source.base or source.layer
    if layer is None:
        return ("empty",)
    return ("footprint", layer.shape, source.origin)


def _array_support(  # noqa: PLR0911
    source: IndexedCollection,
    name: str,
    array: xr.DataArray,
    cache: dict[tuple[Any, ...], xr.DataArray] | None = None,
) -> xr.DataArray | None:
    """Build lazy support from the selected variable's authoritative layers."""
    import dask.array as da

    if name == "valid_mask":
        # Mask values describe validity; false remains an observable category.
        return xr.ones_like(array, dtype=bool)
    adapters = list(_indexed_arrays(array.data))
    owner = next(
        (item._collection._owner for item in adapters if item._name == name), None
    )
    if owner is None or name not in owner._sources:
        return None
    template = owner._dataset[name]
    cache_key = None
    if cache is not None:
        cache_key = (
            id(owner),
            template.dims,
            template.shape,
            array.dims,
            array.shape,
            frozenset(
                (key, _support_signature(observation))
                for key, observation in owner._sources[name].items()
            ),
        )
    if cache is not None and cache_key in cache:
        return cache[cache_key]
    holder = copy.copy(owner)
    holder._sources = {"valid_mask": owner._sources[name]}
    holder._specs = {
        "valid_mask": _VariableSpec(np.dtype(bool), False, dims=owner._specs[name].dims)
    }
    adapter = _VariableArray(holder, "valid_mask")
    # Avoid hashing the adapter and its potentially large source collection.
    raw = da.from_array(
        adapter,
        chunks=getattr(template.data, "chunks", "auto"),
        fancy=False,
        name=False,
    )
    support = xr.DataArray(raw, dims=template.dims, coords=template.coords)
    positions: dict[str, Any] = {}
    for axis in template.dims:
        if axis in source._dataset.coords:
            indexer = _axis_indexer(owner._dataset, source._dataset, axis)
            if indexer is None:
                return None
            positions[axis] = indexer
        elif axis in source._obs_dims:
            offset = source._obs_dims.index(axis)
            original_keys = list(dict.fromkeys(key[offset] for key in owner._obs_keys))
            keys = list(dict.fromkeys(key[offset] for key in source._obs_keys))
            if len(keys) != 1 or keys[0] not in original_keys:
                return None
            positions[axis] = original_keys.index(keys[0])
        else:
            return None
    result = (
        support.isel(positions, drop=True)
        if any(axis not in array.coords for axis in positions)
        else support.isel(positions)
    )
    if cache is not None and cache_key is not None:
        cache[cache_key] = result
    return result


def _qualified_labels(view: Any, source: IndexedCollection) -> bool:
    """Check labels and support against the pinned selected source without reads."""
    expected = source._dataset
    for dim in view.dims:
        if (
            dim not in expected.dims
            or view.sizes[dim] != expected.sizes[dim]
            or dim not in view.coords
            or dim not in expected.coords
        ):
            return False
    for name in set(view.coords) & (
        set(view.dims) | {"burst_id", "subswath", "dates", "pairs"}
    ):
        if name not in expected.coords or not view.coords[name].variable.equals(
            expected.coords[name].variable
        ):
            return False
    supports = (
        {str(view.name): getattr(view, "_faninsar_support", None)}
        if isinstance(view, xr.DataArray)
        else getattr(view, "_faninsar_supports", {})
    )
    for name, support in supports.items():
        if (
            support is None
            or support.dtype.kind != "b"
            or name
            not in (
                view.data_vars if isinstance(view, xr.Dataset) else {str(view.name)}
            )
        ):
            return False
        variable = (
            xr.Dataset.__getitem__(view, name) if isinstance(view, xr.Dataset) else view
        )
        if not set(support.dims).issubset(variable.dims) or any(
            support.sizes[dim] != variable.sizes[dim] for dim in support.dims
        ):
            return False
        for dim in support.dims:
            if dim not in support.coords or not support.coords[dim].variable.equals(
                variable.coords[dim].variable
            ):
                return False
    return True


def _has_scientific_capability(view: Any, operation: str) -> bool:
    """Check the bound physical selection before exposing a scientific method."""
    source = getattr(view, "_faninsar_source", None)
    if source is None and isinstance(view, xr.Dataset):
        source = _source_view(view)
    if (
        source is None
        or not {"y", "x"}.issubset(view.dims)
        or any(size == 0 for size in view.sizes.values())
        or (
            isinstance(view, xr.DataArray)
            and getattr(view, "_faninsar_support", None) is None
        )
    ):
        return False
    if not _qualified_labels(view, source):
        return False
    if not _orthogonal_selection(
        view if isinstance(view, xr.Dataset) else view.to_dataset(name=str(view.name))
    ):
        return False
    if operation == "geocode":
        return (
            getattr(source, "_stack", None) is not None
            and source._frame.domain == "radar"
            and source._frame.crs is None
        )
    if source._burst_axis_size() == 0:
        return False
    return source._layout_generation is not None


def _compatible_arrays(left: xr.DataArray, right: xr.DataArray) -> bool:
    """Check exact labeled grids and, where present, physical source identity."""
    left_coords = set(left.coords) - {"valid_region"}
    right_coords = set(right.coords) - {"valid_region"}
    if left.dims != right.dims or left_coords != right_coords:
        return False
    if any(not left.coords[name].equals(right.coords[name]) for name in left_coords):
        return False
    a = getattr(left, "_faninsar_source", None)
    b = getattr(right, "_faninsar_source", None)
    if a is None or b is None:
        return (
            a is None
            and b is None
            and left.rio.crs == right.rio.crs
            and left.rio.crs is not None
            and left.rio.transform() == right.rio.transform()
        )
    layout_a = a._layout_generation
    layout_b = b._layout_generation
    if layout_a is None or layout_b is None:
        same_layout = (
            layout_a is None and layout_b is None and a._products == b._products
        )
    elif layout_a[1] is None or layout_b[1] is None:
        same_layout = layout_a == layout_b
    else:
        same_layout = layout_a[1] == layout_b[1]
    return (
        a._obs_keys == b._obs_keys
        and a._frame == b._frame
        and same_layout
        and a._spatial_origin == b._spatial_origin
    )


class InSARDataArray(ArrayViewerMixin, FanInSARDisplayMixin, xr.DataArray):
    """A source-qualified raster carrying its effective validity support."""

    __slots__ = (
        "_faninsar_attrs",
        "_faninsar_full_view",
        "_faninsar_owner",
        "_faninsar_session",
        "_faninsar_source",
        "_faninsar_support",
        "_faninsar_view_evidence",
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Normalize observation-dependent regions supplied to public construction."""
        super().__init__(*args, **kwargs)
        # xarray's positional constructor ends with indexes and fastpath.
        fastpath = kwargs.get("fastpath", args[6] if len(args) > 6 else False)
        if fastpath:
            return
        region = self._coords.get("valid_region")
        if (
            region is not None
            and region.dtype.kind == "b"
            and set(region.dims) - {"y", "x", "pixels"}
        ):
            normalized = InSARDataArray.from_array(self)
            self._variable = normalized._variable
            self._coords = normalized._coords
            self._indexes = normalized._indexes
            self._faninsar_source = getattr(normalized, "_faninsar_source", None)
            self._faninsar_support = getattr(normalized, "_faninsar_support", None)

    @property
    def pairs(self) -> BoundPairs | xr.DataArray:
        """Return the bound scientific index or the ordinary coordinate."""
        index = self.xindexes.get("pairs")
        if isinstance(index, BoundPairs):
            return index
        return super().__getattr__("pairs")

    if TYPE_CHECKING:
        # Xarray declares all arithmetic results as Self, but array operands can
        # lose the physical evidence required by a concrete scientific subtype.

        @overload
        def __getattr__(self, name: Literal["geocode", "merge_bursts"]) -> None: ...

        @overload
        def __getattr__(self, name: str) -> Any: ...

        @overload
        def __add__(self, other: complex | np.number) -> Self: ...

        @overload
        def __add__(self, other: xr.Dataset) -> xr.Dataset: ...

        @overload
        def __add__(self, other: xr.DataArray) -> InSARDataArray: ...

        @overload
        def __add__(self, other: Any) -> xr.DataArray | xr.Dataset: ...

        def __add__(self, other: Any) -> xr.DataArray | xr.Dataset: ...  # ty: ignore[incompatible-method-override]

        @overload
        def __sub__(self, other: complex | np.number) -> Self: ...

        @overload
        def __sub__(self, other: xr.Dataset) -> xr.Dataset: ...

        @overload
        def __sub__(self, other: xr.DataArray) -> InSARDataArray: ...

        @overload
        def __sub__(self, other: Any) -> xr.DataArray | xr.Dataset: ...

        def __sub__(self, other: Any) -> xr.DataArray | xr.Dataset: ...  # ty: ignore[incompatible-method-override]

        @overload
        def __mul__(self, other: complex | np.number) -> Self: ...

        @overload
        def __mul__(self, other: xr.Dataset) -> xr.Dataset: ...

        @overload
        def __mul__(self, other: xr.DataArray) -> InSARDataArray: ...

        @overload
        def __mul__(self, other: Any) -> xr.DataArray | xr.Dataset: ...

        def __mul__(self, other: Any) -> xr.DataArray | xr.Dataset: ...  # ty: ignore[incompatible-method-override]

        @overload
        def __truediv__(self, other: complex | np.number) -> Self: ...

        @overload
        def __truediv__(self, other: xr.Dataset) -> xr.Dataset: ...

        @overload
        def __truediv__(self, other: xr.DataArray) -> InSARDataArray: ...

        @overload
        def __truediv__(self, other: Any) -> xr.DataArray | xr.Dataset: ...

        def __truediv__(self, other: Any) -> xr.DataArray | xr.Dataset: ...  # ty: ignore[incompatible-method-override]

    def form_interferograms(self, **kwargs: Any) -> Any:
        """Form interferograms from this selected qualified scene variable."""
        from faninsar.processing.interferometry._leaf import form_leaf

        return form_leaf(self, **kwargs)

    def invert_timeseries(self, **kwargs: Any) -> Any:
        """Invert this qualified unwrapped-phase variable without mutating it."""
        from faninsar.timeseries._leaf_inversion import invert_leaf

        return invert_leaf(self, **kwargs)

    @classmethod
    def from_array(
        cls,
        array: xr.DataArray,
        *,
        source: IndexedCollection | None = None,
        support: xr.DataArray | None = None,
        role: VariableRole | str | None = None,
        valid_region: xr.DataArray | None = None,
        _already_decoded: bool = False,
    ) -> InSARDataArray:
        """Wrap an array without computing its values.

        Parameters
        ----------
        array : xarray.DataArray
            Array to wrap without loading its samples.
        source : IndexedCollection, optional
            Qualified physical source.
        support : xarray.DataArray, optional
            Boolean validity support.
        role : VariableRole or str, optional
            Explicit scientific role, validated against dtype and units.
        valid_region : xarray.DataArray, optional
            Shared boolean region whose dimensions are a subset of a detached
            array. Qualified physical arrays cannot replace their source region.

        Returns
        -------
        InSARDataArray
            Managed view of the original data.

        """
        if valid_region is not None and (
            source is not None or getattr(array, "_faninsar_source", None) is not None
        ):
            reject_invalid_state("explicit valid_region requires a detached array")
        # Work with the base class: managed assign_coords routes back here.
        array = xr.DataArray(
            array.variable,
            array._coords,
            name=array.name,
            indexes=array._indexes,
            fastpath=True,
        )
        if valid_region is not None:
            _validate_array_support(array, valid_region)
            array = array.assign_coords(valid_region=valid_region.variable)
        if source is None and support is None and array.name != "valid_region":
            reference = array.attrs.get("faninsar:valid_mask")
            if isinstance(reference, str) and reference:
                support = array.coords.get(reference)
            elif reference is None:
                candidate = array.coords.get("valid_region")
                if candidate is None:
                    candidate = array.coords.get("valid_mask")
                if candidate is not None and candidate.dtype.kind == "b":
                    support = candidate
        if source is None and "valid_mask" in array.coords:
            legacy = array.coords["valid_mask"]
            if legacy.dtype.kind == "b":
                from faninsar.core.xarray_support import _same_support

                common = support is not None and _same_support(legacy, support)
                if common and "valid_region" not in array.coords:
                    array = array.assign_coords(valid_region=legacy.variable)
                array = array.drop_vars("valid_mask")
                if support is not None and "valid_mask" in support.coords:
                    support = xr.DataArray(
                        support.variable,
                        {
                            dim: support.coords[dim]
                            for dim in support.dims
                            if dim in support.coords
                        },
                    )
                if array.attrs.get("faninsar:valid_mask") == "valid_mask":
                    array.attrs = dict(array.attrs)
                    array.attrs.pop("faninsar:valid_mask")
        if support is not None:
            _validate_array_support(array, support)
        if (
            source is None
            and not _already_decoded
            and support is not None
            and array.dtype.kind in "fc"
            and not (isinstance(support.data, np.ndarray) and bool(support.data.all()))
        ):
            plain = xr.DataArray(
                array.variable,
                array._coords,
                name=array.name,
                indexes=array._indexes,
                fastpath=True,
            )
            array = plain.where(support)
            array.attrs = dict(plain.attrs)
        if "valid_region" in array.coords and array.name != "valid_region":
            from faninsar.core.xarray_support import spatial_valid_region

            region = spatial_valid_region(array.coords["valid_region"].variable)
            array = array.drop_vars("valid_region")
            if region is not None:
                array = array.assign_coords(valid_region=region)
        variable = array.variable
        if role is not None:
            normalized = validate_variable_role(array, role)
            variable = variable.copy(deep=False)
            variable.attrs = {**variable.attrs, "faninsar:role": normalized.value}
        result = InSARDataArray(
            variable,
            array._coords,
            name=array.name,
            indexes=array._indexes,
            fastpath=True,
        )
        result._faninsar_source = source
        result._faninsar_support = support
        return _classify_array(result)

    def _replace(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Discard capabilities for xarray transformations without explicit proof."""
        result = super()._replace(*args, **kwargs)
        return InSARDataArray(
            result.variable,
            result._coords,
            name=result.name,
            indexes=result._indexes,
            fastpath=True,
        )

    def chunk(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Change chunking without changing the qualified physical selection."""
        result = super().chunk(*args, **kwargs)
        return InSARDataArray.from_array(
            result,
            source=getattr(self, "_faninsar_source", None),
            support=getattr(self, "_faninsar_support", None),
        )

    def _unqualified_result(
        self, operation: str, *args: Any, **kwargs: Any
    ) -> InSARDataArray:
        """Apply an xarray operation without retaining unverified evidence."""
        result = getattr(super(), operation)(*args, **kwargs)
        if operation in {"fillna", "astype", "interp", "interp_like"}:
            result.attrs = dict(result.attrs)
            result.attrs.pop("faninsar:role", None)
        return InSARDataArray.from_array(result, _already_decoded=True)

    # These native operations can invalidate the bound physical selection.
    def transpose(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Transpose values and aligned support without physical capabilities."""
        result = self._unqualified_result("transpose", *args, **kwargs)
        support = getattr(self, "_faninsar_support", None)
        if support is not None:
            result._faninsar_support = support.transpose(
                *(dim for dim in result.dims if dim in support.dims)
            )
        return result

    def assign_coords(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray assign_coords without scientific capabilities."""
        return self._unqualified_result("assign_coords", *args, **kwargs)

    def reset_index(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray reset_index without scientific capabilities."""
        return self._unqualified_result("reset_index", *args, **kwargs)

    def set_index(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray set_index without scientific capabilities."""
        return self._unqualified_result("set_index", *args, **kwargs)

    def swap_dims(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray swap_dims without scientific capabilities."""
        return self._unqualified_result("swap_dims", *args, **kwargs)

    def rename(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Rename values and aligned support without physical capabilities."""
        result = self._unqualified_result("rename", *args, **kwargs)
        support = getattr(self, "_faninsar_support", None)
        if support is not None:
            mapping = args[0] if args and isinstance(args[0], Mapping) else {}
            mapping = {**mapping, **kwargs}
            relevant = {
                k: v
                for k, v in mapping.items()
                if k in support.dims or k in support.coords
            }
            result._faninsar_support = support.rename(relevant) if relevant else support
        return result

    def roll(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray roll without scientific capabilities."""
        return self._unqualified_result("roll", *args, **kwargs)

    def sortby(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray sortby without scientific capabilities."""
        return self._unqualified_result("sortby", *args, **kwargs)

    def fillna(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray fillna without scientific capabilities."""
        return self._unqualified_result("fillna", *args, **kwargs)

    def expand_dims(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray expand_dims without scientific capabilities."""
        return self._unqualified_result("expand_dims", *args, **kwargs)

    def astype(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray astype without scientific capabilities."""
        return self._unqualified_result("astype", *args, **kwargs)

    def copy(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray copy without scientific capabilities."""
        result = self._unqualified_result("copy", *args, **kwargs)
        data = kwargs.get("data", args[1] if len(args) > 1 else None)
        if data is not None:
            result.attrs = dict(result.attrs)
            result.attrs.pop("faninsar:role", None)
        else:
            support = getattr(self, "_faninsar_support", None)
            if support is not None:
                deep = kwargs.get("deep", args[0] if args else True)
                result._faninsar_support = support.copy(deep=deep)
        return result

    def reduce(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply a generic reduction without retaining scientific role."""
        result = super().reduce(*args, **kwargs)
        result.attrs = dict(result.attrs)
        result.attrs.pop("faninsar:role", None)
        return InSARDataArray.from_array(result)

    def mean(
        self,
        dim: Any = None,
        *,
        skipna: bool | None = None,
        keep_attrs: bool | None = None,
        **kwargs: Any,
    ) -> InSARDataArray:
        """Compute the arithmetic mean and retain compatible declared roles.

        Linear phase and coherence retain their roles by default. Pass
        ``keep_attrs=True`` to retain any compatible declared role, or
        ``False`` to discard it. Circular phase is averaged arithmetically;
        use :meth:`circular_mean` for a circular average.
        """
        from faninsar.core.variable_role import mean_role_attrs

        result = super().mean(dim=dim, skipna=skipna, keep_attrs=keep_attrs, **kwargs)
        result.attrs = {**result.attrs, **mean_role_attrs(self, result, keep_attrs)}
        from faninsar.core.dataset_reductions import retain_valid_region

        return retain_valid_region(self, result)

    def _unary_op(self, f: Any, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Discard the role when applying an arbitrary unary operation."""
        result = super()._unary_op(f, *args, **kwargs)
        result.attrs = dict(result.attrs)
        result.attrs.pop("faninsar:role", None)
        return InSARDataArray.from_array(result, _already_decoded=True)

    @property
    def real(self) -> InSARDataArray:
        """Return the real component without the original scientific role."""
        result = super().real
        result.attrs = dict(result.attrs)
        result.attrs.pop("faninsar:role", None)
        return InSARDataArray.from_array(result, _already_decoded=True)

    @property
    def imag(self) -> InSARDataArray:
        """Return the imaginary component without the original scientific role."""
        result = super().imag
        result.attrs = dict(result.attrs)
        result.attrs.pop("faninsar:role", None)
        return InSARDataArray.from_array(result, _already_decoded=True)

    def __array_ufunc__(
        self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any
    ) -> Any:
        """Discard role metadata on arbitrary NumPy ufunc results."""
        result = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)

        def clear_role(value: Any) -> Any:
            if isinstance(value, xr.DataArray):
                value.attrs = dict(value.attrs)
                value.attrs.pop("faninsar:role", None)
            return value

        if isinstance(result, tuple):
            return tuple(clear_role(value) for value in result)
        return clear_role(result)

    def reindex(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray reindex without scientific capabilities."""
        return self._unqualified_result("reindex", *args, **kwargs)

    def reindex_like(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray reindex_like without scientific capabilities."""
        return self._unqualified_result("reindex_like", *args, **kwargs)

    def stack(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray stack without scientific capabilities."""
        return self._unqualified_result("stack", *args, **kwargs)

    def unstack(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray unstack without scientific capabilities."""
        return self._unqualified_result("unstack", *args, **kwargs)

    def squeeze(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray squeeze without scientific capabilities."""
        return self._unqualified_result("squeeze", *args, **kwargs)

    def interp(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray interp without scientific capabilities."""
        return self._unqualified_result("interp", *args, **kwargs)

    def interp_like(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray interp_like without scientific capabilities."""
        return self._unqualified_result("interp_like", *args, **kwargs)

    def drop_indexes(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Apply xarray drop_indexes without scientific capabilities."""
        return self._unqualified_result("drop_indexes", *args, **kwargs)

    def reset_coords(  # ty: ignore[incompatible-method-override]
        self, *args: Any, **kwargs: Any
    ) -> InSARDataArray | xr.Dataset:
        """Reset coordinates while retaining xarray's Dataset return behavior."""
        result = super().reset_coords(*args, **kwargs)
        if isinstance(result, xr.DataArray):
            return InSARDataArray.from_array(result)
        return result

    @property
    def valid_region(self) -> xr.DataArray | None:
        """Return the shared boolean region when one is known."""
        region = self.coords.get("valid_region")
        return None if region is None else _managed_boolean_array(region)

    def compute(self, **kwargs: Any) -> InSARDataArray:
        """Compute values and their independently stored support together."""
        import dask

        raw = xr.DataArray(
            self.variable,
            self._coords,
            name=self.name,
            indexes=self._indexes,
            fastpath=True,
        )
        support = getattr(self, "_faninsar_support", None)
        computed, computed_support = dask.compute(raw, support, **kwargs)
        computed.load()
        if computed_support is not None:
            computed_support.load()
        result = InSARDataArray.from_array(
            computed,
            source=getattr(self, "_faninsar_source", None),
            support=computed_support,
        )
        return propagate_selection(self, result)

    def load(self, **kwargs: Any) -> InSARDataArray:
        """Load values and support in place."""
        computed = self.compute(**kwargs)
        self._variable = computed._variable
        self._coords = computed._coords
        self._faninsar_support = getattr(computed, "_faninsar_support", None)
        return self

    def _select(
        self, operation: str, indexers: Mapping[Any, Any] | None, **kwargs: Any
    ) -> InSARDataArray:
        source = getattr(self, "_faninsar_source", None)
        support = getattr(self, "_faninsar_support", None)
        if operation == "isel":
            combined = dict(indexers or {})
            combined.update(
                {k: v for k, v in kwargs.items() if k not in {"drop", "missing_dims"}}
            )
            indexers = combined
            kwargs = {k: v for k, v in kwargs.items() if k in {"drop", "missing_dims"}}
        method = getattr(super(), operation)
        result = method(indexers, **kwargs)
        probe_kwargs = dict(kwargs)
        probe_kwargs["drop"] = False
        probe = method(indexers, **probe_kwargs)
        if (
            source is not None
            and _qualified_labels(self, source)
            and _orthogonal_selection(probe.to_dataset(name=str(self.name)))
        ):
            result._faninsar_source = source._from_selected(
                _plain_dataset(result.to_dataset(name=str(self.name))),
                _plain_dataset(probe.to_dataset(name=str(self.name))),
            )
        else:
            result._faninsar_source = None
        if support is not None:
            combined = dict(indexers or {})
            combined.update(
                {
                    k: v
                    for k, v in kwargs.items()
                    if k not in {"drop", "method", "tolerance", "missing_dims"}
                }
            )
            combined = {
                k: v
                for k, v in combined.items()
                if k in support.dims or k in support.coords
            }
            options = {
                k: v
                for k, v in kwargs.items()
                if k in {"drop", "method", "tolerance", "missing_dims"}
            }
            result._faninsar_support = _select_support(
                self, support, operation, combined, options
            )
        return propagate_selection(self, _classify_array(result))

    @overload
    def isel(
        self,
        indexers: None = None,
        drop: bool = False,
        missing_dims: str = "raise",
        *,
        dates: int | None = None,
        pairs: int | None = None,
    ) -> Self: ...

    @overload
    def isel(
        self,
        indexers: Mapping[Any, Any] | None = None,
        drop: bool = False,
        missing_dims: str = "raise",
        **indexers_kwargs: Any,
    ) -> InSARDataArray: ...

    def isel(
        self,
        indexers: Mapping[Any, Any] | None = None,
        drop: bool = False,
        missing_dims: str = "raise",
        **indexers_kwargs: Any,
    ) -> InSARDataArray:
        """Select positions while preserving qualified support."""
        return self._select(
            "isel", indexers, drop=drop, missing_dims=missing_dims, **indexers_kwargs
        )

    def _drop_selection(
        self,
        operation: str,
        indexers: Mapping[Any, Any] | None,
        *,
        errors: str = "raise",
        **kwargs: Any,
    ) -> InSARDataArray:
        """Drop labels or positions from both samples and support."""
        combined = dict(indexers or {})
        combined.update(kwargs)
        options = {"errors": errors} if operation == "drop_sel" else {}
        result = getattr(super(), operation)(combined, **options)
        support = getattr(self, "_faninsar_support", None)
        if support is not None:
            relevant = {
                key: value for key, value in combined.items() if key in support.dims
            }
            result._faninsar_support = getattr(support, operation)(relevant, **options)
        source = getattr(self, "_faninsar_source", None)
        if source is not None and _qualified_labels(self, source):
            dataset = _plain_dataset(result.to_dataset(name=str(self.name)))
            result._faninsar_source = source._from_selected(dataset, dataset)
        else:
            result._faninsar_source = None
        return _classify_array(result)

    def drop_sel(
        self,
        labels: Mapping[Any, Any] | None = None,
        *,
        errors: str = "raise",
        **labels_kwargs: Any,
    ) -> InSARDataArray:
        """Drop coordinate labels while retaining aligned support."""
        return self._drop_selection("drop_sel", labels, errors=errors, **labels_kwargs)

    def drop_isel(
        self, indexers: Mapping[Any, Any] | None = None, **indexers_kwargs: Any
    ) -> InSARDataArray:
        """Drop positions while retaining aligned support."""
        return self._drop_selection("drop_isel", indexers, **indexers_kwargs)

    @overload
    def sel(
        self,
        indexers: None = None,
        method: str | None = None,
        tolerance: Any = None,
        drop: bool = False,
        *,
        dates: str | float | np.datetime64 | None = None,
        pairs: str | float | np.datetime64 | None = None,
    ) -> Self: ...

    @overload
    def sel(
        self,
        indexers: Mapping[Any, Any] | None = None,
        method: str | None = None,
        tolerance: Any = None,
        drop: bool = False,
        **indexers_kwargs: Any,
    ) -> InSARDataArray: ...

    def sel(
        self,
        indexers: Mapping[Any, Any] | None = None,
        method: str | None = None,
        tolerance: Any = None,
        drop: bool = False,
        **indexers_kwargs: Any,
    ) -> InSARDataArray:
        """Select labels while preserving qualified support."""
        return self._select(
            "sel",
            indexers,
            method=method,
            tolerance=tolerance,
            drop=drop,
            **indexers_kwargs,
        )

    @property
    def role(self) -> VariableRole | None:
        """Return the validated scientific role, independent of support."""
        role = self.attrs.get("faninsar:role")
        if role is None:
            return None
        return validate_variable_role(self, role)

    def circular_mean(
        self, dim: str | list[str] | None = None, *, min_resultant: float = 1e-7
    ) -> InSARDataArray:
        """Average circular radians over valid samples using unit phasors.

        Resultants at or below ``min_resultant`` are masked. This operation is
        distinct from xarray's ordinary numeric mean.
        """
        if self.role != VariableRole.CIRCULAR_PHASE:
            reject_invalid_state("circular_mean requires a phase role")
        if not 0 <= min_resultant <= 1:
            reject_invalid_state("min_resultant must be between zero and one")
        raw = xr.DataArray(
            self.variable,
            self._coords,
            name=self.name,
            indexes=self._indexes,
            fastpath=True,
        )
        support = getattr(self, "_faninsar_support", None)
        if support is not None:
            raw = raw.where(support)
        phasor = np.exp(1j * raw).mean(dim=dim, skipna=True)
        magnitude = abs(phasor)
        output = xr.apply_ufunc(np.angle, phasor, dask="allowed").where(
            magnitude > min_resultant
        )
        output.attrs = dict(self.attrs)
        from faninsar.core.dataset_reductions import retain_valid_region

        output = retain_valid_region(self, output)
        return InSARDataArray.from_array(output, support=magnitude > min_resultant)

    def _binary_op(self, other: Any, f: Any, reflexive: bool = False) -> InSARDataArray:
        is_date_screen = (
            isinstance(other, xr.DataArray)
            and f is operator.sub
            and not reflexive
            and normalize_variable_role(self.attrs.get("faninsar:role"))
            == VariableRole.CIRCULAR_PHASE
            and other.dims == ("dates",)
            and "dates" in self.dims
        )
        if is_date_screen:
            if other.attrs.get("units") not in {"rad", "radian", "radians"}:
                reject(
                    "phase screen requires explicit radian units",
                    ValueError,
                    logger=logger,
                )
            if "dates" not in other.coords or not other.coords["dates"].variable.equals(
                self.coords["dates"].variable
            ):
                reject(
                    "phase screen dates must match exactly", ValueError, logger=logger
                )
            if other.dtype.kind != "f":
                reject(
                    "phase screen must contain real floating values",
                    ValueError,
                    logger=logger,
                )
            other_source = getattr(other, "_faninsar_source", None)
            if other_source is not None:
                from faninsar.stack.product_groups import _source_attributes

                left_lineage = _source_attributes(self).get("faninsar:lineage")
                right_lineage = _source_attributes(other).get("faninsar:lineage")
                if left_lineage is None or left_lineage != right_lineage:
                    reject(
                        "phase screen source lineage does not match",
                        ValueError,
                        logger=logger,
                    )
            other_support = getattr(other, "_faninsar_support", None)
            if other_support is not None and (
                other_support.dtype.kind != "b"
                or other_support.dims != other.dims
                or other_support.shape != other.shape
                or any(
                    dim not in other_support.coords
                    or not other_support.coords[dim].variable.equals(
                        other.coords[dim].variable
                    )
                    for dim in other.dims
                )
            ):
                reject("phase screen support is not aligned", ValueError, logger=logger)
        result = super()._binary_op(other, f, reflexive)
        result.attrs = dict(result.attrs)
        result.attrs.pop("faninsar:role", None)
        result._faninsar_source = getattr(self, "_faninsar_source", None)
        result._faninsar_support = getattr(self, "_faninsar_support", None)
        if isinstance(other, xr.DataArray):
            left_support = getattr(self, "_faninsar_support", None)
            right_support = getattr(other, "_faninsar_support", None)
            date_screen = (
                f is operator.sub
                and not reflexive
                and normalize_variable_role(self.attrs.get("faninsar:role"))
                == VariableRole.CIRCULAR_PHASE
                and self.attrs.get("units") in {"rad", "radian", "radians"}
                and other.dims == ("dates",)
                and other.dtype.kind == "f"
                and other.attrs.get("units") in {"rad", "radian", "radians"}
                and "dates" in self.dims
                and "dates" in other.coords
                and other.coords["dates"].variable.equals(self.coords["dates"].variable)
                and left_support is not None
                and getattr(self, "_faninsar_source", None) is not None
            )
            if date_screen:
                screen_valid = xr.apply_ufunc(np.isfinite, other, dask="allowed")
                if right_support is not None:
                    screen_valid = screen_valid & right_support
                result._faninsar_support = left_support & screen_valid
            elif (
                not _compatible_arrays(self, other)
                or left_support is None
                or right_support is None
            ):
                result._faninsar_source = None
                result._faninsar_support = None
            else:
                result._faninsar_support = left_support & right_support
        elif not np.isscalar(other):
            result._faninsar_source = None
            result._faninsar_support = None
        return _classify_array(result)

    def where(
        self, cond: Any, other: Any = xr.core.dtypes.NA, drop: bool = False
    ) -> InSARDataArray:
        """Apply a condition and intersect the effective validity support."""
        condition = cond(self) if callable(cond) else cond
        replacement = other(self) if callable(other) else other
        if isinstance(condition, _ProductDataArray):
            condition = xr.DataArray(
                condition.variable,
                condition._coords,
                name=condition.name,
                indexes=condition._indexes,
                fastpath=True,
            )
        raw = super().where(condition, other=replacement, drop=drop)
        if other is not xr.core.dtypes.NA:
            raw.attrs = dict(raw.attrs)
            raw.attrs.pop("faninsar:role", None)
        result = self.from_array(raw, source=getattr(self, "_faninsar_source", None))
        support = getattr(self, "_faninsar_support", None)
        if support is not None:
            support, _ = xr.align(support, raw, join="inner")
            condition, _ = (
                xr.align(condition, raw, join="inner")
                if isinstance(condition, xr.DataArray)
                else (condition, raw)
            )
            if support.dtype.kind != "b":
                reject_invalid_state("validity support must be boolean")
            truth = (
                condition.astype(bool)
                if hasattr(condition, "astype")
                else np.asarray(condition, dtype=bool)
            )
            result._faninsar_support = support & truth
            if drop:
                source = getattr(self, "_faninsar_source", None)
                if source is not None:
                    selected = _plain_dataset(result.to_dataset(name=str(self.name)))
                    result._faninsar_source = source._from_selected(selected, selected)
        return _classify_array(result)

    def to_cog(
        self,
        path: str | Path | None = None,
        *,
        mask: np.ndarray | None = None,
        overwrite: bool = False,
    ) -> CogExportReport:
        """Export current values and effective support to a COG."""
        return _export_native_array(
            self,
            path,
            mask=mask,
            support=getattr(self, "_faninsar_support", None),
            overwrite=overwrite,
        )


class RadarDataArray(InSARDataArray):
    """A qualified radar-grid array with direct geocoding."""

    __slots__ = ()

    def geocode(self, *, grid: GridSpec | None = None) -> GeoDataArray:
        """Geocode the current samples to a geographic grid."""
        from faninsar.interferograms.readers._geocode_views import geocode_array

        if not _has_scientific_capability(self, "geocode"):
            reject_invalid_state("geocode requires a qualified radar selection")
        return cast("GeoDataArray", geocode_array(self, grid=grid))


class GeoDataArray(InSARDataArray):
    """A qualified geographic-grid array."""

    __slots__ = ()

    @property
    def geogrid(self) -> Any:
        """Return the selected geographic grid without reading its samples."""
        from faninsar.data.datasets.geogrid import GeoGrid

        return GeoGrid(
            shape=(self.sizes["y"], self.sizes["x"]),
            transform=self.rio.transform(),
            crs=self.rio.crs,
        )


class BurstMixin:
    """Operations for a qualified burst layout or merged burst lineage."""

    __slots__ = ()

    def merge_bursts(self) -> Self:
        """Merge current samples using the committed midpoint layout."""
        from faninsar.interferograms.readers._merge_views import merge_current_array

        if not _has_scientific_capability(self, "merge_bursts"):
            reject_invalid_state("burst merge requires a qualified physical selection")
        result = merge_current_array(self)
        if result is self:
            return self
        source = getattr(result, "_faninsar_source", None)
        if source is not None:
            source._attrs["_faninsar_merged_bursts"] = True
        return cast("Self", _classify_array(result))


# Xarray's inherited Self contracts cannot express result downgrades after
# selection or arithmetic. The implementations deliberately return the safe
# base type when physical evidence no longer qualifies the original subtype.
class BurstRadarDataArray(BurstMixin, RadarDataArray):  # ty: ignore[incompatible-method-override]
    """A radar array carrying a qualified burst layout."""

    __slots__ = ()


class BurstGeoDataArray(BurstMixin, GeoDataArray):  # ty: ignore[incompatible-method-override]
    """A geographic array carrying a qualified burst layout."""

    __slots__ = ()


def _geographic_array_metadata(
    array: InSARDataArray, source: IndexedCollection
) -> xr.DataArray | None:
    """Attach the selected affine grid without reading raster samples."""
    from affine import Affine

    frame = source._frame
    if frame.crs is None or frame.transform is None:
        return None
    full = frame.pixel_coords()
    positions: list[tuple[int, int]] = []
    for dim in ("y", "x"):
        if dim not in array.coords or array.sizes[dim] == 0:
            return None
        labels = np.asarray(array.coords[dim].values)
        full_labels = np.asarray(full[dim])
        first = np.flatnonzero(np.isclose(full_labels, labels[0], rtol=0, atol=1e-9))
        if len(first) != 1:
            return None
        start = int(first[0])
        if len(labels) > 1:
            second = np.flatnonzero(
                np.isclose(full_labels, labels[1], rtol=0, atol=1e-9)
            )
            if len(second) != 1:
                return None
            step = int(second[0]) - start
        else:
            step = 1
        indices = start + step * np.arange(len(labels))
        if (
            step == 0
            or np.any(indices < 0)
            or np.any(indices >= len(full_labels))
            or not np.allclose(full_labels[indices], labels, rtol=0, atol=1e-9)
        ):
            return None
        positions.append((start, step))
    (row, row_step), (col, col_step) = positions
    transform = (
        Affine(*frame.transform[:6])
        * Affine.translation(col + (1 - col_step) / 2, row + (1 - row_step) / 2)
        * Affine.scale(col_step, row_step)
    )
    plain = xr.DataArray(
        array.variable.copy(deep=False),
        dict(array._coords),
        name=array.name,
        indexes=dict(array._indexes),
        fastpath=True,
    )
    plain.rio.write_crs(frame.crs, inplace=True)
    return plain.rio.write_transform(transform, inplace=True)


def _classify_array(array: InSARDataArray) -> InSARDataArray:
    """Return the concrete class justified by the current physical evidence."""
    source = getattr(array, "_faninsar_source", None)
    support = getattr(array, "_faninsar_support", None)
    spatial = {"y", "x"}.issubset(array.dims) and all(
        size > 0 for size in array.sizes.values()
    )
    valid = (
        source is not None and support is not None and _qualified_labels(array, source)
    )
    if valid and not _orthogonal_selection(array.to_dataset(name=str(array.name))):
        valid = False
    radar = (
        spatial
        and valid
        and source is not None
        and source._frame.domain == "radar"
        and source._frame.crs is None
    )
    aligned_support = (
        support is not None
        and support.dtype.kind == "b"
        and support.dims == array.dims
        and support.shape == array.shape
        and all(
            dim in array.coords
            and dim in support.coords
            and array.coords[dim].variable.equals(support.coords[dim].variable)
            for dim in array.dims
        )
    )
    geo_array = (
        _geographic_array_metadata(array, source)
        if spatial and valid and source is not None and source._frame.domain != "radar"
        else None
    )
    geographic = spatial and (
        geo_array is not None
        or (source is None and array.rio.crs is not None and aligned_support)
    )
    burst = valid and _has_scientific_capability(array, "merge_bursts")
    target = (
        (BurstRadarDataArray if burst else RadarDataArray)
        if radar
        else (
            (BurstGeoDataArray if burst else GeoDataArray)
            if geographic
            else InSARDataArray
        )
    )
    if type(array) is target and geo_array is None:
        return array
    classified = geo_array if geo_array is not None else array
    result = target(
        classified.variable,
        classified._coords,
        name=classified.name,
        indexes=classified._indexes,
        fastpath=True,
    )
    result._faninsar_source = source if valid else None
    result._faninsar_support = support
    return result


# Compatibility for existing internal consumers.
_ProductDataArray = InSARDataArray


def _managed_boolean_array(array: xr.DataArray) -> InSARDataArray:
    """Expose boolean values without treating false as missing support."""
    coords = {
        name: coord for name, coord in array._coords.items() if name != "valid_region"
    }
    raw = xr.DataArray(
        array.variable.copy(deep=False),
        coords,
        name=array.name,
        indexes=array._indexes,
        fastpath=True,
    )
    raw.attrs = {**raw.attrs, "faninsar:role": "mask"}
    raw.attrs.pop("faninsar:valid_mask", None)
    return InSARDataArray.from_array(raw)


def _validate_array_support(array: xr.DataArray, support: xr.DataArray) -> None:
    """Validate boolean support against the dimensions and labels of an array."""
    if support.dtype.kind != "b":
        reject_invalid_state("validity support must be boolean")
    if not set(support.dims).issubset(array.dims) or any(
        support.sizes[dim] != array.sizes[dim] for dim in support.dims
    ):
        reject_invalid_state("validity support dimensions must match the array")
    for dim in support.dims:
        if (
            dim in support.coords
            and dim in array.coords
            and not support.coords[dim].variable.equals(array.coords[dim].variable)
        ):
            reject_invalid_state("validity support coordinates must match the array")


def _managed_metadata_dataset(dataset: xr.Dataset) -> xr.Dataset:
    """Wrap detached metadata without assigning product capabilities."""
    from faninsar.plotting.viewer.managed import MetadataDataset

    copied = dataset.copy(deep=False)
    return MetadataDataset._construct_direct(
        copied._variables,
        copied._coord_names,
        copied._dims,
        copied._attrs,
        copied._indexes,
        copied._encoding,
    )


def _select_support(
    owner: xr.Dataset | xr.DataArray,
    support: xr.DataArray,
    operation: str,
    indexers: Mapping[Any, Any],
    options: Mapping[str, Any],
) -> xr.DataArray:
    """Apply the same resolved pair rows to independent support arrays."""
    combined = {
        key: value
        for key, value in indexers.items()
        if key in support.dims or key in support.coords
    }
    if operation == "sel" and "pairs" in combined:
        index = owner.xindexes.get("pairs")
        if isinstance(index, BoundPairs):
            position = index.sel({"pairs": combined.pop("pairs")}).dim_indexers.get(
                "pairs"
            )
            if position is not None:
                support = support.isel(pairs=position, drop=options.get("drop", False))
    return getattr(support, operation)(combined, **options)


def _select_supports(
    dataset: _ProductDataset,
    operation: str,
    indexers: Mapping[Any, Any] | None,
    extra: Mapping[Any, Any],
    **options: Any,
) -> dict[str, xr.DataArray]:
    """Apply Dataset indexers to independently carried variable supports."""
    combined = dict(indexers or {})
    combined.update(extra)
    return {
        name: _select_support(dataset, support, operation, combined, options)
        for name, support in getattr(dataset, "_faninsar_supports", {}).items()
    }


def _shared_dataset_support(
    dataset: xr.Dataset, array: xr.DataArray
) -> xr.DataArray | None:
    """Return a compatible shared mask without expanding or loading its values."""
    if getattr(dataset, "_faninsar_look_leaves", None) is not None:
        # Inventory variables are object references, not a common raster grid.
        return None
    name = "valid_region" if "valid_region" in dataset.coords else "valid_mask"
    if array.name == name or name not in dataset.variables:
        return None
    mask = dataset.variables[name]
    from faninsar.core.dataset_reductions import _is_reduced_mask

    if mask.dtype.kind != "b" and _is_reduced_mask(dataset, name):
        return None
    if not set(mask.dims).issubset(array.dims):
        return None
    if any(mask.sizes[dim] != array.sizes[dim] for dim in mask.dims):
        return None
    if mask.dtype.kind != "b":
        reject_invalid_state("shared validity support must be boolean")
    return xr.DataArray(
        mask, {dim: array.coords[dim] for dim in mask.dims if dim in array.coords}
    )


class _ProductDataset(DatasetViewerMixin, FanInSARDisplayMixin, xr.Dataset):
    """Native Dataset with typed variables and optional selection evidence."""

    __slots__ = (
        "_faninsar_binding",
        "_faninsar_full_view",
        "_faninsar_reduced_masks",
        "_faninsar_session",
        "_faninsar_source",
        "_faninsar_supports",
        "_faninsar_view_evidence",
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Normalize observation-dependent regions supplied to public construction."""
        super().__init__(*args, **kwargs)
        region = self._variables.get("valid_region")
        if (
            region is not None
            and region.dtype.kind == "b"
            and (
                "valid_region" not in self._coord_names
                or bool(set(region.dims) - {"y", "x", "pixels"})
            )
        ):
            normalized = _ProductDataset.from_dataset(self)
            self._variables = normalized._variables
            self._coord_names = normalized._coord_names
            self._dims = normalized._dims
            self._attrs = normalized._attrs
            self._indexes = normalized._indexes
            self._encoding = normalized._encoding
            self._faninsar_source = getattr(normalized, "_faninsar_source", None)
            self._faninsar_supports = getattr(normalized, "_faninsar_supports", {})

    @property
    def default(self) -> Self:
        """Return a complete bound default leaf for group compatibility."""
        from faninsar.stack.product_groups import _is_bound_default

        if _is_bound_default(self):
            return self
        name = "default"
        raise AttributeError(name)

    def add_variable(
        self,
        name: str,
        data: xr.DataArray | None = None,
        *,
        like: xr.DataArray | None = None,
        schema: xr.DataArray | None = None,
        role: Any = None,
    ) -> Any:
        """Publish a variable on this complete bound product."""
        from faninsar.stack.product_groups import add_variable

        return add_variable(self, name, data, like=like, schema=schema, role=role)

    def _available(self, variable: str | None) -> xr.DataArray:
        """Return source inventory aligned with the current observation labels."""
        source = getattr(self, "_faninsar_source", None) or _source_view(self)
        if source is None or not _qualified_labels(self, source):
            reject_invalid_state("availability requires a qualified physical source")
        if source._family == "scene":
            known = set(_scene_specs()) | set(_SCENE_GEOMETRY_NAMES)
            name = "slc" if variable is None else variable
        else:
            optional = {
                "coherence",
                "unwrapped_phase",
                "connected_components",
                "complex_ion",
                "wrapped_ion",
                "amplitude_ion",
                "unwrapped_ion",
                "connected_components_ion",
            }
            known = set(_ifg_specs(optional)) | set(source._availability)
            name = variable
        if name not in known:
            logger.error("unknown availability variable: %r", name)
            raise KeyError(name)
        presence = source._availability.get(name, {})
        labels_per_axis = []
        for position, axis in enumerate(source._obs_dims):
            labels = source._dataset_axis_labels(source._dataset, axis)
            if labels is None:
                labels = list(dict.fromkeys(key[position] for key in source._obs_keys))
            labels_per_axis.append(labels)
        shape = tuple(len(labels) for labels in labels_per_axis)
        values = np.zeros(shape, dtype=bool)
        for positions in itertools.product(*(range(size) for size in shape)):
            key = tuple(labels_per_axis[i][pos] for i, pos in enumerate(positions))
            values[positions] = presence.get(key, presence.get(())) is not None
        coords: dict[str, Any] = {}
        for axis, labels in zip(source._obs_dims, labels_per_axis, strict=True):
            if axis == _DATE_AXIS:
                coords[axis] = (
                    axis,
                    np.asarray(
                        [_datetime64(str(v)) for v in labels], dtype="datetime64[ns]"
                    ),
                )
            elif axis == _BURST_AXIS:
                coords[axis] = (axis, [str(item[1]) for item in labels])
                coords["subswath"] = (axis, [str(item[0]) for item in labels])
            else:
                coords[axis] = (axis, labels)
        result = xr.DataArray(values, dims=source._obs_dims, coords=coords)
        if _BURST_AXIS in result.dims and "burst_id" in self.dims:
            result = result.sel(subswath=self.coords["subswath"].item())
        elif _BURST_AXIS in result.dims and "subswath" in self.dims:
            result = result.sel(burst_id=self.coords["burst_id"].item())
        for axis in source._obs_dims:
            if axis in result.dims and axis not in self.dims:
                if axis == _BURST_AXIS and ({"burst_id", "subswath"} & set(self.dims)):
                    continue
                if result.sizes[axis] == 1:
                    result = result.isel({axis: 0}, drop=axis not in self.coords)
        result.name = "available" if variable is None else f"available_{variable}"
        return _managed_boolean_array(result)

    def __getattribute__(self, name: str) -> Any:
        if name in {"merge_bursts", "geocode"} and not _has_scientific_capability(
            self, name
        ):
            raise AttributeError(name)
        return super().__getattribute__(name)

    def __dir__(self) -> list[str]:
        """List only currently available scientific operations."""
        return [
            name
            for name in super().__dir__()
            if name not in {"merge_bursts", "geocode"}
            or _has_scientific_capability(self, name)
        ]

    if TYPE_CHECKING:
        fis: FanInSARDatasetAccessor

    @classmethod
    def from_dataset(
        cls,
        dataset: xr.Dataset,
        *,
        source: IndexedCollection | None = None,
        supports: Mapping[str, xr.DataArray] | None = None,
        valid_region: xr.DataArray | None = None,
    ) -> Self:
        """Expose native variables and indexes through the typed Dataset.

        Parameters
        ----------
        dataset : xarray.Dataset
            Native dataset whose labels and metadata are detached from the
            caller while sharing its lazy raster graph.
        source : IndexedCollection, optional
            Proven reader selection when the caller already holds it.
        supports : mapping of str to xarray.DataArray, optional
            Effective per-variable validity on the current grid.
        valid_region : xarray.DataArray, optional
            Shared boolean region on a subset of detached dataset dimensions.
            Qualified physical datasets cannot replace their source region.

        Returns
        -------
        Self
            Native xarray product Dataset.

        """
        if source is None:
            source = _source_view(dataset)
        if source is not None and valid_region is not None:
            reject_invalid_state("explicit valid_region requires a detached dataset")
        copied = _plain_dataset(dataset, deep=True)
        if (
            "valid_region" in copied.data_vars
            and copied["valid_region"].dtype.kind == "b"
        ):
            copied = copied.set_coords("valid_region")
        if valid_region is not None:
            if valid_region.dtype.kind != "b" or not set(valid_region.dims).issubset(
                copied.dims
            ):
                reject_invalid_state(
                    "valid_region must be boolean on dataset dimensions"
                )
            for dim in valid_region.dims:
                if valid_region.sizes[dim] != copied.sizes[dim] or (
                    dim in valid_region.coords
                    and dim in copied.coords
                    and not valid_region.coords[dim].variable.equals(
                        copied.coords[dim].variable
                    )
                ):
                    reject_invalid_state("valid_region labels must match the dataset")
            copied = copied.assign_coords(valid_region=valid_region.variable)
        effective_supports = dict(supports or {})
        if source is None:
            for name in copied.data_vars:
                array = copied[name]
                support = effective_supports.get(name)
                reference = array.attrs.get("faninsar:valid_mask")
                if support is None and isinstance(reference, str) and reference:
                    support = copied.coords.get(reference)
                if support is None and reference is None:
                    support = _shared_dataset_support(copied, array)
                if support is not None:
                    _validate_array_support(array, support)
                    effective_supports[str(name)] = support
                    if array.dtype.kind in "fc":
                        masked = array.where(support)
                        masked.attrs = dict(array.attrs)
                        copied[name] = masked
        if (
            source is None
            and "valid_mask" in copied.variables
            and "valid_mask" not in (supports or {})
        ):
            legacy = copied["valid_mask"]
            if legacy.dtype.kind == "b":
                from faninsar.core.xarray_support import _same_support

                common = all(
                    _same_support(legacy, support)
                    for name, support in effective_supports.items()
                    if name != "valid_mask"
                ) and all(
                    array.attrs.get("faninsar:valid_mask") in (None, "valid_mask")
                    for name, array in copied.data_vars.items()
                    if name != "valid_mask"
                )
                if common and "valid_region" not in copied.coords:
                    copied = copied.assign_coords(valid_region=legacy.variable)
                copied = copied.drop_vars("valid_mask")
                effective_supports.pop("valid_mask", None)
                for name in copied.data_vars:
                    if copied[name].attrs.get("faninsar:valid_mask") == "valid_mask":
                        copied[name].attrs.pop("faninsar:valid_mask")
        if "valid_region" in copied.coords:
            from faninsar.core.xarray_support import spatial_valid_region

            region = spatial_valid_region(copied.coords["valid_region"].variable)
            copied = copied.drop_vars("valid_region")
            if region is not None:
                copied = copied.assign_coords(valid_region=region)
        if cls.__name__ == "InterferogramDataset":
            copied = decode_product_indexes(copied)
        result = cls._construct_direct(
            copied._variables,
            copied._coord_names,
            copied._dims,
            copied._attrs,
            copied._indexes,
            copied._encoding,
        )
        result._faninsar_source = source
        result._faninsar_supports = effective_supports
        for name, support in result._faninsar_supports.items():
            if name not in result.data_vars:
                reject_invalid_state(f"validity support variable {name!r} is absent")
            _validate_array_support(
                super(_ProductDataset, result).__getitem__(name), support
            )
        return cast("Self", _classify_dataset(result))

    @overload
    def __getitem__(
        self,
        key: Literal[
            "slc",
            "amplitude",
            "intensity",
            "phase",
            "complex",
            "wrapped_phase",
            "unwrapped_phase",
            "coherence",
            "connected_components",
        ],
    ) -> InSARDataArray: ...

    @overload
    def __getitem__(self, key: Any) -> Any: ...

    def __getitem__(self, key: Any) -> Any:
        """Select a native variable or variable subset."""
        return self._getitem_with_support_cache(key, None)

    def _getitem_with_support_cache(
        self, key: Any, cache: dict[tuple[Any, ...], xr.DataArray] | None
    ) -> Any:
        """Select a variable, optionally reusing conversion-local support."""
        result = super().__getitem__(key)
        if (
            isinstance(key, str)
            and key in self._coord_names
            and isinstance(result, xr.DataArray)
        ):
            return InSARDataArray.from_array(result)
        if (
            isinstance(result, xr.DataArray)
            and isinstance(key, str)
            and key in self.data_vars
        ):
            source = getattr(self, "_faninsar_source", None)
            if source is None:
                source = _source_view(self)
            elif not _qualified_labels(self, source):
                source = None
            support = getattr(self, "_faninsar_supports", {}).get(key)
            if support is None and source is not None:
                support = _array_support(source, key, result, cache)
            if support is None and source is None:
                reference = result.attrs.get("faninsar:valid_mask")
                if isinstance(reference, str) and reference:
                    support = result.coords.get(reference)
                elif reference is None:
                    support = _shared_dataset_support(self, result)
            if support is not None and "valid_region" in support.coords:
                support = support.drop_vars("valid_region")
            if (
                support is not None
                and support.dims == result.dims
                and support.shape == result.shape
            ):
                # Rebind matching labels to the product's actual indexes. Masks
                # may arrive with pandas indexes while the product has domain indexes.
                matching = all(
                    (dim not in result.coords and dim not in support.coords)
                    or (
                        dim in result.coords
                        and dim in support.coords
                        and result.coords[dim].variable.equals(
                            support.coords[dim].variable
                        )
                    )
                    for dim in result.dims
                )
                matching = matching and all(
                    name in result.coords
                    and coordinate.variable.equals(result.coords[name].variable)
                    for name, coordinate in support.coords.items()
                )
                if matching:
                    support = xr.DataArray(
                        support.variable,
                        result._coords,
                        name=support.name,
                        indexes=result._indexes,
                        fastpath=True,
                    )
            return bind_array(
                _ProductDataArray.from_array(
                    result, source=source, support=support, _already_decoded=True
                ),
                self,
                key,
            )
        if isinstance(result, _ProductDataset):
            from faninsar.core.dataset_reductions import _carry_reduced_masks

            _carry_reduced_masks(self, result)
            source = _source_view(self)
            result._faninsar_supports = {
                name: support
                for name, support in getattr(self, "_faninsar_supports", {}).items()
                if name in result.data_vars
            }
            if (
                source is None
                and getattr(self, "_faninsar_source", None) is None
                and "valid_mask" in self.data_vars
                and "valid_mask" not in result.variables
            ):
                for name in result.data_vars:
                    if name not in result._faninsar_supports:
                        support = _shared_dataset_support(self, result[name])
                        if support is not None:
                            result._faninsar_supports[str(name)] = support
            if source is not None:
                result._faninsar_source = source._view(_plain_dataset(result))
        return result

    def drop_vars(self, names: Any, *, errors: str = "raise") -> Self:
        """Drop variables while preserving remaining variable supports."""
        result = super().drop_vars(names, errors=errors)
        source = getattr(self, "_faninsar_source", None)
        if source is not None:
            source = source._view(_plain_dataset(result))
        supports = {
            name: value
            for name, value in getattr(self, "_faninsar_supports", {}).items()
            if name in result.data_vars
        }
        return type(self).from_dataset(result, source=source, supports=supports)

    def sel(
        self,
        indexers: Mapping[Any, Any] | None = None,
        method: str | None = None,
        tolerance: Any = None,
        drop: bool = False,
        **indexers_kwargs: Any,
    ) -> Self:
        """Select labels with xarray semantics and retain scalar evidence."""
        _reject_retired_aliases(indexers or {})
        _reject_retired_aliases(indexers_kwargs)
        source = getattr(self, "_faninsar_source", None)
        if source is None:
            source = _source_view(self)
        elif not _qualified_labels(self, source):
            source = None
        selected = super().sel(
            indexers, method=method, tolerance=tolerance, drop=drop, **indexers_kwargs
        )
        selected._faninsar_source = None
        if source is not None and _orthogonal_selection(selected):
            probe = (
                super().sel(
                    indexers, method=method, tolerance=tolerance, **indexers_kwargs
                )
                if drop
                else selected
            )
            selected._faninsar_source = source._from_selected(
                _plain_dataset(selected), _plain_dataset(probe)
            )
        selected._faninsar_session = getattr(self, "_faninsar_session", None)
        from faninsar.core.dataset_reductions import _carry_reduced_masks

        _carry_reduced_masks(self, selected)
        remember_view(selected, trusted_full_view(self))
        selected._faninsar_supports = _select_supports(
            self,
            "sel",
            indexers,
            indexers_kwargs,
            drop=drop,
            method=method,
            tolerance=tolerance,
        )
        return cast("Self", _classify_dataset(selected))

    def isel(
        self,
        indexers: Mapping[Any, Any] | None = None,
        drop: bool = False,
        missing_dims: str = "raise",
        **indexers_kwargs: Any,
    ) -> Self:
        """Select positions with xarray semantics and retain scalar evidence."""
        _reject_retired_aliases(indexers or {})
        _reject_retired_aliases(indexers_kwargs)
        combined = dict(indexers or {})
        combined.update(indexers_kwargs)
        indexers = combined
        indexers_kwargs = {}
        source = getattr(self, "_faninsar_source", None)
        if source is None:
            source = _source_view(self)
        elif not _qualified_labels(self, source):
            source = None
        selected = super().isel(
            indexers, drop=drop, missing_dims=missing_dims, **indexers_kwargs
        )
        selected._faninsar_source = None
        if source is not None and _orthogonal_selection(selected):
            probe = (
                super().isel(indexers, missing_dims=missing_dims, **indexers_kwargs)
                if drop
                else selected
            )
            selected._faninsar_source = source._from_selected(
                _plain_dataset(selected), _plain_dataset(probe)
            )
        selected._faninsar_session = getattr(self, "_faninsar_session", None)
        from faninsar.core.dataset_reductions import _carry_reduced_masks

        _carry_reduced_masks(self, selected)
        remember_view(selected, trusted_full_view(self))
        selected._faninsar_supports = _select_supports(
            self,
            "isel",
            indexers,
            indexers_kwargs,
            drop=drop,
            missing_dims=missing_dims,
        )
        return cast("Self", _classify_dataset(selected))

    def to_dataarray(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Convert variables to a managed DataArray."""
        return InSARDataArray.from_array(super().to_dataarray(*args, **kwargs))

    def to_array(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Convert variables to a managed DataArray."""
        return self.to_dataarray(*args, **kwargs)

    def to_xarray(self) -> xr.Dataset:
        """Return a native base Dataset over the same lazy values."""
        from faninsar.core.xarray_support import native_dataset_with_supports

        cache: dict[tuple[Any, ...], xr.DataArray] = {}
        supports = {
            str(name): getattr(
                self._getitem_with_support_cache(name, cache),
                "_faninsar_support",
                None,
            )
            for name in self.data_vars
            if name != "valid_mask"
        }
        source = _source_view(self)
        decoded_names = {
            str(name)
            for name in self.data_vars
            if source is not None
            and str(name) in source._sources
            and str(name)
            in {
                "slc",
                "complex",
                "complex_ion",
                "amplitude",
                "intensity",
                "phase",
                "wrapped_phase",
                "amplitude_ion",
                "wrapped_ion",
                "coherence",
                "unwrapped_phase",
                "unwrapped_ion",
            }
            and str(name) not in getattr(self, "_faninsar_supports", {})
            and self[name].dtype.kind in "fc"
            and _indexed_array(self[name].data, str(name)) is not None
        }
        return native_dataset_with_supports(
            _plain_dataset(self, deep=False), supports, already_decoded=decoded_names
        )

    def compute(self, **kwargs: Any) -> Self:
        """Compute dataset values and external per-variable support together."""
        import dask

        supports = dict(getattr(self, "_faninsar_supports", {}))
        if getattr(self, "_faninsar_source", None) is not None:
            for name in self.data_vars:
                if name not in supports:
                    support = getattr(self[name], "_faninsar_support", None)
                    if support is not None:
                        supports[str(name)] = support
        names = list(supports)
        from faninsar.core.xarray_support import _same_support

        shared_names = {}
        for coord_name in ("valid_region", "valid_mask"):
            if coord_name not in self.variables:
                continue
            shared = xr.Dataset.__getitem__(self, coord_name)
            for name, support in supports.items():
                if _same_support(shared, support):
                    shared_names[name] = coord_name
        computed = dask.compute(
            _plain_dataset(self, deep=False),
            *(supports[name] for name in names),
            **kwargs,
        )
        computed[0].load()
        for support in computed[1:]:
            support.load()
        native = computed[0]
        result = type(self)._construct_direct(
            native._variables,
            native._coord_names,
            native._dims,
            native._attrs,
            native._indexes,
            native._encoding,
        )
        result._faninsar_source = getattr(self, "_faninsar_source", None)
        from faninsar.core.dataset_reductions import _carry_reduced_masks

        _carry_reduced_masks(self, result)
        result._faninsar_supports = dict(zip(names, computed[1:], strict=True))
        for name, coord_name in shared_names.items():
            result._faninsar_supports[name] = xr.Dataset.__getitem__(result, coord_name)
        result = cast("Self", _classify_dataset(result))
        if isinstance(self, InterferogramDataset) and isinstance(
            result, InterferogramDataset
        ):
            leaves = getattr(self, "_faninsar_look_leaves", None)
            if leaves is not None:
                result._faninsar_look_leaves = leaves.copy()
                result._faninsar_look_variable_names = (
                    self._faninsar_look_variable_names
                )
                result._faninsar_inventory_pairs = self._faninsar_inventory_pairs
                result._faninsar_baseline_provider = self._faninsar_baseline_provider
            provider = getattr(self, "_faninsar_looks_provider", None)
            if provider is not None:
                result._faninsar_looks_provider = provider
                result._faninsar_looks_variables = self._faninsar_looks_variables.copy()
        result._faninsar_session = getattr(self, "_faninsar_session", None)
        remember_view(result, trusted_full_view(self))
        return result

    def load(self, **kwargs: Any) -> Self:
        """Load dataset values and their external supports in place."""
        computed = self.compute(**kwargs)
        self._variables = computed._variables
        self._indexes = computed._indexes
        self._faninsar_supports = computed._faninsar_supports
        return self

    def _binary_op(
        self, other: Any, f: Any, reflexive: bool = False, join: Any = None
    ) -> Self:
        raw = super()._binary_op(other, f, reflexive=reflexive, join=join)
        supports: dict[str, xr.DataArray] = {}
        source = _source_view(self) or getattr(self, "_faninsar_source", None)
        for name in raw.data_vars:
            raw[name].attrs = dict(raw[name].attrs)
            raw[name].attrs.pop("faninsar:role", None)
            if name not in self.data_vars:
                source = None
                continue
            right = (
                other[name]
                if isinstance(other, xr.Dataset) and name in other.data_vars
                else other
            )
            current = self[name]._binary_op(right, f, reflexive)
            support = getattr(current, "_faninsar_support", None)
            if support is not None:
                supports[str(name)] = support
            if getattr(current, "_faninsar_source", None) is None:
                source = None
        return type(self).from_dataset(raw, source=source, supports=supports)

    def where(
        self, cond: Any, other: Any = xr.core.dtypes.NA, drop: bool = False
    ) -> Self:
        """Apply native Dataset masking while retaining variable supports."""
        condition = cond(self) if callable(cond) else cond
        replacement = other(self) if callable(other) else other
        raw = super().where(condition, other=replacement, drop=drop)
        supports: dict[str, xr.DataArray] = {}
        for name in raw.data_vars:
            if name not in self.data_vars:
                continue
            mask = condition[name] if isinstance(condition, xr.Dataset) else condition
            support = getattr(self[name], "_faninsar_support", None)
            if support is not None:
                support, variable = xr.align(support, raw[name], join="inner")
                if isinstance(mask, xr.DataArray):
                    mask, _ = xr.align(mask, variable, join="inner")
                if support.dtype.kind != "b":
                    reject_invalid_state("validity support must be boolean")
                truth = (
                    mask.astype(bool)
                    if hasattr(mask, "astype")
                    else np.asarray(mask, dtype=bool)
                )
                supports[str(name)] = support & truth
        source = _source_view(self) or getattr(self, "_faninsar_source", None)
        if drop and source is not None:
            selected = _plain_dataset(raw)
            source = source._from_selected(selected, selected)
        return type(self).from_dataset(raw, source=source, supports=supports)

    def to_cog(
        self,
        path: str | Path | None = None,
        *,
        mask: np.ndarray | None = None,
        overwrite: bool = False,
    ) -> CogExportReport:
        """Export current values and their selected validity support."""
        names = [name for name in self.data_vars if name != "valid_mask"]
        if getattr(self, "_faninsar_supports", {}) and len(names) == 1:
            return self[names[0]].to_cog(path=path, mask=mask, overwrite=overwrite)
        return self.fis.to_cog(path=path, mask=mask, overwrite=overwrite)

    @property
    def provenance(self) -> xr.Dataset:
        """Return the selection's source metadata using :attr:`fis`."""
        return _managed_metadata_dataset(self.fis.provenance)


class SceneDataset(_ProductDataset):
    """Lazy native xarray Dataset over committed scenes."""

    __slots__ = ()

    def available(self, variable: str | None = None) -> xr.DataArray:
        """Return observation inventory or availability of a scientific variable.

        Parameters
        ----------
        variable : str, optional
            Scientific variable to query. If omitted, query scene inventory.

        Returns
        -------
        InSARDataArray
            Managed boolean availability on the selected observation axes.

        Raises
        ------
        KeyError
            If the variable is not recognized.

        """
        return self._available(variable)

    if TYPE_CHECKING:
        dates: xr.DataArray
        bursts: xr.DataArray
        slc: InSARDataArray
        amplitude: InSARDataArray
        intensity: InSARDataArray
        phase: InSARDataArray

    def form_interferograms(
        self,
        *,
        phase: str = "slc",
        amplitude: xr.DataArray | None = None,
        **kwargs: Any,
    ) -> Any:
        """Form interferograms from a selected scene variable and support."""
        from faninsar.processing.interferometry._leaf import form_leaf

        array = self[phase]
        if array.role == VariableRole.CIRCULAR_PHASE and amplitude is None:
            amplitude = self["amplitude"]
        return form_leaf(array, amplitude=amplitude, **kwargs)

    @property
    def acquisitions(self) -> Acquisitions:
        """Return the selected physical inputs using :attr:`fis`."""
        return self.fis.acquisitions


@dataclass(frozen=True, repr=False)
class _GridRasterReference:
    """Reference a real lazy raster on one independent grid."""

    _leaf: InterferogramDataset
    _name: str

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        """Keep shared grid references when xarray copies metadata."""
        return self

    def __repr__(self) -> str:
        return "<grid raster>"


class _LookInventoryArray(ArrayViewerMixin, FanInSARDisplayMixin, xr.DataArray):
    """Object-valued references whose selection resolves an independent grid."""

    __slots__ = ("_faninsar_inventory",)

    @classmethod
    def from_inventory(
        cls, array: xr.DataArray, inventory: InterferogramDataset
    ) -> Self:
        """Bind a reference array to the inventory that owns its grids."""
        result = cls(
            array.variable,
            array._coords,
            name=array.name,
            indexes=array._indexes,
            fastpath=True,
        )
        result._faninsar_inventory = inventory
        return result

    def sel(self, indexers: Any = None, **kwargs: Any) -> xr.DataArray:
        """Select inventory labels and resolve scalar looks to a real raster."""
        selected = self._faninsar_inventory.sel(indexers, **kwargs)
        return selected[self.name]

    def isel(self, indexers: Any = None, **kwargs: Any) -> xr.DataArray:
        """Select inventory positions and resolve scalar looks to a real raster."""
        selected = self._faninsar_inventory.isel(indexers, **kwargs)
        return selected[self.name]

    def mean(self, dim: Any = None, **kwargs: Any) -> Self:
        """Reject averaging independent-grid references.

        Raises
        ------
        ValueError
            If the array holds inventory references instead of raster samples.
            Select a scalar look before averaging.

        """
        inventory = getattr(self, "_faninsar_inventory", None)
        if inventory is None:
            return super().mean(dim=dim, **kwargs)
        looks = [tuple(coerce_looks(value)) for value in self.coords["looks"].values]
        leaves = inventory._faninsar_look_leaves
        available = [look for look in looks if self.name in leaves[coerce_looks(look)]]
        message = f"Available looks (range, azimuth): {looks}. "
        if available:
            message += (
                f"Select one grid with .sel(looks={available[0]}) before "
                f"computing the mean of {self.name!r}."
            )
        else:
            message += f"{self.name!r} is absent from all selected grids."
        logger.error(message)
        raise ValueError(message)

    def copy(self, deep: bool = True, data: Any = None) -> xr.DataArray:
        """Copy references, retaining selection binding only for unchanged data."""
        array = xr.DataArray(
            self.variable,
            self._coords,
            name=self.name,
            indexes=self._indexes,
            fastpath=True,
        ).copy(deep=deep, data=data)
        if data is not None:
            return array
        return _LookInventoryArray.from_inventory(array, self._faninsar_inventory)

    def rename(self, new_name_or_name_dict: Any = None, **names: Any) -> xr.DataArray:
        """Rename as a plain reference array when identity has changed."""
        array = xr.DataArray(
            self.variable,
            self._coords,
            name=self.name,
            indexes=self._indexes,
            fastpath=True,
        )
        return array.rename(new_name_or_name_dict, **names)


class InterferogramDataset(_ProductDataset):
    """Lazy native xarray Dataset over committed interferograms."""

    __slots__ = (
        "_faninsar_baseline_provider",
        "_faninsar_inventory_pairs",
        "_faninsar_look_leaves",
        "_faninsar_look_variable_names",
        "_faninsar_looks_provider",
        "_faninsar_looks_variables",
    )

    def _getitem_with_support_cache(
        self, key: Any, cache: dict[tuple[Any, ...], xr.DataArray] | None
    ) -> Any:
        """Return grid references on inventories and native rasters on leaves."""
        result = super()._getitem_with_support_cache(key, cache)
        leaves = getattr(self, "_faninsar_look_leaves", None)
        if isinstance(key, str) and key in self.data_vars and leaves is not None:
            return _LookInventoryArray.from_inventory(result, self)
        if isinstance(result, InterferogramDataset) and leaves is not None:
            names = set(result.data_vars)
            result._faninsar_look_leaves = {
                look: leaf[[name for name in leaf.data_vars if name in names]]
                for look, leaf in leaves.items()
            }
            result._faninsar_look_variable_names = self._faninsar_look_variable_names
            result._faninsar_inventory_pairs = self._faninsar_inventory_pairs
            result._faninsar_baseline_provider = self._faninsar_baseline_provider
        return result

    def copy(self, deep: bool = False, data: Any = None) -> Self:
        """Copy the inventory and retain unchanged independent-grid references."""
        result = super().copy(deep=deep, data=data)
        leaves = getattr(self, "_faninsar_look_leaves", None)
        if leaves is not None and data is None:
            result._faninsar_look_leaves = leaves.copy()
            result._faninsar_look_variable_names = self._faninsar_look_variable_names
            result._faninsar_inventory_pairs = self._faninsar_inventory_pairs
            result._faninsar_baseline_provider = self._faninsar_baseline_provider
        return result

    @classmethod
    def open(cls, path: str | Path, *, reader: Any, registry: Any = None) -> Self:
        """Open a standalone interferogram leaf through an explicit reader."""
        if registry is not None and not isinstance(reader, str):
            reject(
                "registry is valid only with a reader string", TypeError, logger=logger
            )
        if isinstance(reader, str):
            reader = (registry or cls.readers).resolve(reader)
        if isinstance(reader, type):
            try:
                reader = reader()
            except Exception as error:
                reject(
                    "could not construct reader",
                    RuntimeError,
                    cause=error,
                    logger=logger,
                )
        if not callable(getattr(reader, "read", None)):
            reject_invalid_state("reader must define a callable read method")
        result = reader.read(path)
        if not isinstance(result, cls):
            reject_invalid_state("reader must return an InterferogramDataset")
        return result

    readers = ReaderRegistry()
    from faninsar.interferograms.readers.netcdf import NetCDFInterferogramReader

    readers.register("netcdf", NetCDFInterferogramReader)

    def unwrap(self, **kwargs: Any) -> Any:
        """Unwrap selected interferograms using a supported spatial backend."""
        from faninsar.processing.interferometry._leaf import unwrap_leaf

        return unwrap_leaf(self, **kwargs)

    def invert_timeseries(self, **kwargs: Any) -> Any:
        """Invert the default unwrapped phase on this selected leaf."""
        return self["unwrapped_phase"].invert_timeseries(**kwargs)

    @property
    def baseline(self) -> Any:
        """Return measured baselines bound to this selection's pair graph."""
        from faninsar.core.pair import Pairs

        leaves = getattr(self, "_faninsar_look_leaves", None)
        if leaves is not None:
            pair_coord = self.coords.get("pairs")
            look_coord = self.coords.get("looks")
            if pair_coord is None or look_coord is None or look_coord.ndim != 1:
                reject_invalid_state("baselines require a qualified physical source")
            looks = [coerce_looks(value) for value in look_coord.values.tolist()]
            if len(set(looks)) != len(looks) or set(looks) != set(leaves):
                reject_invalid_state("baselines require a qualified physical source")
            labels = [str(value) for value in np.atleast_1d(pair_coord.values)]
            if tuple(labels) != getattr(self, "_faninsar_inventory_pairs", None):
                reject_invalid_state("baselines require a qualified physical source")
            baseline_provider = getattr(self, "_faninsar_baseline_provider", None)
            if baseline_provider is None:
                reject_invalid_state("baselines require a qualified physical source")
            pairs = self.xindexes.get("pairs")
            if not isinstance(pairs, Pairs):
                pairs = Pairs.from_names(labels)
            return baseline_provider._baseline_for_pairs(pairs)

        source = _source_view(self) or getattr(self, "_faninsar_source", None)
        if source is None or not _qualified_labels(self, source):
            reject_invalid_state("baselines require a qualified physical source")
        provider = source._provider
        if provider is None:
            reject_invalid_state("measured baselines are unavailable for this view")
        labels = source._dataset_axis_labels(_plain_dataset(self), _PAIR_AXIS)
        if labels is None:
            labels = list(dict.fromkeys(str(key[0]) for key in source._obs_keys))
        pairs = Pairs.from_names([str(label) for label in labels])
        if hasattr(provider, "_baseline_for_pairs"):
            return provider._baseline_for_pairs(pairs)
        baseline = getattr(provider, "baseline", None)
        if baseline is None:
            reject_invalid_state("measured baselines are unavailable for this view")
        return baseline.sel(pairs=pairs)

    def available(self, variable: str) -> xr.DataArray:
        """Return observation availability of a scientific variable.

        Parameters
        ----------
        variable : str
            Scientific variable to query.

        Returns
        -------
        InSARDataArray
            Managed boolean availability on the selected observation axes.

        Raises
        ------
        KeyError
            If the variable is not recognized.

        """
        leaves = getattr(self, "_faninsar_look_leaves", None)
        if leaves is not None:
            if variable not in self._faninsar_look_variable_names:
                logger.error("unknown availability variable: %r", variable)
                raise KeyError(variable)
            looks = [coerce_looks(value) for value in self.coords["looks"].values]
            pair_coord = self.coords["pairs"]
            pairs = np.atleast_1d(pair_coord.values).tolist()
            values = np.zeros((len(looks), len(pairs)), dtype=bool)
            for row, look in enumerate(looks):
                leaf = leaves[look]
                if variable not in leaf.data_vars:
                    continue
                source = getattr(leaf, "_faninsar_source", None) or _source_view(leaf)
                if source is None:
                    flags = np.ones(len(leaf.pairs), dtype=bool)
                else:
                    try:
                        available = leaf.available(variable)
                        for dim in tuple(available.dims):
                            if dim != "pairs":
                                available = available.any(dim)
                        flags = np.atleast_1d(available.values).astype(bool)
                    except (KeyError, ValueError):
                        flags = np.ones(len(leaf.pairs), dtype=bool)
                flags_by_pair = {}
                for label, flag in zip(leaf.pairs.names, flags, strict=True):
                    key = str(label)
                    flags_by_pair[key] = flags_by_pair.get(key, False) or bool(flag)
                values[row] = [flags_by_pair.get(str(pair), False) for pair in pairs]
            if pair_coord.ndim == 0:
                values = values[:, 0]
            dims = ("looks", "pairs") if pair_coord.ndim else ("looks",)
            return _managed_boolean_array(
                xr.DataArray(
                    values, dims=dims, coords=self.coords, name=f"available_{variable}"
                )
            )
        return self._available(variable)

    def _bind_looks_provider(self, provider: StackInterferogramCollection) -> None:
        """Bind switching to this view's unchanged variables and coordinates."""
        self._faninsar_looks_provider = provider
        self._faninsar_looks_variables = {
            name: (variable, variable._data)
            for name, variable in self._variables.items()
        }

    def _looks_provider(self) -> StackInterferogramCollection:
        """Return the provider for the current view when one is available."""
        provider = getattr(self, "_faninsar_looks_provider", None)
        if provider is None:
            source = getattr(self, "_faninsar_source", None) or _source_view(self)
            provider = source._provider if source is not None else None
        if provider is None:
            reject_invalid_state("looks are unavailable for this interferogram view")
        return provider

    @property
    def pairs(self) -> BoundPairs:
        """Return the selected scientific pair index."""
        return self.xindexes["pairs"]

    @property
    def looks(self) -> Look | Looks:
        """Return the scalar look or the ordered inventory identities."""
        index = self.xindexes.get("looks")
        if isinstance(index, BoundLooks):
            return index.values[0] if index.scalar else index
        return self._looks_provider().looks

    @property
    def available_looks(self) -> list[Look]:
        """Return range-first looks available to this view."""
        provider = getattr(self, "_faninsar_looks_provider", None)
        if provider is not None and self._catalog_unchanged():
            return provider.available_looks
        index = self.xindexes.get("looks")
        if isinstance(index, BoundLooks):
            return list(index.values)
        return self._looks_provider().available_looks

    def _catalog_unchanged(self) -> bool:
        """Check that a catalog capability still describes this exact view."""
        original = getattr(self, "_faninsar_looks_variables", {})
        return original.keys() == self._variables.keys() and all(
            self._variables[name] is variable and variable._data is data
            for name, (variable, data) in original.items()
        )

    def _select_catalog(
        self, operation: str, indexers: Mapping[Any, Any], **options: Any
    ) -> InterferogramDataset:
        """Resolve a fresh catalog look selector against all committed grids."""
        provider = self._faninsar_looks_provider
        if not self._catalog_unchanged():
            message = "catalog look selection requires an unchanged view"
            logger.error(message)
            raise ValueError(message)
        remaining = dict(indexers)
        looks = remaining.pop("looks")
        from faninsar.core.sar_tools import normalize_look_selection
        from faninsar.interferograms.readers._product_indexes import bind_look_index

        available = provider.available_looks
        scalar = isinstance(looks, int | np.integer) and not isinstance(looks, bool)
        if operation == "sel":
            normalized, scalar = normalize_look_selection(looks)
            if (
                options.get("method") is not None
                or options.get("tolerance") is not None
            ):
                message = "look selection supports exact labels only"
                logger.error(message)
                raise ValueError(message)
            look = normalized[0] if scalar else None
        else:
            look = available[looks] if scalar else None
        if scalar:
            if look not in available:
                logger.error("look is unavailable: %s", look)
                raise KeyError(look)
            if look == provider.looks and "pairs" in self.coords:
                leaf = self
            else:
                selected_provider = provider.sel(looks=look)
                leaf = _catalog_leaf(provider._stack, selected_provider)
            source = getattr(leaf, "_faninsar_source", None)
            supports = getattr(leaf, "_faninsar_supports", {})
            selected = InterferogramDataset.from_dataset(
                bind_look_index(leaf, [look], scalar=True),
                source=source,
                supports=supports,
            )
        else:
            inventory = build_stack_look_inventory(provider._stack, provider)
            selected = getattr(inventory, operation)({"looks": looks}, **options)
        if remaining:
            selected = getattr(selected, operation)(remaining, **options)
        return selected

    def _select_inventory(
        self, operation: str, indexers: Mapping[Any, Any] | None, **options: Any
    ) -> InterferogramDataset:
        """Select inventory metadata and bind scalar looks to their leaf."""
        leaves = self._faninsar_look_leaves
        pair_coord = self.coords.get("pairs")
        labels = (
            tuple(str(value) for value in np.atleast_1d(pair_coord.values))
            if pair_coord is not None
            else None
        )
        qualified_pairs = labels == getattr(self, "_faninsar_inventory_pairs", None)
        combined = dict(indexers or {})
        combined.update(
            {
                key: options.pop(key)
                for key in list(options)
                if key not in {"drop", "method", "tolerance", "missing_dims"}
            }
        )
        raw = _plain_dataset(self, deep=False)
        spatial = {
            key: combined.pop(key)
            for key in list(combined)
            if key not in raw.dims and key not in raw.coords
        }
        selected = getattr(raw, operation)(combined, **options)
        look_coord = selected.coords.get("looks")
        if look_coord is None:
            message = "look selection cannot discard its identity"
            logger.error(message)
            raise ValueError(message)
        if look_coord.ndim == 0:
            look = coerce_looks(look_coord.item())
            leaf = leaves[look]
            pair_coord = selected.coords.get("pairs")
            if pair_coord is not None:
                labels = np.atleast_1d(pair_coord.values).tolist()
                present = set(leaf.pairs.names.tolist())
                labels = [label for label in labels if label in present]
                if pair_coord.ndim == 0:
                    if not labels:
                        raise KeyError(pair_coord.item())
                    leaf = leaf.sel(pairs=labels[0])
                elif labels != leaf.pairs.names.tolist():
                    leaf = leaf.sel(pairs=labels)
            from faninsar.interferograms.readers._product_indexes import bind_look_index

            source = getattr(leaf, "_faninsar_source", None)
            supports = getattr(leaf, "_faninsar_supports", {})
            result = InterferogramDataset.from_dataset(
                bind_look_index(leaf, [look], scalar=True),
                source=source,
                supports=supports,
            )
            if spatial:
                result = getattr(result, operation)(spatial, **options)
            return result
        if spatial:
            # A multi-grid inventory has no shared spatial coordinate.
            getattr(raw, operation)(spatial, **options)
        requested = [coerce_looks(value) for value in look_coord.values.tolist()]
        if len(set(requested)) != len(requested):
            message = "look inventory requires unique look identities"
            logger.error(message)
            raise ValueError(message)
        for name in selected.data_vars:
            entries = selected[name].attrs.get("faninsar:grid_dtypes")
            if type(entries) is tuple and all(
                type(entry) is tuple
                and len(entry) == 2
                and all(type(value) is str for value in entry)
                for entry in entries
            ):
                labels = {str(look) for look in requested}
                attrs = dict(selected[name].attrs)
                attrs["faninsar:grid_dtypes"] = tuple(
                    entry for entry in entries if entry[0] in labels
                )
                selected[name] = selected[name].assign_attrs(attrs)
        result = _inventory_from_dataset(selected)
        result._faninsar_look_leaves = {look: leaves[look] for look in requested}
        result._faninsar_look_variable_names = self._faninsar_look_variable_names
        selected_pairs = selected.coords.get("pairs")
        result._faninsar_inventory_pairs = (
            tuple(str(value) for value in np.atleast_1d(selected_pairs.values))
            if selected_pairs is not None
            else None
        )
        result._faninsar_baseline_provider = (
            self._faninsar_baseline_provider if qualified_pairs else None
        )
        return result

    def isel(
        self,
        indexers: Mapping[Any, Any] | None = None,
        drop: bool = False,
        missing_dims: str = "raise",
        **indexers_kwargs: Any,
    ) -> Self:
        """Select inventory positions or raster positions on a single grid."""
        combined = dict(indexers or {})
        combined.update(indexers_kwargs)
        if (
            "looks" in combined
            and getattr(self, "_faninsar_looks_provider", None) is not None
        ):
            return cast(
                "Self",
                self._select_catalog(
                    "isel", combined, drop=drop, missing_dims=missing_dims
                ),
            )
        if getattr(self, "_faninsar_look_leaves", None) is not None:
            return cast(
                "Self",
                self._select_inventory(
                    "isel",
                    indexers,
                    drop=drop,
                    missing_dims=missing_dims,
                    **indexers_kwargs,
                ),
            )
        return super().isel(
            indexers, drop=drop, missing_dims=missing_dims, **indexers_kwargs
        )

    def sel(
        self,
        indexers: Mapping[Any, Any] | None = None,
        method: str | None = None,
        tolerance: Any = None,
        drop: bool = False,
        **indexers_kwargs: Any,
    ) -> Self:
        """Select labels, optionally choosing a committed independent looks grid.

        Look switching requires an unsliced Stack view; other selectors can be
        composed in the same call and retain native xarray selection semantics.
        """
        from xarray.core.utils import either_dict_or_kwargs

        combined = either_dict_or_kwargs(indexers, indexers_kwargs, "sel")
        if getattr(self, "_faninsar_look_leaves", None) is not None:
            return cast(
                "Self",
                self._select_inventory(
                    "sel", combined, method=method, tolerance=tolerance, drop=drop
                ),
            )
        if "looks" not in combined:
            return super().sel(
                indexers,
                method=method,
                tolerance=tolerance,
                drop=drop,
                **indexers_kwargs,
            )
        if getattr(self, "_faninsar_looks_provider", None) is not None:
            return cast(
                "Self",
                self._select_catalog(
                    "sel", combined, method=method, tolerance=tolerance, drop=drop
                ),
            )
        return super().sel(combined, method=method, tolerance=tolerance, drop=drop)

    if TYPE_CHECKING:
        bursts: xr.DataArray
        complex: InSARDataArray
        amplitude: InSARDataArray
        wrapped_phase: InSARDataArray
        unwrapped_phase: InSARDataArray
        coherence: InSARDataArray
        connected_components: InSARDataArray


def _inventory_from_dataset(dataset: xr.Dataset) -> InterferogramDataset:
    """Bind inventory metadata without copying broadcast reference storage."""
    copied = decode_product_indexes(dataset.copy(deep=False))
    result = InterferogramDataset._construct_direct(
        copied._variables,
        copied._coord_names,
        copied._dims,
        copied._attrs,
        copied._indexes,
        copied._encoding,
    )
    result._faninsar_source = None
    result._faninsar_supports = {}
    return result


def build_look_inventory(
    leaves: Mapping[Any, InterferogramDataset],
    *,
    _baseline_provider: StackInterferogramCollection | None = None,
) -> InterferogramDataset:
    """Build a metadata inventory of independently gridded interferograms.

    Parameters
    ----------
    leaves : mapping
        Range-first Look or tuple keys and typed interferogram leaves.

    Returns
    -------
    InterferogramDataset
        Indexed metadata with per-grid variable availability. Select a scalar
        look to access its independent raster grid.

    """
    from faninsar.interferograms.readers._product_indexes import bind_look_index

    normalized = {}
    for key, leaf in leaves.items():
        look = coerce_looks(key)
        if look in normalized:
            message = f"duplicate look identity: {look}"
            logger.error(message)
            raise ValueError(message)
        normalized[look] = leaf
    pairs = sorted(
        {str(name) for leaf in normalized.values() for name in leaf.pairs.names}
    )
    known_optional = {
        "coherence",
        "unwrapped_phase",
        "connected_components",
        "complex_ion",
        "wrapped_ion",
        "amplitude_ion",
        "unwrapped_ion",
        "connected_components_ion",
    }
    names = sorted(
        set(_ifg_specs(known_optional))
        | {str(name) for leaf in normalized.values() for name in leaf.data_vars}
    )
    actual_names = sorted(
        {str(name) for leaf in normalized.values() for name in leaf.data_vars}
    )
    references = {}
    for name in actual_names:
        values = np.empty(len(normalized), dtype=object)
        for index, leaf in enumerate(normalized.values()):
            values[index] = (
                _GridRasterReference(leaf, name) if name in leaf.data_vars else None
            )
        present = [
            (look, leaf._variables[name])
            for look, leaf in normalized.items()
            if name in leaf.data_vars
        ]
        attrs = dict(present[0][1].attrs)
        for _, array in present[1:]:
            attrs = {
                key: value
                for key, value in attrs.items()
                if key in array.attrs and np.array_equal(value, array.attrs[key])
            }
        attrs["faninsar:grid_dtypes"] = tuple(
            (str(look), str(array.dtype)) for look, array in present
        )
        attrs["faninsar:representation"] = (
            "Grid references; select one look for raster data. "
            "Use available(variable) for pair availability."
        )
        if all("pairs" in array.dims for _, array in present):
            values = np.broadcast_to(values[:, None], (len(normalized), len(pairs)))
            dims = ("looks", "pairs")
        else:
            dims = ("looks",)
        references[name] = xr.Variable(dims, values, attrs=attrs, fastpath=True)
    dataset = xr.Dataset(references, coords={"pairs": pairs})
    dataset = bind_look_index(dataset, list(normalized))
    result = _inventory_from_dataset(dataset)
    result._faninsar_look_leaves = normalized
    result._faninsar_look_variable_names = frozenset(names)
    result._faninsar_inventory_pairs = tuple(pairs)
    if _baseline_provider is None:
        from faninsar.interferograms.readers.stack import StackInterferogramCollection

        for leaf in normalized.values():
            source = _source_view(leaf) or getattr(leaf, "_faninsar_source", None)
            if source is None and not len(leaf.pairs):
                continue
            if source is None or not _qualified_labels(leaf, source):
                _baseline_provider = None
                break
            provider = source._provider
            if not isinstance(provider, StackInterferogramCollection) or (
                _baseline_provider is not None
                and _baseline_provider._stack is not provider._stack
            ):
                _baseline_provider = None
                break
            _baseline_provider = provider
    result._faninsar_baseline_provider = _baseline_provider
    return result


def _catalog_leaf(
    stack: Stack, provider: StackInterferogramCollection
) -> InterferogramDataset:
    """Open one catalog grid, representing absent planned rows explicitly."""
    leaf = cast(
        "InterferogramDataset",
        build_interferogram_collection(stack, provider).as_dataset(),
    )
    if "pairs" not in leaf.coords:
        leaf = InterferogramDataset.from_dataset(
            leaf.assign_coords(pairs=("pairs", np.array([], dtype=str)))
        )
    return leaf


def build_stack_look_inventory(
    stack: Stack,
    provider: StackInterferogramCollection,
    *,
    available: list[Look] | None = None,
) -> InterferogramDataset:
    """Discover committed independent grids and construct their inventory."""
    leaves = {}
    for look in provider.available_looks if available is None else available:
        selected = provider.sel(looks=look)
        leaves[look] = _catalog_leaf(stack, selected)
    return build_look_inventory(leaves, _baseline_provider=provider)


def selected_look_leaves(
    inventory: InterferogramDataset,
) -> dict[Look, InterferogramDataset]:
    """Return each grid constrained to the current inventory selection.

    The returned leaves are suitable for individual storage assets. Rebuild
    the multi-grid inventory with :func:`build_look_inventory` after reopening.

    Parameters
    ----------
    inventory : InterferogramDataset
        Dimensioned look inventory.

    Returns
    -------
    dict of Look to InterferogramDataset
        Scoped, independently gridded leaves in inventory order.

    Raises
    ------
    ValueError
        If the input is not a bound dimensioned inventory.

    """
    if (
        getattr(inventory, "_faninsar_look_leaves", None) is None
        or "looks" not in inventory.dims
    ):
        message = "expected a bound dimensioned look inventory"
        logger.error(message)
        raise ValueError(message)
    return {
        coerce_looks(value): inventory.sel(looks=coerce_looks(value))
        for value in inventory.coords["looks"].values.tolist()
    }


class RadarDataset:
    """Mixin for physically qualified radar product Datasets."""

    __slots__ = ()

    def geocode(self, *, grid: Any = None) -> Self:
        """Geocode selected spatial variables to the requested grid."""
        from faninsar.interferograms.readers._geocode_views import geocode_dataset

        return geocode_dataset(self, grid=grid)


class GeoDataset:
    """Mixin for physically qualified geographic product Datasets."""

    __slots__ = ()

    @property
    def geogrid(self) -> Any:
        """Return the selected geographic grid without reading raster samples."""
        for name in self.data_vars:
            array = self[name]
            if isinstance(array, GeoDataArray):
                return array.geogrid
        reject_invalid_state("geographic grid is unavailable for this selection")
        return None


class BurstDataset:
    """Mixin for a physically qualified burst Dataset."""

    __slots__ = ()

    def merge_bursts(self) -> xr.Dataset:
        """Merge current selected variables through the committed layout."""
        source = _source_view(self) or getattr(self, "_faninsar_source", None)
        if source is None or not _qualified_labels(self, source):
            reject_invalid_state("burst merge requires a qualified physical source")
        if source._burst_axis_size() == 0:
            return self
        unchanged = _source_view(self)
        if unchanged is not None and not hasattr(unchanged, "_pinned_layout"):
            merged_source = unchanged.merge_bursts()
            merged_source._attrs["_faninsar_merged_bursts"] = True
            return merged_source.as_dataset()
        variables: dict[str, xr.DataArray] = {}
        supports: dict[str, xr.DataArray] = {}
        for name in self.data_vars:
            merged = self[name].merge_bursts()
            variables[str(name)] = merged
            support = getattr(merged, "_faninsar_support", None)
            if support is not None:
                supports[str(name)] = support
        merged_source = source.merge_bursts()
        merged_source._attrs["_faninsar_merged_bursts"] = True
        attrs = dict(self.attrs)
        attrs["representation"] = "merged"
        dataset = xr.Dataset(variables, attrs=attrs)
        return type(self).from_dataset(dataset, source=merged_source, supports=supports)


class RadarSceneDataset(RadarDataset, SceneDataset):
    """A radar scene Dataset."""

    __slots__ = ()


class GeoSceneDataset(GeoDataset, SceneDataset):
    """A geographic scene Dataset."""

    __slots__ = ()


class BurstRadarSceneDataset(BurstDataset, RadarSceneDataset):
    """A radar scene Dataset with a qualified burst layout."""

    __slots__ = ()


class BurstGeoSceneDataset(BurstDataset, GeoSceneDataset):
    """A geographic scene Dataset with a qualified burst layout."""

    __slots__ = ()


class RadarInterferogramDataset(RadarDataset, InterferogramDataset):
    """A radar interferogram Dataset."""

    __slots__ = ()


class GeoInterferogramDataset(GeoDataset, InterferogramDataset):
    """A geographic interferogram Dataset."""

    __slots__ = ()


class BurstRadarInterferogramDataset(BurstDataset, RadarInterferogramDataset):
    """A radar interferogram Dataset with a qualified burst layout."""

    __slots__ = ()


class BurstGeoInterferogramDataset(BurstDataset, GeoInterferogramDataset):
    """A geographic interferogram Dataset with a qualified burst layout."""

    __slots__ = ()


def _classify_dataset(dataset: _ProductDataset) -> _ProductDataset:
    """Classify a product from its selected source and physical evidence."""
    source = getattr(dataset, "_faninsar_source", None) or _source_view(dataset)
    family = SceneDataset if isinstance(dataset, SceneDataset) else InterferogramDataset
    target: type[_ProductDataset] = family
    if (
        source is not None
        and {"y", "x"}.issubset(dataset.dims)
        and all(dataset.sizes.values())
        and _qualified_labels(dataset, source)
        and _orthogonal_selection(dataset)
    ):
        radar = source._frame.domain == "radar" and source._frame.crs is None
        geo = (
            source._frame.domain != "radar"
            and source._frame.crs is not None
            and source._frame.transform is not None
        )
        if geo:
            spatial = [
                str(name)
                for name, variable in dataset.data_vars.items()
                if {"y", "x"}.issubset(variable.dims)
            ]
            geo = bool(spatial) and all(
                isinstance(dataset[name], GeoDataArray) for name in spatial
            )
        burst = _has_scientific_capability(dataset, "merge_bursts")
        if family is SceneDataset:
            target = (
                (BurstRadarSceneDataset if burst else RadarSceneDataset)
                if radar
                else (
                    (BurstGeoSceneDataset if burst else GeoSceneDataset)
                    if geo
                    else family
                )
            )
        else:
            target = (
                (BurstRadarInterferogramDataset if burst else RadarInterferogramDataset)
                if radar
                else (
                    (BurstGeoInterferogramDataset if burst else GeoInterferogramDataset)
                    if geo
                    else family
                )
            )
    elif source is None and {"y", "x"}.issubset(dataset.dims):
        spatial = [
            str(name)
            for name, variable in dataset.data_vars.items()
            if {"y", "x"}.issubset(variable.dims)
        ]
        if spatial and all(isinstance(dataset[name], GeoDataArray) for name in spatial):
            target = (
                GeoSceneDataset if family is SceneDataset else GeoInterferogramDataset
            )
    if type(dataset) is target:
        return dataset
    result = target._construct_direct(
        dict(dataset._variables),
        set(dataset._coord_names),
        dims=dict(dataset.sizes),
        attrs=dict(dataset.attrs),
        indexes=dict(dataset._indexes),
        encoding=dict(dataset.encoding),
    )
    result._faninsar_source = source
    result._faninsar_supports = getattr(dataset, "_faninsar_supports", {})
    from faninsar.core.dataset_reductions import _carry_reduced_masks

    _carry_reduced_masks(dataset, result)
    return result
