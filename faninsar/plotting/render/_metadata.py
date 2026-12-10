"""Safe, bounded public metadata projection for owned displays."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from math import prod
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
from packaging.version import Version


@dataclass(frozen=True)
class DisplaySettings:
    """Limits and initial expansion state for display rendering."""

    width: int = 80
    max_rows: int = 12
    max_attrs: int = 12
    max_preview: int = 12
    max_details: int = 200
    max_string: int = 160
    expand_coords: bool = True
    expand_data_vars: bool = True
    expand_indexes: bool = False
    expand_attrs: bool = True
    expand_data: bool = True
    expand_groups: bool | None = None
    default_indexes: bool = False
    max_children: int = 6


def display_settings() -> DisplaySettings:
    """Read bounded public xarray display options at the renderer boundary."""
    options = xr.get_options()

    def enabled(key: str, default: bool) -> bool:
        value = options.get(key, "default")
        return value if isinstance(value, bool) else default

    return DisplaySettings(
        width=max(20, min(500, int(options.get("display_width", 80)))),
        max_rows=max(1, min(100, int(options.get("display_max_rows", 12)))),
        max_children=max(1, min(100, int(options.get("display_max_children", 6)))),
        max_details=max(
            1, min(1000, int(options.get("display_values_threshold", 200)))
        ),
        expand_coords=enabled("display_expand_coords", True),
        expand_data_vars=enabled("display_expand_data_vars", True),
        expand_indexes=enabled("display_expand_indexes", False),
        expand_attrs=enabled("display_expand_attrs", True),
        expand_data=enabled("display_expand_data", True),
        expand_groups=(
            options.get("display_expand_groups")
            if isinstance(options.get("display_expand_groups"), bool)
            else None
        ),
        default_indexes=bool(options.get("display_default_indexes", False)),
    )


@dataclass(frozen=True)
class DisplayDask:
    """Small Dask metadata snapshot, independent of the task graph contents."""

    chunksize: tuple[int | float, ...]
    numblocks: tuple[int, ...]
    chunk_count: int
    layers: int | None
    storage: str
    chunk_bytes: int | None
    boundaries: tuple[tuple[float, ...] | None, ...]


@dataclass(frozen=True)
class DisplayVariable:
    """A variable's metadata and, when safe, bounded eager values."""

    name: str
    dims: tuple[str, ...]
    shape: tuple[int | float, ...]
    dtype: str
    nbytes: int | float
    preview: str
    details: str
    attrs: tuple[tuple[str, str], ...]
    is_index: bool
    inherited: bool
    dask: DisplayDask | None = None


@dataclass(frozen=True)
class DisplayIndex:
    """A public index's name, class and bounded summary."""

    name: str
    type_name: str
    summary: str
    html_details: str


@dataclass(frozen=True)
class DisplayNode:
    """A dataset or tree node, including its children."""

    name: str | None
    path: str
    sizes: tuple[tuple[str, int | float], ...]
    nbytes: int | float
    coordinates: tuple[DisplayVariable, ...]
    data_vars: tuple[DisplayVariable, ...]
    indexes: tuple[DisplayIndex, ...]
    attrs: tuple[tuple[str, str], ...]
    children: tuple[DisplayNode, ...]
    type_label: str | None = None


@dataclass(frozen=True)
class DisplayModel:
    """A format-independent snapshot of an xarray view."""

    kind: Literal["dataset", "array", "tree"]
    title: str
    name: str | None
    node: DisplayNode
    variable: DisplayVariable | None
    suffix: str
    sections: tuple[tuple[str, str], ...]


def _scalar(value: object, limit: int) -> str:
    """Format known scalar types without invoking arbitrary object reprs."""
    if type(value) in (np.str_, np.bytes_):
        result = repr(value.item())
    elif type(value) is tuple:
        items = [_scalar(item, max(1, limit // 4)) for item in value[:8]]
        if len(value) > 8:
            items.append("...")
        result = "(" + ", ".join(items) + ("," if len(value) == 1 else "") + ")"
    elif type(value) is np.datetime64:
        result = np.datetime_as_string(value, unit="auto")
    elif (
        value is None
        or type(value) in (str, int, float, bool, complex, bytes)
        or (isinstance(value, np.generic) and value.dtype.kind != "O")
        or type(value) in (date, datetime, timedelta, pd.Timestamp, pd.Timedelta)
    ):
        result = repr(value) if type(value) in (str, bytes) else str(value)
    else:
        result = f"<{type(value).__name__}>"
    return result if len(result) <= limit else result[: max(0, limit - 3)] + "..."


def _attributes(
    attrs: object, settings: DisplaySettings
) -> tuple[tuple[str, str], ...]:
    """Bound attribute values without sampling array-like objects."""
    result = []
    for key, value in attrs.items():
        if type(value) in (list, tuple):
            values = [
                _scalar(item, settings.max_string)
                for item in value[: settings.max_preview]
            ]
            if len(value) > settings.max_preview:
                values.append("...")
            if type(value) is tuple:
                text = "(" + ", ".join(values) + ("," if len(value) == 1 else "") + ")"
            else:
                text = "[" + ", ".join(values) + "]"
        else:
            text = (
                value[: settings.max_string]
                if type(value) is str
                else _scalar(value, settings.max_string)
            )
        label = (
            key[: settings.max_string]
            if type(key) is str
            else _scalar(key, settings.max_string)
        )
        result.append((label, text[: settings.max_string]))
    return tuple(result)


def _safe_array(array: object) -> bool:
    """Prove that every array view leads to ordinary owned NumPy memory."""
    seen: set[int] = set()
    while type(array) is np.ndarray:
        if id(array) in seen:
            return False
        seen.add(id(array))
        if array.base is None:
            return bool(array.flags.owndata)
        array = array.base
    return False


def _preview(
    variable: xr.Variable, settings: DisplaySettings, storage: object = None
) -> tuple[str, str]:
    """Inspect public backing storage; only exact ndarrays can be sampled safely."""
    if storage is None:
        storage = xr.NamedArray.data.__get__(variable)
    placeholder = f"[{variable.size} values with dtype={variable.dtype}]"
    if not _safe_array(storage):
        if type(storage).__module__.startswith("dask.array"):
            import dask.array as da

            if type(storage) is da.Array:
                chunks = tuple(max(axis, default=0) for axis in storage.chunks)
                meta_type = type(storage._meta)
                if meta_type is np.ndarray:
                    meta = "np.ndarray"
                elif meta_type is np.ma.MaskedArray:
                    meta = "np.MaskedArray"
                else:
                    meta = f"{meta_type.__module__}.{meta_type.__name__}"
                return f"dask.array<chunksize={chunks}, meta={meta}>", repr(storage)
        return placeholder, placeholder
    count = min(storage.size, settings.max_preview)
    values = [_scalar(storage.flat[i], settings.max_string) for i in range(count)]
    if storage.size > count:
        values.append("...")
    inline = " ".join(values)
    if storage.dtype.kind not in "OUS" and (
        storage.ndim <= 3 or storage.size <= settings.max_details
    ):
        details = (
            "array("
            + np.array2string(
                storage,
                threshold=settings.max_details,
                edgeitems=1,
                max_line_width=settings.width,
                separator=", ",
            ).replace("\n", "\n      ")
            + ")"
        )
    else:
        details = "array([" + ", ".join(values) + "])"
    return inline, details


def _index_source(index: object) -> object:
    """Return only publicly obtainable, positively verified index storage."""
    if type(index) is pd.RangeIndex:
        return index
    if type(index) not in (pd.Index, pd.DatetimeIndex, pd.TimedeltaIndex):
        return None
    source = index.values
    if type(source) is pd.arrays.StringArray:
        if (
            int(np.__version__.split(".")[0]) < 2
            or int(pd.__version__.split(".")[0]) != 3
        ):
            return None
        # StringArray's __array__(copy=False) exposes its existing ndarray;
        # to_numpy() is not used because it scans and may materialize values.
        source = np.asarray(source, copy=False)
    return source if _safe_array(source) else None


def _index_items(index: object, settings: DisplaySettings) -> list[str] | None:
    """Read only bounded values after proving all backing arrays safe."""
    count = min(len(index), settings.max_preview)
    if type(index) is pd.MultiIndex:
        sources = [_index_source(level) for level in index.levels]
        codes = index.codes
        if any(source is None for source in sources) or any(
            not _safe_array(code) for code in codes
        ):
            return None
        items = []
        for i in range(count):
            value = tuple(
                source[code[i]] if code[i] >= 0 else None
                for source, code in zip(sources, codes, strict=True)
            )
            items.append(_scalar(value, settings.max_string))
    else:
        source = _index_source(index)
        if source is None:
            return None
        if type(index) is pd.DatetimeIndex and index.tz is not None:
            items = [_scalar(index[i], settings.max_string) for i in range(count)]
        else:
            items = [_scalar(source[i], settings.max_string) for i in range(count)]
    if len(index) > count:
        items.append("...")
    return items


def _bound_pair_items(index: object, settings: DisplaySettings) -> list[str] | None:
    """Read a bounded preview from the immutable, owned pair-name buffer."""
    from faninsar.interferograms.readers._product_indexes import BoundPairs

    if type(index) is not BoundPairs:
        return None
    names = index.names
    count = min(len(names), settings.max_preview)
    items = [_scalar(names[i], settings.max_string) for i in range(count)]
    if len(names) > count:
        items.append("...")
    return items


def _index_summary(index: object, names: list[str], settings: DisplaySettings) -> str:
    """Describe a known index without invoking arbitrary representations."""
    pair_items = _bound_pair_items(index, settings)
    if pair_items is not None:
        return f"BoundPairs ({', '.join(names)}): [{', '.join(pair_items)}]"
    if type(index) not in (xr.indexes.PandasIndex, xr.indexes.PandasMultiIndex):
        return type(index).__name__
    values = index.to_pandas_index()
    items = _index_items(values, settings)
    body = ", ".join(items) if items is not None else "values unavailable"
    return f"{type(index).__name__} ({', '.join(names)}): [{body}]"


def _index_html_details(index: object, settings: DisplaySettings) -> str:
    """Describe index values without accessing unsafe storage."""
    if type(index) not in (xr.indexes.PandasIndex, xr.indexes.PandasMultiIndex):
        return type(index).__name__
    values = index.to_pandas_index()
    items = _index_items(values, settings)
    if items is None:
        return f"{type(index).__name__}(values unavailable)"
    body = ", ".join(items)
    name = _scalar(values.name, settings.max_string)
    if type(values) is pd.MultiIndex:
        return f"PandasIndex(MultiIndex([{body}], name={name}))"
    dtype = _scalar(str(values.dtype), settings.max_string)
    return f"PandasIndex(Index([{body}], dtype={dtype}, name={name}))"


def _dask_metadata(variable: xr.Variable, storage: object) -> DisplayDask | None:
    """Project Dask metadata without traversing its graph or reading values."""
    if not type(storage).__module__.startswith("dask.array"):
        return None
    import dask.array as da

    if type(storage) is not da.Array:
        return None
    chunksize = tuple(storage.chunksize)
    numblocks = tuple(storage.numblocks)
    graph = storage.dask
    layers = getattr(graph, "layers", None)
    layer_count = len(layers) if type(layers) is dict else None
    meta_type = type(storage._meta)
    storage_name = f"{meta_type.__module__}.{meta_type.__name__}"
    if meta_type is np.ndarray:
        storage_name = "numpy.ndarray"
    elif meta_type is np.ma.MaskedArray:
        storage_name = "numpy.ma.MaskedArray"
    chunk_bytes = (
        int(prod(chunksize) * variable.dtype.itemsize)
        if all(np.isfinite(size) for size in chunksize)
        else None
    )
    boundaries = []
    for axis in storage.chunks[-3:]:
        if len(axis) > 12 or not all(np.isfinite(size) for size in axis):
            boundaries.append(None)
            continue
        total = sum(axis)
        if total <= 0:
            boundaries.append(None)
            continue
        cumulative = 0
        positions = []
        for size in axis[:-1]:
            cumulative += size
            positions.append(float(cumulative / total))
        boundaries.append(tuple(positions))
    return DisplayDask(
        chunksize,
        numblocks,
        prod(numblocks),
        layer_count,
        storage_name,
        chunk_bytes,
        tuple(boundaries),
    )


def _variable(
    name: object,
    variable: xr.Variable,
    settings: DisplaySettings,
    *,
    is_index: bool = False,
    inherited: bool = False,
    index: object = None,
) -> DisplayVariable:
    storage = xr.NamedArray.data.__get__(variable)
    preview, details = _preview(variable, settings, storage)
    dtype = str(variable.dtype)
    entries = variable.attrs.get("faninsar:grid_dtypes")
    if dtype == "object" and type(entries) is tuple and entries:
        bounded = entries[: settings.max_preview]
        if all(
            type(entry) is tuple
            and len(entry) == 2
            and all(type(value) is str for value in entry)
            for entry in bounded
        ):
            pairs = [
                (label[: settings.max_string], value[: settings.max_string])
                for label, value in bounded
            ]
            dtypes = list(dict.fromkeys(value for _, value in pairs))
            if len(entries) > len(bounded):
                dtypes.append("...")
            dtype = "/".join(dtypes)
            preview = "per-look rasters"
            details = (
                preview
                + ": "
                + ", ".join(f"{label}: {value}" for label, value in pairs)
            )
            if len(entries) > len(bounded):
                details += ", ..."
    pair_items = _bound_pair_items(index, settings)
    if pair_items is not None:
        preview = " ".join(pair_items)
        details = "array([" + ", ".join(pair_items) + "])"
    if type(index) in (xr.indexes.PandasIndex, xr.indexes.PandasMultiIndex):
        values = index.to_pandas_index()
        if type(values) is pd.MultiIndex:
            if name == variable.dims[0]:
                preview = "MultiIndex"
                details = preview
            elif name in values.names:
                level = values.names.index(name)
                indices = values.codes[level]
                source = _index_source(values.levels[level])
                if source is not None and _safe_array(indices):
                    count = min(len(indices), settings.max_preview)
                    items = [
                        _scalar(
                            source[indices[i]] if indices[i] >= 0 else None,
                            settings.max_string,
                        )
                        for i in range(count)
                    ]
                    if len(indices) > count:
                        items.append("...")
                    preview = " ".join(items)
                    details = preview
        else:
            items = _index_items(values, settings)
            if items is not None:
                preview = " ".join(items)
                details = "array([" + ", ".join(items) + "])"

    return DisplayVariable(
        str(name),
        tuple(map(str, variable.dims)),
        tuple(variable.shape),
        dtype,
        variable.nbytes,
        preview,
        details,
        _attributes(variable.attrs, settings),
        is_index,
        inherited,
        _dask_metadata(variable, storage),
    )


def _node(
    dataset: xr.Dataset,
    settings: DisplaySettings,
    *,
    name: str | None = None,
    path: str = "/",
    local_coords: set[object] | None = None,
    local_sizes: object = None,
    children: tuple[DisplayNode, ...] = (),
) -> DisplayNode:
    variables = dataset.variables
    coords = set(dataset.coords)
    xindexes = dataset.xindexes
    coord_items = tuple(
        _variable(
            key,
            value,
            settings,
            is_index=key in xindexes,
            index=xindexes.get(key),
            inherited=local_coords is not None and key not in local_coords,
        )
        for key, value in variables.items()
        if key in coords
    )
    if Version(xr.__version__) >= Version("2026.9.0"):
        dim_order = {str(dim): i for i, dim in enumerate(dataset.sizes)}
        coord_items = tuple(
            sorted(
                coord_items,
                key=lambda var: dim_order.get(var.dims[0], len(dim_order))
                if var.dims
                else len(dim_order),
            )
        )
    data_items = tuple(
        _variable(key, value, settings)
        for key, value in variables.items()
        if key not in coords
    )
    # Index objects can share an identity, for example a MultiIndex and its levels.
    groups: dict[int, tuple[object, list[str]]] = {}
    for key, index in xindexes.items():
        groups.setdefault(id(index), (index, []))[1].append(str(key))
    indexes = tuple(
        DisplayIndex(
            ", ".join(names),
            type(index).__name__,
            _index_summary(index, names, settings),
            _index_html_details(index, settings),
        )
        for index, names in groups.values()
    )
    return DisplayNode(
        name,
        path,
        tuple(
            (str(k), v)
            for k, v in (
                local_sizes if local_sizes is not None else dataset.sizes
            ).items()
        ),
        sum(v.nbytes for v in (*coord_items, *data_items)),
        coord_items,
        data_items,
        indexes,
        _attributes(dataset.attrs, settings),
        children,
    )


def _tree_node(tree: xr.DataTree, settings: DisplaySettings) -> DisplayNode:
    local = tree.to_dataset(inherit=False)
    full = tree.to_dataset(inherit=True)
    children = tuple(_tree_node(child, settings) for child in tree.children.values())
    return _node(
        full,
        settings,
        name=tree.name,
        path=tree.path,
        local_coords=set(local.coords),
        local_sizes=local.sizes,
        children=children,
    )


def project_display(
    view: xr.Dataset | xr.DataArray | xr.DataTree,
    *,
    title: str,
    suffix: str = "",
    sections: tuple[tuple[str, str], ...] = (),
    settings: DisplaySettings | None = None,
) -> DisplayModel:
    """Project an xarray object once without reading lazy sample data.

    Parameters
    ----------
    view : xarray.Dataset or xarray.DataArray or xarray.DataTree
        Public metadata source.
    title : str
        Runtime owner title.
    suffix : str, optional
        Collection identity suffix.
    sections : tuple of tuple of str, optional
        Additional domain section titles and text.
    settings : DisplaySettings, optional
        Preview and formatting limits.

    Returns
    -------
    DisplayModel
        Immutable rendering snapshot.

    """
    settings = settings or display_settings()
    if isinstance(view, xr.DataTree):
        return DisplayModel(
            "tree", title, view.name, _tree_node(view, settings), None, suffix, sections
        )
    if isinstance(view, xr.DataArray):
        variable = _variable(view.name, view.variable, settings)
        # Constructing an empty Dataset with public coordinates preserves indexes.
        node = _node(xr.Dataset(coords=view.coords, attrs=view.attrs), settings)
        return DisplayModel(
            "array",
            title,
            None if view.name is None else str(view.name),
            node,
            variable,
            suffix,
            sections,
        )
    return DisplayModel(
        "dataset", title, None, _node(view, settings), None, suffix, sections
    )
