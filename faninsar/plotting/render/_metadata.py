"""Safe, bounded public metadata projection for owned displays."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr


@dataclass(frozen=True)
class DisplaySettings:
    """Limits and initial expansion state for display rendering."""

    width: int = 80
    max_rows: int = 12
    max_attrs: int = 12
    max_preview: int = 12
    max_string: int = 160
    expand_coords: bool = True
    expand_data_vars: bool = True
    expand_indexes: bool = False
    expand_attrs: bool = True
    expand_data: bool = True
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
        expand_coords=enabled("display_expand_coords", True),
        expand_data_vars=enabled("display_expand_data_vars", True),
        expand_indexes=enabled("display_expand_indexes", False),
        expand_attrs=enabled("display_expand_attrs", True),
        expand_data=enabled("display_expand_data", True),
        default_indexes=bool(options.get("display_default_indexes", False)),
    )


@dataclass(frozen=True)
class DisplayVariable:
    """A variable's metadata and, when safe, bounded eager values."""

    name: str
    dims: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: str
    nbytes: int
    preview: str
    details: str
    attrs: tuple[tuple[str, str], ...]
    is_index: bool
    inherited: bool


@dataclass(frozen=True)
class DisplayIndex:
    """A public index's name, class and bounded summary."""

    name: str
    type_name: str
    summary: str


@dataclass(frozen=True)
class DisplayNode:
    """A dataset or tree node, including its children."""

    name: str | None
    path: str
    sizes: tuple[tuple[str, int], ...]
    nbytes: int
    coordinates: tuple[DisplayVariable, ...]
    data_vars: tuple[DisplayVariable, ...]
    indexes: tuple[DisplayIndex, ...]
    attrs: tuple[tuple[str, str], ...]
    children: tuple[DisplayNode, ...]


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
    if (
        value is None
        or type(value) in (str, int, float, bool, complex, bytes)
        or (isinstance(value, np.generic) and value.dtype.kind != "O")
        or type(value) in (date, datetime, timedelta, pd.Timestamp, pd.Timedelta)
    ):
        result = str(value)
    else:
        result = f"<{type(value).__name__}>"
    return result if len(result) <= limit else result[: max(0, limit - 3)] + "..."


def _attributes(
    attrs: object, settings: DisplaySettings
) -> tuple[tuple[str, str], ...]:
    """Bound attribute values without sampling array-like objects."""
    result = []
    for index, (key, value) in enumerate(attrs.items()):
        if index >= settings.max_attrs:
            result.append(("...", ""))
            break
        if type(value) in (list, tuple):
            values = [
                _scalar(item, settings.max_string)
                for item in value[: settings.max_preview]
            ]
            if len(value) > settings.max_preview:
                values.append("...")
            text = "[" + ", ".join(values) + "]"
        else:
            text = _scalar(value, settings.max_string)
        result.append((_scalar(key, settings.max_string), text[: settings.max_string]))
    return tuple(result)


def _preview(variable: xr.Variable, settings: DisplaySettings) -> tuple[str, str]:
    """Inspect public backing storage; only exact ndarrays can be sampled safely."""
    storage = xr.NamedArray.data.__get__(variable)
    placeholder = f"[{variable.size} values with dtype={variable.dtype}]"
    if type(storage) is not np.ndarray:
        if type(storage).__module__.startswith("dask.array"):
            import dask.array as da

            if type(storage) is da.Array:
                chunks = tuple(max(axis, default=0) for axis in storage.chunks)
                summary = (
                    f"dask.array<shape={storage.shape}, "
                    f"chunksize={chunks}, dtype={storage.dtype}>"
                )
                return summary, summary
        return placeholder, placeholder
    count = min(storage.size, settings.max_preview)
    values = [
        repr(_scalar(storage.flat[i], settings.max_string))
        if storage.dtype.kind in "US"
        else _scalar(storage.flat[i], settings.max_string)
        for i in range(count)
    ]
    if storage.size > count:
        values.append("...")
    inline = " ".join(values)
    if storage.dtype.kind not in "OUS" and storage.size <= settings.max_preview:
        details = (
            "array("
            + np.array2string(
                storage,
                threshold=settings.max_preview,
                edgeitems=max(1, settings.max_preview // 2),
                max_line_width=settings.width,
                separator=", ",
            ).replace("\n", "\n      ")
            + ")"
        )
    else:
        details = "array([" + ", ".join(values) + "])"
    return inline, details


def _variable(
    name: object,
    variable: xr.Variable,
    settings: DisplaySettings,
    *,
    is_index: bool = False,
    inherited: bool = False,
    index: object = None,
) -> DisplayVariable:
    preview, details = _preview(variable, settings)
    if type(index) is xr.indexes.PandasIndex and variable.ndim == 1:
        values = index.to_pandas_index()
        items = [
            _scalar(values[i], settings.max_string)
            for i in range(min(len(values), settings.max_preview))
        ]
        if len(values) > settings.max_preview:
            items.append("...")
        preview = " ".join(items)
        details = "[" + ", ".join(items) + "]"
    return DisplayVariable(
        str(name),
        tuple(map(str, variable.dims)),
        tuple(variable.shape),
        str(variable.dtype),
        int(variable.nbytes),
        preview,
        details,
        _attributes(variable.attrs, settings),
        is_index,
        inherited,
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
        DisplayIndex(", ".join(names), type(index).__name__, type(index).__name__)
        for index, names in groups.values()
    )
    return DisplayNode(
        name,
        path,
        tuple(
            (str(k), int(v))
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
