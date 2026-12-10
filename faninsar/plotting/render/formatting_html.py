# This file is a copy of xarray/core/formatting_html.py,
# with modifications to format FanInSAR objects as HTML.

"""Format FanInSAR objects as HTML for Jupyter notebooks."""

from __future__ import annotations

import uuid
from collections import OrderedDict
from functools import lru_cache, partial
from html import escape, unescape
from importlib.resources import files
from typing import TYPE_CHECKING, Any

import xarray as xr


def owner_title(owner: object) -> str:
    """Return the owned runtime title."""
    return f"faninsar.{type(owner).__name__}"


STATIC_FILES = (("faninsar.plotting.render", "static/style.css"),)

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Mapping, Sequence

    import numpy as np
    from xarray import Coordinates, DataArray, Dataset, DataTree, Index, Variable

    from faninsar import Pairs
    from faninsar.plotting.render._metadata import (
        DisplayIndex,
        DisplayModel,
        DisplayNode,
        DisplaySettings,
        DisplayVariable,
    )

    T_Xarray = DataArray | Variable | Dataset


@lru_cache(None)
def _load_static_files() -> list[str]:
    """Lazily load the resource files into memory the first time they are needed."""
    return [
        files(package).joinpath(resource).read_text(encoding="utf-8")
        for package, resource in STATIC_FILES
    ]


def _safe_preview(value: object) -> str:
    """Format only positively verified eager values, with bounded output."""
    import numpy as np
    import pandas as pd

    from faninsar.core.acquisition import Acquisition
    from faninsar.core.dates import DaySpan

    from ._metadata import _index_source, _safe_array

    if type(value) in (Acquisition, DaySpan):
        value = value.values
    elif type(value) in (pd.Index, pd.DatetimeIndex, pd.TimedeltaIndex, pd.RangeIndex):
        value = _index_source(value)
    if _safe_array(value):
        shown = value.flat[:12]
        parts = []
        for original in shown:
            item = original
            if value.dtype.hasobject and value.dtype.kind != "O":
                parts.append("<structured value>")
                continue
            if value.dtype.kind == "O" and type(item) not in (
                str,
                bytes,
                bool,
                int,
                float,
                complex,
            ):
                parts.append(f"<{type(item).__name__}>")
                continue
            if isinstance(item, np.generic) and item.dtype.kind != "O":
                item = item.item() if item.dtype.kind not in "mM" else item
            if isinstance(item, np.datetime64):
                parts.append(np.datetime_as_string(item, unit="auto"))
            elif type(item) in (str, bytes):
                parts.append(repr(item))
            elif type(item) in (bool, int, float, complex) or isinstance(
                item, np.generic
            ):
                parts.append(str(item))
            else:
                parts.append(f"<{type(item).__name__}>")
        if value.size > 12:
            parts.append("...")
        return " ".join(parts)
    if type(value) in (list, tuple):
        parts = []
        for item in value[:12]:
            if type(item) in (str, bytes, int, float, bool, complex):
                parts.append(repr(item) if type(item) in (str, bytes) else str(item))
            else:
                parts.append(f"<{type(item).__name__}>")
        return " ".join(parts) + (" ..." if len(value) > 12 else "")
    return "[values unavailable]"


def short_data_repr_html(array: object) -> str:
    """Return a bounded representation without reading unknown backends."""
    import numpy as np

    from faninsar.core.acquisition import Acquisition
    from faninsar.core.dates import DaySpan

    from ._metadata import _safe_array

    if type(array) in (Acquisition, DaySpan):
        data = array.values
    elif isinstance(array, xr.Variable):
        data = xr.NamedArray.data.__get__(array)
    else:
        data = array
    if _safe_array(data) and not data.dtype.hasobject:
        with np.printoptions(threshold=200, edgeitems=3):
            details = np.array_repr(data, max_line_width=120)
    else:
        details = _safe_preview(data)
    return f"<pre>{escape(details)}</pre>"


def format_dims(
    dim_sizes: tuple[str, int],
    dims_with_index: Mapping[Hashable, object],
) -> str:
    """Build a collapsible HTML section."""
    """Format dimensions as HTML."""
    if not dim_sizes:
        return ""

    dim_css_map = {
        dim: " class='xr-has-index'" if dim in dims_with_index else ""
        for dim in dim_sizes
    }

    dims_li = "".join(
        f"<li><span{dim_css_map[dim]}>{escape(str(dim))}</span>: {size}</li>"
        for dim, size in dim_sizes.items()
    )

    return f"<ul class='xr-dim-list'>{dims_li}</ul>"


def _icon(icon_name: str) -> str:
    """Return an inline icon without document-global identifiers."""
    paths = {
        "icon-database": "M16 0C7 0 0 2 0 5v4c0 3 7 5 16 5s16-2 16-5V5c0-3-7-5-16-5zM0 12v6c0 3 7 5 16 5s16-2 16-5v-6c-3 3-29 3-32 0zm0 9v6c0 3 7 5 16 5s16-2 16-5v-6c-3 3-29 3-32 0z",  # noqa: E501
        "icon-file-text2": "M4 0h16l8 8v22a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2V2a2 2 0 0 1 2-2zm1 3v26h20V10h-7V3zm4 12h14v2H9zm0 5h14v2H9zm0 5h14v2H9z",  # noqa: E501
    }
    path = paths.get(icon_name, "")
    return f"<svg aria-hidden='true' class='icon xr-{escape(icon_name)}' viewBox='0 0 32 32'><path d='{path}'></path></svg>"  # noqa: E501


def summarize_attrs(attrs: dict[Hashable, object]) -> str:
    """Return a summary of the attributes as HTML."""
    from faninsar.plotting.render import HtmlProperties

    return str(HtmlProperties(attrs, margin="0px 0px 0px 1em"))


def summarize_variable(
    name: Hashable,
    var: Variable,
    is_index: bool = False,
    dtype: np.dtype = None,
) -> str:
    """Return a summary of the variable as HTML."""
    variable = var.variable if hasattr(var, "variable") else var

    cssclass_idx = " class='xr-has-index'" if is_index else ""
    dims_str = f"({', '.join(escape(dim) for dim in var.dims)})"
    name = escape(str(name))
    dtype = dtype or escape(str(var.dtype))

    # "unique" ids required to expand/collapse subsections
    attrs_id = "attrs-" + str(uuid.uuid4())
    data_id = "data-" + str(uuid.uuid4())
    disabled = "" if len(var.attrs) else "disabled"

    source = (
        xr.NamedArray.data.__get__(variable)
        if isinstance(variable, xr.Variable)
        else variable
    )
    if is_index and type(var) is xr.DataArray:
        import numpy as np
        import pandas as pd

        from ._metadata import _index_source

        index = var.indexes.get(var.name)
        if type(index) is pd.Index:
            eager = _index_source(index)
            if eager is not None:
                sample = eager[:200]
                if all(type(item) is str for item in sample):
                    source = np.asarray(sample, dtype=variable.dtype)
    preview = escape(_safe_preview(source))
    attrs_ul = summarize_attrs(var.attrs)
    data_repr = short_data_repr_html(source)

    attrs_icon = _icon("icon-file-text2")
    data_icon = _icon("icon-database")

    return (
        f"<div class='xr-var-name'><span{cssclass_idx}>{name}</span></div>"
        f"<div class='xr-var-dims'>{dims_str}</div>"
        f"<div class='xr-var-dtype'>{dtype}</div>"
        f"<div class='xr-var-preview xr-preview'>{preview}</div>"
        f"<input id='{attrs_id}' class='xr-var-attrs-in' "
        f"type='checkbox' {disabled}>"
        f"<label for='{attrs_id}' title='Show/Hide attributes'>"
        f"{attrs_icon}</label>"
        f"<input id='{data_id}' class='xr-var-data-in' type='checkbox'>"
        f"<label for='{data_id}' title='Show/Hide data repr'>"
        f"{data_icon}</label>"
        f"<div class='xr-var-attrs'>{attrs_ul}</div>"
        f"<div class='xr-var-data'>{data_repr}</div>"
    )


def summarize_coords(variables: Coordinates) -> str:
    """Return a summary of the coordinates as HTML."""
    li_items = []
    for k, v in variables.items():
        li_content = summarize_variable(k, v, is_index=k in variables.xindexes)
        li_items.append(f"<li class='xr-var-item'>{li_content}</li>")

    vars_li = "".join(li_items)

    return f"<ul class='xr-var-list'>{vars_li}</ul>"


def summarize_vars(variables: Mapping[Hashable, Variable]) -> str:
    """Return a summary of the variables as HTML."""
    vars_li = "".join(
        f"<li class='xr-var-item'>{summarize_variable(k, v)}</li>"
        for k, v in variables.items()
    )

    return f"<ul class='xr-var-list'>{vars_li}</ul>"


def summarize_raster_layers(layers: Sequence[Mapping[str, object]]) -> str:
    """Return one HTML row per lazy raster layer.

    Entries carry only names, declared shapes, and frame labels. Rendering a
    layer entry never opens a raster or invokes an accessor that could
    materialize geometry; every dynamic value is escaped because product labels
    are data.

    Parameters
    ----------
    layers : sequence of mapping
        Each mapping has ``name``, ``shape``, ``frame``, and ``available``.

    Returns
    -------
    str
        HTML ``ul`` with one item per layer.

    """
    items: list[str] = []
    for layer in layers:
        name = escape(str(layer.get("name", "")))
        shape = layer.get("shape")
        if isinstance(shape, tuple) and len(shape) == 2:
            shape_text = f"y: {int(shape[0])}, x: {int(shape[1])}"
        else:
            shape_text = escape(str(shape))
        frame = escape(str(layer.get("frame", "")))
        available = bool(layer.get("available", True))
        state = "" if available else " (not committed)"
        items.append(
            "<li class='xr-var-item'>"
            f"<div class='xr-var-name'><span>{name}</span></div>"
            f"<div class='xr-var-dims'>({shape_text})</div>"
            f"<div class='xr-var-dtype'>{frame}{state}</div>"
            "</li>"
        )
    return f"<ul class='xr-var-list'>{''.join(items)}</ul>"


def raster_layer_section(layers: Sequence[Mapping[str, object]]) -> str:
    """Render the Raster layers section for a lazy scene view."""
    entries = tuple(layers)
    return collapsible_section(
        "Raster layers",
        details=summarize_raster_layers(entries),
        n_items=len(entries),
        enabled=bool(entries),
        collapsed=False,
    )


def short_index_repr_html(index: Index) -> str:
    """Render only known eager indexes without invoking their HTML hooks."""
    import numpy as np
    import pandas as pd

    from faninsar.core.acquisition import Acquisition
    from faninsar.core.dates import DaySpan

    from ._metadata import _index_source

    if type(index) in (Acquisition, DaySpan):
        return array_repr(index)
    if type(index) in (pd.Index, pd.DatetimeIndex, pd.TimedeltaIndex, pd.RangeIndex):
        source = _index_source(index)
        if source is not None and type(index) is pd.Index:
            values = list(source[:12])
            if all(
                type(item) in (str, bytes, int, float, bool)
                or (isinstance(item, np.generic) and item.dtype.kind != "O")
                for item in values
            ):
                contents = ", ".join(repr(item) for item in values)
                if len(index) > 12:
                    contents += ", ..."
                name = (
                    repr(index.name)
                    if type(index.name) in (str, int, type(None))
                    else "None"
                )
                details = (
                    f"Index([{contents}], dtype={str(index.dtype)!r}, name={name})"
                )
                return f"<pre>{escape(details)}</pre>"
    return f"<pre>{escape(_safe_preview(index))}</pre>"


def summarize_index(coord_names: Hashable, index: Index) -> str:
    """Return a summary of the index as HTML."""
    names = (coord_names,) if isinstance(coord_names, str) else coord_names
    name = "<br>".join([escape(str(n)) for n in names])

    index_id = f"index-{uuid.uuid4()}"
    details = short_index_repr_html(index)

    if details.startswith("<pre>") and details.endswith("</pre>"):
        preview = escape(unescape(details[5:-6]))
    else:
        preview = escape(_safe_preview(index))

    data_icon = _icon("icon-database")

    return (
        f"<div class='xr-index-name'><div>{name}</div></div>"
        f"<div class='xr-index-preview'>{preview}</div>"
        f"<div></div>"
        f"<input id='{index_id}' class='xr-index-data-in' type='checkbox'/>"
        f"<label for='{index_id}' title='Show/Hide index repr'>{data_icon}</label>"
        f"<div class='xr-index-data'>{details}</div>"
    )


def summarize_indexes(indexes: Any) -> str:
    """Return a summary of the indexes as HTML."""
    indexes_li = "".join(
        f"<li class='xr-var-item'>{summarize_index(v, i)}</li>"
        for v, i in indexes.items()
    )
    return f"<ul class='xr-var-list'>{indexes_li}</ul>"


def summarize_indexes_faninsar(indexes: Any) -> str:
    """Return a summary of the indexes as HTML for FanInSAR objects."""
    from faninsar.plotting.render import HtmlIndexes

    return str(
        HtmlIndexes(
            indexes, lambda value, max_width=50: _safe_preview(value)[:max_width]
        )
    )


def collapsible_section(
    name: Hashable,
    inline_details: str = "",
    details: str = "",
    n_items: int | None = None,
    enabled: bool = True,
    collapsed: bool = False,
) -> str:
    """Build a collapsible HTML section."""
    # "unique" id to expand/collapse the section
    data_id = "section-" + str(uuid.uuid4())

    has_items = n_items is not None and n_items
    n_items_span = "" if n_items is None else f" <span>({n_items})</span>"
    enabled = "" if enabled and has_items else "disabled"
    collapsed = "" if collapsed or not has_items else "checked"
    tip = " title='Expand/collapse section'" if enabled else ""

    return (
        f"<input id='{data_id}' class='xr-section-summary-in' "
        f"type='checkbox' {enabled} {collapsed}>"
        f"<label for='{data_id}' class='xr-section-summary' {tip}>"
        f"{name}:{n_items_span}</label>"
        f"<div class='xr-section-inline-details'>{inline_details}</div>"
        f"<div class='xr-section-details'>{details}</div>"
    )


def _display_boolean(name: str, default: bool) -> bool:
    """Read public xarray display preferences with an owned default."""
    value = xr.get_options().get(name, "default")
    return default if value == "default" else bool(value)


def _mapping_section(
    mapping: T_Xarray,
    name: str,
    details_func: Callable,
    max_items_collapse: int,
    expand_option_name: str,
    enabled: bool = True,
) -> str:
    n_items = len(mapping)
    expanded = _display_boolean(
        expand_option_name,
        n_items < max_items_collapse,
    )
    collapsed = not expanded

    return collapsible_section(
        name,
        details=details_func(mapping),
        n_items=n_items,
        enabled=enabled,
        collapsed=collapsed,
    )


def dim_section(obj: DataArray | Dataset) -> str:
    """Render dimension metadata as an HTML section."""
    dim_list = format_dims(obj.sizes, obj.xindexes.dims)

    return collapsible_section(
        "Dimensions",
        inline_details=dim_list,
        enabled=False,
        collapsed=True,
    )


def array_section(obj: DataArray) -> str:
    """Render a data array preview as an HTML section."""
    # "unique" id to expand/collapse the section
    data_id = "section-" + str(uuid.uuid4())
    collapsed = (
        "checked" if _display_boolean("display_expand_data", default=True) else ""
    )
    variable = getattr(obj, "variable", obj)
    preview = escape(
        _safe_preview(
            xr.NamedArray.data.__get__(variable)
            if isinstance(variable, xr.Variable)
            else variable
        )
    )
    data_repr = short_data_repr_html(obj)
    data_icon = _icon("icon-database")

    return (
        "<div class='xr-array-wrap'>"
        f"<input id='{data_id}' class='xr-array-in' type='checkbox' {collapsed}>"
        f"<label for='{data_id}' title='Show/hide data repr'>{data_icon}</label>"
        f"<div class='xr-array-preview xr-preview'><span>{preview}</span></div>"
        f"<div class='xr-array-data'>{data_repr}</div>"
        "</div>"
    )


def pairs_section(pairs: Pairs) -> str:
    """Format a Pairs object as HTML."""
    # function import is delayed to avoid circular import
    from faninsar.plotting.render import PairsSVG, add_svg_string

    # "unique" id to expand/collapse the section
    data_id = "section-" + str(uuid.uuid4())
    preview = escape(
        f"{owner_title(pairs)}<pairs={len(pairs)},dates={len(pairs.dates)}>"
    )
    data_repr = pairs.to_dataframe().to_html(max_rows=5, justify="center")
    data_repr = add_svg_string(data_repr, PairsSVG(len(pairs)).to_tag())
    data_icon = _icon("icon-database")

    return (
        "<div class='xr-array-wrap'>"
        f"<input id='{data_id}' class='xr-array-in' type='checkbox' checked>"
        f"<label for='{data_id}' title='Show/hide data repr'>{data_icon}</label>"
        f"<div class='xr-array-preview xr-preview'><span>{preview}</span></div>"
        f"<div class='xr-array-data'>{data_repr}</div>"
        "</div>"
    )


coord_section = partial(
    _mapping_section,
    name="Coordinates",
    details_func=summarize_coords,
    max_items_collapse=25,
    expand_option_name="display_expand_coords",
)


datavar_section = partial(
    _mapping_section,
    name="Data variables",
    details_func=summarize_vars,
    max_items_collapse=15,
    expand_option_name="display_expand_data_vars",
)

index_section = partial(
    _mapping_section,
    name="Indexes",
    details_func=summarize_indexes,
    max_items_collapse=0,
    expand_option_name="display_expand_indexes",
)

index_section_faninsar = partial(
    _mapping_section,
    name="Indexes",
    details_func=summarize_indexes_faninsar,
    max_items_collapse=0,
    expand_option_name="display_expand_indexes",
)

attr_section = partial(
    _mapping_section,
    name="Attributes",
    details_func=summarize_attrs,
    max_items_collapse=10,
    expand_option_name="display_expand_attrs",
)

stats_section = partial(
    _mapping_section,
    name="Statistic",
    details_func=summarize_attrs,
    max_items_collapse=10,
    expand_option_name="display_expand_attrs",
)

property_section = partial(
    _mapping_section,
    name="Properties",
    details_func=summarize_indexes,
    max_items_collapse=0,
    expand_option_name="display_expand_indexes",
)


def _get_indexes_dict(indexes: Any) -> dict[tuple[str], int]:
    """Return a dictionary of indexes with their variables."""
    return {
        tuple(index_vars.keys()): idx for idx, index_vars in indexes.group_by_index()
    }


def _obj_repr(
    obj: object,
    header_components: list[str],
    sections: list[str],
    *,
    fallback: str | None = None,
) -> str:
    """Return HTML repr of an faninsar object.

    If CSS is not injected (untrusted notebook), fallback to the plain text repr.

    """
    fallback = fallback if fallback is not None else owner_title(obj)
    if xr.get_options().get("display_style") == "text":
        return f"<pre>{escape(fallback)}</pre>"
    header = f"<div class='xr-header'>{''.join(h for h in header_components)}</div>"
    sections = "".join(f"<li class='xr-section-item'>{s}</li>" for s in sections)

    (css_style,) = _load_static_files()
    return (
        "<div class='faninsar-display'>"
        f"<style>{css_style}</style>"
        f"<pre class='xr-text-repr-fallback'>{escape(fallback)}</pre>"
        "<div class='xr-wrap' style='display:none'>"
        f"{header}"
        f"<ul class='xr-sections'>{sections}</ul>"
        "</div>"
        "</div>"
    )


def array_repr(arr: DataArray) -> str:
    """Render a data array as HTML."""
    if isinstance(arr, xr.DataArray):
        return _native_xarray_repr(arr, xr.DataArray)

    dims = OrderedDict((k, v) for k, v in zip(arr.dims, arr.shape, strict=True))
    indexed_dims = arr.xindexes.dims if hasattr(arr, "xindexes") else {}

    obj_type = escape(owner_title(arr))
    arr_name = escape(f"'{arr.name}'") if getattr(arr, "name", None) else ""

    header_components = [
        f"<div class='xr-obj-type'>{obj_type}</div>",
        f"<div class='xr-array-name'>{arr_name}</div>",
        format_dims(dims, indexed_dims),
    ]

    sections = [array_section(arr)]

    if hasattr(arr, "coords"):
        sections.append(coord_section(arr.coords))

    if hasattr(arr, "xindexes"):
        indexes = _get_indexes_dict(arr.xindexes)
        sections.append(index_section(indexes))
    if hasattr(arr, "attrs"):
        sections.append(attr_section(arr.attrs))
    if hasattr(arr, "stats"):
        sections.append(stats_section(arr.stats))

    dims_text = ", ".join(f"{key}: {value}" for key, value in dims.items())
    fallback = f"<{owner_title(arr)} ({dims_text})>\n{_safe_preview(arr)}"
    if hasattr(arr, "stats"):
        fallback += "\nStatistic:\n" + "\n".join(
            f"    {key}: {value}" for key, value in arr.stats.items()
        )
    return _obj_repr(arr, header_components, sections, fallback=fallback)


def dataset_repr(ds: Dataset) -> str:
    """Render a dataset as HTML."""
    if isinstance(ds, xr.Dataset):
        return _native_xarray_repr(ds, xr.Dataset)

    obj_type = owner_title(ds)

    header_components = [f"<div class='xr-obj-type'>{escape(obj_type)}</div>"]

    sections = [
        dim_section(ds),
        coord_section(ds.coords),
        datavar_section(ds.data_vars),
        index_section(_get_indexes_dict(ds.xindexes)),
        attr_section(ds.attrs),
    ]

    return _obj_repr(ds, header_components, sections)


def pairs_repr(pairs: Pairs) -> str:
    """Render a Pairs value as HTML."""
    # function import is delayed to avoid circular import
    from faninsar.plotting.render import HtmlDims

    obj_type = owner_title(pairs)
    dim = HtmlDims({"pairs": len(pairs), "dates": len(pairs.dates)}, sep="=")
    header_components = [
        f"<div class='xr-obj-type'>{escape(obj_type)}</div>",
        f"<div class='xr-array-name'>{''}</div>",
        str(dim),
    ]

    sections = [
        pairs_section(pairs),
        index_section_faninsar(pairs.xindexes),
    ]

    frame = pairs.to_dataframe()
    fallback = (
        f"<{owner_title(pairs)} (pairs: {len(pairs)}, dates: {len(pairs.dates)})>\n"
        + frame.to_string(max_rows=12)
    )
    return _obj_repr(pairs, header_components, sections, fallback=fallback)


def _wrap_datatree_repr(r: str, end: bool = False) -> str:
    """Wrap HTML representation with a tee to the left of it.

    Enclosing HTML tag is a <div> with :code:`display: inline-grid` style.

    Turns:
    [    title    ]
    |   details   |
    |_____________|

    into (A):
    |─ [    title    ]
    |  |   details   |
    |  |_____________|

    or (B):
    └─ [    title    ]
       |   details   |
       |_____________|

    Parameters
    ----------
    r: str
        HTML representation to wrap.
    end: bool
        Specify if the line on the left should continue or end.

        Default is True.

    Returns
    -------
    str
        Wrapped HTML representation.

        Tee color is set to the variable :code:`--xr-border-color`.

    """
    # height of line
    end = bool(end)
    height = "100%" if end is False else "1.2em"
    return "".join(
        [
            "<div style='display: inline-grid; grid-template-columns: 0px 20px auto; width: 100%;'>",  # noqa: E501
            "<div style='",
            "grid-column-start: 1;",
            "border-right: 0.2em solid;",
            "border-color: var(--xr-border-color);",
            f"height: {height};",
            "width: 0px;",
            "'>",
            "</div>",
            "<div style='",
            "grid-column-start: 2;",
            "grid-row-start: 1;",
            "height: 1em;",
            "width: 20px;",
            "border-bottom: 0.2em solid;",
            "border-color: var(--xr-border-color);",
            "'>",
            "</div>",
            "<div style='",
            "grid-column-start: 3;",
            "'>",
            r,
            "</div>",
            "</div>",
        ],
    )


def datatree_repr(dt: DataTree) -> str:
    """Render a DataTree as HTML."""
    return _native_xarray_repr(dt, xr.DataTree)


def _native_xarray_repr(obj: object, xarray_type: type) -> str:
    """Dispatch explicitly so subclasses may delegate here without recursion."""
    from faninsar.plotting.render._xarray_display import FanInSARDisplayMixin

    if isinstance(obj, FanInSARDisplayMixin):
        return FanInSARDisplayMixin._repr_html_(obj)
    return xarray_type._repr_html_(obj)


def repr_inline(
    cls: object | str,
    data_ls: list,
    length: int,
    *args,
    **kwargs,
) -> str:
    """Return the inline representation of the class.

    Parameters
    ----------
    cls : object or str
        Class used to generate the inline representation.
    data_ls : list
        List of data in string format.
    length : int
        Length of the class.
    max_width : int, optional
        Maximum width of the inline representation, by default None.
    *args, **kwargs : optional
        Additional arguments.

    """
    name = cls.__class__.__name__ if not isinstance(cls, str) else cls
    max_width = _parse_max_width(*args, **kwargs)
    string = f"{name}([...], length={length})"
    if len(string) > max_width:
        string = f"{name}(length={length})"
        if len(string) > max_width:
            return ""
        return string

    data_str_used = ""
    all_used = False
    used_data = False
    for i, data in enumerate(data_ls):
        data_str = str(data)
        data_str_used += f"{data_str}, "
        if len(string) + len(data_str_used) > max_width:
            break
        used_data = True
        if i == len(data_ls) - 1:
            all_used = True

    if used_data:
        if all_used:
            string = f"{name}([{data_str_used[:-2]}], length={length})"
        else:
            string = f"{name}([{data_str_used}...], length={length})"

    return string


def _parse_max_width(*args, **kwargs) -> int:
    """Parse the maximum width from the arguments."""
    if args and isinstance(args[0], int):
        return args[0]
    max_width = kwargs.get("max_width")
    if max_width is not None:
        return max_width
    return 75


def _model_attrs(attrs: tuple[tuple[str, str], ...]) -> str:
    """Render bounded projected attribute text."""
    return (
        "<dl class='xr-attrs'>"
        + "".join(
            f"<dt><span>{escape(key)} :</span></dt><dd>{escape(value)}</dd>"
            for key, value in attrs
        )
        + "</dl>"
    )


def _dask_preview(var: DisplayVariable) -> str:
    """Summarize the chunk grid without inspecting the task graph."""
    dask = var.dask
    assert dask is not None
    noun = "chunk" if dask.chunk_count == 1 else "chunks"
    return f"chunksize={dask.chunksize} · {dask.chunk_count} {noun}"


def _dask_details(var: DisplayVariable) -> str:
    """Render a bounded, accessible schematic and projected Dask metadata."""
    from .formatting import _size

    dask = var.dask
    assert dask is not None
    chunk_bytes = _size(dask.chunk_bytes) if dask.chunk_bytes is not None else "unknown"
    noun = "chunk" if dask.chunk_count == 1 else "chunks"
    graph = f"{dask.chunk_count} {noun}"
    if dask.layers is not None:
        graph += f", {dask.layers} layers"
    rows = (
        ("Bytes", _size(var.nbytes), chunk_bytes),
        ("Shape", str(var.shape), str(dask.chunksize)),
        ("Dask graph", graph, ""),
        ("Data type", var.dtype, dask.storage),
    )
    table = (
        "<table aria-label='Dask array metadata'><thead><tr><th></th>"
        "<th scope='col'>Array</th><th scope='col'>Chunk</th></tr></thead><tbody>"
        + "".join(
            f"<tr><th scope='row'>{escape(label)}</th><td>{escape(array)}</td>"
            f"<td>{escape(chunk)}</td></tr>"
            for label, array, chunk in rows
        )
        + "</tbody></table>"
    )
    if any(size == 0 for size in var.shape):
        return (
            f"<div class='xr-dask-details'>{table}"
            "<p>Empty array; no layout shown.</p></div>"
        )

    rank = len(dask.numblocks)
    shown = min(rank, 3)
    approximate = any(boundary is None for boundary in dask.boundaries)
    description = (
        f"Schematic chunk grid for the last {shown} dimensions; "
        f"full grid {dask.numblocks}. "
    )
    if rank == 0:
        description += "Scalar array, one chunk."
    elif approximate:
        description += "Unknown or large axes use at most 12 equally spaced cells."
    else:
        description += "Grid boundaries are proportional to chunk sizes."
    if rank > 3:
        description += " Earlier dimensions are not shown in the diagram."

    def positions(axis: int) -> tuple[float, ...]:
        """Return bounded proportional or clearly described schematic positions."""
        boundary = dask.boundaries[axis]
        if boundary is not None:
            return boundary
        count = min(dask.numblocks[axis], 12)
        return tuple(i / count for i in range(1, count))

    depth = rank >= 3
    x_positions = positions(-1) if rank else ()
    y_positions = positions(-2) if rank >= 2 else ()
    z_positions = positions(-3) if depth else ()
    # The front face is y/x; the shallow top and right faces show the third axis.
    lines = []
    for value in x_positions:
        x = 1 + value * 120
        lines.append(f"<line x1='{x:.2f}' y1='21' x2='{x:.2f}' y2='93'/>")
        if depth:
            lines.append(f"<line x1='{x:.2f}' y1='21' x2='{x + 20:.2f}' y2='1'/>")
    for value in y_positions:
        y = 21 + value * 72
        lines.append(f"<line x1='1' y1='{y:.2f}' x2='121' y2='{y:.2f}'/>")
        if depth:
            lines.append(f"<line x1='121' y1='{y:.2f}' x2='141' y2='{y - 20:.2f}'/>")
    for value in z_positions:
        offset = value * 20
        lines.append(
            f"<line x1='{1 + offset:.2f}' y1='{21 - offset:.2f}' "
            f"x2='{121 + offset:.2f}' y2='{21 - offset:.2f}'/>"
        )
        lines.append(
            f"<line x1='{121 + offset:.2f}' y1='{21 - offset:.2f}' "
            f"x2='{121 + offset:.2f}' y2='{93 - offset:.2f}'/>"
        )
    faces = (
        "<polygon points='1,21 21,1 141,1 121,21'/>"
        "<polygon points='121,21 141,1 141,73 121,93'/>"
        if depth
        else ""
    )
    svg = (
        "<svg viewBox='0 0 143 95' role='img' "
        f"aria-label='{escape(description, quote=True)}'>"
        f"{faces}<rect x='1' y='21' width='120' height='72'/>"
        f"<g>{''.join(lines)}</g></svg>"
    )
    axes = []
    for dim, count in list(zip(var.dims, dask.numblocks, strict=True))[-6:]:
        axes.append(f"<div class='xr-dask-axis'>{escape(dim)}: {count}</div>")
    if rank > 6:
        axes.insert(0, "<div>Earlier axes omitted</div>")
    caption = "Last-three-axis chunk view" if rank > 3 else "Chunk grid (schematic)"
    return (
        f"<div class='xr-dask-details'>{table}<div>{svg}"
        f"<div class='xr-dask-axes'>{''.join(axes)}</div>"
        f"<p>{caption}</p></div></div>"
    )


def _model_variable(var: DisplayVariable) -> str:
    """Render a projected variable with independent accessible controls."""
    attrs_id = f"attrs-{uuid.uuid4()}"
    data_id = f"data-{uuid.uuid4()}"
    indexed = " class='xr-has-index'" if var.is_index else ""
    disabled = " disabled" if not var.attrs else ""
    dims = ", ".join(escape(dim) for dim in var.dims)
    preview = _dask_preview(var) if var.dask else var.preview
    details = _dask_details(var) if var.dask else f"<pre>{escape(var.details)}</pre>"
    return (
        "<li class='xr-var-item'>"
        f"<div class='xr-var-name'><span{indexed}>{escape(var.name)}</span></div>"
        f"<div class='xr-var-dims'>({dims})</div>"
        f"<div class='xr-var-dtype'>{escape(var.dtype)}</div>"
        f"<div class='xr-var-preview xr-preview'>{escape(preview)}</div>"
        f"<input id='{attrs_id}' class='xr-var-attrs-in' type='checkbox'{disabled} aria-label='Show attributes'>"  # noqa: E501
        f"<label for='{attrs_id}' title='Show/Hide attributes'>{_icon('icon-file-text2')}</label>"  # noqa: E501
        f"<input id='{data_id}' class='xr-var-data-in' type='checkbox' aria-label='Show data'>"  # noqa: E501
        f"<label for='{data_id}' title='Show/Hide data repr'>{_icon('icon-database')}</label>"  # noqa: E501
        f"<div class='xr-var-attrs'>{_model_attrs(var.attrs)}</div>"
        f"<div class='xr-var-data'>{details}</div></li>"
    )


def _model_indexes(indexes: tuple[DisplayIndex, ...]) -> str:
    """Render projected index summaries."""
    rows = []
    for index in indexes:
        control = f"index-{uuid.uuid4()}"
        rows.append(
            "<li class='xr-var-item'>"
            f"<div class='xr-index-name'><div>{escape(index.name)}</div></div>"
            f"<div class='xr-index-preview'>{escape(index.type_name)}</div>"
            "<input type='checkbox' disabled><label></label>"
            f"<input id='{control}' class='xr-index-data-in' type='checkbox' aria-label='Show index'>"  # noqa: E501
            f"<label for='{control}' title='Show/Hide index repr'>{_icon('icon-database')}</label>"  # noqa: E501
            f"<div class='xr-index-data'><pre>{escape(index.html_details)}</pre>"
            "</div></li>"
        )
    return "<ul class='xr-var-list'>" + "".join(rows) + "</ul>"


def _expanded(option: str, count: int, threshold: int) -> bool:
    """Resolve the public display option and native automatic threshold."""
    value = xr.get_options().get(option, "default")
    return value if isinstance(value, bool) else count < threshold


def _model_node(
    node: DisplayNode,
    settings: DisplaySettings,
    *,
    tree: bool = False,
    array: bool = False,
    root: bool = True,
    ancestor_sizes: tuple[tuple[str, int], ...] = (),
) -> str:
    """Render dataset sections and recursively connected tree children."""
    sizes = dict(ancestor_sizes)
    sizes.update(node.sizes)
    sections: list[str] = []
    local_coords = tuple(v for v in node.coordinates if not v.inherited)
    inherited = tuple(v for v in node.coordinates if v.inherited)
    if tree and node.children:
        count = len(node.children)
        limit = settings.max_children
        head = (limit + 1) // 2
        tail = limit // 2
        visible = set(range(min(head, count))) | set(
            range(max(head, count - tail), count)
        )
        children = []
        for i, child in enumerate(node.children):
            if i not in visible:
                if i == head:
                    children.append("<div>...</div>")
                continue
            content = (
                "<div class='xr-header'><div class='xr-group-name'>"
                + escape(
                    f"{child.type_label}: {child.path}"
                    if child.type_label
                    else child.path
                )
                + "</div></div><ul class='xr-sections'>"
                + _model_node(
                    child,
                    settings,
                    tree=True,
                    root=False,
                    ancestor_sizes=tuple(sizes.items()),
                )
                + "</ul>"
            )
            children.append(_wrap_datatree_repr(content, end=i == count - 1))
        details = (
            "<div style='display: inline-grid; grid-template-columns: 100%; "
            "grid-column: 1 / -1'>" + "".join(children) + "</div>"
        )
        expanded = _expanded("display_expand_groups", count, 1 if node.data_vars else 6)
        inline = f"({limit}/{count})" if count > limit else ""
        sections.append(
            collapsible_section(
                "Groups",
                inline_details=inline,
                details=details,
                n_items=count,
                collapsed=not expanded,
            )
        )
    show_dims = not array and (
        not tree or local_coords or (root and inherited) or node.data_vars
    )
    if show_dims:
        sections.append(
            collapsible_section(
                "Dimensions",
                inline_details=format_dims(
                    sizes,
                    {v.name: True for v in node.coordinates if v.is_index},
                ),
                enabled=False,
                collapsed=True,
            )
        )
    coord_groups = [("Coordinates", local_coords if tree else node.coordinates)]
    if tree and root and inherited:
        coord_groups.append(("Inherited coordinates", inherited))
    for label, values in (*coord_groups, ("Data variables", node.data_vars)):
        if label == "Data variables" and array:
            continue
        if not values and (tree or label != "Data variables"):
            continue
        option = (
            "display_expand_coords"
            if label != "Data variables"
            else "display_expand_data_vars"
        )
        threshold = 25 if label != "Data variables" else 15
        rows = (
            "<ul class='xr-var-list'>" + "".join(map(_model_variable, values)) + "</ul>"
        )
        sections.append(
            collapsible_section(
                label,
                details=rows,
                n_items=len(values),
                collapsed=not _expanded(option, len(values), threshold),
            )
        )
    indexes = tuple(
        index
        for index in node.indexes
        if settings.default_indexes
        or index.type_name not in ("PandasIndex", "PandasMultiIndex")
    )
    if indexes and not tree:
        sections.append(
            collapsible_section(
                "Indexes",
                details=_model_indexes(indexes),
                n_items=len(indexes),
                collapsed=not _expanded("display_expand_indexes", len(indexes), 0),
            )
        )
    if node.attrs:
        sections.append(
            collapsible_section(
                "Attributes",
                details=_model_attrs(node.attrs),
                n_items=len(node.attrs),
                collapsed=not _expanded("display_expand_attrs", len(node.attrs), 10),
            )
        )
    return "".join(
        f"<li class='xr-section-item'>{section}</li>" for section in sections
    )


def render_html(
    model: DisplayModel,
    settings: DisplaySettings | None = None,
    *,
    dataset_graphic: str = "",
) -> str:
    """Render an owned metadata snapshot as self-contained notebook HTML.

    Parameters
    ----------
    model : DisplayModel
        A bounded snapshot produced by the owned public metadata projection.
    settings : DisplaySettings, optional
        Initial expansion states and text formatting limits.
    dataset_graphic : str, optional
        Trusted SVG markup displayed above array values or below dataset sections.

    Returns
    -------
    str
        Escaped HTML with self-contained styling and keyboard controls.

    """
    from ._metadata import display_settings
    from .formatting import render_text

    settings = settings or display_settings()
    fallback = escape(render_text(model, settings))
    if xr.get_options().get("display_style") == "text":
        return f"<pre>{fallback}</pre>"
    (css,) = _load_static_files()
    header = f"<div class='xr-obj-type'>{escape(model.title)}</div>"
    if model.suffix:
        header += f"<div class='xr-obj-type'>{escape(model.suffix.strip())}</div>"
    if model.name is not None:
        header += f"<div class='xr-obj-name'>{escape(repr(model.name))}</div>"
    if model.kind == "array":
        header += format_dims(
            dict(model.node.sizes),
            {v.name: True for v in model.node.coordinates if v.is_index},
        )
    body = _model_node(
        model.node, settings, tree=model.kind == "tree", array=model.kind == "array"
    )
    if model.kind == "array" and model.variable is not None:
        control = f"section-{uuid.uuid4()}"
        checked = " checked" if settings.expand_data else ""
        var = model.variable
        preview = _dask_preview(var) if var.dask else var.preview
        details = (
            _dask_details(var) if var.dask else f"<pre>{escape(var.details)}</pre>"
        )
        array = (
            "<li class='xr-section-item'><div class='xr-array-wrap'>"
            f"<input id='{control}' class='xr-array-in' type='checkbox'{checked} aria-label='Show data'>"  # noqa: E501
            f"<label for='{control}' title='Show/Hide data repr'>{_icon('icon-database')}</label>"  # noqa: E501
            f"<div class='xr-array-preview xr-preview'><span>{escape(preview)}</span></div>"  # noqa: E501
            f"<div class='xr-array-data'>{details}</div>"
            "</div></li>"
        )
        body = array + body
    for label, content in model.sections:
        section = collapsible_section(
            escape(label),
            details=f"<pre>{escape(content)}</pre>",
            n_items=1,
            collapsed=False,
        )
        body += f"<li class='xr-section-item'>{section}</li>"
    if dataset_graphic and model.kind in ("dataset", "array"):
        graphic = (
            "<li class='xr-section-item'><div class='xr-dataset-graphic'>"
            f"{dataset_graphic}</div></li>"
        )
        body = graphic + body if model.kind == "array" else body + graphic
    return (
        "<div class='faninsar-display'>"
        f"<style>{css}</style><pre class='xr-text-repr-fallback'>{fallback}</pre>"
        "<div class='xr-wrap' style='display:none'>"
        f"<div class='xr-header'>{header}</div><ul class='xr-sections'>{body}</ul></div></div>"  # noqa: E501
    )
