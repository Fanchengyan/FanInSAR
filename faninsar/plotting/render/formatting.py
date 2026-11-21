"""FanInSAR-owned text formatting for scientific displays.

Layout based on xarray (Copyright 2014-2024 xarray Developers), Apache-2.0:
https://www.apache.org/licenses/LICENSE-2.0
"""

from __future__ import annotations

import xarray as xr

from ._metadata import (
    DisplayModel,
    DisplayNode,
    DisplaySettings,
    DisplayVariable,
    _preview,
    _safe_array,
    display_settings,
)


def _size(size: int) -> str:
    """Format a byte count in compact decimal units."""
    value = float(size)
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if value < 1000 or unit == "TB":
            return f"{value:g}{unit}"
        value /= 1000
    return f"{size}B"


def _rows(
    title: str,
    variables: tuple[DisplayVariable, ...],
    settings: DisplaySettings,
    *,
    width: int | None = None,
    expanded: bool = True,
) -> list[str]:
    """Format a mapping with native-style row counts and head/tail limits."""
    if not variables:
        return []
    width = width if width is not None else max([7, *(len(v.name) for v in variables)])
    total = len(variables)
    if not expanded:
        return [f"{title}: ({total})"]
    truncated = total > settings.max_rows
    lines = [f"{title}: ({settings.max_rows}/{total})" if truncated else f"{title}:"]
    if truncated:
        first = (settings.max_rows + 1) // 2
        last = settings.max_rows // 2
        shown = list(variables[:first])
        if last:
            shown += [None, *variables[-last:]]
    else:
        shown = list(variables)
    for variable in shown:
        if variable is None:
            lines.append(f"    {'...':<{width}}  ...")
            continue
        marker = "*" if variable.is_index else " "
        dims = f"({', '.join(variable.dims)}) " if variable.dims else ""
        prefix = (
            f"  {marker} {variable.name:<{width}}  {dims}{variable.dtype} "
            f"{_size(variable.nbytes)} "
        )
        preview = variable.preview
        available = max(0, settings.width - len(prefix))
        if len(preview) > available:
            preview = preview[: max(0, available - 3)] + "..."
        lines.append(prefix + preview)
    return lines


def _node_lines(
    node: DisplayNode,
    settings: DisplaySettings,
    *,
    include_inherited: bool = True,
    show_empty: bool = False,
) -> list[str]:
    width = max([7, *(len(v.name) for v in (*node.coordinates, *node.data_vars))])
    sizes = ", ".join(f"{name}: {size}" for name, size in node.sizes)
    lines = [f"{'Dimensions:':<{width + 6}}({sizes})"]
    coords = tuple(v for v in node.coordinates if not v.inherited)
    inherited = tuple(v for v in node.coordinates if v.inherited)
    lines.extend(
        _rows(
            "Coordinates",
            coords,
            settings,
            width=width,
            expanded=settings.expand_coords,
        )
    )
    if include_inherited:
        lines.extend(
            _rows(
                "Inherited coordinates",
                inherited,
                settings,
                width=width,
                expanded=settings.expand_coords,
            )
        )
    coord_names = {v.name for v in node.coordinates}
    without = [name for name, _ in node.sizes if name not in coord_names]
    if without:
        lines.append("Dimensions without coordinates: " + ", ".join(without))
    lines.extend(
        _rows(
            "Data variables",
            node.data_vars,
            settings,
            width=width,
            expanded=settings.expand_data_vars,
        )
    )
    if show_empty and not node.data_vars:
        lines.extend(("Data variables:", "    *empty*"))
    indexes = tuple(
        index
        for index in node.indexes
        if settings.default_indexes
        or index.type_name not in ("PandasIndex", "PandasMultiIndex")
    )
    if indexes:
        lines.append("Indexes:")
        lines.extend(
            f"    {index.name}: {index.summary}"
            for index in indexes[: settings.max_rows]
        )
    if node.attrs:
        if not settings.expand_attrs:
            lines.append(f"Attributes: ({len(node.attrs)})")
            return lines
        lines.append("Attributes:")
        width = max([7, *(len(key) for key, _ in node.attrs)])
        lines.extend(
            f"    {key + ':':<{width + 1}}  {value}" for key, value in node.attrs
        )
    return lines


def _tree_lines(
    node: DisplayNode,
    settings: DisplaySettings,
    prefix: str = "",
    *,
    root: bool = True,
    last: bool = True,
) -> list[str]:
    branch = "" if root else ("└── " if last else "├── ")
    lines = [f"{prefix}{branch}Group: {node.path}"]
    child_prefix = prefix + ("" if root else ("    " if last else "│   "))
    content_prefix = (
        "│   "
        if root and node.children
        else ("    " if root else child_prefix + "    ")
    )
    if (
        node.sizes
        or any(not v.inherited for v in node.coordinates)
        or node.data_vars
        or node.attrs
    ):
        lines.extend(
            content_prefix + line
            for line in _node_lines(node, settings, include_inherited=root)
        )
    for index, child in enumerate(node.children):
        lines.extend(
            _tree_lines(
                child,
                settings,
                child_prefix,
                root=False,
                last=index == len(node.children) - 1,
            )
        )
    return lines


def render_text(model: DisplayModel, settings: DisplaySettings | None = None) -> str:
    """Render a projected snapshot without xarray's formatting machinery.

    Parameters
    ----------
    model : DisplayModel
        Immutable metadata snapshot.
    settings : DisplaySettings, optional
        Output bounds.

    Returns
    -------
    str
        Human-readable xarray-style text.

    """
    settings = settings or display_settings()
    if model.kind == "tree":
        name = f" {model.name!r}" if model.name is not None else ""
        lines = [
            f"<{model.title}{name}>{model.suffix}",
            *_tree_lines(model.node, settings),
        ]
    elif model.kind == "array":
        variable = model.variable
        assert variable is not None
        name = f" {model.name!r}" if model.name is not None else ""
        dims = ", ".join(
            f"{key}: {size}"
            for key, size in zip(variable.dims, variable.shape, strict=True)
        )
        lines = [
            f"<{model.title}{name} ({dims})> Size: "
            f"{_size(variable.nbytes)}{model.suffix}",
            variable.details if settings.expand_data else variable.preview,
        ]
        lines.extend(
            _rows(
                "Coordinates",
                model.node.coordinates,
                settings,
                expanded=settings.expand_coords,
            )
        )
        coord_names = {v.name for v in model.node.coordinates}
        without = [dim for dim in variable.dims if dim not in coord_names]
        if without:
            lines.append("Dimensions without coordinates: " + ", ".join(without))
        if model.node.attrs:
            lines.extend(
                _node_lines(
                    DisplayNode(None, "/", (), 0, (), (), (), model.node.attrs, ()),
                    settings,
                )[1:]
            )
    else:
        lines = [
            f"<{model.title}>{model.suffix} Size: {_size(model.node.nbytes)}",
            *_node_lines(model.node, settings, show_empty=True),
        ]
    for title, body in model.sections:
        lines.extend((f"{title}:", body))
    return "\n".join(lines)


def short_data_repr(array: object) -> str:
    """Return a bounded preview for a directly supplied eager NumPy array."""
    if _safe_array(array):
        variable = xr.Variable(tuple(f"dim_{i}" for i in range(array.ndim)), array)
        return _preview(variable, display_settings())[1]
    size = getattr(array, "size", "?")
    dtype = getattr(array, "dtype", "?")
    return f"[{size} values with dtype={dtype}]"
