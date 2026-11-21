"""FanInSAR-owned text formatting for scientific displays."""

from __future__ import annotations

import numpy as np

from ._metadata import (
    DisplayModel,
    DisplayNode,
    DisplaySettings,
    DisplayVariable,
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
    title: str, variables: tuple[DisplayVariable, ...], settings: DisplaySettings
) -> list[str]:
    """Format one variable section with bounded rows and columns."""
    if not variables:
        return []
    shown = variables[: settings.max_rows]
    width = max(7, max((len(v.name) for v in shown), default=0))
    lines = [title + ":"]
    for variable in shown:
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
    if len(variables) > len(shown):
        lines.append("    ...")
    return lines


def _node_lines(
    node: DisplayNode,
    settings: DisplaySettings,
    *,
    include_inherited: bool = True,
    show_empty: bool = False,
) -> list[str]:
    sizes = ", ".join(f"{name}: {size}" for name, size in node.sizes)
    lines = [f"Dimensions:  ({sizes})"]
    coords = tuple(v for v in node.coordinates if include_inherited or not v.inherited)
    lines.extend(_rows("Coordinates", coords, settings))
    coord_names = {v.name for v in coords}
    without = [name for name, _ in node.sizes if name not in coord_names]
    if without:
        lines.append("Dimensions without coordinates: " + ", ".join(without))
    lines.extend(_rows("Data variables", node.data_vars, settings))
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
            for line in _node_lines(node, settings, include_inherited=False)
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
            variable.details,
        ]
        lines.extend(_rows("Coordinates", model.node.coordinates, settings))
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
    if type(array) is np.ndarray:
        return np.array2string(array, threshold=12, edgeitems=3)
    size = getattr(array, "size", "?")
    dtype = getattr(array, "dtype", "?")
    return f"[{size} values with dtype={dtype}]"
