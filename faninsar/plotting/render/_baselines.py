"""Project baseline values into the shared xarray display model."""

from __future__ import annotations

from dataclasses import replace
from html import escape
from typing import TYPE_CHECKING

import xarray as xr

from ._metadata import _scalar
from ._xarray_display import display_model
from .formatting import _size, render_text
from .formatting_html import (
    _array_data_section,
    _dataframe_table,
    _load_static_files,
    _model_node,
)

if TYPE_CHECKING:
    from faninsar.core.baseline import Baselines

    from ._metadata import DisplayModel, DisplaySettings


def _model(baselines: Baselines) -> tuple[DisplayModel, DisplaySettings]:
    """Project acquisition values, metadata, and the selected graph."""
    model, settings = display_model(baselines, baselines._as_dataset())
    pairs = baselines.pairs
    # These coordinates are owned by Baselines, so bounded indexing is safe
    # even when their immutable buffers do not own NumPy memory.
    dates = baselines.dates
    sources = {"dates": dates.to_numpy() if dates.tz is None else dates}
    if pairs is not None:
        sources["pairs"] = pairs.names
    previews = {}
    for name, source in sources.items():
        count = min(len(source), settings.max_preview)
        items = [_scalar(source[i], settings.max_string) for i in range(count)]
        if len(source) > count:
            items.append("...")
        previews[name] = (" ".join(items), "array([" + ", ".join(items) + "])")
    coordinates = tuple(
        replace(var, preview=previews[var.name][0], details=previews[var.name][1])
        if var.name in previews
        else var
        for var in model.node.coordinates
    )
    variable = next(var for var in model.node.data_vars if var.name == "baseline")
    model = replace(
        model,
        kind="array",
        name="baseline",
        variable=variable,
        node=replace(
            model.node,
            coordinates=coordinates,
            sizes=tuple(zip(variable.dims, variable.shape, strict=True)),
        ),
    )
    return model, settings


def _counts(baselines: Baselines) -> str:
    """Describe the acquisition and graph counts independently of array shape."""
    pairs = baselines.pairs
    pair_count = len(pairs) if pairs is not None else "None"
    return f"dates: {len(baselines.dates)}, pairs: {pair_count}"


def _text(baselines: Baselines, model: DisplayModel, settings: DisplaySettings) -> str:
    """Render the owned array header with graph counts and normal array details."""
    variable = model.variable
    assert variable is not None
    name = f" {model.name!r}" if model.name is not None else ""
    header = (
        f"<{model.title}{name} ({_counts(baselines)})> "
        f"Size: {_size(variable.nbytes)}{model.suffix}"
    )
    _, _, body = render_text(model, settings).partition("\n")
    return header + "\n" + body


def baselines_text(baselines: Baselines) -> str:
    """Return a bounded plain-text Baselines representation."""
    model, settings = _model(baselines)
    return _text(baselines, model, settings)


def baselines_html(baselines: Baselines) -> str:
    """Return a notebook representation with measured data and its graph."""
    from ._baseline_svg import baseline_svg
    from .html_component import add_svg_string

    model, settings = _model(baselines)
    fallback = escape(_text(baselines, model, settings))
    if xr.get_options()["display_style"] == "text":
        return f"<pre>{fallback}</pre>"
    (css,) = _load_static_files()
    variable = model.variable
    assert variable is not None
    label = "Baseline" + (f" ({baselines.units})" if baselines.units else "")
    frame = baselines.series.to_frame(name=label)
    frame.index.name = None
    frame.columns.name = "Date"
    table = _dataframe_table(frame)
    graph = baseline_svg(baselines)
    if graph:
        content = add_svg_string(
            f'<div style="white-space:nowrap">{table}</div>', graph
        )
        details = f'<div class="xr-baseline-details">{content}</div>'
    else:
        details = table
    data = _array_data_section(
        variable.preview, details, expanded=settings.expand_data, accessible=True
    )
    body = _model_node(model.node, settings, array=True)
    return (
        "<div class='faninsar-display'>"
        f"<style>{css}</style>"
        f"<pre class='xr-text-repr-fallback'>{fallback}</pre>"
        "<div class='xr-wrap' style='display:none'><div class='xr-header'>"
        f"<div class='xr-obj-type'>{escape(model.title)}</div>"
        f"<div class='xr-obj-name'>{escape(repr(model.name))}</div>"
        f"<div>({escape(_counts(baselines))})</div></div>"
        f"<ul class='xr-sections'><li class='xr-section-item'>{data}</li>"
        f"{body}</ul></div></div>"
    )
