"""Project baseline values into the shared xarray display model."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import xarray as xr

from ._metadata import _scalar
from ._xarray_display import display_model, html_from_model
from .formatting import render_text
from .formatting_html import render_html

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


def baselines_text(baselines: Baselines) -> str:
    """Return a bounded plain-text Baselines representation."""
    model, settings = _model(baselines)
    return render_text(model, settings)


def baselines_html(baselines: Baselines) -> str:
    """Return a notebook representation with an acquisition graph."""
    model, settings = _model(baselines)
    if xr.get_options()["display_style"] == "text":
        return html_from_model(model, settings)
    from ._baseline_svg import baseline_svg

    return render_html(model, settings, dataset_graphic=baseline_svg(baselines))
