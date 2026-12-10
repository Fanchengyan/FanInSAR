"""Project baseline values into the shared xarray display model."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from ._metadata import DisplayModel, DisplaySettings, display_settings
from ._xarray_display import display_model, html_from_model
from .formatting import render_text
from .formatting_html import render_html

if TYPE_CHECKING:
    from faninsar.core.baseline import Baselines


def _model(baselines: Baselines) -> tuple[DisplayModel, DisplaySettings]:
    """Project acquisition values, metadata, and the selected graph."""
    values = baselines.values
    finite = np.isfinite(values)
    finite_count = int(np.count_nonzero(finite))
    attrs: dict[str, object] = {}
    if baselines.units is not None:
        attrs["units"] = baselines.units
    if baselines.kind is not None:
        attrs["kind"] = baselines.kind
    if baselines.reference_date is not None:
        attrs["reference_date"] = str(baselines.reference_date)
    attrs["finite_count"] = f"{finite_count} / {len(values)}"
    attrs["value_range"] = (
        f"{np.min(values, where=finite, initial=np.inf)} to "
        f"{np.max(values, where=finite, initial=-np.inf)}"
        if finite_count
        else "—"
    )
    pairs = baselines.pairs
    attrs["pair_count"] = len(pairs) if pairs is not None else "unbound"
    view = xr.DataArray(
        values,
        dims=("dates",),
        coords={"dates": pd.DatetimeIndex(baselines.dates)},
        name="baseline",
        attrs=attrs,
    )
    sections: tuple[tuple[str, str], ...] = ()
    if pairs is not None:
        settings = display_settings()
        count = len(pairs)
        limit = settings.max_rows
        if count <= limit:
            indices = list(range(count))
        else:
            head = (limit + 1) // 2
            tail = limit // 2
            indices = [*range(head), None, *range(count - tail, count)]
        names = "\n".join(
            "..." if index is None else pairs[index].name for index in indices
        )
        sections = (("Pairs", names),)
    return display_model(baselines, view, sections=sections)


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

    pairs = baselines.pairs
    section_options = {"Pairs": (len(pairs), True)} if pairs is not None else {}
    return render_html(
        model,
        settings,
        array_graphic=baseline_svg(baselines),
        section_options=section_options,
    )
