"""Project baseline values into the shared xarray display model."""

from __future__ import annotations

from dataclasses import replace
from html import escape
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from ._metadata import _scalar
from ._xarray_display import display_model
from .formatting import _size, render_text
from .formatting_html import _load_static_files, _model_node, collapsible_section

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


def _date(date: pd.Timestamp) -> str:
    """Format an actual acquisition without discarding time or timezone."""
    from ._baseline_svg import _date_label

    return "—" if pd.isna(date) else _date_label(pd.Timestamp(date))


def _value(value: float, units: str | None) -> str:
    """Format a numeric baseline and its optional units."""
    return f"{value:.6g}" + (f" {units}" if units else "")


def _summary(baselines: Baselines) -> str:
    """Render finite extrema and an unambiguous source reference."""
    dates, values = baselines.dates, baselines.values
    finite = np.flatnonzero(np.isfinite(values))
    extrema = []
    for label, reducer in (("Minimum", np.argmin), ("Maximum", np.argmax)):
        index = int(finite[reducer(values[finite])]) if finite.size else None
        extrema.append((label, index))
    reference = baselines.reference_date
    matches = np.flatnonzero(dates == reference) if reference is not None else []
    ref_index = int(matches[0]) if len(matches) == 1 else None
    if ref_index is not None and not np.isfinite(values[ref_index]):
        ref_index = None
    extrema.append(("Reference", ref_index))
    rows = []
    for label, index in extrema:
        value = "—" if index is None else _value(float(values[index]), baselines.units)
        date = (
            _date(reference)
            if label == "Reference" and reference is not None
            else "—"
            if index is None
            else _date(dates[index])
        )
        rows.append(
            f"<tr><th scope='row'>{label}</th><td>{escape(value)}</td>"
            f"<td>{escape(date)}</td></tr>"
        )
    valid_dates = dates[~dates.isna()]
    if valid_dates.empty:
        span = "—"
    else:
        start, end = valid_dates.min(), valid_dates.max()
        duration = end - start
        elapsed = (
            f"{duration.days} days"
            if duration == pd.Timedelta(days=duration.days)
            else str(duration)
        )
        span = elapsed
    pairs = baselines.pairs
    footer = f"{len(finite)}/{len(values)} valid"
    if pairs is not None:
        footer += f" · {len(pairs)} pairs"
    footer += f" · {span}"
    label = f"{baselines.kind.capitalize()} baseline" if baselines.kind else "Baseline"
    return (
        "<div class='baseline-summary'><div class='baseline-label'>"
        f"{escape(label)}</div>"
        "<table><thead><tr><th></th><th scope='col'>Value</th>"
        "<th scope='col'>Date</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
        f"<div class='baseline-footer'>{escape(footer)}</div></div>"
    )


def _values_table(baselines: Baselines, limit: int) -> str:
    """Render a bounded head and tail of the acquisition values."""
    dates, values = baselines.dates, baselines.values
    count = len(values)
    head = (limit + 1) // 2
    tail = limit // 2
    indices = list(range(min(count, head)))
    if count > limit:
        indices += [-1]
        if tail:
            indices += list(range(count - tail, count))
    else:
        indices += list(range(head, count))
    rows = []
    for index in indices:
        if index == -1:
            rows.append("<tr><td colspan='2'>…</td></tr>")
        else:
            rows.append(
                f"<tr><td>{escape(_date(dates[index]))}</td>"
                f"<td>{escape(_value(float(values[index]), None))}</td></tr>"
            )
    label = "Baseline" + (f" ({baselines.units})" if baselines.units else "")
    return (
        "<table class='baseline-values'><thead><tr><th scope='col'>Date</th>"
        f"<th scope='col'>{escape(label)}</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )


def baselines_html(baselines: Baselines) -> str:
    """Return a notebook representation with summary and acquisition graph."""
    model, settings = _model(baselines)
    fallback = escape(_text(baselines, model, settings))
    if xr.get_options()["display_style"] == "text":
        return f"<pre>{fallback}</pre>"
    from ._baseline_svg import baseline_svg

    (css,) = _load_static_files()
    graph = baseline_svg(baselines)
    graphic = f"<div class='baseline-graph'>{graph}</div>" if graph else ""
    values = collapsible_section(
        "Values",
        inline_details=escape(str(baselines.values.dtype)),
        details=_values_table(baselines, settings.max_rows),
        n_items=len(baselines.values),
        collapsed=True,
    )
    body = _model_node(model.node, settings, array=True)
    return (
        "<div class='faninsar-display faninsar-baselines'>"
        f"<style>{css}"
        ".faninsar-baselines .baseline-overview{display:flex;flex-wrap:wrap;"
        "gap:1em;align-items:center}"
        ".faninsar-baselines .baseline-summary{flex:1 1 260px;min-width:0}"
        ".faninsar-baselines .baseline-graph{flex:1 1 300px;min-width:0}"
        ".faninsar-baselines .baseline-label{font-weight:600;margin-bottom:.3em}"
        ".faninsar-baselines .baseline-footer{font-size:.85em;opacity:.75;"
        "margin-top:.4em}"
        ".faninsar-baselines table{text-align:left;margin:0;"
        "border-collapse:collapse;width:100%}"
        ".faninsar-baselines th,.faninsar-baselines td{padding:.2em .5em;"
        "text-align:left}"
        "</style>"
        f"<pre class='xr-text-repr-fallback'>{fallback}</pre>"
        "<div class='xr-wrap' style='display:none'><div class='xr-header'>"
        f"<div class='xr-obj-type'>{escape(model.title)}</div>"
        f"<div class='xr-obj-name'>{escape(repr(model.name))}</div>"
        f"<div>({escape(_counts(baselines))})</div></div>"
        f"<div class='baseline-overview'>{_summary(baselines)}{graphic}</div>"
        f"<ul class='xr-sections'><li class='xr-section-item'>{values}</li>"
        f"{body}</ul></div></div>"
    )
