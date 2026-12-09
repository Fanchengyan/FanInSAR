"""Owned compact text and notebook representations of baselines."""

from __future__ import annotations

import textwrap
from html import escape
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import xarray as xr

from ._metadata import display_settings
from ._xarray_display import owner_title
from .formatting_html import _obj_repr, collapsible_section

if TYPE_CHECKING:
    from faninsar.core.baseline import Baselines


def _indices(count: int, limit: int) -> list[int | None]:
    """Select bounded head and tail positions, with an omission marker."""
    if count <= limit:
        return list(range(count))
    head = (limit + 1) // 2
    tail = limit // 2
    return [*range(head), None, *range(count - tail, count)]


def _date(value: object) -> str:
    """Format a timestamp without hiding a non-midnight time."""
    if pd.isna(value):
        return "NaT"
    stamp = pd.Timestamp(value)
    if stamp == stamp.normalize() and stamp.tzinfo is None:
        return stamp.strftime("%Y-%m-%d")
    return str(stamp)


def _number(value: np.float32) -> str:
    """Format a stored value without losing float32 precision."""
    return "NaN" if np.isnan(value) else str(value)


def _summary(baselines: Baselines) -> list[tuple[str, str]]:
    """Build truthful acquisition and finite-value metadata."""
    dates = baselines.dates
    rows = []
    first, last = dates.min(skipna=True), dates.max(skipna=True)
    if not pd.isna(first):
        delta = last - first
        span = (
            f"{delta.days} d" if delta == pd.Timedelta(days=delta.days) else str(delta)
        )
        rows.append(("Dates", f"{_date(first)} to {_date(last)} ({span})"))
    else:
        rows.append(("Dates", "—"))
    kind = baselines.kind
    if kind is not None:
        rows.append(("Kind", str(kind)))
    reference = baselines.reference_date
    if reference is not None and not pd.isna(reference):
        rows.append(("Reference", _date(reference)))
    values = baselines.values
    finite = np.isfinite(values)
    count = np.count_nonzero(finite)
    rows.append(("Finite", f"{count} / {len(values)}"))
    if count:
        minimum = np.min(values, where=finite, initial=np.inf)
        maximum = np.max(values, where=finite, initial=-np.inf)
        units = baselines.units
        suffix = f" {units}" if units else ""
        rows.append(("Range", f"{_number(minimum)} to {_number(maximum)}{suffix}"))
    else:
        rows.append(("Range", "—"))
    return rows


def _title(baselines: Baselines) -> str:
    """Return the runtime class title and graph counts."""
    pairs = baselines.pairs
    count = "unbound" if pairs is None else str(len(pairs))
    return f"{owner_title(baselines)} (acquisitions: {len(baselines)}, pairs: {count})"


def _value_rows(baselines: Baselines, limit: int) -> list[tuple[str, str]]:
    """Format bounded rows in the original acquisition order."""
    return [
        ("...", "")
        if index is None
        else (_date(baselines.dates[index]), _number(baselines.values[index]))
        for index in _indices(len(baselines), limit)
    ]


def _pair_lines(baselines: Baselines, limit: int) -> list[str]:
    """Format only selected pair names, retaining the graph order."""
    pairs = baselines.pairs
    if pairs is None:
        return []
    return [
        "..." if index is None else pairs[index].name
        for index in _indices(len(pairs), limit)
    ]


def _clip(line: str, width: int) -> str:
    """Constrain a line to the configured display width."""
    return line if len(line) <= width else line[: width - 3] + "..."


def _text(
    title: str,
    summary: list[tuple[str, str]],
    values: list[tuple[str, str]],
    dtype: str,
    units: str | None,
    width: int,
) -> str:
    """Render one projected snapshot as plain text."""
    label_width = max(len(name) for name, _ in summary)
    lines = [f"<{title}>"]
    for name, value in summary:
        prefix = f"{name + ':':<{label_width + 1}}  "
        lines.extend(
            textwrap.wrap(
                f"{prefix}{value}",
                width=width,
                subsequent_indent=" " * len(prefix),
            )
        )
    lines.append(f"Values ({dtype}):")
    baseline_label = f"Baseline ({units})" if units else "Baseline"
    date_width = max([len("Date"), *(len(date) for date, _ in values)])
    value_width = max([len(baseline_label), *(len(value) for _, value in values)])
    lines.append(f"  {'Date':<{date_width}}  {baseline_label:>{value_width}}")
    lines.extend(
        f"  {date:<{date_width}}  {value:>{value_width}}" for date, value in values
    )
    return "\n".join(_clip(line.rstrip(), width) for line in lines)


def baselines_text(baselines: Baselines) -> str:
    """Return a bounded plain-text Baselines representation."""
    settings = display_settings()
    return _text(
        _title(baselines),
        _summary(baselines),
        _value_rows(baselines, settings.max_rows),
        str(baselines.values.dtype),
        baselines.units,
        settings.width,
    )


def baselines_html(baselines: Baselines) -> str:
    """Return an escaped, self-contained notebook representation."""
    settings = display_settings()
    title = _title(baselines)
    summary = _summary(baselines)
    values = _value_rows(baselines, settings.max_rows)
    dtype = str(baselines.values.dtype)
    units = baselines.units
    fallback = _text(title, summary, values, dtype, units, settings.width)
    if xr.get_options()["display_style"] == "text":
        return f"<pre>{escape(fallback)}</pre>"
    metadata = "".join(
        f"<dt>{escape(name)}</dt><dd>{escape(value)}</dd>" for name, value in summary
    )
    label = f"Baseline ({units})" if units else "Baseline"
    rows = "".join(
        f"<tr><td>{escape(date)}</td>"
        f"<td class='baseline-value'>{escape(value)}</td></tr>"
        for date, value in values
    )
    table = (
        "<table class='baseline-table' "
        "aria-label='Baseline values by acquisition date'>"
        "<thead><tr><th scope='col'>Date</th>"
        f"<th scope='col' class='baseline-value'>{escape(label)}</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
    )
    sections = [
        f"<dl class='baseline-metadata'>{metadata}</dl>",
        collapsible_section(
            "Values",
            inline_details=f"{len(baselines)} acquisitions · {escape(dtype)}",
            details=table,
            n_items=len(baselines),
        ),
    ]
    pairs = baselines.pairs
    if pairs is not None:
        names = "".join(
            f"<li>{escape(name)}</li>"
            for name in _pair_lines(baselines, settings.max_rows)
        )
        sections.append(
            collapsible_section(
                "Pairs",
                inline_details=f"{len(pairs)} bound rows",
                details=f"<ul aria-label='Bound pair names'>{names}</ul>",
                n_items=len(pairs),
                collapsed=True,
            )
        )
    return _obj_repr(
        baselines,
        [f"<div class='xr-obj-type'>{escape(title)}</div>"],
        sections,
        fallback=fallback,
    )
