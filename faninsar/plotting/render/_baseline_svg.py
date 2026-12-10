"""Compact, data-backed SVG previews for baseline values."""

from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from faninsar.core.baseline import Baselines

_MAX_POINTS = 500
_MAX_EDGES = 200
_MAX_PAIR_CANDIDATES = 2000


def _xml(value: str) -> str:
    """Escape text and remove characters forbidden by XML 1.0."""
    return escape(
        "".join(
            c
            for c in value
            if c in "\t\n\r"
            or 32 <= ord(c) <= 0xD7FF
            or 0xE000 <= ord(c) <= 0xFFFD
            or 0x10000 <= ord(c) <= 0x10FFFF
        )
    )


def _sample_indices(count: int, limit: int) -> np.ndarray:
    """Return evenly spaced positions without allocating an input-sized array."""
    if count <= limit:
        return np.arange(count, dtype=np.intp)
    return np.linspace(0, count - 1, limit, dtype=np.intp)


def _date_label(date: pd.Timestamp) -> str:
    """Show short dates when midnight is unambiguous; retain time and zone otherwise."""
    if date.tz is None and date == date.normalize():
        return date.strftime("%Y-%m-%d")
    return date.isoformat()


def baseline_svg(baselines: Baselines) -> str:
    """Render a bounded SVG preview of measured values and known pairs.

    Parameters
    ----------
    baselines : Baselines
        Eager acquisition values with an optional bound pair graph.

    Returns
    -------
    str
        Responsive inline SVG. A visible note identifies sampled previews.

    Notes
    -----
    Pairs have day precision and are drawn only when each exact endpoint
    identifies one measured acquisition. Ambiguous duplicate timestamps and
    missing values never acquire inferred connections.

    """
    dates, values = baselines.dates, baselines.values
    valid = np.isfinite(values) & ~dates.isna()
    valid_indices = np.flatnonzero(valid)
    if not len(valid_indices):
        return ""

    date_numbers = dates.asi8
    # Python integers prevent overflow in the span of distant timestamps.
    valid_dates = date_numbers[valid_indices]
    valid_values = values[valid_indices]
    x_min = int(valid_dates.min())
    x_max = int(valid_dates.max())
    y_min = float(valid_values.min())
    y_max = float(valid_values.max())
    first_index = int(valid_indices[valid_dates.argmin()])
    last_index = int(valid_indices[valid_dates.argmax()])
    extrema = {
        first_index,
        last_index,
        int(valid_indices[valid_values.argmin()]),
        int(valid_indices[valid_values.argmax()]),
    }

    pairs = baselines.pairs
    pair_count = 0 if pairs is None else len(pairs)
    candidate_count = min(pair_count, _MAX_PAIR_CANDIDATES)
    edges: list[tuple[int, int]] = []
    drawable_count = 0
    selected = set(extrema)
    if pairs is not None and candidate_count:
        # Count duplicates across all dates, including rows with missing values.
        unique_mask = ~dates.duplicated(keep=False) & valid
        unique_indices = np.flatnonzero(unique_mask)
        unique_dates = dates[unique_indices]
        candidates = pairs.values[_sample_indices(pair_count, candidate_count)]
        # A naive day-valued pair cannot exactly identify a timezone-aware date.
        if unique_dates.tz is None:
            endpoints = unique_dates.get_indexer(candidates.reshape(-1)).reshape(-1, 2)
            drawable = endpoints[(endpoints >= 0).all(axis=1)]
            drawable_count = len(drawable)
            for first, second in drawable[_sample_indices(drawable_count, _MAX_EDGES)]:
                a, b = int(unique_indices[first]), int(unique_indices[second])
                selected.update((a, b))
                edges.append((a, b))

    remaining = _MAX_POINTS - len(selected)
    for position in _sample_indices(
        len(valid_indices), min(remaining, len(valid_indices))
    ):
        selected.add(int(valid_indices[position]))
    # Fill collisions in the evenly spaced sample without exceeding the budget.
    if len(selected) < min(_MAX_POINTS, len(valid_indices)):
        for index in valid_indices:
            selected.add(int(index))
            if len(selected) >= min(_MAX_POINTS, len(valid_indices)):
                break
    indices = sorted(selected)
    sampled = (
        len(indices) < len(valid_indices)
        or candidate_count < pair_count
        or drawable_count > _MAX_EDGES
    )
    label = "Baseline" + (f" ({baselines.units})" if baselines.units else "")
    description = (
        f"{len(indices)} of {len(valid_indices)} finite acquisitions shown; "
        f"{len(edges)} pair lines drawn from {pair_count} bound pairs."
    )
    if sampled:
        description += " Preview sampled."
    elif len(edges) < pair_count:
        description += " Some pairs have unmatched, missing, or ambiguous endpoints."

    def x_pos(index: int) -> float:
        if x_min == x_max:
            return 245.0
        return 75 + 330 * ((int(date_numbers[index]) - x_min) / (x_max - x_min))

    def y_pos(index: int) -> float:
        if y_min == y_max:
            return 66.0
        return 115 - 95 * ((float(values[index]) - y_min) / (y_max - y_min))

    first = pd.Timestamp(dates[first_index])
    last = pd.Timestamp(dates[last_index])
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
        'viewBox="0 0 420 165" '
        'style="width:100%;max-width:420px;height:auto;color:inherit">',
        "<title>Baseline values and bound acquisition pairs</title>",
        f"<desc>{_xml(description)}</desc>",
        '<g fill="none" stroke="currentColor" stroke-opacity="0.5">'
        '<path d="M75 17 V115 H405"/></g>',
        '<g fill="currentColor" font-size="10">'
        f'<text x="5" y="12">{_xml(label)}</text>',
    ]
    y_label = 69 if y_min == y_max else 24
    parts.append(f'<text x="70" y="{y_label}" text-anchor="end">{y_max:.4g}</text>')
    if y_min != y_max:
        parts.append(f'<text x="70" y="118" text-anchor="end">{y_min:.4g}</text>')
    if x_min == x_max:
        parts.append(
            f'<text x="245" y="130" text-anchor="middle">'
            f"{_xml(_date_label(first))}</text>"
        )
    else:
        parts.append(f'<text x="75" y="130">{_xml(_date_label(first))}</text>')
        parts.append(
            f'<text x="405" y="143" text-anchor="end">{_xml(_date_label(last))}</text>'
        )
    if sampled or len(edges) < pair_count:
        parts.append(
            f'<text x="75" y="158" font-size="9">'
            f"{len(indices)}/{len(valid_indices)} finite points · "
            f"{len(edges)}/{pair_count} pairs shown</text>"
        )
    parts.append('</g><g stroke="currentColor" stroke-opacity="0.5" stroke-width="1">')
    parts.extend(
        f'<line x1="{x_pos(a):.2f}" y1="{y_pos(a):.2f}" '
        f'x2="{x_pos(b):.2f}" y2="{y_pos(b):.2f}"/>'
        for a, b in edges
    )
    parts.append('</g><g fill="currentColor">')
    parts.extend(
        f'<circle cx="{x_pos(index):.2f}" cy="{y_pos(index):.2f}" r="2.4"/>'
        for index in indices
    )
    parts.append("</g></svg>")
    return "".join(parts)
