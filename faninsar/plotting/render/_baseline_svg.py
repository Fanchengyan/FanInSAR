"""Compact, data-backed SVG previews for baseline values."""

from __future__ import annotations

from html import escape
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from faninsar.core.baseline import Baselines

_MAX_POINTS = 500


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
        Responsive inline SVG, or an empty string for over 500 dates.

    Notes
    -----
    Pairs have day precision and are drawn only when each exact endpoint
    identifies one measured acquisition. Ambiguous duplicate timestamps and
    missing values never acquire inferred connections.

    """
    dates = baselines.dates
    if len(dates) > _MAX_POINTS:
        return ""
    values = baselines.values
    valid = np.isfinite(values) & ~dates.isna()
    indices = np.flatnonzero(valid)
    if not len(indices):
        return ""

    date_numbers = dates.asi8
    valid_dates = date_numbers[indices]
    valid_values = values[indices]
    x_min = int(valid_dates.min())
    x_max = int(valid_dates.max())
    y_min = float(valid_values.min())
    y_max = float(valid_values.max())
    first_index = int(indices[valid_dates.argmin()])
    last_index = int(indices[valid_dates.argmax()])

    edges: list[tuple[int, int]] = []
    pairs = baselines.pairs
    if pairs is not None and len(pairs) and dates.tz is None:
        # Sort the complete date axis before filtering missing values: an invalid
        # middle acquisition must never cause its neighbours to be connected.
        ordered = np.flatnonzero(~dates.isna())
        ordered = ordered[np.argsort(date_numbers[ordered], kind="stable")]
        unique = ~dates.duplicated(keep=False)
        left, right = ordered[:-1], ordered[1:]
        eligible = valid[left] & valid[right] & unique[left] & unique[right]
        left, right = left[eligible], right[eligible]
        if len(left):
            timestamps = dates.to_numpy()
            days = timestamps.astype("datetime64[D]")
            exact = (timestamps[left] == days[left]) & (
                timestamps[right] == days[right]
            )
            left, right = left[exact], right[exact]
            candidates = np.ascontiguousarray(
                np.column_stack((days[left], days[right]))
            )
            pair_values = np.ascontiguousarray(pairs.values)
            row_type = np.dtype((np.void, candidates.dtype.itemsize * 2))
            present = np.isin(
                candidates.view(row_type).ravel(), pair_values.view(row_type).ravel()
            )
            edges = list(zip(left[present], right[present], strict=True))

    label = "Baseline" + (f" ({baselines.units})" if baselines.units else "")
    description = (
        f"{len(indices)} finite acquisitions; {len(edges)} adjacent pair lines."
    )

    def x_pos(index: int) -> float:
        if x_min == x_max:
            return 227.5
        return 90 + 275 * ((int(date_numbers[index]) - x_min) / (x_max - x_min))

    def y_pos(index: int) -> float:
        if y_min == y_max:
            return 90.0
        return 160 - 140 * ((float(values[index]) - y_min) / (y_max - y_min))

    first = pd.Timestamp(dates[first_index])
    last = pd.Timestamp(dates[last_index])
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
        'viewBox="0 0 380 230" '
        'style="width:100%;max-width:380px;height:auto;color:inherit">',
        "<title>Baseline values and bound acquisition pairs</title>",
        f"<desc>{_xml(description)}</desc>",
        '<g fill="none" stroke="currentColor" stroke-opacity="0.5">'
        '<path d="M90 17 V160 H365"/></g>',
        '<g fill="currentColor" font-size="10">'
        f'<text x="12" y="90" text-anchor="middle" '
        f'transform="rotate(-90 12 90)">{_xml(label)}</text>',
        '<text x="227.5" y="218" text-anchor="middle">Dates</text>',
    ]
    y_label = 93 if y_min == y_max else 24
    parts.append(f'<text x="84" y="{y_label}" text-anchor="end">{y_max:.4g}</text>')
    if y_min != y_max:
        parts.append(f'<text x="84" y="163" text-anchor="end">{y_min:.4g}</text>')
    if x_min == x_max:
        parts.append(
            f'<text x="227.5" y="176" text-anchor="middle">'
            f"{_xml(_date_label(first))}</text>"
        )
    else:
        parts.append(f'<text x="90" y="176">{_xml(_date_label(first))}</text>')
        parts.append(
            f'<text x="365" y="190" text-anchor="end">{_xml(_date_label(last))}</text>'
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
