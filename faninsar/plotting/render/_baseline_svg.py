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
    """Render a bounded SVG preview of measured baseline values.

    Parameters
    ----------
    baselines : Baselines
        Eager acquisition values.

    Returns
    -------
    str
        Responsive inline SVG, or an empty string for over 500 dates.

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

    label = {
        "perpendicular": "Perpendicular baseline",
        "temporal": "Temporal baseline",
        None: "Baseline",
    }[baselines.kind]
    if baselines.units:
        label += f" ({baselines.units})"
    description = f"{len(indices)} finite acquisitions."

    def x_pos(index: int) -> float:
        if x_min == x_max:
            return 227.5
        return 90 + 275 * ((int(date_numbers[index]) - x_min) / (x_max - x_min))

    def y_pos(index: int) -> float:
        if y_min == y_max:
            return 110.0
        return 190 - 160 * ((float(values[index]) - y_min) / (y_max - y_min))

    first = pd.Timestamp(dates[first_index])
    last = pd.Timestamp(dates[last_index])
    first_label = _date_label(first)
    last_label = _date_label(last)
    y_tick_width = max(len(f"{y_min:.4g}"), len(f"{y_max:.4g}")) * 7
    y_title_x = max(8, 84 - y_tick_width - 10)
    stagger_dates = x_min != x_max and (len(first_label) + len(last_label)) * 7 > 275
    dates_title_y = 238 if stagger_dates else 224
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" role="img" '
        'width="450" height="308" viewBox="0 0 380 260" '
        'style="height:auto;color:inherit">',
        "<title>Baseline values</title>",
        f"<desc>{_xml(description)}</desc>",
        '<g fill="none" stroke="currentColor" stroke-opacity="0.5">'
        '<path d="M90 27 V190 H365"/></g>',
        '<g fill="currentColor" font-size="13">'
        f'<text x="{y_title_x}" y="110" text-anchor="middle" '
        f'transform="rotate(-90 {y_title_x} 110)">{_xml(label)}</text>',
        f'<text x="227.5" y="{dates_title_y}" text-anchor="middle">Dates</text>',
    ]
    y_label = 113 if y_min == y_max else 34
    parts.append(f'<text x="84" y="{y_label}" text-anchor="end">{y_max:.4g}</text>')
    if y_min != y_max:
        parts.append(f'<text x="84" y="193" text-anchor="end">{y_min:.4g}</text>')
    if x_min == x_max:
        parts.append(
            f'<text x="227.5" y="206" text-anchor="middle">{_xml(first_label)}</text>'
        )
    else:
        parts.append(f'<text x="90" y="206">{_xml(first_label)}</text>')
        last_y = 220 if stagger_dates else 206
        parts.append(
            f'<text x="365" y="{last_y}" text-anchor="end">{_xml(last_label)}</text>'
        )
    parts.append('</g><g fill="currentColor">')
    parts.extend(
        f'<circle cx="{x_pos(index):.2f}" cy="{y_pos(index):.2f}" r="2.4"/>'
        for index in indices
    )
    parts.append("</g></svg>")
    return "".join(parts)
