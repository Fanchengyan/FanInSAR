"""Typed options for managed raster viewers."""

from __future__ import annotations

from typing import Literal, TypedDict


class HistColorbarOptions(TypedDict, total=False):
    """Style options for the raster histogram colorbar."""

    location: Literal["left", "right", "top", "bottom"]
    log: bool
    shrink: float
    fraction: float
    pad: float
    hist_fraction: float
