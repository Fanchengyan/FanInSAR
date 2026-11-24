"""Readers for persisted interferogram product collections.

The reader package contains the concrete file-backed implementations used by
explicit interferogram readers. It is separate from the public analysis
workflow and does not expose a second product hierarchy.
"""

from __future__ import annotations

from .geometry import GeometryAssets
from .metadata import (
    GEOMETRY_ASSETS,
    INTERFEROGRAM_ASSETS,
    GeometryAssetName,
    InterferogramAssetName,
)

__all__ = [
    "GEOMETRY_ASSETS",
    "INTERFEROGRAM_ASSETS",
    "GeometryAssetName",
    "GeometryAssets",
    "InterferogramAssetName",
]
