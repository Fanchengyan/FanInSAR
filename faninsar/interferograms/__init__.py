"""Interferogram products and reader boundary."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .readers._indexed import (
        BurstGeoDataArray,
        BurstMixin,
        BurstRadarDataArray,
        GeoDataArray,
        InSARDataArray,
        InterferogramDataset,
        RadarDataArray,
        SceneDataset,
    )

from .products import (
    AcquisitionKey,
    AssetKind,
    AssetTransform,
    AssetTransformOperation,
    Interferogram,
    InterferogramProduct,
    InterferogramProductIndex,
    InterferogramProductKey,
    PhaseConvention,
)

_ARRAY_EXPORTS = {
    "BurstGeoDataArray",
    "BurstMixin",
    "BurstRadarDataArray",
    "GeoDataArray",
    "InSARDataArray",
    "InterferogramDataset",
    "SceneDataset",
    "RadarDataArray",
}
_READER_EXPORTS = {
    "NetCDFInterferogramReader",
    "InterferogramReader",
    "ReaderRegistry",
    "ENTRY_POINT_GROUP",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve interferogram arrays and reader implementations."""
    if name in _ARRAY_EXPORTS:
        from .readers import _indexed

        return getattr(_indexed, name)
    if name in _READER_EXPORTS:
        if name == "NetCDFInterferogramReader":
            from .readers.netcdf import NetCDFInterferogramReader

            return NetCDFInterferogramReader
        if name == "InterferogramReader":
            from .protocols import InterferogramReader

            return InterferogramReader
        from .registry import (
            ENTRY_POINT_GROUP,
            ReaderRegistry,
        )

        return locals()[name]
    raise AttributeError(name)


__all__ = [
    "ENTRY_POINT_GROUP",
    "AcquisitionKey",
    "AssetKind",
    "AssetTransform",
    "AssetTransformOperation",
    "BurstGeoDataArray",
    "BurstMixin",
    "BurstRadarDataArray",
    "GeoDataArray",
    "InSARDataArray",
    "Interferogram",
    "InterferogramDataset",
    "InterferogramProduct",
    "InterferogramProductIndex",
    "InterferogramProductKey",
    "InterferogramReader",
    "NetCDFInterferogramReader",
    "PhaseConvention",
    "RadarDataArray",
    "ReaderRegistry",
    "SceneDataset",
]
