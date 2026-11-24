"""Explicit Network product and reader boundary."""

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
    NetworkProduct,
    NetworkProductIndex,
    NetworkProductKey,
    NetworkProductRecord,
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
    "InterferogramCollection",
    "NetCDFInterferogramReader",
    "NetworkReader",
    "ReaderRegistry",
    "ENTRY_POINT_GROUP",
}


def __getattr__(name: str) -> Any:
    """Lazily resolve path-based Network and reader implementations."""
    if name in _ARRAY_EXPORTS:
        from .readers import _indexed

        return getattr(_indexed, name)
    if name in _READER_EXPORTS:
        if name == "InterferogramCollection":
            from .readers.interferogram import InterferogramCollection

            return InterferogramCollection
        if name == "NetCDFInterferogramReader":
            from .readers.netcdf import NetCDFInterferogramReader

            return NetCDFInterferogramReader
        if name == "NetworkReader":
            from .protocols import NetworkReader

            return NetworkReader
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
    "InterferogramCollection",
    "InterferogramDataset",
    "NetCDFInterferogramReader",
    "NetworkProduct",
    "NetworkProductIndex",
    "NetworkProductKey",
    "NetworkProductRecord",
    "NetworkReader",
    "PhaseConvention",
    "RadarDataArray",
    "ReaderRegistry",
    "SceneDataset",
]
