"""Coordinate-view membership shared by online and portable STAC catalogs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from collections.abc import Callable

View = Literal["geo", "radar", "lazy", "neutral"]
VIEW_TITLES: dict[View, str] = {
    "geo": "Geocoded (on disk)",
    "radar": "Radar (on disk)",
    "lazy": "Lazy Geocode",
}
VIEW_SUFFIXES: dict[View, str] = {"geo": "geo", "radar": "radar", "lazy": "lazy geo"}


def coordinate_view(record: Any) -> Literal["geo", "radar", "neutral"]:
    """Identify the persisted grid from domain metadata and real extent."""
    properties = record.item.get("properties", {})
    domain = properties.get("faninsar:mask_domain", properties.get("faninsar:domain"))
    if domain == "radar":
        return "radar"
    if domain == "geo" or record.bbox is not None:
        return "geo"
    return "neutral"


def members(
    index: Any, *, preview_available: Callable[[Any], bool] | None = None
) -> dict[View, list[Any]]:
    """Partition records into persisted grids and eligible lazy presentations."""
    result: dict[View, list[Any]] = {"geo": [], "radar": [], "lazy": [], "neutral": []}
    for record in index.records:
        view = coordinate_view(record)
        result[view].append(record)
        if (
            view == "radar"
            and preview_available is not None
            and preview_available(record)
        ):
            result["lazy"].append(record)
    return result


def populated(groups: dict[View, list[Any]]) -> list[View]:
    """Return nonempty views in deterministic presentation order."""
    return [view for view in ("geo", "radar", "lazy") if groups[view]]


def family_title(view: View, family: str) -> str:
    """Return a coordinate-qualified title, or a neutral legacy title."""
    if view == "neutral":
        return family
    return f"{family} ({VIEW_SUFFIXES[view]})"
