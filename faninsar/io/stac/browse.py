"""Coordinate-view membership shared by online and portable STAC catalogs."""

from __future__ import annotations

from datetime import date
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


def family_collection(index: Any, view: str, family: str) -> Any | None:
    """Return the real geographic Collection for a browse family, if any."""
    if view != "geo":
        return None
    collection = next((c for c in index.collections if c.family == family), None)
    if collection is None:
        return None
    covered = set(collection.item_ids)
    if any(
        record.family == family
        and coordinate_view(record) == "geo"
        and record.public_id not in covered
        for record in index.records
    ):
        return None
    return collection


def item_title(record: Any) -> str:
    """Return an observation label when authoritative IFG metadata permits."""
    properties = record.item.get("properties", {})
    if record.kind == "ifg" or (
        record.kind == "geocoded" and record.family == "interferograms"
    ):
        pair = properties.get("faninsar:pair")
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            try:
                days = [date.fromisoformat(value).isoformat() for value in pair]
            except (TypeError, ValueError):
                pass
            else:
                if record.kind == "ifg":
                    label = "IFG"
                else:
                    name = properties.get("faninsar:name")
                    label = (
                        f"Geocoded {name}"
                        if isinstance(name, str) and name
                        else "Geocoded product"
                    )
                parts = [f"{label} {days[0]} → {days[1]}"]
                rg = properties.get("faninsar:range_looks")
                az = properties.get("faninsar:azimuth_looks")
                if all(
                    isinstance(value, int) and not isinstance(value, bool) and value > 0
                    for value in (rg, az)
                ):
                    parts.append(f"looks {rg}x{az} (range x azimuth)")
                burst = properties.get("faninsar:burst_id")
                if isinstance(burst, str) and burst:
                    parts.append(f"burst {burst}")
                return " · ".join(parts)
        path = record.source_relative_path
        if path.startswith("ifg/ifg_"):
            return "ifg/" + path.removeprefix("ifg/ifg_")
        return path
    title = properties.get("title")
    if isinstance(title, str) and title:
        return title
    return record.source_relative_path
