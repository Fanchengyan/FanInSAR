"""Self-describing raster file stems shared by COG and canonical Zarr writers.

One rule describes both formats::

    <label>[_ml<range>x<azimuth>]_<date-or-pair>[_<unit-id>]_<domain>

The label names the scientific layer, the look marker appears only for real
multilooking, the date or ``reference-secondary`` pair token identifies the
acquisition, an optional unit keeps a per-unit payload distinguishable from a
merged export, and the coordinate domain is always last. The suffix decides the
file format: ``.zarr`` for canonical products and ``.cog.tif`` for COG exports.

The helpers are pure: they validate filename components and never inspect a
product, open a raster, or import a stack or network module. This keeps COG
naming and persisted-product naming in exact agreement without making the
storage layer depend on a higher domain.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "cog_filename",
    "date_token",
    "raster_stem",
    "zarr_name",
]

_DOMAIN_LABELS = frozenset({"radar", "geo"})


def _component(value: object, field: str) -> str:
    """Return one validated filename component.

    Parameters
    ----------
    value : object
        Candidate component.
    field : str
        Human-facing field name used in the error message.

    Returns
    -------
    str
        The component unchanged.

    Raises
    ------
    TypeError
        If *value* is not a string.
    ValueError
        If the string is empty, a path, a traversal component, or contains a
        path separator.

    """
    if not isinstance(value, str):
        message = f"{field} must be a filename component string; got {value!r}"
        raise TypeError(message)
    candidate = Path(value)
    if (
        not value
        or value in {".", ".."}
        or candidate.is_absolute()
        or len(candidate.parts) != 1
        or candidate.name != value
        or "/" in value
        or "\\" in value
    ):
        message = f"{field} must be a safe filename component: {value!r}"
        raise ValueError(message)
    return value


def _resolved_looks(looks: tuple[int, int] | Sequence[int]) -> tuple[int, int]:
    """Return positive integer look factors, preserving range-first order."""
    try:
        ranges, azimuths = (int(value) for value in looks)
    except (TypeError, ValueError) as error:
        message = f"looks must be a two-integer sequence; got {looks!r}"
        raise ValueError(message) from error
    if ranges < 1 or azimuths < 1:
        message = f"looks must be positive; got {looks!r}"
        raise ValueError(message)
    return ranges, azimuths


def date_token(
    *,
    date: str | None = None,
    pair: Sequence[str] | None = None,
) -> str:
    """Return the canonical date or ``reference-secondary`` filename token.

    Parameters
    ----------
    date : str, optional
        Acquisition date label, for example ``"20170110"``.
    pair : sequence of str, optional
        Reference and secondary acquisition labels. The filename token joins
        them with a hyphen; product directories keep their existing underscore
        spelling.

    Returns
    -------
    str
        Validated token, safe as one filename component.

    Raises
    ------
    ValueError
        If neither or both a date and a pair are supplied, or a component is
        unsafe.

    """
    if (date is None) == (pair is None):
        message = "exactly one of date= or pair= is required"
        raise ValueError(message)
    if date is not None:
        return _component(date, "date")
    values = tuple(pair or ())
    if len(values) != 2:
        message = f"pair must contain two acquisition labels; got {pair!r}"
        raise ValueError(message)
    reference = _component(values[0], "pair reference")
    secondary = _component(values[1], "pair secondary")
    return f"{reference}-{secondary}"


def raster_stem(
    *,
    label: str,
    token: str,
    domain: str,
    looks: tuple[int, int] | Sequence[int] = (1, 1),
    unit: str | None = None,
) -> str:
    """Return the shared filename stem for one canonical raster.

    Parameters
    ----------
    label : str
        Scientific layer label, for example ``"slc"``, ``"complex"``, or
        ``"unwrapped_phase"``.
    token : str
        Date or ``reference-secondary`` token returned by :func:`date_token`.
    domain : {"radar", "geo"}
        Coordinate domain; always the last stem segment.
    looks : tuple of int, optional
        Range-first look factors. ``(1, 1)`` omits the look marker.
    unit : str, optional
        Safe per-unit identifier, omitted for merged products.

    Returns
    -------
    str
        ``<label>[_mlRxA]_<token>[_<unit>]_<domain>``.

    Raises
    ------
    ValueError
        If the label, unit, domain, or look factors are invalid.

    """
    resolved_label = _component(label, "raster label")
    resolved_token = _component(token, "date or pair token")
    if domain not in _DOMAIN_LABELS:
        message = f"domain must be 'radar' or 'geo'; got {domain!r}"
        raise ValueError(message)
    ranges, azimuths = _resolved_looks(looks)
    parts = [resolved_label]
    if (ranges, azimuths) != (1, 1):
        parts.append(f"ml{ranges}x{azimuths}")
    parts.append(resolved_token)
    if unit is not None:
        parts.append(_component(unit, "unit id"))
    parts.append(domain)
    return "_".join(parts)


def zarr_name(
    *,
    label: str,
    token: str,
    domain: str,
    looks: tuple[int, int] | Sequence[int] = (1, 1),
    unit: str | None = None,
) -> str:
    """Return the canonical Zarr directory name for one raster payload."""
    stem = raster_stem(
        label=label,
        token=token,
        domain=domain,
        looks=looks,
        unit=unit,
    )
    return f"{stem}.zarr"


def cog_filename(
    *,
    label: str,
    token: str,
    domain: str,
    looks: tuple[int, int] | Sequence[int] = (1, 1),
    unit: str | None = None,
) -> str:
    """Return the COG filename for one exported layer.

    A merged export omits *unit*; a burst product includes its unit token so
    two burst exports of the same pair cannot silently share a destination.
    """
    stem = raster_stem(
        label=label,
        token=token,
        domain=domain,
        looks=looks,
        unit=unit,
    )
    return f"{stem}.cog.tif"
