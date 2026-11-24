"""Qualified, lazily resolved colormaps for interactive viewers."""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib as mpl
import numpy as np
from matplotlib.colors import Colormap, to_hex

from faninsar.logging import reject, setup_logger

from .cmap_loader import cmaps

logger = setup_logger(__name__)

CATEGORY_SLOTS = 256


def category_indices(values: np.ndarray, *, binary: bool = False) -> np.ndarray:
    """Map literal integer category IDs to stable palette slots.

    IDs separated by multiples of 256 share colors. Binary false and true
    use opposite ends of the palette. Missing support is handled separately.

    Parameters
    ----------
    values : numpy.ndarray
        Literal category values.
    binary : bool, default False
        Map false and true to opposite palette ends.

    Returns
    -------
    numpy.ndarray
        Unsigned palette slots.

    """
    values = np.asarray(values)
    if binary:
        return np.where(values, CATEGORY_SLOTS - 1, 0).astype(np.uint8)
    return np.remainder(values, CATEGORY_SLOTS).astype(np.uint8)


def category_tick_labels(
    values: np.ndarray, valid: np.ndarray, *, binary: bool = False
) -> dict[int, str]:
    """Describe visible literal IDs at a bounded number of color slots.

    Parameters
    ----------
    values : numpy.ndarray
        Literal category values.
    valid : numpy.ndarray
        Boolean support mask for visible values.
    binary : bool, default False
        Label the binary endpoints.

    Returns
    -------
    dict of int to str
        Palette slots and their visible literal labels.

    """
    ids = np.unique(np.asarray(values)[np.asarray(valid, dtype=bool)])
    if binary:
        return {0: "False", 255: "True"}
    if not len(ids):
        return {}
    slots = category_indices(ids)
    present = np.unique(slots)
    if len(present) > 12:
        present = present[np.linspace(0, len(present) - 1, 12, dtype=int)]
    result = {}
    for slot in present:
        members = ids[slots == slot]
        label = " / ".join(str(value) for value in members[:2])
        if len(members) > 2:
            label += f" (+{len(members) - 2})"
        result[int(slot)] = label
    return result


@dataclass(frozen=True, order=True)
class PaletteEntry:
    """A colormap identified by its source and name.

    Attributes
    ----------
    family : str
        Source collection or ``"matplotlib"``.
    name : str
        Name within that collection.

    """

    family: str
    name: str


def catalog() -> tuple[PaletteEntry, ...]:
    """Return available base maps grouped by source without loading samples."""
    entries = []
    project_names = set()
    for family in ("GMT", "SCM", "cmocean", "colorcet", "mintpy"):
        names = getattr(cmaps, family).names
        entries.extend(PaletteEntry(family, name) for name in names)
        project_names.update(names)
    entries.extend(
        PaletteEntry("builtin", n) for n in cmaps.names if n not in project_names
    )
    entries.extend(
        PaletteEntry("matplotlib", n) for n in mpl.colormaps if not n.endswith("_r")
    )
    return tuple(sorted(entries))


def resolve_palette(family: str, name: str, *, reverse: bool = False) -> Colormap:
    """Resolve a qualified map and optionally reverse it.

    Parameters
    ----------
    family : str
        Source collection, ``"builtin"``, or ``"matplotlib"``.
    name : str
        Colormap name in the source collection.
    reverse : bool, default False
        Reverse the chosen map.

    Returns
    -------
    matplotlib.colors.Colormap
        The resolved map.

    Raises
    ------
    ValueError
        If the qualified map is unknown.

    """
    if family == "matplotlib":
        if name not in mpl.colormaps:
            reject(f"Unknown Matplotlib colormap: {name}", ValueError, logger=logger)
        result = mpl.colormaps[name]
    elif family == "builtin":
        entry = PaletteEntry(family, name)
        if entry not in catalog():
            reject(f"Unknown colormap: {family}:{name}", ValueError, logger=logger)
        result = getattr(cmaps, name)
    elif family in {"GMT", "SCM", "cmocean", "colorcet", "mintpy"}:
        loader = getattr(cmaps, family)
        if name not in loader.names:
            reject(f"Unknown colormap: {family}:{name}", ValueError, logger=logger)
        result = getattr(loader, name)
    else:
        reject(f"Unknown colormap family: {family}", ValueError, logger=logger)
    return result.reversed() if reverse else result


def sample_palette(
    family: str, name: str, *, reverse: bool = False, size: int = 256
) -> list[str]:
    """Sample a qualified map as RGBA hex values for other renderers.

    Parameters
    ----------
    family, name : str
        Palette source and name.
    reverse : bool, default False
        Reverse the chosen map.
    size : int, default 256
        Number of samples, at least two.

    Returns
    -------
    list of str
        RGBA hex colors.

    Raises
    ------
    ValueError
        If the palette is unknown or the sample size is below two.

    """
    if size < 2:
        reject("Palette sample size must be at least two", ValueError, logger=logger)
    cmap = resolve_palette(family, name, reverse=reverse)
    return [to_hex(color, keep_alpha=True) for color in cmap(np.linspace(0, 1, size))]


def favorites(role: str | None) -> tuple[PaletteEntry, ...]:
    """Return curated choices for a scientific role.

    Parameters
    ----------
    role : str or None
        Scientific variable role.

    Returns
    -------
    tuple of PaletteEntry
        Suggested qualified palettes.

    """
    if role == "phase":
        names = ("twilight", "hsv")
    elif role in {
        "unwrapped_phase",
        "cumulative_phase",
        "displacement",
        "residual_phase",
    }:
        names = ("RdBu_r", "coolwarm")
    elif role in {"labels", "mask", "footprint"}:
        names = ("tab20", "gray")
    else:
        names = (
            ("gray", "viridis")
            if role in {"amplitude", "intensity", "coherence"}
            else ("viridis", "gray")
        )
    return tuple(PaletteEntry("matplotlib", name) for name in names)
