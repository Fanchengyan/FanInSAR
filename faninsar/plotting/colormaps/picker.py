"""Qualified, lazily resolved colormaps for interactive viewers."""

from __future__ import annotations

from dataclasses import dataclass, field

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


# Classifications are explicit, not inferred from a palette's name or colors.
# Matplotlib: https://matplotlib.org/stable/gallery/color/colormap_reference.html
# SCM: https://www.fabiocrameri.ch/colourmaps/
# cmocean: https://matplotlib.org/cmocean/
# ColorCET aliases and categories: https://colorcet.holoviz.org/user_guide/Continuous.html
# GMT: https://docs.generic-mapping-tools.org/dev/reference/cpts.html
_CATEGORIES = {
    "builtin": {
        "cyclic": "coronaO coronaDeepO nacreO nacreDeepO opalO opalLCO opalDO opalLCDO"
    },
    "matplotlib": {
        "sequential": (
            "viridis plasma inferno magma cividis Greys Purples Blues Greens "
            "Oranges Reds YlOrBr YlOrRd OrRd PuRd RdPu BuPu GnBu PuBu YlGnBu "
            "PuBuGn BuGn YlGn gray bone pink spring summer autumn winter cool "
            "Wistia hot afmhot gist_heat copper gist_gray gist_yarg binary "
        ),
        "diverging": (
            "PiYG PRGn BrBG PuOr RdGy RdBu RdYlBu RdYlGn Spectral coolwarm bwr "
            "seismic berlin managua vanimo "
        ),
        "cyclic": "twilight twilight_shifted hsv",
        "qualitative": (
            "Pastel1 Pastel2 Paired Accent okabe_ito Dark2 Set1 Set2 Set3 "
            "tab10 tab20 tab20b tab20c "
        ),
        "miscellaneous": (
            "flag prism ocean gist_earth terrain gist_stern gnuplot gnuplot2 "
            "CMRmap cubehelix brg gist_rainbow rainbow jet turbo nipy_spectral "
            "gist_ncar "
        ),
    },
    "SCM": {
        "sequential": (
            "acton bamako batlow batlowK batlowW bilbao buda davos devon grayC "
            "hawaii imola lajolla lapaz lipari navia nuuk oslo tokyo turku "
        ),
        "diverging": "bam berlin broc cork lisbon managua roma tofino vanimo vik",
        "cyclic": "bamO brocO corkO romaO vikO",
        "multi-sequential": "bukavu fes glasgow oleron",
    },
    "colorcet": {
        "sequential": "bgy bgyw blues bmw bmy dimgray fire gray kb kbc kg kgy kr",
        "diverging": "bjy bkr bky bwy coolwarm cwr gwv",
        "cyclic": "colorwheel",
        "isoluminant": "isolum",
        "rainbow": "rainbow",
    },
    "GMT": {
        "cyclic": "cyclic",
        "sequential": "viridis plasma inferno magma gray hot cool copper",
    },
    "cmocean": {
        "sequential": (
            "thermal haline solar ice gray deep dense algae matter turbid "
            "speed amp tempo rain "
        ),
        "diverging": "topo balance delta curl diff tarn",
        "cyclic": "phase",
    },
}
_CATEGORY_LOOKUP = {
    (family, name): category
    for family, groups in _CATEGORIES.items()
    for category, names in groups.items()
    for name in names.split()
}


def _category(family: str, name: str) -> str:
    """Return sourced metadata, preserving unknown for unclassified entries."""
    return _CATEGORY_LOOKUP.get((family, name.removesuffix("_r")), "unknown")


def _generated_reverse(name: str) -> bool:
    """Identify standard Matplotlib reverse maps without hiding overrides."""
    if not name.endswith("_r") or name[:-2] not in mpl.colormaps:
        return False
    points = np.linspace(0, 1, 256)
    return bool(
        np.allclose(
            mpl.colormaps[name](points), mpl.colormaps[name[:-2]].reversed()(points)
        )
    )


@dataclass(frozen=True, order=True)
class PaletteEntry:
    """A colormap identified by its source and name.

    Attributes
    ----------
    family : str
        Source collection or ``"matplotlib"``.
    name : str
        Name within that collection.
    category : str
        Scientific category, or ``unknown`` when unclassified.

    """

    family: str
    name: str
    category: str = field(default="unknown", compare=False)


def catalog(
    *, family: str | None = None, category: str | None = None, query: str = ""
) -> tuple[PaletteEntry, ...]:
    """Return qualified palettes matching optional filters.

    Parameters
    ----------
    family : str or None, optional
        Source collection; None includes all collections.
    category : str or None, optional
        Scientific category, including ``unknown``; None includes all.
    query : str, default ""
        Case-insensitive substring of the qualified name.

    Returns
    -------
    tuple of PaletteEntry
        Matching palettes in qualified order.

    """
    entries = []
    project_names = set()
    for source_family in ("GMT", "SCM", "cmocean", "colorcet", "mintpy"):
        names = getattr(cmaps, source_family).names
        entries.extend(
            PaletteEntry(source_family, name, _category(source_family, name))
            for name in names
        )
        project_names.update(names)
    entries.extend(
        PaletteEntry("builtin", n, _category("builtin", n))
        for n in cmaps.names
        if n not in project_names
    )
    entries.extend(
        PaletteEntry("matplotlib", n, _category("matplotlib", n))
        for n in mpl.colormaps
        if not _generated_reverse(n)
    )
    query = query.casefold().strip()
    return tuple(
        sorted(
            entry
            for entry in entries
            if (family is None or entry.family == family)
            and (category is None or entry.category == category)
            and (not query or query in f"{entry.family}:{entry.name}".casefold())
        )
    )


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
        if (
            name not in mpl.colormaps
            and name.endswith("_r")
            and name[:-2] in mpl.colormaps
        ):
            name, reverse = name[:-2], not reverse
        if name not in mpl.colormaps:
            reject(f"Unknown Matplotlib colormap: {name}", ValueError, logger=logger)
        result = mpl.colormaps[name]
    elif family == "builtin":
        if name.endswith("_r") and name not in cmaps.names and name[:-2] in cmaps.names:
            name, reverse = name[:-2], not reverse
        entry = PaletteEntry(family, name)
        if entry not in catalog():
            reject(f"Unknown colormap: {family}:{name}", ValueError, logger=logger)
        result = getattr(cmaps, name)
    elif family in {"GMT", "SCM", "cmocean", "colorcet", "mintpy"}:
        loader = getattr(cmaps, family)
        if (
            name.endswith("_r")
            and name not in loader.names
            and name[:-2] in loader.names
        ):
            name, reverse = name[:-2], not reverse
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


def favorites(
    role: str | None, *, component: str | None = None
) -> tuple[PaletteEntry, ...]:
    """Return curated choices for a scientific role.

    Parameters
    ----------
    role : str or None
        Scientific variable role.
    component : str or None, optional
        Complex projection, used to select signed I/Q palettes.

    Returns
    -------
    tuple of PaletteEntry
        Suggested qualified palettes.

    """
    if component in {"real", "imag"}:
        names = ("RdBu_r", "coolwarm")
    elif role in {"phase", "circular_phase"}:
        names = ("twilight", "hsv")
    elif role in {
        "unwrapped_phase",
        "linear_phase",
        "cumulative_phase",
        "displacement",
        "residual_phase",
    }:
        names = ("RdBu_r", "coolwarm")
    elif role in {"labels", "mask", "footprint"}:
        names = ("tab20", "gray")
    else:
        names = ("viridis", "gray")
    return tuple(
        PaletteEntry("matplotlib", name, _category("matplotlib", name))
        for name in names
    )
