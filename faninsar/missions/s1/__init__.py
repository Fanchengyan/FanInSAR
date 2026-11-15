"""Sentinel-1 mission package: constants + SAFE reader (same package)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar

from faninsar.logging import reject, setup_logger
from faninsar.missions.base import Sensor, register
from faninsar.missions.s1.annotation import (
    parse_annotation_xml,
)
from faninsar.missions.s1.errors import (
    Sentinel1ProductError,
    reject_product,
)
from faninsar.missions.s1.io import (
    BurstArray,
    RemoteSafe,
    estimate_burst_bytes,
    export_swath_bursts,
    extract_burst,
    extract_bursts,
    extract_remote_burst,
    read_burst_window,
    read_full_burst,
    read_swath_bursts,
    stitch_bursts,
)
from faninsar.missions.s1.orbit import read_eof_orbit
from faninsar.missions.s1.overlap import BurstOverlapWindow, burst_overlap_windows
from faninsar.missions.s1.safe import open_safe_acquisition, open_safe_product
from faninsar.missions.s1.search import (
    S1DualPolarization,
    S1Polarization,
    S1PolarizationRequest,
    S1ProductType,
    normalize_polarizations,
    product_filters,
)
from faninsar.missions.s1.selection import decode_s1_selection, select_s1_acquisitions
from faninsar.missions.s1.types import S1Burst, S1Product, S1Swath

SPEED_OF_LIGHT_M_S: float = 299_792_458.0
S1_C_BAND_WAVELENGTH_M: float = 0.05546576


def __getattr__(name: str) -> Any:
    """Load heavy Sentinel-1 adapters lazily to avoid circular imports."""
    if name == "S1Stack":
        from faninsar.missions.s1.stack import S1Stack

        return S1Stack
    if name == "measure_s1_pair_misreg":
        from faninsar.missions.s1.measure import measure_s1_pair_misreg

        return measure_s1_pair_misreg
    if name == "coregister_s1_scene":
        from faninsar.missions.s1.coregister import coregister_s1_scene

        return coregister_s1_scene
    if name == "S1Search":
        from faninsar.missions.s1.s1search import S1Search

        return S1Search
    if name == "search_acquisitions":
        from faninsar.missions.s1.s1search import search_acquisitions

        return search_acquisitions
    raise AttributeError(name)


def _scene_unit_swath(tag: str) -> str:
    """Return the Sentinel-1 sub-swath encoded in a committed unit tag."""
    parts = str(tag).split("_")
    if len(parts) == 3 and parts[0].startswith("f") and parts[2].startswith("b"):
        return parts[1]
    if len(parts) == 2 and parts[1].startswith("b"):
        return parts[0]
    message = f"Sentinel-1 scene unit tag has no swath identity: {tag!r}"
    return reject(message, ValueError)


@register(name="sentinel1")
class Sentinel1Sensor(Sensor):
    """Sentinel-1 SAFE / ZIP adapter implementing SensorAdapter."""

    name = "sentinel1"
    wavelength_m: float = S1_C_BAND_WAVELENGTH_M
    decode_selection = staticmethod(decode_s1_selection)
    select_acquisitions = staticmethod(select_s1_acquisitions)
    scene_unit_kind = "burst"
    scene_selection_aliases: ClassVar[dict[str, str]] = {
        "bursts": "units",
        "swaths": "swath",
    }

    @staticmethod
    def scene_unit_metadata(units: Any) -> dict[str, tuple[str, ...]]:
        """Return Sentinel-1 swath labels aligned with the scene unit axis."""
        return {"swath": tuple(_scene_unit_swath(unit.tag) for unit in units)}

    @staticmethod
    def resolve_scene_burst_footprints(stack: Any, observations: Any) -> Any:
        """Resolve source-coverage footprints for scene burst observations."""
        from faninsar.missions.s1.scene_bursts import resolve_s1_scene_burst_footprints

        return resolve_s1_scene_burst_footprints(stack, observations)

    def open_product(self, uri: str, **kwargs: Any) -> Any:
        """Open a SAFE directory or ZIP."""
        return open_safe_product(Path(uri), **kwargs)

    def to_slc_product(self, handle: Any, **_kwargs: Any) -> Any:
        """Return the open product handle for production loaders."""
        return handle

    def read_slc_window(self, handle: Any, window: Any, **kwargs: Any) -> Any:
        """Read a complex window when the handle supports it."""
        if hasattr(handle, "read_window"):
            return handle.read_window(window, **kwargs)
        message = "Sentinel1 handle does not expose read_window; use production loaders"
        return reject(message, NotImplementedError)


__all__ = [
    "S1_C_BAND_WAVELENGTH_M",
    "SPEED_OF_LIGHT_M_S",
    "BurstArray",
    "BurstOverlapWindow",
    "RemoteSafe",
    "S1Burst",
    "S1DualPolarization",
    "S1Polarization",
    "S1PolarizationRequest",
    "S1Product",
    "S1ProductType",
    "S1Search",
    "S1Stack",
    "S1Swath",
    "Sentinel1ProductError",
    "Sentinel1Sensor",
    "burst_overlap_windows",
    "coregister_s1_scene",
    "estimate_burst_bytes",
    "export_swath_bursts",
    "extract_burst",
    "extract_bursts",
    "extract_remote_burst",
    "measure_s1_pair_misreg",
    "normalize_polarizations",
    "open_safe_acquisition",
    "open_safe_product",
    "parse_annotation_xml",
    "product_filters",
    "read_burst_window",
    "read_eof_orbit",
    "read_full_burst",
    "read_swath_bursts",
    "reject_product",
    "search_acquisitions",
    "stitch_bursts",
]
