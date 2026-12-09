"""Committed physical burst inventory and source-coverage footprints."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr

from faninsar.logging import setup_logger
from faninsar.plotting._canvas import notebook_plot
from faninsar.plotting.viewer.managed import ArrayViewerMixin
from faninsar.processing.errors import reject_invalid_state

if TYPE_CHECKING:
    from faninsar.stack.session import Stack

logger = setup_logger(__name__)


class BurstDataArray(ArrayViewerMixin, xr.DataArray):
    """One source footprint per committed physical burst ID."""

    __slots__ = ()

    @notebook_plot
    def plot(self, ax: Any = None, **kwargs: Any) -> Any:
        """Plot selected footprints with their exact selectable physical IDs."""
        import geopandas as gpd

        from faninsar.plotting.burst_footprints import plot_burst_footprints

        ids = np.atleast_1d(self.coords["bursts"].values)
        geometries = np.atleast_1d(self.values)
        frame = gpd.GeoDataFrame(
            {"burst_id": ids.tolist(), "geometry": geometries.tolist()},
            geometry="geometry",
            crs="EPSG:4326",
        )
        return plot_burst_footprints(frame, ax=ax, physical_ids=True, **kwargs)


def stack_bursts(stack: Stack) -> BurstDataArray | None:
    """Read only the committed Reference inventory and qualified footprints."""
    from faninsar.interferograms.readers._indexed import (
        _scene_unit_identity,
        _sensor_for,
    )

    reference = stack.reference_scene
    if reference is None:
        return None
    identities = _scene_unit_identity(
        reference, _sensor_for(stack, {reference.date_id: reference})
    )
    if not identities:
        return None
    labels = [str(value[1]) for value in identities.values()]
    if len(labels) != len(set(labels)):
        reject_invalid_state("duplicate physical burst IDs in Reference inventory")
    footprints = reference.footprint
    geometry_by_id: dict[str, Any] = {}
    if not footprints.empty and "geometry_method" in footprints:
        if footprints.crs is None or footprints.crs.to_epsg() != 4326:
            reject_invalid_state("Reference burst footprints must use EPSG:4326")
        for _, row in footprints.iterrows():
            if row.geometry_method != "rdr2geo_four_corners":
                continue
            burst_id = str(row.burst_id)
            if burst_id in geometry_by_id:
                reject_invalid_state(f"duplicate Reference footprint ID {burst_id!r}")
            geometry_by_id[burst_id] = row.geometry
    values = np.empty(len(labels), dtype=object)
    for index, label in enumerate(labels):
        values[index] = geometry_by_id.get(label)
    return BurstDataArray(
        values,
        dims=("bursts",),
        coords={
            "bursts": labels,
            "subswath": ("bursts", [v[0] for v in identities.values()]),
        },
        name="footprint",
        attrs={"crs": "EPSG:4326", "faninsar:role": "footprint"},
    )
