"""Frozen geometry and DEM evidence for named radar products."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import Any

import dask.array as da
import numpy as np
import xarray as xr

from faninsar.processing.errors import reject_invalid_state
from faninsar.processing.geometry.api import ConstantDEM, RasterDEM
from faninsar.processing.geometry.grids import GridSpec
from faninsar.processing.geometry.record import radar_geometry_from_record

DEM = "__faninsar_geocode_dem"
DEM_VALIDITY = "__faninsar_geocode_dem_validity"
GRID_VALIDITY = "__faninsar_geocode_grid_validity"


def _grid_record(grid: GridSpec) -> dict[str, Any]:
    return {
        "crs": grid.crs,
        "transform": list(grid.transform[:6]),
        "shape": list(grid.shape),
    }


def _grid(record: dict[str, Any], validity: np.ndarray | None = None) -> GridSpec:
    return GridSpec(
        record["crs"],
        record["transform"],
        shape=tuple(record["shape"]),
        validity=validity,
    )


def capture(source: Any) -> tuple[dict[str, xr.DataArray], dict[str, Any] | None]:  # noqa: PLR0911
    """Capture only locally materialized, interpretable geocoding evidence."""
    stack = source._stack
    if stack is None or source._frame.domain != "radar":
        return {}, None
    if isinstance(stack, FrozenGeocode):
        return stack.assets, copy.deepcopy(stack.evidence)
    reference = getattr(stack, "reference_scene", None)
    record = None if reference is None else reference.radar_geometry
    if reference is None or reference.domain != "radar" or record is None:
        return {}, None
    dem = stack._geometry_dem()
    if not isinstance(dem, (ConstantDEM, RasterDEM)):
        return {}, None
    try:
        radar_geometry_from_record(record)
        shape = tuple(reference.grid_shape)
        if tuple(record["shape"]) != shape:
            return {}, None
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
        return {}, None
    try:
        grid = stack._geocode_destination_grid(None)
    except (ValueError, RuntimeError):
        grid = None
    shapes = {
        tuple(layer.full_radar_shape)
        for cells in source._sources.values()
        for cell in cells.values()
        if cell is not None
        for layer in [cell.layer or cell.base]
        if layer is not None
    }
    if shapes != {shape}:
        return {}, None
    kinds = {}
    for name, cells in source._sources.items():
        values = {
            str(cell.layer.asset_kind)
            for cell in cells.values()
            if cell is not None
            and cell.layer is not None
            and cell.layer.asset_kind is not None
        }
        if len(values) == 1:
            kinds[name] = values.pop()
    assets = {}
    evidence: dict[str, Any] = {
        "record": copy.deepcopy(record),
        "shape": list(shape),
        "grid": None if grid is None else _grid_record(grid),
        "kinds": kinds,
        "dem_product": getattr(getattr(stack, "_dem_source", None), "product", None),
    }
    if grid is not None and grid.validity is not None:
        assets[GRID_VALIDITY] = xr.DataArray(
            da.from_array(grid.validity, chunks=(256, 256)),
            dims=("__geo_grid_y", "__geo_grid_x"),
        )
        evidence["grid_validity"] = True
    if isinstance(dem, ConstantDEM):
        evidence["dem"] = {
            "kind": "constant",
            "height": dem.height,
            "datum": dem.vertical_datum,
        }
    else:
        evidence["dem"] = {
            "kind": "raster",
            "grid": _grid_record(dem.grid),
            "datum": dem.vertical_datum,
        }
        if dem.grid.validity is not None:
            evidence["dem"]["grid_validity"] = True
            assets[DEM_VALIDITY] = xr.DataArray(
                da.from_array(dem.grid.validity, chunks=(256, 256)),
                dims=("__geo_dem_y", "__geo_dem_x"),
            )
        assets[DEM] = xr.DataArray(
            da.from_array(dem.array, chunks=(256, 256)),
            dims=("__geo_dem_y", "__geo_dem_x"),
        )
    return assets, evidence


class FrozenGeocode:
    """Minimal immutable provider using captured radar geometry and DEM only."""

    def __init__(self, evidence: dict[str, Any], raw: xr.Dataset) -> None:
        self.evidence = copy.deepcopy(evidence)
        self.assets = {
            name: raw[name]
            for name in (DEM, DEM_VALIDITY, GRID_VALIDITY)
            if name in raw
        }
        self.config = SimpleNamespace(device="cpu")
        self._geometry = radar_geometry_from_record(evidence["record"])
        self._shape = tuple(evidence["shape"])
        if self._shape != tuple(evidence["record"]["shape"]):
            reject_invalid_state("stored radar geometry has inconsistent shape")
        if evidence.get("grid_validity") and (
            GRID_VALIDITY not in self.assets
            or self.assets[GRID_VALIDITY].dtype.kind != "b"
            or self.assets[GRID_VALIDITY].shape != tuple(evidence["grid"]["shape"])
        ):
            reject_invalid_state("invalid stored geocode grid validity")
        self._grid = None
        info = evidence["dem"]
        if info["kind"] == "constant":
            self._dem = ConstantDEM(info["height"], vertical_datum=info["datum"])
        elif info["kind"] == "raster":
            if (
                DEM not in self.assets
                or self.assets[DEM].shape != tuple(info["grid"]["shape"])
                or self.assets[DEM].dtype != np.dtype("float32")
            ):
                reject_invalid_state("invalid stored geocode DEM raster")
            if info.get("grid_validity") and (
                DEM_VALIDITY not in self.assets
                or self.assets[DEM_VALIDITY].dtype.kind != "b"
                or self.assets[DEM_VALIDITY].shape != self.assets[DEM].shape
            ):
                reject_invalid_state("invalid stored geocode DEM validity")
            self._dem = None
        else:
            reject_invalid_state("invalid stored geocode DEM")

    def _geocode_destination_grid(self, grid: GridSpec | None) -> GridSpec:
        from faninsar.stack.grid import resolve_stack_grid

        if grid is not None:
            return resolve_stack_grid(grid)
        if self.evidence["grid"] is None:
            reject_invalid_state("named product requires an explicit geocode grid")
        if self._grid is None:
            validity = (
                np.asarray(self.assets[GRID_VALIDITY])
                if self.evidence.get("grid_validity")
                else None
            )
            self._grid = _grid(self.evidence["grid"], validity)
        return self._grid

    def _geocode_geometry(self, shape: tuple[int, int]) -> object:
        if tuple(shape) != self._shape:
            reject_invalid_state("stored radar geometry shape does not match product")
        return self._geometry

    def _geometry_dem(self) -> object:
        if self._dem is None:
            info = self.evidence["dem"]
            self._dem = RasterDEM(
                array=np.asarray(self.assets[DEM]),
                grid=_grid(
                    info["grid"],
                    np.asarray(self.assets[DEM_VALIDITY])
                    if info.get("grid_validity")
                    else None,
                ),
                vertical_datum=info["datum"],
            )
        return self._dem

    def _dem_request_bounds(self, bounds: Any) -> Any:
        from faninsar.processing.geometry.dem_view import native_spacing_deg
        from faninsar.processing.geometry.managed_dem import (
            expand_bounds,
            interpolation_margin_deg,
        )

        return (
            None
            if bounds is None
            else expand_bounds(
                bounds,
                interpolation_margin_deg(
                    native_spacing_deg(self.evidence.get("dem_product"))
                ),
            )
        )

    def _ensure_dem_covers_request(self, bounds: Any) -> None:
        from faninsar.processing.geometry.managed_dem import require_dem_coverage

        dem = self._geometry_dem()
        if bounds is not None and isinstance(dem, RasterDEM):
            require_dem_coverage(dem, bounds)

    def _call_with_dem_coverage(self, bounds: Any, operation: Any) -> Any:
        self._ensure_dem_covers_request(bounds)
        return operation()
