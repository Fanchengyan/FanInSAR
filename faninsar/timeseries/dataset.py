"""Labeled views of scientific time-series results."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

import numpy as np
import xarray as xr

from faninsar.core.dataset_reductions import _carry_reduced_masks, _is_reduced_mask
from faninsar.logging import reject, setup_logger
from faninsar.plotting.render._xarray_display import FanInSARDisplayMixin
from faninsar.plotting.viewer.accessor import (
    DatasetViewerMixin,
    remember_view,
    trusted_full_view,
)
from faninsar.plotting.viewer.managed import bind_array

if TYPE_CHECKING:
    from faninsar.interferograms.readers._indexed import InSARDataArray
    from faninsar.timeseries.results import TimeSeries

logger = setup_logger(__name__)


def _decode_support(values: Any, support: Any) -> Any:
    """Decode a support bitmap without loading or rechunking sample data."""
    chunks = getattr(values, "chunks", None)
    if chunks is not None and hasattr(support, "rechunk"):
        support = support.rechunk(chunks[-support.ndim :])
    missing = complex(np.nan, np.nan) if values.dtype.kind == "c" else np.nan
    return np.where(support, values, missing)


def _normalize_legacy_support(dataset: xr.Dataset) -> xr.Dataset:
    """Consume legacy boolean masks while preserving each variable's support."""
    from faninsar.core.xarray_support import (
        _same_support,
        native_dataset_with_supports,
        spatial_valid_region,
    )

    shared = dataset.get("valid_mask")
    residual = dataset.get("residual_valid_mask")
    shared = shared if shared is not None and shared.dtype.kind == "b" else None
    residual = residual if residual is not None and residual.dtype.kind == "b" else None
    if shared is None and residual is None:
        return dataset
    supports: dict[str, xr.DataArray | None] = {}
    region = dataset.coords.get("valid_region")
    for name, array in dataset.data_vars.items():
        if name in {"valid_mask", "residual_valid_mask"}:
            continue
        reference = array.attrs.get("faninsar:valid_mask")
        support = dataset.get(reference) if reference else None
        if reference is None:
            support = (
                residual
                if name == "residual_phase" and residual is not None
                else region
                if region is not None
                else shared
            )
        if support is not None and not set(support.dims).issubset(array.dims):
            support = None
        supports[str(name)] = support
    consumed = [
        name
        for name, value in (("valid_mask", shared), ("residual_valid_mask", residual))
        if value is not None
    ]
    dataset = dataset.drop_vars(consumed)
    common = (
        shared is not None
        and residual is None
        and bool(supports)
        and all(
            support is not None and _same_support(shared, support)
            for support in supports.values()
        )
    )
    if common and shared is not None and "valid_region" not in dataset.coords:
        region = spatial_valid_region(shared.variable)
        if region is not None:
            dataset = dataset.assign_coords(valid_region=region)
    return native_dataset_with_supports(dataset, supports)


def _normalize_dynamic_region(dataset: xr.Dataset) -> xr.Dataset:
    """Retain exact input support while exposing only its spatial union."""
    from faninsar.core.xarray_support import (
        SUPPORT_REFERENCE,
        native_dataset_with_supports,
        spatial_valid_region,
    )

    if "valid_region" not in dataset.coords:
        return dataset
    original = dataset.coords["valid_region"]
    region = spatial_valid_region(original.variable)
    if region is None or region.dims == original.dims:
        return dataset
    supports: dict[str, xr.DataArray | None] = {}
    for name, array in dataset.data_vars.items():
        reference = array.attrs.get(SUPPORT_REFERENCE)
        support = dataset.coords.get(reference) if reference else None
        if reference is None and set(original.dims).issubset(array.dims):
            support = original
        supports[str(name)] = support
    dataset = dataset.drop_vars("valid_region").assign_coords(valid_region=region)
    dataset = native_dataset_with_supports(dataset, supports)
    for name, support in supports.items():
        if support is None:
            dataset[name].attrs[SUPPORT_REFERENCE] = ""
    return dataset


class TimeSeriesDataset(DatasetViewerMixin, FanInSARDisplayMixin, xr.Dataset):
    """Native labeled view of a cumulative time-series result."""

    __slots__ = (
        "_faninsar_binding",
        "_faninsar_full_view",
        "_faninsar_reduced_masks",
        "_faninsar_session",
        "_faninsar_view_evidence",
    )

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Construct a time-series view and qualify known physical variables."""
        normalized = xr.Dataset(*args, **kwargs)
        if (
            "valid_region" in normalized.data_vars
            and normalized["valid_region"].dtype.kind == "b"
        ):
            normalized = normalized.set_coords("valid_region")
        normalized = _normalize_dynamic_region(_normalize_legacy_support(normalized))
        super().__init__(normalized.data_vars, normalized.coords, normalized.attrs)
        from faninsar.core.variable_role import VariableRole

        roles = {
            "los_displacement": VariableRole.DISPLACEMENT,
            "cumulative_phase": VariableRole.CUMULATIVE_PHASE,
            "residual_phase": VariableRole.RESIDUAL_PHASE,
        }
        for name, role in roles.items():
            if name not in self.data_vars:
                continue
            array = super().__getitem__(name)
            if "faninsar:role" in array.attrs:
                continue
            units = array.attrs.get("units")
            allowed_units = (
                {"m", "mm"}
                if role == VariableRole.DISPLACEMENT
                else {"rad", "radian", "radians"}
            )
            if array.dtype.kind != "f" or units not in allowed_units:
                continue
            self[name] = array.assign_attrs(
                {**array.attrs, "faninsar:role": role.value}
            )

    def __getitem__(self, key: Any) -> Any:
        """Return managed scientific arrays while preserving context."""
        result = super().__getitem__(key)
        if (
            isinstance(key, str)
            and key in self._coord_names
            and isinstance(result, xr.DataArray)
        ):
            from faninsar.interferograms.readers._indexed import InSARDataArray

            return InSARDataArray.from_array(result)
        if (
            isinstance(key, str)
            and key in self.data_vars
            and isinstance(result, xr.DataArray)
        ):
            from faninsar.interferograms.readers._indexed import (
                InSARDataArray,
                _shared_dataset_support,
            )

            reference = result.attrs.get("faninsar:valid_mask")
            support = result.coords.get(reference) if reference else None
            if key == "residual_phase" and "residual_valid_mask" in self:
                candidate = super().__getitem__("residual_valid_mask")
                if candidate.dtype.kind == "b" or not _is_reduced_mask(
                    self, "residual_valid_mask"
                ):
                    support = candidate
            elif key in {"valid_mask", "residual_valid_mask"}:
                support = None
            elif support is None and reference is None:
                support = _shared_dataset_support(self, result)
            return bind_array(
                InSARDataArray.from_array(result, support=support),
                self,
                key,
            )
        if isinstance(result, TimeSeriesDataset):
            _carry_reduced_masks(self, result)
            from faninsar.interferograms.readers._indexed import _shared_dataset_support

            if "valid_mask" in self.data_vars and "valid_mask" not in result.variables:
                for name in result.data_vars:
                    array = super(TimeSeriesDataset, result).__getitem__(name)
                    support = _shared_dataset_support(self, array)
                    if support is not None:
                        result = result.assign_coords(valid_mask=support)
                        break
            if (
                "residual_phase" in result.data_vars
                and "residual_valid_mask" in self.data_vars
                and "residual_valid_mask" not in result.variables
            ):
                support = super().__getitem__("residual_valid_mask")
                phase = super(TimeSeriesDataset, result).__getitem__("residual_phase")
                if set(support.dims).issubset(phase.dims):
                    result = result.assign_coords(residual_valid_mask=support)
        return result

    def to_dataarray(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Convert variables to a managed DataArray."""
        from faninsar.interferograms.readers._indexed import InSARDataArray

        return InSARDataArray.from_array(super().to_dataarray(*args, **kwargs))

    def to_array(self, *args: Any, **kwargs: Any) -> InSARDataArray:
        """Convert variables to a managed DataArray."""
        return self.to_dataarray(*args, **kwargs)

    def to_xarray(self) -> xr.Dataset:
        """Return a native Dataset over the same lazy values."""
        from faninsar.core.xarray_support import native_dataset_with_supports
        from faninsar.interferograms.readers._indexed import _plain_dataset

        supports = {
            str(name): getattr(self[name], "_faninsar_support", None)
            for name in self.data_vars
            if name not in {"valid_mask", "residual_valid_mask"}
        }
        return native_dataset_with_supports(_plain_dataset(self, deep=False), supports)

    def sel(self, *args: Any, **kwargs: Any) -> TimeSeriesDataset:
        """Select labels while retaining the owning Stack context."""
        result = super().sel(*args, **kwargs)
        _carry_reduced_masks(self, result)
        result._faninsar_session = getattr(self, "_faninsar_session", None)
        remember_view(result, trusted_full_view(self))
        return result

    def isel(self, *args: Any, **kwargs: Any) -> TimeSeriesDataset:
        """Select positions while retaining the owning Stack context."""
        result = super().isel(*args, **kwargs)
        _carry_reduced_masks(self, result)
        result._faninsar_session = getattr(self, "_faninsar_session", None)
        remember_view(result, trusted_full_view(self))
        return result

    def compute(self, **kwargs: Any) -> TimeSeriesDataset:
        """Compute values while preserving the status of reduced masks."""
        result = super().compute(**kwargs)
        _carry_reduced_masks(self, result)
        return result

    @property
    def default(self) -> Self:
        """Return a complete bound default leaf for group compatibility."""
        from faninsar.stack.product_groups import _is_bound_default

        if _is_bound_default(self):
            return self
        name = "default"
        raise AttributeError(name)

    def add_variable(
        self,
        name: str,
        data: xr.DataArray | None = None,
        *,
        like: xr.DataArray | None = None,
        schema: xr.DataArray | None = None,
        role: Any = None,
    ) -> Any:
        """Publish a variable on this complete bound product."""
        from faninsar.stack.product_groups import add_variable

        return add_variable(self, name, data, like=like, schema=schema, role=role)


def result_to_dataset(result: TimeSeries) -> TimeSeriesDataset:
    """Build a labeled view without inferring unavailable validity support.

    Parameters
    ----------
    result : TimeSeries
        Scientific result to label.

    Returns
    -------
    TimeSeriesDataset
        Labeled cumulative values and optional diagnostics.

    Raises
    ------
    ValueError
        If result axes or authoritative grid metadata conflict.

    """
    values = result.phase_cumulative_rad
    if values.ndim not in (2, 3) or values.shape[0] != len(result.dates):
        reject(
            "time-series cumulative shape conflicts with dates",
            ValueError,
            logger=logger,
        )
    try:
        dates = np.array(
            [f"{date[:4]}-{date[4:6]}-{date[6:8]}" for date in result.dates],
            dtype="datetime64[ns]",
        )
    except ValueError as error:
        reject("time-series dates are invalid", ValueError, cause=error, logger=logger)
    spatial = result.spatial
    if spatial is not None:
        if values.ndim == 3 and values.shape[1:] != spatial.shape:
            reject(
                "time-series spatial shape conflicts with grid",
                ValueError,
                logger=logger,
            )
        if values.ndim == 2 and values.shape[1] != np.prod(spatial.shape):
            reject(
                "time-series pixel count conflicts with grid shape",
                ValueError,
                logger=logger,
            )
        if values.ndim == 2 and result.metadata.get("flatten_order") == "C":
            values = values.reshape((values.shape[0], *spatial.shape))
    gridded = values.ndim == 3
    coords: dict[str, Any] = {"dates": dates}
    if gridded:
        height, width = values.shape[1:]
        coords.update(y=np.arange(height), x=np.arange(width))
        if spatial is not None and spatial.domain == "geo":
            a, b, c, d, e, f = spatial.transform
            if b == 0 and d == 0:
                coords.update(
                    x=c + (np.arange(width) + 0.5) * a,
                    y=f + (np.arange(height) + 0.5) * e,
                )
        selected_coords = result.metadata.get("spatial_coordinates")
        if selected_coords is not None:
            for dim, size in (("y", height), ("x", width)):
                labels = selected_coords.get(dim)
                if labels is not None:
                    if len(labels) != size:
                        reject(
                            "time-series spatial coordinates conflict with grid",
                            ValueError,
                            logger=logger,
                        )
                    coords[dim] = labels
        dims = ("dates", "y", "x")
        spatial_dims = ("y", "x")
        shape = (height, width)
    else:
        coords["pixels"] = np.arange(values.shape[1])
        dims = ("dates", "pixels")
        spatial_dims = ("pixels",)
        shape = (values.shape[1],)
    attrs: dict[str, Any] = dict(result.metadata)
    attrs.update(
        temporal_reference=result.dates[0] if result.dates else None,
        reference=result.metadata.get("reference"),
        source_pairs=list(result.pair_ids),
        validity_status="available"
        if result.valid_pixel_mask is not None
        else "unknown",
    )
    if spatial is not None and gridded:
        attrs.update(spatial.to_dict())
    # The public displacement view is millimetres; canonical _m fields remain
    # metres. Scaling the backing array preserves lazy array implementations.
    if result.displacement_cumulative_m is None:
        attrs.pop("displacement_unit", None)
    else:
        displacement = result.displacement_cumulative_m
        if displacement.shape != result.phase_cumulative_rad.shape:
            reject(
                "time-series displacement shape conflicts with phase",
                ValueError,
                logger=logger,
            )
        if gridded and displacement.ndim == 2:
            displacement = displacement.reshape((len(result.dates), *shape))
        attrs["displacement_unit"] = "mm"
    data_vars: dict[str, Any] = {
        "cumulative_phase": (dims, values, {**attrs, "units": "rad"}),
    }
    if result.displacement_cumulative_m is not None:
        data_vars["los_displacement"] = (
            dims,
            displacement * 1000.0,
            {**attrs, "units": "mm"},
        )
    residual = result.residual_phase_pairs_rad
    expected_residual_shape = (len(result.pair_ids), *shape)
    flat_residual_shape = (len(result.pair_ids), int(np.prod(shape)))
    if residual.shape != expected_residual_shape and not (
        gridded
        and result.metadata.get("flatten_order") == "C"
        and residual.shape == flat_residual_shape
    ):
        reject(
            "time-series residual shape conflicts with pair axis",
            ValueError,
            logger=logger,
        )
    coords["pairs"] = list(result.pair_ids)
    data_vars["residual_phase"] = (
        ("pairs", *spatial_dims),
        residual.reshape((len(result.pair_ids), *shape)),
        {"units": "rad"},
    )
    if result.residual_valid_mask is not None:
        residual_mask = result.residual_valid_mask
        if residual_mask.dtype.kind != "b" or residual_mask.shape != residual.shape:
            if result.valid_pixel_mask is not None:
                reject(
                    "time-series residual validity mask shape or dtype is invalid",
                    ValueError,
                    logger=logger,
                )
        elif residual.dtype.kind in "fc":
            data_vars["residual_phase"] = (
                ("pairs", *spatial_dims),
                _decode_support(
                    residual.reshape((len(result.pair_ids), *shape)),
                    residual_mask.reshape((len(result.pair_ids), *shape)),
                ),
                {"units": "rad"},
            )
        else:
            data_vars["residual_valid_mask"] = (
                ("pairs", *spatial_dims),
                residual_mask.reshape((len(result.pair_ids), *shape)),
                {"units": "1"},
            )
    if result.valid_pixel_mask is not None:
        mask = result.valid_pixel_mask
        if mask.dtype.kind != "b" or (
            mask.shape != shape
            and not (
                gridded
                and result.metadata.get("flatten_order") == "C"
                and mask.shape == (int(np.prod(shape)),)
            )
        ):
            reject(
                "time-series validity mask shape or dtype is invalid",
                ValueError,
                logger=logger,
            )
        mask = mask.reshape(shape)
        for name in ("cumulative_phase", "los_displacement"):
            if name not in data_vars:
                continue
            variable_dims, data, variable_attrs = data_vars[name]
            if data.dtype.kind in "fc":
                data_vars[name] = (
                    variable_dims,
                    _decode_support(data, mask),
                    variable_attrs,
                )
            else:
                # Integer samples need their original lossless support bitmap.
                coords["_faninsar_solution_support"] = (spatial_dims, mask)
                data_vars[name] = (
                    variable_dims,
                    data,
                    {
                        **variable_attrs,
                        "faninsar:valid_mask": "_faninsar_solution_support",
                    },
                )
    return TimeSeriesDataset(data_vars=data_vars, coords=coords, attrs=attrs)
