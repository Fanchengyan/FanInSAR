"""Owned viewer entry points for FanInSAR-managed arrays."""

from __future__ import annotations

from typing import Any, Literal

import xarray as xr

from faninsar.logging import setup_logger
from faninsar.plotting.render._xarray_display import FanInSARDisplayMixin
from faninsar.plotting.viewer.accessor import DatasetPlotAccessor, DatasetViewerMixin
from faninsar.plotting.viewer.options import HistColorbarOptions  # noqa: TC001

logger = setup_logger(__name__)


def plain_array(array: xr.DataArray) -> xr.DataArray:
    """Return a base DataArray over the same lazy variables and indexes."""
    result = xr.DataArray(
        array.variable.copy(deep=False),
        {name: coord.copy(deep=False) for name, coord in array._coords.items()},
        name=array.name,
        indexes=array._indexes,
        fastpath=True,
    )
    support = getattr(array, "_faninsar_support", None)
    if result.name not in {"valid_mask", "valid_region"}:
        from faninsar.core.xarray_support import native_array_with_support

        result = native_array_with_support(result, support)
    return result


def _array_evidence(array: xr.DataArray) -> tuple[Any, ...]:
    """Record value and metadata identity without reading array samples."""
    return (
        array.variable,
        array.variable._data,
        repr(array.attrs),
        tuple(
            (key, id(coord), id(coord._data), repr(coord.attrs))
            for key, coord in array._coords.items()
        ),
    )


def _evidence_matches(array: xr.DataArray, evidence: Any) -> bool:
    """Check that view values and metadata remain unchanged."""
    if evidence is None:
        return False
    current = _array_evidence(array)
    return (
        current[0] is evidence[0]
        and current[1] is evidence[1]
        and current[2:] == evidence[2:]
    )


def bind_array(array: Any, dataset: xr.Dataset, name: str) -> Any:
    """Bind array selection to the current dataset and its trusted full view."""
    from faninsar.plotting.viewer.accessor import trusted_full_view

    array._faninsar_owner = type(dataset)
    array._faninsar_session = getattr(dataset, "_faninsar_session", None)
    array._faninsar_attrs = dict(dataset.attrs)
    full = trusted_full_view(dataset)
    if name in full.data_vars:
        snapshot = xr.Dataset.copy(full, deep=False)
        snapshot._faninsar_session = getattr(full, "_faninsar_session", None)
        if hasattr(full, "_faninsar_source"):
            snapshot._faninsar_source = getattr(full, "_faninsar_source", None)
            snapshot._faninsar_supports = dict(getattr(full, "_faninsar_supports", {}))
        array._faninsar_full_view = snapshot
    else:
        array._faninsar_full_view = None
    array._faninsar_view_evidence = _array_evidence(array)
    return array


def propagate_selection(original: Any, selected: Any) -> Any:
    """Retain viewer context only through an explicitly selected array."""
    evidence = getattr(original, "_faninsar_view_evidence", None)
    if _evidence_matches(original, evidence):
        selected._faninsar_full_view = getattr(original, "_faninsar_full_view", None)
        selected._faninsar_view_evidence = _array_evidence(selected)
    selected._faninsar_owner = getattr(original, "_faninsar_owner", None)
    selected._faninsar_session = getattr(original, "_faninsar_session", None)
    selected._faninsar_attrs = getattr(original, "_faninsar_attrs", {})
    return selected


def array_as_dataset(
    array: xr.DataArray,
    *,
    collapse_variable: bool = True,
    name_override: str | None = None,
) -> xr.Dataset:
    """Adapt current values and support to the shared dataset viewer lazily."""
    from faninsar.interferograms.readers._indexed import _ProductDataset
    from faninsar.plotting.viewer.accessor import remember_view

    display_name = (
        name_override
        if name_override is not None
        else str(array.name)
        if array.name is not None
        else "value"
    )
    name = display_name
    if name in array._coords:
        name = "__faninsar_value__"
        while name in array._coords:
            name = "_" + name
    coords = array._coords
    if array.name in {"valid_mask", "valid_region"}:
        # This coordinate is mask data, not independent support.
        coords = {key: value for key, value in coords.items() if key != array.name}
    raw = xr.DataArray(
        array.variable, coords, name=name, indexes=array._indexes, fastpath=True
    )
    if collapse_variable and "variable" in raw.dims and raw.sizes["variable"] == 1:
        raw = raw.isel(variable=0, drop=True)
    dataset = raw.to_dataset()
    dataset.attrs = dict(getattr(array, "_faninsar_attrs", {}))
    if name != display_name:
        dataset.attrs["_faninsar_display_name"] = display_name
    owner = getattr(array, "_faninsar_owner", None) or _ProductDataset
    support = getattr(array, "_faninsar_support", None)
    if (
        support is not None
        and not issubclass(owner, _ProductDataset)
        and array.name not in {"valid_mask", "valid_region"}
    ):
        if "variable" not in raw.dims and "variable" in support.dims:
            support = support.isel(variable=0, drop=True)
        dataset = dataset.assign_coords(valid_mask=support)
    result = owner._construct_direct(
        dataset._variables,
        dataset._coord_names,
        dataset._dims,
        dataset._attrs,
        dataset._indexes,
        dataset._encoding,
    )
    if isinstance(result, _ProductDataset):
        result._faninsar_source = (
            getattr(array, "_faninsar_source", None)
            if name_override is None or name_override == array.name
            else None
        )
    result._faninsar_session = getattr(array, "_faninsar_session", None)
    if (
        support is not None
        and "variable" not in raw.dims
        and "variable" in support.dims
    ):
        support = support.isel(variable=0, drop=True)
    if isinstance(result, _ProductDataset):
        result._faninsar_supports = {name: support} if support is not None else {}
    evidence = getattr(array, "_faninsar_view_evidence", None)
    full = getattr(array, "_faninsar_full_view", None)
    if _evidence_matches(array, evidence) and full is not None and name in full:
        remember_view(result, full)
    return result


def _check_visualizable(array: xr.DataArray) -> None:
    """Reject inventory and footprint arrays before raster dispatch."""
    if array.attrs.get("faninsar:role") == "footprint":
        message = "Use .plot() to display burst footprints"
        logger.error("%s", message)
        raise ValueError(message)
    if getattr(array, "_faninsar_inventory", None) is not None:
        message = "Select one looks grid with .sel(looks=...) before plotting"
        logger.error("%s", message)
        raise ValueError(message)


def _viewer_array_dataset(array: xr.DataArray) -> xr.Dataset:
    """Merge qualified current burst samples before adapting to the viewer."""
    from faninsar.interferograms.readers._indexed import _has_scientific_capability

    merge = getattr(type(array), "merge_bursts", None)
    if (
        "bursts" in array.dims
        and callable(merge)
        and _has_scientific_capability(array, "merge_bursts")
    ):
        array = merge(array)
    return array_as_dataset(array)


class ArrayPlotAccessor:
    """Dispatch a managed array to the FanInSAR viewer."""

    def __init__(self, array: xr.DataArray) -> None:
        """Bind the current array."""
        self.array = array

    def __call__(
        self,
        *,
        variables: str | list[str] | None = None,
        compare_coords: str | list[str] | None = None,
        frame_coord: str | None = None,
        ref_points: object = "inherit",
        interactive: bool | None = None,
        layout: Literal["tight", "constrained", "manual"] | None = None,
        ncols: int | None = None,
        subplots_adjust: dict[str, float] | None = None,
        figsize: tuple[float, float] | None = None,
        dpi: float | None = None,
        hist_colorbar: bool = True,
        hist_colorbar_kwargs: HistColorbarOptions | None = None,
        **kwargs: Any,
    ) -> Any:
        """Open a raster viewer or numeric profile.

        Parameters
        ----------
        variables : str or list of str, optional
            Actual variable names in display order.
        compare_coords : str or list of str, optional
            Unique non-spatial panel-local coordinates.
        frame_coord : str, optional
            Shared coordinate navigated by position.
        ref_points : object, optional
            Reference points or inherited policy.
        interactive : bool or None, optional
            Enable interactive controls when available.
        layout : {"tight", "constrained", "manual"} or None
            Matplotlib layout engine.
        ncols : int or None
            Positive number of panel columns.
        subplots_adjust : dict or None
            Manual Matplotlib subplot settings.
        figsize : tuple of float or None
            Figure dimensions in inches.
        dpi : float or None
            Figure resolution in dots per inch.
        hist_colorbar : bool, default True
            Initially show the raster histogram colorbar.
        hist_colorbar_kwargs : dict or None
            Raster colorbar options: location, log, shrink, fraction, pad,
            and hist_fraction. Defaults are bottom, False, 1, 0.2, 0.12,
            and 0.85, respectively.
        **kwargs : Any
            Other viewer options, including legacy scalar component.

        Returns
        -------
        DatasetPlot or ProfilePlot
            Owned raster viewer or numeric profile.

        """
        _check_visualizable(self.array)
        return DatasetPlotAccessor(_viewer_array_dataset(self.array))(
            variables=variables,
            compare_coords=compare_coords,
            frame_coord=frame_coord,
            ref_points=ref_points,
            interactive=interactive,
            layout=layout,
            ncols=ncols,
            subplots_adjust=subplots_adjust,
            figsize=figsize,
            dpi=dpi,
            hist_colorbar=hist_colorbar,
            hist_colorbar_kwargs=hist_colorbar_kwargs,
            **kwargs,
        )

    def __getattr__(self, name: str) -> Any:
        """Explain how to access native plotting methods."""
        message = f"Use .to_xarray().plot.{name} for xarray plotting methods"
        logger.error("%s", message)
        raise AttributeError(message)


class ArrayViewerMixin:
    """Provide managed plotting and explicit native xarray conversion."""

    __slots__ = ()

    @property
    def plot(self) -> ArrayPlotAccessor:
        """Return the owned array plot accessor."""
        return ArrayPlotAccessor(self)

    def explore(
        self,
        *,
        variables: str | list[str] | None = None,
        compare_coords: str | list[str] | None = None,
        frame_coord: str | None = None,
        ref_points: object = "inherit",
        basemap: object = None,
        layout: Literal["horizontal", "vertical"] = "horizontal",
        width: int = 650,
        height: int = 500,
        gap: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Open the optional interactive viewer.

        Parameters
        ----------
        variables : str or list of str, optional
            Actual variable names in display order.
        compare_coords : str or list of str, optional
            Unique non-spatial panel-local coordinates.
        frame_coord : str, optional
            Shared coordinate navigated by position.
        ref_points : object, optional
            Reference points or inherited policy.
        basemap : str or None, optional
            Explicit basemap; None keeps the view offline.
        layout : {"horizontal", "vertical"}
            Panel arrangement.
        width, height : int
            Panel size in CSS pixels.
        gap : int or None
            Gap between panels in CSS pixels.
        **kwargs : Any
            Other explorer options, including legacy scalar component.

        Returns
        -------
        DatasetExplorer
            Interactive view requiring a live kernel or server.

        """
        _check_visualizable(self)
        return DatasetViewerMixin.explore(
            _viewer_array_dataset(self),
            variables=variables,
            compare_coords=compare_coords,
            frame_coord=frame_coord,
            ref_points=ref_points,
            basemap=basemap,
            layout=layout,
            width=width,
            height=height,
            gap=gap,
            **kwargs,
        )

    def to_dataset(
        self, dim: Any = None, *, name: Any = None, promote_attrs: bool = False
    ) -> xr.Dataset:
        """Convert a single array to a managed Dataset."""
        if dim is None:
            if name is None and self.name is None:
                message = "unable to convert unnamed DataArray without a name"
                logger.error("%s", message)
                raise ValueError(message)
            result = array_as_dataset(self, collapse_variable=False, name_override=name)
            if promote_attrs:
                result.attrs = dict(self.attrs)
            return result
        from faninsar.interferograms.readers._indexed import _ProductDataset

        raw = xr.DataArray(
            self.variable,
            self._coords,
            name=self.name,
            indexes=self._indexes,
            fastpath=True,
        )
        result = raw.to_dataset(dim=dim, name=name, promote_attrs=promote_attrs)
        return _ProductDataset._construct_direct(
            result._variables,
            result._coord_names,
            result._dims,
            result._attrs,
            result._indexes,
            result._encoding,
        )

    def to_xarray(self) -> xr.DataArray:
        """Return a native DataArray, retaining known support as a coordinate."""
        return plain_array(self)


class MetadataArray(ArrayViewerMixin, xr.DataArray):
    """A managed metadata array without scientific product capabilities."""

    __slots__ = ()


class MetadataDataset(DatasetViewerMixin, FanInSARDisplayMixin, xr.Dataset):
    """A detached metadata dataset with managed visualization."""

    __slots__ = (
        "_faninsar_full_view",
        "_faninsar_reduced_masks",
        "_faninsar_session",
        "_faninsar_view_evidence",
    )

    def __getitem__(self, key: Any) -> Any:
        """Return managed metadata variables and coordinates."""
        result = super().__getitem__(key)
        if isinstance(key, str) and isinstance(result, xr.DataArray):
            return MetadataArray(
                result.variable,
                result._coords,
                name=result.name,
                indexes=result._indexes,
                fastpath=True,
            )
        return result

    def to_xarray(self) -> xr.Dataset:
        """Return a native dataset sharing lazy values."""
        copied = self.copy(deep=False)
        return xr.Dataset._construct_direct(
            copied._variables,
            copied._coord_names,
            copied._dims,
            copied._attrs,
            copied._indexes,
            copied._encoding,
        )
