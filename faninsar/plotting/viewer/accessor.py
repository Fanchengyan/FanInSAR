"""Dataset viewer entry points for managed scientific objects."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from faninsar.logging import setup_logger

if TYPE_CHECKING:
    import xarray as xr

    from .explorer import DatasetExplorer
    from .matplotlib import DatasetPlot, ProfilePlot

logger = setup_logger(__name__)
_DEFAULT_WHERE = object()


def _is_reduced_mask(dataset: Any, name: str) -> bool:
    """Identify the exact variable produced by a managed mask reduction."""
    return (
        getattr(dataset, "_faninsar_reduced_masks", {}).get(name)
        is dataset._variables.get(name)
        and name in dataset._variables
    )


def _carry_reduced_masks(source: Any, result: Any) -> None:
    """Carry reduced-mask evidence through a representation-only operation."""
    result._faninsar_reduced_masks = {
        name: result._variables[name]
        for name in ("valid_mask", "residual_valid_mask")
        if name in result._variables and _is_reduced_mask(source, name)
    }


class DatasetPlotAccessor:
    """Dispatch dataset quick-look calls to the owned viewer."""

    def __init__(self, dataset: xr.Dataset) -> None:
        """Bind a typed Dataset to its plot accessor."""
        self.dataset = dataset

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
        **kwargs: Any,
    ) -> DatasetPlot | ProfilePlot:
        """Open the Matplotlib dataset viewer.

        Parameters
        ----------
        variables : str or list of str, optional
            Ordered actual variables to display.
        compare_coords : str or list of str, optional
            Unique one-dimensional non-spatial coordinates selected per panel.
            Coordinates must use distinct dimensions and not share the frame axis.
        frame_coord : str, optional
            Shared one-dimensional observation coordinate, addressed by position.
            Duplicate frame labels remain distinct.
        ref_points : object, optional
            Inherited, explicit, or disabled reference points.
        interactive : bool or None, optional
            Enable controls where supported.
        layout : {"tight", "constrained", "manual"} or None
            Figure layout engine; manual permits subplot adjustments.
        ncols : int or None
            Positive number of panel columns.
        subplots_adjust : dict or None
            Matplotlib subplot settings, used with manual layout.
        figsize : tuple of float or None
            Figure dimensions in inches.
        dpi : float or None
            Figure resolution in dots per inch.
        **kwargs : Any
            Other plot options, including ``full_resolution``. Legacy scalar
            ``component`` and ``variable`` keywords remain supported. Paired
            component presets are rejected; select a complex variable by name.

        Returns
        -------
        DatasetPlot or ProfilePlot
            Owned raster viewer or one-dimensional numeric profile.

        Raises
        ------
        ValueError
            If the selected data or an option cannot be displayed.

        """
        from faninsar.plotting.viewer.matplotlib import plot_dataset

        figure_options = {
            name: value
            for name, value in {
                "layout": layout,
                "ncols": ncols,
                "subplots_adjust": subplots_adjust,
                "figsize": figsize,
                "dpi": dpi,
            }.items()
            if value is not None
        }
        return plot_dataset(
            self.dataset,
            variables=variables,
            compare_coords=compare_coords,
            frame_coord=frame_coord,
            ref_points=ref_points,
            interactive=interactive,
            **figure_options,
            **kwargs,
        )

    def __getattr__(self, name: str) -> Any:
        """Explain how to explicitly access native xarray plot methods."""
        message = (
            f"Managed plotting has no {name!r} method; use "
            f".to_xarray().plot.{name}(...) for xarray plotting."
        )
        logger.error("%s", message)
        raise AttributeError(message)


class DatasetViewerMixin:
    """Expose viewer entry points on typed Dataset leaves."""

    __slots__ = ()

    def copy(self, *args: Any, **kwargs: Any) -> Any:
        """Copy a Dataset and carry evidence only for unchanged mask data."""
        result = super().copy(*args, **kwargs)
        data = kwargs.get("data", args[1] if len(args) > 1 else None)
        if data is None:
            _carry_reduced_masks(self, result)
        return result

    def mean(
        self,
        dim: Any = None,
        *,
        skipna: bool | None = None,
        keep_attrs: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """Compute arithmetic means, retaining compatible declared roles.

        Linear-phase and coherence roles are retained by default. Explicit
        ``keep_attrs=True`` retains any compatible declared role; ``False``
        drops it from reduced variables. Unchanged variables follow xarray.
        """
        from faninsar.core.variable_role import mean_role_attrs

        if dim is None or dim is Ellipsis:
            dimensions = set(self.dims)
        elif isinstance(dim, str):
            dimensions = {dim}
        else:
            dim = tuple(dim)
            dimensions = set(dim)
        result = super().mean(dim=dim, skipna=skipna, keep_attrs=keep_attrs, **kwargs)
        _carry_reduced_masks(self, result)
        reduced_masks = result._faninsar_reduced_masks
        for name in ("valid_mask", "residual_valid_mask"):
            if (
                name in result.data_vars
                and name in self.data_vars
                and self._variables[name].dtype.kind == "b"
                and dimensions.intersection(self._variables[name].dims)
            ):
                reduced_masks[name] = result._variables[name]
        for name in result.data_vars:
            if name not in self.data_vars or not dimensions.intersection(
                self._variables[name].dims
            ):
                continue
            variable = result._variables[name]
            role_attrs = mean_role_attrs(self._variables[name], variable, keep_attrs)
            if role_attrs:
                replacement = variable.copy(deep=False)
                replacement.attrs = {**replacement.attrs, **role_attrs}
                result._variables[name] = replacement
        return result

    @staticmethod
    def _drop_derived_roles(result: Any, names: set[str] | None = None) -> Any:
        """Remove role declarations from variables changed by a computation."""
        import xarray as xr

        if not isinstance(result, xr.Dataset):
            return result
        for name in result.data_vars:
            if names is not None and name not in names:
                continue
            variable = result._variables[name]
            if "faninsar:role" in variable.attrs:
                replacement = variable.copy(deep=False)
                replacement.attrs = {
                    key: value
                    for key, value in variable.attrs.items()
                    if key != "faninsar:role"
                }
                result._variables[name] = replacement
        return result

    def reduce(self, *args: Any, **kwargs: Any) -> Any:
        """Drop roles on variables affected by a Dataset reduction."""
        dim = args[1] if len(args) > 1 else kwargs.get("dim")
        if dim is None or dim is Ellipsis:
            dimensions = set(self.dims)
        elif isinstance(dim, str):
            dimensions = {dim}
        else:
            dimensions = set(dim)
        changed = {
            name
            for name in self.data_vars
            if dimensions.intersection(self._variables[name].dims)
        }
        return self._drop_derived_roles(super().reduce(*args, **kwargs), changed)

    def _binary_op(self, *args: Any, **kwargs: Any) -> Any:
        """Drop role declarations after Dataset arithmetic."""
        return self._drop_derived_roles(super()._binary_op(*args, **kwargs))

    def _unary_op(self, *args: Any, **kwargs: Any) -> Any:
        """Drop role declarations after unary Dataset operations."""
        return self._drop_derived_roles(super()._unary_op(*args, **kwargs))

    def __array_ufunc__(
        self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any
    ) -> Any:
        """Drop role declarations after arbitrary NumPy ufuncs."""
        result = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
        if isinstance(result, tuple):
            return tuple(self._drop_derived_roles(item) for item in result)
        return self._drop_derived_roles(result)

    def where(self, cond: Any, other: Any = _DEFAULT_WHERE, drop: bool = False) -> Any:
        """Drop role declarations when replacement values change the data."""
        import xarray as xr

        # A distinct sentinel is needed to preserve xarray's default fill value.
        replacement = xr.core.dtypes.NA if other is _DEFAULT_WHERE else other
        result = super().where(cond, other=replacement, drop=drop)
        if replacement is not xr.core.dtypes.NA:
            return self._drop_derived_roles(result)
        return result

    def transpose(self, *args: Any, **kwargs: Any) -> Any:
        """Transpose while retaining qualified Stack and full-view evidence."""
        result = super().transpose(*args, **kwargs)
        _carry_reduced_masks(self, result)
        result._faninsar_session = getattr(self, "_faninsar_session", None)
        source = getattr(self, "_faninsar_source", None)
        if source is not None:
            from faninsar.interferograms.readers._indexed import _plain_dataset

            result._faninsar_source = source._view(_plain_dataset(result))
        supports = getattr(self, "_faninsar_supports", None)
        if supports is not None:
            result._faninsar_supports = {
                name: support.transpose(*result._variables[name].dims)
                for name, support in supports.items()
                if name in result._variables
            }
        remember_view(result, trusted_full_view(self))
        return result

    @property
    def plot(self) -> DatasetPlotAccessor:
        """Return the callable FanInSAR viewer accessor."""
        return DatasetPlotAccessor(self)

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
    ) -> DatasetExplorer:
        """Open the optional interactive geographic explorer.

        Parameters
        ----------
        variables : str or list of str, optional
            Ordered actual variables to display.
        compare_coords : str or list of str, optional
            Unique one-dimensional non-spatial coordinates selected per panel.
            Coordinates must use distinct dimensions and not share the frame axis.
        frame_coord : str, optional
            Shared one-dimensional observation coordinate, addressed by position.
            Duplicate frame labels remain distinct.
        ref_points : object, optional
            Inherited, explicit, or disabled reference points.
        basemap : str or None, optional
            Explicit built-in basemap; None keeps the viewer offline.
        layout : str
            Panel arrangement, horizontal or vertical.
        width, height : int
            Panel dimensions in CSS pixels.
        gap : int or None
            Gap between panels in CSS pixels.
        **kwargs : Any
            Explorer options, including ``full_resolution`` and ``cmap``.
            Legacy scalar ``component`` and ``variable`` keywords remain
            supported; paired component presets are rejected.

        Returns
        -------
        DatasetExplorer
            Displayable controller requiring a live kernel or server.

        Raises
        ------
        ImportError
            If optional explorer dependencies are unavailable.
        ValueError
            If the basemap or selected data is invalid.
        TypeError
            If an option is unknown.

        """
        from faninsar.plotting.viewer.explorer import explore_dataset

        return explore_dataset(
            self,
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


def trusted_full_view(dataset: xr.Dataset) -> xr.Dataset:
    """Return the full view only while selected variables remain unchanged."""
    evidence = getattr(dataset, "_faninsar_view_evidence", None)
    if evidence is None:
        return dataset
    for name, (variable, data) in evidence.items():
        current = dataset._variables.get(name)
        if current is not variable or current._data is not data:
            return dataset
    return getattr(dataset, "_faninsar_full_view", dataset)


def remember_view(dataset: xr.Dataset, full_view: xr.Dataset) -> None:
    """Retain crop-independent source evidence without trusting later edits."""
    dataset._faninsar_full_view = full_view
    dataset._faninsar_view_evidence = {
        name: (dataset._variables[name], dataset._variables[name]._data)
        for name in dataset.data_vars
    }
