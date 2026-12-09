"""Dataset viewer entry points for managed scientific objects."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from faninsar.core.dataset_reductions import DatasetReductionMixin, _carry_reduced_masks
from faninsar.logging import reject, setup_logger
from faninsar.plotting.viewer.options import HistColorbarOptions  # noqa: TC001

if TYPE_CHECKING:
    import xarray as xr

    from .explorer import DatasetExplorer
    from .matplotlib import DatasetPlot, ProfilePlot

logger = setup_logger(__name__)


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
        hist_colorbar: bool = True,
        hist_colorbar_kwargs: HistColorbarOptions | None = None,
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
        hist_colorbar : bool, default True
            Initially show the raster histogram colorbar.
        hist_colorbar_kwargs : dict or None
            Raster colorbar options: location, log, shrink, fraction, pad,
            and hist_fraction. Defaults are bottom, False, 1, 0.2, 0.12,
            and 0.85, respectively.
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
        if not isinstance(hist_colorbar, bool):
            reject("hist_colorbar must be a boolean", ValueError, logger=logger)
        if not hist_colorbar:
            figure_options["hist_colorbar"] = False
        if hist_colorbar_kwargs is not None:
            figure_options["hist_colorbar_kwargs"] = hist_colorbar_kwargs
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


class DatasetViewerMixin(DatasetReductionMixin):
    """Expose viewer entry points on typed Dataset leaves."""

    __slots__ = ()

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
