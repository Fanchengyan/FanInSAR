"""Matplotlib display for selected FanInSAR Dataset frames."""

from __future__ import annotations

import io
import re
import sys
from collections import Counter
from datetime import UTC, datetime
from html import escape
from threading import RLock, get_ident
from typing import TYPE_CHECKING, Any, Literal

import matplotlib as mpl
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.transforms import Affine2D

from faninsar.core.variable_role import VariableRole
from faninsar.logging import reject, setup_logger
from faninsar.plotting.colorbar import HistColorbar
from faninsar.plotting.colormaps.picker import (
    CATEGORY_SLOTS,
    catalog,
    category_indices,
    category_tick_labels,
    favorites,
    resolve_palette,
)
from faninsar.plotting.formatters import AutoPiLocator, PiFormatter
from faninsar.plotting.viewer.options import HistColorbarOptions  # noqa: TC001

if TYPE_CHECKING:
    import xarray as xr

    from .model import FrameModel

logger = setup_logger(__name__)
_IPYMPL_IMPORT_LOCK = RLock()


def _set_control_visible(control: Any, visible: bool) -> None:
    """Keep widget event handling consistent with its visual state."""
    if not visible and getattr(control, "capturekeystrokes", False):
        control.stop_typing()
    control.ax.set_visible(visible)
    control.set_active(visible)


def _visible_compare_coords(comparison: Any) -> tuple[str, ...]:
    """Return panel coordinates with redundant managed single-look grids hidden."""
    return tuple(
        name
        for name in getattr(comparison, "compare_coords", ())
        if not (
            name == "looks"
            and getattr(comparison, "inventory", None) is not None
            and len(comparison.coordinate_options(name)) == 1
        )
    )


def _preview_size(
    size: tuple[float, float], panel_count: int = 1
) -> tuple[float, float]:
    """Fit output proportions into the notebook preview viewport."""
    scale = min((14 if panel_count > 1 else 10) / size[0], 7 / size[1])
    return size[0] * scale, size[1] * scale


def _notebook() -> bool:
    """Return whether the current process is a Jupyter kernel."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    return getattr(get_ipython(), "kernel", None) is not None


def _ipympl_canvas(figure: Figure) -> Any:
    """Create an unregistered widget manager without changing pyplot's backend."""
    # ipympl 0.10's package initializer calls matplotlib.use unconditionally
    # when matplotlib is already imported. Suppress that call during import;
    # switching back afterwards would destroy existing pyplot figures.
    with _IPYMPL_IMPORT_LOCK:
        if "ipympl" in sys.modules:
            from ipympl.backend_nbagg import Canvas, FigureManager
        else:
            original_use = mpl.use
            importing_thread = get_ident()

            def use_without_ipympl_switch(
                backend: Any, *args: Any, **kwargs: Any
            ) -> Any:
                if (
                    get_ident() == importing_thread
                    and backend == "module://ipympl.backend_nbagg"
                    and sys._getframe(1).f_globals.get("__name__") == "ipympl"
                ):
                    return None
                return original_use(backend, *args, **kwargs)

            try:
                mpl.use = use_without_ipympl_switch
                from ipympl.backend_nbagg import Canvas, FigureManager
            finally:
                mpl.use = original_use
    canvas = Canvas(figure)
    return FigureManager(canvas, 0)


class DatasetPlot:
    """Own a figure, its current frame, and interactive controls.

    Attributes
    ----------
    figure : matplotlib.figure.Figure
        Figure available for customization and saving.
    ax : matplotlib.axes.Axes
        Main image axes.
    model : FrameModel
        Shared selection and scientific display model.

    """

    __module__ = "faninsar"

    def __init__(
        self,
        dataset: xr.Dataset | FrameModel,
        *,
        interactive: bool | None = None,
        variables: str | list[str] | None = None,
        compare_coords: str | list[str] | None = None,
        frame_coord: str | None = None,
        ref_points: object = "inherit",
        full_resolution: bool = False,
        layout: Literal["tight", "constrained", "manual"] | None = None,
        ncols: int | None = None,
        subplots_adjust: dict[str, float] | None = None,
        hist_colorbar: bool = True,
        hist_colorbar_kwargs: HistColorbarOptions | None = None,
        **kwargs: Any,
    ) -> None:
        """Create a Matplotlib viewer for a scientific dataset.

        Parameters
        ----------
        dataset : xarray.Dataset
            Dataset in its intended selection scope; a frame model is also
            accepted internally for existing managed viewer calls.
        variables : str or list of str, optional
            Actual raster variable names in display order. Complex variables
            open as a shared-scale real and imaginary pair.
        compare_coords : str or list of str, optional
            Unique, non-spatial coordinates selected independently per panel.
        frame_coord : str, optional
            One non-spatial coordinate navigated by position across panels.
        interactive : bool or None, optional
            Enable interactive controls when available.
        ref_points : object, optional
            Inherited, explicit or disabled reference points.
        full_resolution : bool, default False
            Read the full selected raster rather than a bounded preview.
        layout : {"tight", "constrained", "manual"} or None
            Matplotlib figure layout engine.
        ncols : int or None
            Positive number of panel columns.
        subplots_adjust : dict or None
            Matplotlib subplot adjustments, valid with manual layout.
        hist_colorbar : bool, default True
            Initially show each raster histogram colorbar.
        hist_colorbar_kwargs : HistColorbarOptions or None
            Location, log count scale and geometry of the histogram colorbar.
        **kwargs : Any
            Figure and image options, including figsize, dpi and ax.

        """
        model = dataset
        if layout not in (None, "tight", "constrained", "manual"):
            reject(f"Invalid figure layout: {layout!r}", ValueError, logger=logger)
        if ncols is not None and (
            isinstance(ncols, bool) or not isinstance(ncols, int) or ncols < 1
        ):
            reject("ncols must be a positive integer", ValueError, logger=logger)
        if subplots_adjust is not None and layout != "manual":
            reject(
                "subplots_adjust requires layout='manual'", ValueError, logger=logger
            )
        if subplots_adjust is not None and set(subplots_adjust) - {
            "left",
            "right",
            "bottom",
            "top",
            "wspace",
            "hspace",
        }:
            reject("Invalid subplots_adjust keys", ValueError, logger=logger)
        if kwargs.get("ax") is not None and (
            layout is not None
            or ncols is not None
            or subplots_adjust is not None
            or kwargs.get("figsize") is not None
            or kwargs.get("dpi") is not None
        ):
            reject(
                "Caller-owned ax cannot be combined with global figure controls",
                ValueError,
                logger=logger,
            )
        self._layout = layout
        self._ncols = ncols
        self._subplots_adjust = dict(subplots_adjust or {})
        comparison = None
        import xarray as xr

        if isinstance(model, xr.Dataset):
            from .model import build_comparison

            comparison = build_comparison(
                model,
                variables=variables,
                compare_coords=compare_coords,
                frame_coord=frame_coord,
                ref_points=ref_points,
                full_resolution=full_resolution,
            )
            model = comparison.model
        self.model = model
        inventory = kwargs.pop("_looks_inventory", None)
        model_options = kwargs.pop("_looks_model_options", {})
        unavailable_selection = kwargs.pop("_unavailable_selection", None)
        self._comparison = comparison
        if inventory is not None and comparison is None:
            from .model import MultiLookComparison

            self._comparison = MultiLookComparison(model, inventory, model_options)
            if unavailable_selection is not None:
                panel = self._comparison.panels[0]
                panel.variable, panel.component = unavailable_selection
                self._comparison.refresh(indices={0})
            for frame in model.frames[1:]:
                self._comparison.add_panel()
                panel = self._comparison.panels[-1]
                panel.variable, panel.component, panel.frame = (
                    frame.variable,
                    frame.component,
                    frame,
                )
        self._linking_axes = False
        self._initial_variable = (
            unavailable_selection[0]
            if unavailable_selection
            else (
                comparison.panels[0].variable
                if comparison is not None
                else model.variable
            )
        )
        self._closed = False
        self._markers: list[Any] = []
        self._controls: list[Any] = []
        self._callback_ids: list[tuple[Any, int]] = []
        self._widget_observers: list[tuple[Any, Any]] = []
        self._syncing = False
        self._cmap_override = kwargs.pop("cmap", None)
        self._palette_manual = self._cmap_override is not None
        self._role = None
        self._variable = None
        self._palette_choices = {}
        self._palette_base = None
        self._limits = (kwargs.pop("vmin", None), kwargs.pop("vmax", None))
        options = hist_colorbar_kwargs
        if options is not None and (not isinstance(options, dict) or "show" in options):
            reject(
                "hist_colorbar_kwargs must be a mapping of style options",
                ValueError,
                logger=logger,
            )
        self._hist_defaults = self._validate_hist_settings(
            {"show": hist_colorbar, **(options or {})}
        )
        self._hist_panel_settings = [
            self._hist_defaults.copy() for _ in self._panel_selections()
        ]
        provided_ax = kwargs.pop("ax", None)
        figsize = kwargs.pop("figsize", None)
        self._notebook_explicit_size = figsize is not None
        dpi = kwargs.pop("dpi", None)
        if dpi is None and provided_ax is None:
            dpi = 300
        frames = self._frames()
        if provided_ax is not None and len(frames) > 1:
            reject(
                "A complex pair requires two axes; "
                "select a single component when supplying ax",
                ValueError,
                logger=logger,
            )
        self._imshow_kwargs = kwargs
        self._notebook = _notebook()
        self._owns_figure = provided_ax is None
        self._original_position = (
            provided_ax.get_position(original=True).frozen()
            if provided_ax is not None
            else None
        )
        backend = str(mpl.get_backend()).lower()
        self._widget_backend = False
        self._local_widget_manager = None
        noninteractive = backend in {"agg", "pdf", "ps", "svg", "cairo", "template"}
        self._interactive = (
            interactive
            if interactive is not None
            else (self._notebook or not noninteractive)
        )
        self.widget = None
        self._desktop_output_size = None
        self._notebook_output_size = None
        if figsize is None and provided_ax is None:
            if self._interactive and not self._notebook and not noninteractive:
                figsize = (10, 7)
            elif len(frames) > 1:
                figsize = (10, 5)
        if self._notebook and self._interactive and provided_ax is None:
            self._notebook_output_size = tuple(
                figsize or mpl.rcParams["figure.figsize"]
            )
            preview_output = self._notebook_output_size
            if len(frames) > 1 and not self._notebook_explicit_size:
                preview_output = (10.0, 5.0)
            figsize, screen_dpi = _preview_size(preview_output, len(frames)), 100
        else:
            screen_dpi = dpi
        if provided_ax is not None:
            self.ax = provided_ax
            self.figure = provided_ax.figure
            self._widget_backend = type(self.figure.canvas).__module__.startswith(
                "ipympl."
            )
        elif self._notebook and self._interactive:
            self.figure = Figure(figsize=figsize, dpi=screen_dpi)
            try:
                self._local_widget_manager = _ipympl_canvas(self.figure)
            except ImportError:
                from matplotlib.backends.backend_agg import FigureCanvasAgg

                FigureCanvasAgg(self.figure)
            else:
                self._widget_backend = True
            self.ax = self.figure.subplots()
        elif self._notebook or not self._interactive or noninteractive:
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            self.figure = Figure(figsize=figsize, dpi=screen_dpi)
            FigureCanvasAgg(self.figure)
            self.ax = self.figure.subplots()
        else:
            import matplotlib.pyplot as plt

            self._desktop_output_size = tuple(figsize or mpl.rcParams["figure.figsize"])
            self.figure, self.ax = plt.subplots(figsize=(10, 7), dpi=100)
        if layout in {"tight", "constrained"}:
            self.figure.set_layout_engine(layout)
        elif layout == "manual" and self._subplots_adjust:
            self.figure.subplots_adjust(**self._subplots_adjust)
        if self._owns_figure:
            self.figure.canvas.get_default_filename = self._default_filename
        if (
            self._owns_figure
            and self._widget_backend
            and hasattr(self.figure.canvas, "_figure_label")
        ):
            self.figure.canvas._figure_label = self._default_filename().rsplit(".", 1)[
                0
            ]
        if (
            self._owns_figure
            and self._widget_backend
            and hasattr(self.figure.canvas, "_send_save_buffer")
        ):
            send_buffer = self.figure.canvas._send_save_buffer

            def send_named_buffer(*args: Any, **kwargs: Any) -> Any:
                self.figure.canvas._figure_label = self._default_filename().rsplit(
                    ".", 1
                )[0]
                return send_buffer(*args, **kwargs)

            self.figure.canvas._send_save_buffer = send_named_buffer
        # Matplotlib may multiply figure.dpi by the backend device pixel ratio.
        # Preserve the logical DPI chosen by the caller or in the controls.
        self._export_dpi = float(dpi if dpi is not None else self.figure._original_dpi)
        if self._notebook_output_size is not None:
            self._notebook_print_figure = self.figure.canvas.print_figure

            def save_notebook_plot(*args: Any, **kwargs: Any) -> Any:
                screen_size = self.figure.get_size_inches().copy()
                try:
                    self.figure.set_size_inches(
                        *self._notebook_output_size, forward=False
                    )
                    if kwargs.get("dpi") in (None, "figure"):
                        kwargs["dpi"] = self._export_dpi
                    return self._notebook_print_figure(*args, **kwargs)
                finally:
                    self.figure.set_size_inches(*screen_size, forward=False)

            self.figure.canvas.print_figure = save_notebook_plot
        self.image = None
        self.hist_colorbar = None
        self._overflow = self.figure.text(
            0.02,
            0.01,
            "",
            fontsize=8,
            va="bottom",
        )
        self._overflow.set_visible(False)
        self._view_geometry = None
        self._message = None
        frame = model.current
        if frame is not None and any(value is not None for value in self._limits):
            lo = frame.vmin if self._limits[0] is None else self._limits[0]
            hi = frame.vmax if self._limits[1] is None else self._limits[1]
            if self._comparison is not None:
                self._comparison.set_limits(0, lo, hi)
            else:
                frame = self.model.set_limits(lo, hi)
        self._panel_states = []
        self.axes = (self.ax,)
        self.images = ()
        self.hist_colorbars = ()
        self._draw_frames()
        if self._interactive and self._notebook:
            self._make_notebook_controls()
        elif self._interactive and not noninteractive and self._owns_figure:
            self._make_desktop_controls()
        elif interactive and noninteractive:
            logger.warning(
                "Interactive plotting is unavailable with backend %s; "
                "using a static figure",
                backend,
            )

    def __repr__(self) -> str:
        """Summarize the current public viewer."""
        names = [name for name, _ in self._panel_selections()]
        return f"faninsar.DatasetPlot(variables={names!r})"

    def _repr_mimebundle_(self, **kwargs: Any) -> Any:
        """Return one notebook display for this controller."""
        if self.widget is not None:
            return self.widget._repr_mimebundle_(**kwargs)
        if self._notebook:
            from IPython.core.pylabtools import print_figure

            image = print_figure(self.figure, fmt="png")
            if image is not None:
                return {"text/plain": repr(self), "image/png": image}
        return {"text/plain": repr(self)}

    def _default_filename(self) -> str:
        """Generate an identifiable native save dialog suggestion."""
        parts = [name or "panel" for name, _ in self._panel_selections()]
        comparison = self._comparison
        if comparison is not None:
            for coordinates in getattr(comparison, "panel_coordinates", ()):
                parts.extend(f"{key}-{value}" for key, value in coordinates.items())
        navigation = self._navigation_model
        index = navigation.observation_index
        if index is not None and navigation.observation_labels:
            parts.append(f"obs-{navigation.observation_labels[index]}")
        identity = (
            re.sub(r"[^A-Za-z0-9._-]+", "-", "_".join(map(str, parts))).strip("-._")
            or "faninsar"
        )
        return f"{identity}_{datetime.now(UTC).strftime('%Y%m%dT%H%M%S%f')}.png"

    def set_panel(self, index: int, **coordinates: Any) -> None:
        """Update the coordinate labels for a logical panel."""
        self._comparison.set_panel(index, **coordinates)
        self._draw_frames()
        self._sync_notebook_controls()
        self._sync_desktop_controls()

    def _panel_key(self, frame: Any) -> Any:
        """Identify a projection without conflating separate variables."""
        component = getattr(frame, "component", None)
        return (frame.variable, component) if component is not None else frame.variable

    @staticmethod
    def _validate_hist_settings(changes: dict[str, Any]) -> dict[str, Any]:
        """Validate and complete histogram colorbar settings."""
        settings = {
            "show": True,
            "location": "bottom",
            "log": False,
            "shrink": 1.0,
            "fraction": 0.2,
            "pad": 0.12,
            "hist_fraction": 0.85,
        }
        unknown = set(changes) - set(settings)
        if unknown:
            reject(
                f"Unknown histogram colorbar options: {sorted(unknown)}",
                ValueError,
                logger=logger,
            )
        settings.update(changes)
        if not isinstance(settings["location"], str) or settings["location"] not in {
            "left",
            "right",
            "top",
            "bottom",
        }:
            reject(
                f"Invalid histogram colorbar location: {settings['location']!r}",
                ValueError,
                logger=logger,
            )
        for name in ("show", "log"):
            if not isinstance(settings[name], bool):
                reject(
                    f"{name} must be a boolean, got {settings[name]!r}",
                    ValueError,
                    logger=logger,
                )
        for name in ("shrink", "fraction", "pad", "hist_fraction"):
            value = settings[name]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not np.isfinite(value)
            ):
                reject(
                    f"{name} must be a finite number, got {value!r}",
                    ValueError,
                    logger=logger,
                )
            if (
                (name == "pad" and not 0 <= value < 1)
                or (name != "pad" and not 0 < value <= 1)
                or (name == "hist_fraction" and value == 1)
            ):
                reject(
                    f"Invalid histogram colorbar {name}: {value!r}",
                    ValueError,
                    logger=logger,
                )
        if settings["fraction"] + settings["pad"] >= 1:
            reject(
                f"Histogram colorbar fraction {settings['fraction']!r} plus pad "
                f"{settings['pad']!r} must be less than one",
                ValueError,
                logger=logger,
            )
        return settings

    def _hist_colorbar_settings(self, panel: int) -> dict[str, Any]:
        """Return independent settings for a logical panel."""
        return self._hist_panel_settings[panel].copy()

    def _set_hist_colorbar_settings(self, panel: int, **changes: Any) -> None:
        """Restyle cached panel artists without reading raster data."""
        settings = self._validate_hist_settings(
            {**self._hist_panel_settings[panel], **changes}
        )
        if settings == self._hist_panel_settings[panel]:
            return
        self._hist_panel_settings[panel] = settings
        start, end = self._panel_axis_start(panel), self._panel_axis_start(panel + 1)
        frames = self._frames()
        for index in range(start, min(end, len(self._panel_states))):
            state = self._panel_states[index]
            if state["hist_colorbar"] is not None:
                self._remove_hist_colorbar(state["hist_colorbar"])
                state["hist_colorbar"] = None
            frame = frames[index] if index < len(frames) else None
            if settings["show"] and state["image"] is not None and frame is not None:
                self._load_panel(state)
                self._render_panel_index = panel
                values = np.ma.asarray(self.image.get_array()).compressed()
                label = (
                    "Color slot (ID modulo 256)"
                    if frame.role in {"labels", "mask", "footprint"}
                    else frame.units or ""
                )
                self.hist_colorbar = self._create_hist_colorbar(values, label)
                self._refresh_colorbar_ticks(frame)
                state["hist_colorbar"] = self.hist_colorbar
        self._load_panel(self._panel_states[0])
        self.hist_colorbars = tuple(
            state["hist_colorbar"] for state in self._panel_states
        )
        self.figure.canvas.draw_idle()
        self._refresh_image_widget()

    @staticmethod
    def _remove_hist_colorbar(colorbar: HistColorbar) -> None:
        """Remove owned axes and restore the parent's original layout slot."""
        parent, spec, position, in_layout, anchor, owns_figure = (
            colorbar._viewer_parent_layout
        )
        colorbar.remove()
        if spec is not None:
            parent.set_subplotspec(spec)
        if spec is None or not owns_figure:
            parent.set_position(position, which="both")
        parent.set_anchor(anchor)
        parent.set_in_layout(in_layout)

    def _create_hist_colorbar(self, values: Any, label: str) -> HistColorbar:
        """Create a colorbar while recording the unmodified parent layout."""
        spec = (
            self.ax.get_subplotspec() if hasattr(self.ax, "get_subplotspec") else None
        )
        position = self.ax.get_position(original=True).frozen()
        in_layout = self.ax.get_in_layout()
        anchor = self.ax.get_anchor()
        options = self._hist_panel_settings[self._render_panel_index].copy()
        options.pop("show")
        colorbar = HistColorbar(
            values,
            self.image,
            ax=self.ax,
            label=label,
            use_gridspec=self._owns_figure,
            **options,
        )
        colorbar._viewer_parent_layout = (
            self.ax,
            spec,
            position,
            in_layout,
            anchor,
            self._owns_figure,
        )
        return colorbar

    def _save_panel(self) -> dict[str, Any]:
        """Capture the artists currently bound to the renderer."""
        return {
            name: getattr(self, name)
            for name in (
                "ax",
                "image",
                "hist_colorbar",
                "_overflow",
                "_markers",
                "_palette_base",
                "_role",
                "_variable",
                "_palette_choices",
            )
        }

    def _load_panel(self, state: dict[str, Any]) -> None:
        """Bind the single-frame renderer to one panel."""
        for name, value in state.items():
            if name != "_geometry":
                setattr(self, name, value)

    @property
    def _navigation_model(self) -> Any:
        """Return the model that owns the shared observation selection."""
        return self._comparison or self.model

    def _frames(self) -> tuple[Any, ...]:
        """Return one cached frame per visible panel, including empty panels."""
        if self._comparison is not None:
            return tuple(
                frame
                for panel in self._comparison.panels
                for frame in (getattr(panel, "frames", None) or (panel.frame,))
            )
        return tuple(
            getattr(self.model, "frames", ())
            or ((self.model.current,) if self.model.current is not None else ())
        )

    def _set_figure_layout(self, layout: str | None, ncols: int | None) -> None:
        """Change figure layout using cached frames only."""
        if layout not in (None, "tight", "constrained", "manual"):
            reject("Invalid figure layout", ValueError, logger=logger)
        if ncols is not None and (isinstance(ncols, bool) or ncols < 1):
            reject("Columns must be positive", ValueError, logger=logger)
        # Matplotlib forbids switching engines while a colorbar built under an
        # incompatible engine remains on the figure. Our histogram colorbars
        # have dedicated axes; remove them before the switch and let the normal
        # cached-frame redraw recreate them under the new engine.
        for state in self._panel_states:
            if state["hist_colorbar"] is not None:
                self._remove_hist_colorbar(state["hist_colorbar"])
                state["hist_colorbar"] = None
        try:
            if layout in {"tight", "constrained"}:
                self.figure.set_layout_engine(layout)
            else:
                with mpl.rc_context(
                    {"figure.autolayout": False, "figure.constrained_layout.use": False}
                ):
                    self.figure.set_layout_engine(None)
        except Exception:
            self._layout_changed = True
            self._draw_frames()
            raise
        self._layout = layout
        self._ncols = ncols
        if layout == "manual" and self._subplots_adjust:
            self.figure.subplots_adjust(**self._subplots_adjust)
        self._layout_changed = True
        self._draw_frames()

    def _panel_axis_start(self, index: int) -> int:
        """Map a logical panel to its first rendered axis."""
        if self._comparison is None:
            return index
        return sum(
            max(1, len(getattr(panel, "frames", ()) or (panel.frame,)))
            for panel in self._comparison.panels[:index]
        )

    def _axis_panel_index(self, index: int) -> int:
        """Map an image axis to its logical panel."""
        if self._comparison is None:
            return index
        for panel_index in range(len(self._comparison.panels)):
            if index < self._panel_axis_start(panel_index + 1):
                return panel_index
        return index

    def _panel_selections(self) -> list[tuple[str, str | None]]:
        """Return the configured variable and projection for each panel."""
        if self._comparison is not None:
            return [
                (panel.variable, panel.component) for panel in self._comparison.panels
            ]
        frames = self._frames()
        if frames:
            return [
                (frame.variable, getattr(frame, "component", None)) for frame in frames
            ]
        return [(self.model.variable, None)]

    def _ensure_comparison(self) -> None:
        """Promote existing projections to independent comparison panels."""
        if self._comparison is not None:
            return
        from faninsar.plotting.viewer.model import ComparisonModel

        frames = self._frames()
        self._comparison = ComparisonModel(self.model)
        for frame in frames[1:]:
            self._comparison.add_panel()
            panel = self._comparison.panels[-1]
            panel.variable = frame.variable
            panel.component = getattr(frame, "component", None)
            panel.frame = frame

    def _add_panel(self) -> None:
        """Append an empty comparison slot."""
        if not self._owns_figure:
            reject(
                "Cannot add a panel when an axes was supplied",
                ValueError,
                logger=logger,
            )
        self._ensure_comparison()
        self._comparison.add_panel()
        self._hist_panel_settings.append(self._hist_defaults.copy())
        self._draw_frames()
        self._sync_notebook_controls()
        self._sync_desktop_controls()

    def _remove_panel(self, index: int) -> None:
        """Remove a comparison panel and retain the other panel settings."""
        if self._comparison is None:
            self._ensure_comparison()
        start = self._panel_axis_start(index)
        end = self._panel_axis_start(index + 1)
        self._comparison.remove_panel(index)
        self._hist_panel_settings.pop(index)
        # Retain each surviving panel's palette when axes are rebuilt.
        for _ in range(end - start):
            if start >= len(self._panel_states):
                break
            state = self._panel_states.pop(start)
            if state["hist_colorbar"] is not None:
                self._remove_hist_colorbar(state["hist_colorbar"])
            state["_overflow"].remove()
            state["ax"].remove()
            self._layout_changed = True
        self._draw_frames()
        self._sync_notebook_controls()
        self._sync_desktop_controls()

    def _select_panel(self, index: int, variable: str, component: str | None) -> None:
        """Update the selection of a single panel."""
        self._ensure_comparison()
        if component in {"amplitude_phase", "iq"}:
            first, second = (
                ("amplitude", "phase")
                if component == "amplitude_phase"
                else ("real", "imag")
            )
            self._apply("set_pair", index, variable, first, second)
        else:
            self._apply("set_selection", index, variable, component)

    @staticmethod
    def _frame_geometry(frame: Any) -> Any:
        """Identify compatible spatial grids for shared navigation."""
        if frame is None:
            return None
        return (
            tuple(frame.extent) if frame.extent is not None else None,
            tuple(frame.transform) if frame.transform is not None else None,
            str(getattr(frame, "crs", None)),
            frame.values.shape,
        )

    def _link_view(self, source: Any) -> None:
        """Propagate a viewport only to panels displaying the same grid."""
        if self._linking_axes:
            return
        frames = self._frames()
        axes = [state["ax"] for state in self._panel_states]
        if source not in axes:
            return
        index = axes.index(source)
        if index >= len(frames):
            return
        geometry = self._frame_geometry(frames[index])
        if geometry is None:
            return
        self._linking_axes = True
        try:
            for other, frame in zip(axes, frames, strict=False):
                if other is not source and self._frame_geometry(frame) == geometry:
                    other.set_xlim(source.get_xlim(), emit=False)
                    other.set_ylim(source.get_ylim(), emit=False)
        finally:
            self._linking_axes = False

    def _draw_frames(self) -> None:
        """Render cached projections and preserve panel state and viewports."""
        frames = self._frames()
        count = max(1, len(frames))
        if not self._panel_states:
            self._panel_states = [self._save_panel()]
        old_views = {
            state.get("_geometry"): (state["ax"].get_xlim(), state["ax"].get_ylim())
            for state in self._panel_states
            if state.get("_geometry") is not None
        }
        if len(self._panel_states) != count or getattr(self, "_layout_changed", False):
            self._layout_changed = False
            if not self._owns_figure:
                reject(
                    "A complex pair requires two axes; "
                    "select a single component when supplying ax",
                    ValueError,
                    logger=logger,
                )
            # Keep image axes alive so external references remain valid.
            for state in self._panel_states:
                if state["hist_colorbar"] is not None:
                    self._remove_hist_colorbar(state["hist_colorbar"])
                    state["hist_colorbar"] = None
            toolbar = getattr(self.figure.canvas, "toolbar", None)
            if toolbar is not None and hasattr(toolbar, "_nav_stack"):
                toolbar._nav_stack.clear()
            columns = min(self._ncols or 2, count)
            rows = (count + columns - 1) // columns
            grid = self.figure.add_gridspec(rows, columns)
            while len(self._panel_states) > count:
                state = self._panel_states.pop()
                state["_overflow"].remove()
                state["ax"].remove()
            while len(self._panel_states) < count:
                index = len(self._panel_states)
                ax = self.figure.add_subplot(grid[index // columns, index % columns])
                ax.callbacks.connect("xlim_changed", self._link_view)
                ax.callbacks.connect("ylim_changed", self._link_view)
                self._panel_states.append(
                    {
                        "ax": ax,
                        "image": None,
                        "hist_colorbar": None,
                        "_overflow": self.figure.text(
                            0.02, 0.01, "", fontsize=8, va="bottom"
                        ),
                        "_markers": [],
                        "_palette_base": None,
                        "_role": None,
                        "_variable": None,
                        "_palette_choices": {},
                    }
                )
            for index, state in enumerate(self._panel_states):
                state["ax"].set_subplotspec(grid[index // columns, index % columns])
            if not hasattr(self, "_initial_axis_linked"):
                self._panel_states[0]["ax"].callbacks.connect(
                    "xlim_changed", self._link_view
                )
                self._panel_states[0]["ax"].callbacks.connect(
                    "ylim_changed", self._link_view
                )
                self._initial_axis_linked = True
        elif not hasattr(self, "_initial_axis_linked"):
            self.ax.callbacks.connect("xlim_changed", self._link_view)
            self.ax.callbacks.connect("ylim_changed", self._link_view)
            self._initial_axis_linked = True
        self._linking_axes = True
        try:
            for index, state in enumerate(self._panel_states):
                self._load_panel(state)
                self._render_panel_index = self._axis_panel_index(index)
                frame = frames[index] if index < len(frames) else None
                self._draw_frame(frame)
                if frame is None and self._comparison is not None:
                    panel = self._comparison.panels[self._axis_panel_index(index)]
                    self.ax.set_title(panel.error or "Select a variable")
                geometry = self._frame_geometry(frame)
                if geometry in old_views:
                    self.ax.set_xlim(*old_views[geometry][0])
                    self.ax.set_ylim(*old_views[geometry][1])
                if index:
                    self._overflow.set_visible(False)
                self._panel_states[index] = self._save_panel()
                self._panel_states[index]["_geometry"] = geometry
        finally:
            self._linking_axes = False
        self._load_panel(self._panel_states[0])
        self.axes = tuple(state["ax"] for state in self._panel_states)
        self.images = tuple(state["image"] for state in self._panel_states)
        self.hist_colorbars = tuple(
            state["hist_colorbar"] for state in self._panel_states
        )
        self.figure.canvas.draw_idle()
        self._refresh_image_widget()

    def _draw_frame(self, frame: Any) -> None:
        """Update owned artists using only a frame already loaded by the model."""
        if frame is None:
            if hasattr(self._comparison, "panel_looks"):
                if self.image is not None:
                    self.image.remove()
                    self.image = None
                if self.hist_colorbar is not None:
                    self._remove_hist_colorbar(self.hist_colorbar)
                    self.hist_colorbar = None
            if self.image is not None:
                self.image.set_data(np.full((1, 1), np.nan))
            if self.hist_colorbar is not None:
                self.hist_colorbar.update_data(np.array([]))
            for marker in self._markers:
                marker.remove()
            self._markers.clear()
            self._overflow.set_text("")
            self.ax.set_title(str(getattr(self.model, "error", None) or "No data"))
            return
        transform = frame.transform
        values = np.ma.array(
            frame.values, mask=~np.asarray(frame.valid_mask, dtype=bool)
        )
        if np.iscomplexobj(values):
            reject(
                "Complex values require an explicit amplitude or phase projection",
                ValueError,
                logger=logger,
            )
        discrete = frame.role in {"labels", "mask", "footprint"}
        if discrete:
            values = np.ma.array(
                category_indices(
                    values.data, binary=frame.role in {"mask", "footprint"}
                ),
                mask=np.ma.getmaskarray(values),
            )
            norm = Normalize(-0.5, CATEGORY_SLOTS - 0.5)
        else:
            norm = Normalize(frame.vmin, frame.vmax)
        if self._palette_base is None or self._variable != self._panel_key(frame):
            saved = self._palette_choices.get(self._panel_key(frame))
            if saved is not None:
                self._palette_base = saved[0]
            elif (
                self._cmap_override is not None
                and frame.variable == self._initial_variable
            ):
                from matplotlib import colormaps

                if isinstance(self._cmap_override, str) and ":" in self._cmap_override:
                    self._palette_base = resolve_palette(
                        *self._cmap_override.split(":", 1)
                    )
                else:
                    self._palette_base = (
                        colormaps[self._cmap_override]
                        if isinstance(self._cmap_override, str)
                        else self._cmap_override
                    )
                if isinstance(self._cmap_override, str):
                    family, name = (
                        self._cmap_override.split(":", 1)
                        if ":" in self._cmap_override
                        else ("matplotlib", self._cmap_override)
                    )
                else:
                    family, name = "custom", self._palette_base.name
                self._palette_choices[self._panel_key(frame)] = (
                    self._palette_base,
                    family,
                    name,
                    False,
                )
            else:
                self._palette_base = resolve_palette(
                    *_default_palette(frame.role, getattr(frame, "component", None))
                )
        cmap = (
            self._palette_base.resampled(CATEGORY_SLOTS)
            if discrete
            else self._palette_base
        )
        self._role = frame.role
        self._variable = self._panel_key(frame)
        extent = (
            (0, values.shape[1], values.shape[0], 0)
            if transform is not None
            else frame.extent
        )
        label = "Color slot (ID modulo 256)" if discrete else frame.units or ""
        if self.image is None:
            self.image = self.ax.imshow(
                values, extent=extent, cmap=cmap, norm=norm, **self._imshow_kwargs
            )
        else:
            self.image.set_data(values)
            if extent is not None:
                self.image.set_extent(extent)
            self.image.set_norm(norm)
            self.image.set_cmap(cmap)
            if self.hist_colorbar is not None:
                self.hist_colorbar.update_data(values.compressed())
                self.hist_colorbar.set_cbar_label(label)
        if (
            self._hist_panel_settings[self._render_panel_index]["show"]
            and self.hist_colorbar is None
        ):
            self.hist_colorbar = self._create_hist_colorbar(values.compressed(), label)
        if transform is not None:
            a, b, c, d, e, f = transform
            self.image.set_transform(
                Affine2D.from_values(a, d, b, e, c, f) + self.ax.transData
            )
            h, w = values.shape
            corners = np.array(
                [
                    (c, f),
                    (a * w + c, d * w + f),
                    (b * h + c, e * h + f),
                    (a * w + b * h + c, d * w + e * h + f),
                ]
            )
            self.ax.set_xlim(corners[:, 0].min(), corners[:, 0].max())
            self.ax.set_ylim(corners[:, 1].min(), corners[:, 1].max())
        else:
            self.image.set_transform(self.ax.transData)
        clipped = (
            ["sampled preview (may read all intersecting blocks)"]
            if getattr(frame, "sampled", False)
            else []
        )
        reference_status = getattr(frame, "reference_status", None)
        if reference_status:
            clipped.append(reference_status)
        self._overflow.set_text("; ".join(clipped))
        self._overflow.set_x(self.ax.get_position().x0)
        self._refresh_colorbar_ticks(frame)
        for marker in self._markers:
            marker.remove()
        self._markers.clear()
        if frame.reference_markers is not None:
            x, y, valid = frame.reference_markers
            finite = np.isfinite(x) & np.isfinite(y)
            for selected, color in ((finite & valid, "lime"), (finite & ~valid, "red")):
                if np.any(selected):
                    self._markers.append(
                        self.ax.scatter(x[selected], y[selected], marker="x", c=color)
                    )
        self._overflow.set_visible(bool(self._overflow.get_text()))
        self.ax.set_title(frame.title)

    def _refresh_colorbar_ticks(self, frame: Any) -> None:
        """Reapply literal and overflow ticks after mappable callbacks."""
        if self.hist_colorbar is not None:
            if frame.role in {"labels", "mask", "footprint"}:
                self.hist_colorbar._set_extend("neither")
                ticks = category_tick_labels(
                    frame.values,
                    frame.valid_mask,
                    binary=frame.role in {"mask", "footprint"},
                )
                self.hist_colorbar.set_cbar_ticks(list(ticks), list(ticks.values()))
            else:
                from matplotlib.ticker import AutoLocator, ScalarFormatter

                low = getattr(frame, "clipped_low", False)
                high = getattr(frame, "clipped_high", False)
                extend = (
                    "both"
                    if low and high
                    else "min"
                    if low
                    else "max"
                    if high
                    else "neither"
                )
                self.hist_colorbar._set_extend(extend)
                phase = frame.role in {
                    VariableRole.CIRCULAR_PHASE,
                    VariableRole.LINEAR_PHASE,
                    VariableRole.CUMULATIVE_PHASE,
                    VariableRole.RESIDUAL_PHASE,
                } and frame.units in {"rad", "radian", "radians"}
                if phase:
                    self.hist_colorbar.set_cbar_locator(AutoPiLocator())
                    self.hist_colorbar.set_cbar_formatter(PiFormatter())
                elif low or high:
                    labels = [
                        f"{frame.vmin:g}",
                        f"{frame.vmax:g}",
                    ]
                    self.hist_colorbar.set_cbar_ticks([frame.vmin, frame.vmax], labels)
                else:
                    self.hist_colorbar.set_cbar_locator(AutoLocator())
                    self.hist_colorbar.set_cbar_formatter(ScalarFormatter())

    def _refresh_image_widget(self) -> None:
        if getattr(self, "_image_widget", None) is not None:
            buf = io.BytesIO()
            if self._notebook_output_size is not None:
                self._notebook_print_figure(buf, format="png", dpi=100)
            else:
                self.figure.savefig(buf, format="png", dpi=self._export_dpi)
            self._image_widget.value = buf.getvalue()

    def _apply(self, method: str, *args: Any, **kwargs: Any) -> None:
        """Apply a selection or scale operation and refresh all frontends."""
        panel = kwargs.pop("panel", 0)
        try:
            if self._comparison is None:
                if method in {"set_limits", "reset_limits", "set_scale_mode"}:
                    frames = self._frames()
                    if panel < len(frames) and frames[panel] is not None:
                        kwargs.setdefault(
                            "component", getattr(frames[panel], "component", None)
                        )
                frame = getattr(self.model, method)(*args, **kwargs)
            else:
                target = self._comparison
                if method in {"set_limits", "reset_limits", "set_scale_mode"}:
                    kwargs.pop("component", None)
                    if hasattr(self, "_desktop_menu"):
                        panel = self._axis_panel_index(panel)
                    args = (panel, *args)
                frame = getattr(target, method)(*args, **kwargs)
                if method == "set_pair":
                    # Insert a fresh artist slot at the same position as the model.
                    index = args[0] + 1
                    self._hist_panel_settings.insert(
                        index, self._hist_panel_settings[args[0]].copy()
                    )
                    ax = self.figure.add_axes([0, 0, 0.1, 0.1])
                    ax.callbacks.connect("xlim_changed", self._link_view)
                    ax.callbacks.connect("ylim_changed", self._link_view)
                    self._panel_states.insert(
                        index,
                        {
                            "ax": ax,
                            "image": None,
                            "hist_colorbar": None,
                            "_overflow": self.figure.text(
                                0.02, 0.01, "", fontsize=8, va="bottom"
                            ),
                            "_markers": [],
                            "_palette_base": None,
                            "_role": None,
                            "_variable": None,
                            "_palette_choices": {},
                        },
                    )
                    self._layout_changed = True
            self._draw_frames()
            if frame is not None and hasattr(self, "_desktop_palette"):
                choice = self._palette_choices.get(self._panel_key(frame))
                if choice is not None:
                    self._desktop_palette = (choice[1], choice[2], choice[3])
            if self._message is not None:
                self._message.value = ""
        except (ValueError, IndexError) as error:
            logger.warning("Cannot update viewer: %s", error)
            self._draw_frames()
            if self._message is not None:
                self._message.value = str(error)
            if hasattr(self, "_desktop_status"):
                self._desktop_status.set_text(str(error))
        self._sync_notebook_controls()
        self._sync_desktop_controls()

    def set_palette(
        self,
        family: str,
        name: str,
        *,
        reverse: bool = False,
        component: str | None = None,
        panel: int | None = None,
    ) -> None:
        """Change colors without reading the scientific source again.

        Parameters
        ----------
        family : str
            Palette source collection, or ``"custom"`` for a supplied map.
        name : str
            Palette name within the collection.
        reverse : bool, default False
            Reverse the palette.
        component : str or None, optional
            Displayed projection to customize; None selects the first panel.

        panel : int or None, optional
            Index of the panel to customize.

        Raises
        ------
        ValueError
            If the requested palette is unknown.

        """
        frames = self._frames()
        index = (
            panel
            if panel is not None
            else (
                next(
                    (
                        i
                        for i, frame in enumerate(frames)
                        if getattr(frame, "component", None) == component
                    ),
                    0,
                )
                if component is not None
                else 0
            )
        )
        if index < 0 or index >= len(frames):
            reject("Panel index is out of range", IndexError, logger=logger)
        if (
            component is not None
            and panel is None
            and (
                index >= len(frames)
                or getattr(frames[index], "component", None) != component
            )
        ):
            reject(
                f"Component {component!r} is not displayed", ValueError, logger=logger
            )
        geometry = self._panel_states[0].get("_geometry")
        self._panel_states[0] = self._save_panel()
        self._panel_states[0]["_geometry"] = geometry
        self._load_panel(self._panel_states[index])
        if self.image is None:
            self._load_panel(self._panel_states[0])
            return
        if (
            family == "custom"
            and self._cmap_override is not None
            and not isinstance(self._cmap_override, str)
        ):
            self._palette_base = (
                self._cmap_override.reversed() if reverse else self._cmap_override
            )
        else:
            self._palette_base = resolve_palette(family, name, reverse=reverse)
        self._palette_manual = True
        self._palette_choices[self._panel_key(frames[index])] = (
            self._palette_base,
            family,
            name,
            reverse,
        )
        cmap = (
            self._palette_base.resampled(CATEGORY_SLOTS)
            if self._role in {"labels", "mask", "footprint"}
            else self._palette_base
        )
        self.image.set_cmap(cmap)
        if frames:
            self._refresh_colorbar_ticks(frames[index])
        self.figure.canvas.draw_idle()
        self._refresh_image_widget()
        geometry = self._panel_states[index].get("_geometry")
        self._panel_states[index] = self._save_panel()
        self._panel_states[index]["_geometry"] = geometry
        self._load_panel(self._panel_states[0])

    def _make_notebook_controls(self) -> None:
        """Build a plot-first notebook view with exclusive control sections."""
        try:
            import ipywidgets as widgets
        except ImportError:
            logger.warning(
                "Install ipywidgets for notebook controls; showing a static figure"
            )
            return
        from faninsar.plotting.viewer.explorer import _variable_options

        self._message = widgets.Label(
            value=str(getattr(self.model, "error", None) or "")
        )
        self._variable_choices = _variable_options(self.model)
        self._observation_widget = widgets.IntSlider(
            min=0,
            max=max(0, len(self.model.observation_labels) - 1),
            continuous_update=False,
            description="Frame",
            layout=widgets.Layout(flex="1 1 120px", min_width="0", width="auto"),
        )
        self._label_widget = widgets.Dropdown(
            description="Observation", layout=widgets.Layout(width="100%")
        )
        self._count_widget = widgets.Label()
        self._burst_widget = widgets.Dropdown(description="Burst")
        self._reference_widget = widgets.Dropdown(
            options=["common", "per_image"], description="Reference"
        )
        self._width_widget = widgets.FloatText(
            value=float(
                (self._notebook_output_size or self.figure.get_size_inches())[0]
            ),
            description="Width (in)",
        )
        self._height_widget = widgets.FloatText(
            value=float(
                (self._notebook_output_size or self.figure.get_size_inches())[1]
            ),
            description="Height (in)",
        )
        self._dpi_widget = widgets.FloatText(
            value=self._export_dpi, description="Export DPI"
        )
        self._image_widget = None
        if self._widget_backend:
            canvas = self.figure.canvas
            canvas.toolbar_visible = True
            if self._local_widget_manager is not None:
                # Keep the toolbar aligned with the canvas when Jupyter focuses it.
                canvas.header_visible = False
            canvas.layout.width = f"{self.figure.get_figwidth() * 100:g}px"
        else:
            self._image_widget = widgets.Image(
                format="png",
                layout=widgets.Layout(
                    width=f"{self.figure.get_figwidth() * 100:g}px",
                    height=f"{self.figure.get_figheight() * 100:g}px",
                    object_fit="contain",
                ),
            )
            canvas = self._image_widget
            self._refresh_image_widget()
        self._preview_canvas = canvas
        canvas.layout.flex = "0 0 auto"
        canvas.layout.margin = "0 auto"
        self._preview_viewport = widgets.Box(
            [canvas],
            layout=widgets.Layout(
                width="100%",
                height="auto",
                align_items="center",
                justify_content="flex-start",
                overflow="auto hidden",
            ),
        )

        def watch(widget: Any, callback: Any) -> None:
            widget.observe(callback, names="value")
            self._widget_observers.append((widget, callback))

        def control_pair(*items: Any) -> Any:
            for item in items:
                item.layout.flex = "1 1 165px"
                item.layout.min_width = "0"
                item.layout.width = "auto"
                if hasattr(item.style, "description_width"):
                    item.style.description_width = "initial"
            return widgets.HBox(
                list(items),
                layout=widgets.Layout(width="100%", flex_flow="row wrap"),
            )

        watch(
            self._observation_widget,
            lambda c: (
                None
                if self._syncing
                else self._apply("set_observation_index", c["new"])
            ),
        )
        watch(
            self._label_widget,
            lambda c: (
                None
                if self._syncing or c["new"] is None
                else self._apply("set_observation_index", c["new"])
            ),
        )
        watch(
            self._burst_widget,
            lambda c: (
                None
                if self._syncing or c["new"] is None
                else self._apply("set_burst", self.model.burst_labels[c["new"]])
            ),
        )
        watch(
            self._reference_widget,
            lambda c: (
                None if self._syncing else self._apply("set_reference_policy", c["new"])
            ),
        )

        def move(index: int) -> None:
            labels = self._navigation_model.observation_labels
            if labels:
                self._apply(
                    "set_observation_index", max(0, min(index, len(labels) - 1))
                )

        first, previous, following, last = [
            widgets.Button(
                description=symbol,
                tooltip=label,
                layout=widgets.Layout(width="42px", min_width="42px"),
            )
            for symbol, label in (
                ("⏮", "First"),
                ("◀", "Previous"),
                ("▶", "Next"),
                ("⏭", "Last"),
            )
        ]
        first.on_click(lambda _: move(0))
        previous.on_click(
            lambda _: move((self._navigation_model.observation_index or 0) - 1)
        )
        following.on_click(
            lambda _: move((self._navigation_model.observation_index or 0) + 1)
        )
        last.on_click(
            lambda _: move(len(self._navigation_model.observation_labels) - 1)
        )
        self._navigation_buttons = (first, previous, following, last)
        self._panel_controls = []
        available = catalog()
        all_names = tuple(f"{p.family}:{p.name}" for p in available)

        def make_panel_controls(index: int) -> None:
            variable = widgets.Dropdown(description="Variable")
            looks = (
                widgets.Dropdown(description="Looks")
                if hasattr(self._comparison, "looks")
                and not hasattr(self._comparison, "compare_coords")
                else None
            )
            if looks is not None:
                watch(
                    looks,
                    lambda c: None
                    if self._syncing or c["new"] is None
                    else self._apply("set_looks", index, c["new"]),
                )
            coordinates = {}
            for name in _visible_compare_coords(self._comparison):
                control = widgets.Dropdown(description=name.capitalize())
                watch(
                    control,
                    lambda c, name=name: None
                    if self._syncing or c["new"] is None
                    else self._apply("set_panel", index, **{name: c["new"]}),
                )
                coordinates[name] = control
            remove = widgets.Button(
                description="Remove",
                layout=widgets.Layout(width="90px", min_width="90px"),
            )
            selectors = ([looks] if looks is not None else []) + list(
                coordinates.values()
            )
            for control in [*selectors, variable]:
                control.layout.flex = "1 1 160px"
                control.layout.min_width = "0"
                control.layout.width = "auto"
            selector = widgets.HBox(
                [*selectors, variable, remove],
                layout=widgets.Layout(
                    flex="1 1 280px", min_width="0", flex_flow="row wrap"
                ),
            )
            watch(
                variable,
                lambda c: (
                    None
                    if self._syncing or c["new"] is None
                    else self._select_panel(index, *c["new"])
                ),
            )
            remove.on_click(lambda _: self._remove_panel(index))
            family = widgets.Dropdown(
                options=["All", *sorted({p.family for p in available})],
                description="Source",
            )
            category = widgets.Dropdown(
                options=["All", *sorted({p.category for p in available})],
                description="Category",
            )
            search = widgets.Text(description="Search")
            palette = widgets.Dropdown(options=all_names, description="Name")
            imag_palette = widgets.Dropdown(options=all_names, description="Imaginary")
            reverse = widgets.Checkbox(description="Reverse")
            scale = widgets.Dropdown(
                options=["locked", "per_frame"], description="Mode"
            )
            low = widgets.FloatText(description="Min")
            high = widgets.FloatText(description="Max")
            apply = widgets.Button(description="Apply limits")
            reset = widgets.Button(description="Reset limits")
            title = widgets.HTML()

            hist = {
                "show": widgets.Checkbox(description="Show"),
                "location": widgets.Dropdown(
                    options=["bottom", "top", "left", "right"],
                    description="Location",
                ),
                "log": widgets.Dropdown(
                    options=[("Linear", False), ("Log", True)],
                    description="Count scale",
                ),
                "shrink": widgets.FloatText(description="Length"),
                "fraction": widgets.FloatText(description="Thickness"),
                "pad": widgets.FloatText(description="Gap"),
                "hist_fraction": widgets.FloatText(description="Histogram share"),
            }
            advanced = widgets.Accordion(
                children=[
                    widgets.VBox(
                        [
                            control_pair(hist["shrink"], hist["fraction"]),
                            control_pair(hist["pad"], hist["hist_fraction"]),
                        ],
                        layout=widgets.Layout(width="100%"),
                    )
                ],
                selected_index=None,
                layout=widgets.Layout(width="100%"),
            )
            advanced.set_title(0, "Advanced")
            hist_details = widgets.VBox(
                [control_pair(hist["location"], hist["log"]), advanced],
                layout=widgets.Layout(width="100%"),
            )
            box = widgets.VBox(
                [
                    title,
                    widgets.VBox(
                        [
                            widgets.HTML("<strong>Colormap</strong>"),
                            control_pair(family, category),
                            control_pair(search, palette),
                            control_pair(reverse, imag_palette),
                        ],
                        layout=widgets.Layout(
                            border="1px solid #b8bec7", padding="6px", width="100%"
                        ),
                    ),
                    widgets.VBox(
                        [
                            widgets.HBox(
                                [
                                    widgets.HTML("<strong>HistColorbar</strong>"),
                                    hist["show"],
                                ],
                                layout=widgets.Layout(
                                    width="100%",
                                    align_items="center",
                                    justify_content="space-between",
                                ),
                            ),
                            hist_details,
                        ],
                        layout=widgets.Layout(
                            border="1px solid #b8bec7", padding="6px", width="100%"
                        ),
                    ),
                    widgets.VBox(
                        [
                            widgets.HTML("<strong>Scale</strong>"),
                            scale,
                            control_pair(low, high),
                            control_pair(apply, reset),
                        ],
                        layout=widgets.Layout(
                            border="1px solid #b8bec7", padding="6px", width="100%"
                        ),
                    ),
                ],
                layout=widgets.Layout(flex="1 1 340px", min_width="0"),
            )
            scale.layout.width = "100%"

            def change_hist(change: Any, key: str) -> None:
                if self._syncing:
                    return
                try:
                    self._set_hist_colorbar_settings(index, **{key: change["new"]})
                    self._message.value = ""
                    hist_details.layout.display = "" if hist["show"].value else "none"
                    self._layout_notebook_panels()
                except ValueError as error:
                    self._message.value = str(error)
                    self._syncing = True
                    try:
                        hist[key].value = self._hist_colorbar_settings(index)[key]
                    finally:
                        self._syncing = False

            for key, widget in hist.items():
                watch(widget, lambda change, key=key: change_hist(change, key))
            controls = {
                "box": box,
                "selector": selector,
                "variable": variable,
                "looks": looks
                or (
                    coordinates.get("looks")
                    if getattr(self._comparison, "inventory", None) is not None
                    else None
                ),
                "coordinates": coordinates,
                "remove": remove,
                "title": title,
                "family": family,
                "category": category,
                "search": search,
                "palette": palette,
                "imag_palette": imag_palette,
                "reverse": reverse,
                "scale": scale,
                "low": low,
                "high": high,
                "component": None,
                "hist": hist,
                "hist_details": hist_details,
            }
            self._panel_controls.append(controls)

            def filter_palette(_change: Any, controls: Any = controls) -> None:
                if self._syncing:
                    return
                entries = catalog(
                    family=None
                    if controls["family"].value == "All"
                    else controls["family"].value,
                    category=None
                    if controls["category"].value == "All"
                    else controls["category"].value,
                    query=controls["search"].value,
                )
                options = tuple(f"{p.family}:{p.name}" for p in entries)
                current = controls["palette"].value
                self._syncing = True
                try:
                    controls["palette"].options = options
                    controls["palette"].value = current if current in options else None
                finally:
                    self._syncing = False

            def palette_changed(_change: Any, controls: Any = controls) -> None:
                if not self._syncing and controls["palette"].value:
                    family_name, name = controls["palette"].value.split(":", 1)
                    self.set_palette(
                        family_name,
                        name,
                        reverse=controls["reverse"].value,
                        panel=self._panel_axis_start(index),
                    )

            def imag_palette_changed(_change: Any) -> None:
                if self._syncing or not imag_palette.value:
                    return
                family_name, name = imag_palette.value.split(":", 1)
                self.set_palette(
                    family_name, name, panel=self._panel_axis_start(index) + 1
                )

            watch(imag_palette, imag_palette_changed)
            for widget in (family, category, search):
                watch(widget, filter_palette)
            for widget in (palette, reverse):
                watch(widget, palette_changed)
            watch(
                scale,
                lambda c: (
                    None
                    if self._syncing
                    else self._apply("set_scale_mode", c["new"], panel=index)
                ),
            )
            apply.on_click(
                lambda _, controls=controls: self._apply(
                    "set_limits",
                    controls["low"].value,
                    controls["high"].value,
                    panel=index,
                )
            )
            reset.on_click(
                lambda _, controls=controls: self._apply(
                    "reset_limits", component=controls["component"], panel=index
                )
            )
            self._controls.extend(
                [
                    variable,
                    remove,
                    selector,
                    family,
                    category,
                    search,
                    palette,
                    reverse,
                    imag_palette,
                    *hist.values(),
                    advanced,
                    scale,
                    low,
                    high,
                    apply,
                    reset,
                    box,
                ]
            )

        self._make_panel_control = make_panel_controls
        self._panel_selector_row = widgets.HBox(
            layout=widgets.Layout(width="100%", flex_flow="row wrap")
        )
        self._display_controls = widgets.HBox(
            layout=widgets.Layout(width="100%", flex_flow="row wrap")
        )
        self._add_variable = widgets.Button(
            description="Add variable", disabled=not self._owns_figure
        )
        self._add_variable.on_click(lambda _: self._add_panel())

        self._layout_widget = widgets.Dropdown(
            options=[
                ("Default", None),
                ("Tight", "tight"),
                ("Constrained", "constrained"),
                ("Manual", "manual"),
            ],
            value=self._layout,
            description="Layout",
        )
        self._columns_widget = widgets.BoundedIntText(
            value=self._ncols or 0,
            min=0,
            description="Plot columns",
            tooltip="0 selects automatic columns",
        )

        def resize(_button: Any) -> None:
            size = (float(self._width_widget.value), float(self._height_widget.value))
            dpi = float(self._dpi_widget.value)
            if not all(np.isfinite(value) and value > 0 for value in (*size, dpi)):
                self._message.value = "Output size and DPI must be positive"
                return
            if self._notebook_output_size is None:
                self.figure.set_size_inches(*size)
                self.figure.set_dpi(dpi)
            else:
                self._notebook_output_size = size
                preview = _preview_size(size, len(self._panel_selections()))
                self.figure.set_size_inches(*preview, forward=self._widget_backend)
                self._preview_canvas.layout.width = f"{preview[0] * 100:g}px"
                if not self._widget_backend:
                    self._preview_canvas.layout.height = f"{preview[1] * 100:g}px"
            self._notebook_explicit_size = True
            self._export_dpi = dpi
            self._set_figure_layout(
                self._layout_widget.value, self._columns_widget.value or None
            )
            if self._layout_widget.value == "manual":
                update_spacing(None)
            self.figure.canvas.draw_idle()
            self._layout_notebook_panels()
            self._refresh_image_widget()

        apply_size = widgets.Button(description="Apply figure settings")
        apply_size.on_click(resize)
        self._navigation_row = widgets.HBox(
            [
                first,
                previous,
                self._observation_widget,
                following,
                last,
                self._count_widget,
            ],
            layout=widgets.Layout(flex_flow="row wrap", width="100%"),
        )
        observation = widgets.VBox(
            [
                self._label_widget,
                self._navigation_row,
                self._burst_widget,
                self._reference_widget,
            ]
        )
        display_controls = self._display_controls
        self._spacing_widgets = {
            key: widgets.FloatText(
                value=float(getattr(self.figure.subplotpars, key)), description=key
            )
            for key in ("left", "right", "bottom", "top", "wspace", "hspace")
        }
        apply_spacing = widgets.Button(description="Apply spacing")

        def update_spacing(_button: Any) -> None:
            if self._layout_widget.value != "manual":
                return
            try:
                self.figure.set_layout_engine(None)
                self._layout = "manual"
                self._subplots_adjust = {
                    key: float(widget.value)
                    for key, widget in self._spacing_widgets.items()
                }
                self.figure.subplots_adjust(**self._subplots_adjust)
                self.figure.canvas.draw_idle()
                self._refresh_image_widget()
            except ValueError as error:
                self._message.value = str(error)

        apply_spacing.on_click(update_spacing)

        def spacing_visibility(_change: Any = None) -> None:
            display = "" if self._layout_widget.value == "manual" else "none"
            for control in (*self._spacing_widgets.values(), apply_spacing):
                control.layout.display = display

        watch(self._layout_widget, spacing_visibility)
        spacing_visibility()

        figure_controls = widgets.VBox(
            [
                widgets.HTML("<strong>Figure</strong>"),
                control_pair(self._width_widget, self._height_widget),
                control_pair(self._dpi_widget, self._columns_widget),
                widgets.HTML("<small>Plot columns: 0 = auto</small>"),
                control_pair(self._layout_widget, apply_size),
                control_pair(
                    self._spacing_widgets["left"], self._spacing_widgets["right"]
                ),
                control_pair(
                    self._spacing_widgets["bottom"], self._spacing_widgets["top"]
                ),
                control_pair(
                    self._spacing_widgets["wspace"], self._spacing_widgets["hspace"]
                ),
                apply_spacing,
            ],
            layout=widgets.Layout(
                border="1px solid #b8bec7", padding="6px", width="100%"
            ),
        )
        contents = (observation, display_controls, figure_controls)
        self._section_contents = contents
        self._active_section = 0
        self._section_content = widgets.VBox([contents[0]])
        self._section_buttons = tuple(
            widgets.Button(description=title, layout=widgets.Layout(flex="1 1 auto"))
            for title in ("Observation", "Display", "Figure")
        )

        def toggle_section(index: int) -> None:
            self._active_section = None if self._active_section == index else index
            self._section_content.children = (
                ()
                if self._active_section is None
                else (contents[self._active_section],)
            )
            for position, button in enumerate(self._section_buttons):
                button.button_style = "info" if position == self._active_section else ""

        for index, button in enumerate(self._section_buttons):
            button.on_click(lambda _, index=index: toggle_section(index))
        self._section_buttons[0].button_style = "info"
        self._sections = widgets.VBox(
            [
                widgets.HBox(
                    list(self._section_buttons),
                    layout=widgets.Layout(width="100%", flex_flow="row wrap"),
                ),
                self._section_content,
            ]
        )
        self._controls.extend(
            [
                self._add_variable,
                self._panel_selector_row,
                self._observation_widget,
                self._label_widget,
                self._burst_widget,
                self._reference_widget,
                first,
                previous,
                following,
                last,
                self._width_widget,
                self._height_widget,
                self._dpi_widget,
                apply_size,
                *self._section_buttons,
                self._sections,
            ]
        )
        self._top_controls = widgets.VBox(
            [self._add_variable, self._panel_selector_row]
        )
        self._bottom_controls = widgets.VBox([self._sections, self._message])
        self._plot_content = widgets.VBox(
            [self._top_controls, self._preview_viewport, self._bottom_controls],
            layout=widgets.Layout(
                flex="0 0 auto",
                margin="0 auto",
            ),
        )
        self.widget = widgets.HBox(
            [self._plot_content],
            layout=widgets.Layout(width="100%", overflow="auto hidden"),
        )
        self._sync_notebook_controls()

    def _sync_notebook_controls(self) -> None:
        """Synchronize positions and each visible projection's controls."""
        if not hasattr(self, "_observation_widget"):
            return
        from faninsar.plotting.viewer.explorer import _variable_options

        self._syncing = True
        try:
            self._variable_choices = _variable_options(
                self.model, single_panel=not self._owns_figure
            )
            selections = self._panel_selections()
            while len(self._panel_controls) < len(selections):
                self._make_panel_control(len(self._panel_controls))
            visible_controls = self._panel_controls[: len(selections)]
            self._panel_selector_row.children = tuple(
                c["selector"] for c in visible_controls
            )
            self._display_controls.children = tuple(c["box"] for c in visible_controls)
            for index, (controls, (name, component)) in enumerate(
                zip(visible_controls, selections, strict=True)
            ):
                if (
                    controls["looks"] is not None
                    and "looks" not in controls["coordinates"]
                ):
                    controls["looks"].options = [
                        (str(look), look) for look in self._comparison.looks
                    ]
                    controls["looks"].value = self._comparison.panel_looks[index]
                if controls["looks"] is not None or controls["coordinates"]:
                    choices = _variable_options(
                        self._comparison.panel_model(index),
                        single_panel=not self._owns_figure,
                    )
                else:
                    choices = self._variable_choices
                if not self._owns_figure:
                    choices = {
                        label: value
                        for label, value in choices.items()
                        if value[0] not in self.model.dataset
                        or self.model.dataset[value[0]].dtype.kind != "c"
                    }
                    if name and component is not None:
                        choices = {
                            f"{name} ({component})": (name, component),
                            **choices,
                        }
                for coord, control in controls["coordinates"].items():
                    control.options = [
                        (str(v), v) for v in self._comparison.coordinate_options(coord)
                    ]
                    control.value = self._comparison.panel_coordinates[index][coord]
                controls["variable"].options = [
                    ("Select variable", None),
                    *choices.items(),
                ]
                candidates = [
                    (name, component),
                    (name, None),
                    (name, "amplitude_phase"),
                    ("slc", name),
                ]
                controls["variable"].value = next(
                    (value for value in candidates if value in choices.values()), None
                )
                controls["remove"].disabled = len(selections) <= 1
            navigation = self._navigation_model
            labels = [str(v) for v in navigation.observation_labels]
            counts = Counter(labels)
            options = [
                (label if counts[label] == 1 else f"{label} [{i + 1}]", i)
                for i, label in enumerate(labels)
            ]
            self._label_widget.options = options
            index = navigation.observation_index
            self._label_widget.value = index if labels and index is not None else None
            self._label_widget.layout.display = "" if labels else "none"
            self._observation_widget.max = max(0, len(labels) - 1)
            self._observation_widget.value = index or 0
            self._observation_widget.disabled = len(labels) < 2
            self._count_widget.value = (
                f"{index + 1 if index is not None else 0} / {len(labels)}"
            )
            self._navigation_row.layout.display = "" if labels else "none"
            first, previous, following, last = self._navigation_buttons
            first.disabled = previous.disabled = index is None or index <= 0
            following.disabled = last.disabled = (
                index is None or index >= len(labels) - 1
            )
            self._burst_widget.options = [
                (str(v), i) for i, v in enumerate(self.model.burst_labels)
            ]
            self._burst_widget.value = next(
                (
                    i
                    for i, v in enumerate(self.model.burst_labels)
                    if v == self.model.burst
                ),
                None,
            )
            self._burst_widget.layout.display = (
                "" if self.model.burst_labels else "none"
            )
            self._reference_widget.value = self.model.reference_policy
            self._reference_widget.layout.display = (
                "" if self.model.reference_enabled else "none"
            )
            frames = self._frames()
            for index, controls in enumerate(visible_controls):
                for key, value in self._hist_colorbar_settings(index).items():
                    controls["hist"][key].value = value
                controls["hist_details"].layout.display = (
                    "" if controls["hist"]["show"].value else "none"
                )
                axis_index = self._panel_axis_start(index)
                frame = frames[axis_index] if axis_index < len(frames) else None
                controls["box"].layout.display = "" if frame is not None else "none"
                if frame is None:
                    continue
                component = getattr(frame, "component", None)
                controls["component"] = component
                controls[
                    "title"
                ].value = f"<b>{escape(str(component or frame.variable))}</b>"
                choice = self._panel_states[axis_index]["_palette_choices"].get(
                    self._panel_key(frame)
                )
                if choice and choice[1] is not None:
                    qualified, reverse = f"{choice[1]}:{choice[2]}", choice[3]
                else:
                    entry = favorites(frame.role, component=component)[0]
                    qualified, reverse = f"{entry.family}:{entry.name}", False
                if qualified not in controls["palette"].options:
                    controls["palette"].options = (
                        qualified,
                        *controls["palette"].options,
                    )
                controls["palette"].value = qualified
                controls["reverse"].value = reverse
                has_imag = (
                    axis_index + 1 < len(frames)
                    and getattr(frames[axis_index + 1], "component", None) == "imag"
                    and component == "real"
                )
                controls["imag_palette"].layout.display = "" if has_imag else "none"
                if has_imag:
                    imag_frame = frames[axis_index + 1]
                    imag_choice = self._panel_states[axis_index + 1][
                        "_palette_choices"
                    ].get(self._panel_key(imag_frame))
                    if imag_choice and imag_choice[1] is not None:
                        imag_name = f"{imag_choice[1]}:{imag_choice[2]}"
                    else:
                        entry = favorites(imag_frame.role, component="imag")[0]
                        imag_name = f"{entry.family}:{entry.name}"
                    if imag_name in controls["imag_palette"].options:
                        controls["imag_palette"].value = imag_name
                controls["low"].value, controls["high"].value = frame.vmin, frame.vmax
                if self._comparison is not None:
                    controls["scale"].value = self._comparison.scale_mode_for(index)
                elif hasattr(self.model, "scale_mode_for"):
                    controls["scale"].value = self.model.scale_mode_for(component)
        finally:
            self._syncing = False
        self._layout_notebook_panels()

    def _layout_notebook_panels(self) -> None:
        """Align compact control columns to the current image axes in CSS pixels."""
        if not hasattr(self, "_panel_controls"):
            return
        count = len(self._panel_selections())
        if (
            self._notebook_output_size is not None
            and not self._notebook_explicit_size
            and getattr(self, "_preview_panel_count", None) != count
        ):
            size = self._notebook_output_size
            columns = min(count, 2)
            rows = (count + 1) // 2
            row_height = max(size[1], size[0]) if columns > 1 else size[1]
            row_width = size[0] * columns * (0.8 if columns > 1 else 1)
            row_preview = _preview_size((row_width, row_height), count)
            preview = (row_preview[0], row_preview[1] * rows)
            self.figure.set_size_inches(*preview, forward=self._widget_backend)
            self._preview_canvas.layout.width = f"{preview[0] * 100:g}px"
            if not self._widget_backend:
                self._preview_canvas.layout.height = f"{preview[1] * 100:g}px"
            self._preview_panel_count = count
            self.figure.canvas.draw_idle()
            self._refresh_image_widget()
        # Use rendered bounds so equal-aspect images and their histogram labels,
        # rather than the full canvas, determine the width of the controls.
        renderer = self.figure._get_renderer()
        bounds = []
        for state in self._panel_states:
            axes = [state["ax"]]
            colorbar = state.get("hist_colorbar")
            if colorbar is not None:
                axes.extend((colorbar.ax, colorbar.ax_cbar, colorbar.ax_hist))
            bounds.extend(ax.get_tightbbox(renderer) for ax in axes if ax.get_visible())
        bounds = [box for box in bounds if box is not None]
        canvas_width = self.figure.get_figwidth() * 100
        scale = 100 / self.figure.dpi
        left = min((box.x0 * scale for box in bounds), default=0)
        right = max((box.x1 * scale for box in bounds), default=canvas_width)
        control_width = max(right - left + 24, 520 if count == 1 else 560)
        content_width = max(canvas_width, control_width)
        canvas_offset = (content_width - canvas_width) / 2
        control_center = canvas_offset + (left + right) / 2
        control_left = max(
            0, min(content_width - control_width, control_center - control_width / 2)
        )
        self._notebook_control_width = control_width
        self._notebook_control_left = control_left
        self._plot_content.layout.width = "100%"
        self._plot_content.layout.max_width = f"{content_width:g}px"
        center_offset = control_left - content_width / 2
        operator = "+" if center_offset >= 0 else "-"
        margin = (
            f"clamp(0px, calc(50% {operator} {abs(center_offset):g}px), "
            f"max(0px, calc(100% - {control_width:g}px)))"
        )
        for group in (self._top_controls, self._bottom_controls):
            group.layout.width = "100%"
            group.layout.max_width = f"{control_width:g}px"
            group.layout.margin = f"0 0 0 {margin}"
        for controls in self._panel_controls:
            controls["box"].layout.flex = "1 1 340px"
            controls["box"].layout.min_width = "0"

    def _png(self) -> bytes:
        buf = io.BytesIO()
        self.figure.savefig(buf, format="png", dpi=self._export_dpi)
        return buf.getvalue()

    def _make_desktop_controls(self) -> None:
        from matplotlib.widgets import Button, Slider, TextBox

        self.figure.subplots_adjust(bottom=0.40)
        self._desktop_status = self.figure.text(0.03, 0.005, "", fontsize=7)
        first = Button(self.figure.add_axes([0.04, 0.225, 0.07, 0.04]), "|<")
        previous = Button(self.figure.add_axes([0.12, 0.225, 0.07, 0.04]), "<")
        slider = Slider(
            self.figure.add_axes([0.22, 0.235, 0.38, 0.02]),
            "",
            0,
            max(1, len(self._navigation_model.observation_labels) - 1),
            valinit=0,
            valstep=1,
            valfmt="%d",
        )
        following = Button(self.figure.add_axes([0.65, 0.225, 0.07, 0.04]), ">")
        last = Button(self.figure.add_axes([0.73, 0.225, 0.07, 0.04]), ">|")
        observation_choice = Button(
            self.figure.add_axes([0.12, 0.17, 0.68, 0.04]), "Observation"
        )
        count = self.figure.text(0.83, 0.18, "", fontsize=8)
        self._desktop_navigation = (first, previous, following, last)
        self._desktop_slider = slider
        self._desktop_observation_choice = observation_choice
        self._desktop_count = count
        variable = Button(self.figure.add_axes([0.12, 0.115, 0.68, 0.045]), "Variable")
        self._desktop_variable = variable
        looks = (
            Button(self.figure.add_axes([0.23, 0.06, 0.22, 0.04]), "Looks")
            if hasattr(self._comparison, "looks")
            and not hasattr(self._comparison, "compare_coords")
            else None
        )
        self._desktop_looks = looks
        coord_names = _visible_compare_coords(self._comparison)
        coord_buttons = {}
        other_coord_index = 0
        for name in coord_names:
            if name == "looks":
                position = [0.23, 0.06, 0.22, 0.04]
            else:
                position = [0.05 + other_coord_index * 0.20, 0.30, 0.19, 0.04]
                other_coord_index += 1
            coord_buttons[name] = Button(self.figure.add_axes(position), name)
        self._desktop_coordinates = coord_buttons
        self._desktop_panel_index = 0
        panel_target = Button(self.figure.add_axes([0.04, 0.06, 0.17, 0.04]), "Panel 1")
        add_panel = Button(
            self.figure.add_axes([0.22, 0.015, 0.27, 0.04]), "Add variable"
        )
        remove_panel = Button(
            self.figure.add_axes([0.51, 0.015, 0.27, 0.04]), "Remove panel"
        )
        variable.ax.set_position(
            [0.46, 0.06, 0.34, 0.04]
            if looks is not None or "looks" in coord_buttons
            else [0.23, 0.06, 0.57, 0.04]
        )
        self._desktop_panel_target = panel_target
        self._desktop_add_panel = add_panel
        self._desktop_remove_panel = remove_panel
        burst = TextBox(
            self.figure.add_axes([0.32, 0.30, 0.12, 0.04]),
            "Burst ",
            initial=str(self.model.burst or ""),
        )
        reference = Button(
            self.figure.add_axes([0.47, 0.30, 0.19, 0.04]),
            "Reference: " + self.model.reference_policy,
        )

        def move(step: int) -> None:
            if self._navigation_model.observation_index is not None:
                index = max(
                    0,
                    min(
                        len(self._navigation_model.observation_labels) - 1,
                        self._navigation_model.observation_index + step,
                    ),
                )
                self._apply("set_observation_index", index)

        self._callback_ids.extend(
            [
                (
                    first,
                    first.on_clicked(lambda _: self._apply("set_observation_index", 0)),
                ),
                (previous, previous.on_clicked(lambda _: move(-1))),
                (following, following.on_clicked(lambda _: move(1))),
                (
                    last,
                    last.on_clicked(
                        lambda _: self._apply(
                            "set_observation_index",
                            len(self._navigation_model.observation_labels) - 1,
                        )
                    ),
                ),
                (
                    slider,
                    slider.on_changed(
                        lambda value: (
                            None
                            if self._syncing
                            else self._apply("set_observation_index", int(value))
                        )
                    ),
                ),
            ]
        )

        def open_choices(labels: tuple[str, ...], choose: Any) -> None:
            import matplotlib.pyplot as plt

            if not labels:
                return
            if getattr(self, "_observation_browser", None) is not None:
                plt.close(self._observation_browser)
            browser = plt.figure(figsize=(6, 6))
            self._observation_browser = browser
            page = {"index": 0}
            buttons = [
                Button(browser.add_axes([0.08, 0.86 - i * 0.07, 0.84, 0.055]), "")
                for i in range(10)
            ]
            back = Button(browser.add_axes([0.20, 0.06, 0.25, 0.05]), "Previous")
            forward = Button(browser.add_axes([0.55, 0.06, 0.25, 0.05]), "Next")
            self._observation_browser_controls = [*buttons, back, forward]

            def refresh() -> None:
                for i, button in enumerate(buttons):
                    index = page["index"] * len(buttons) + i
                    _set_control_visible(button, index < len(labels))
                    if index < len(labels):
                        button.label.set_text(labels[index])
                browser.canvas.draw_idle()

            def select(i: int) -> None:
                index = page["index"] * len(buttons) + i
                if index < len(labels):
                    choose(index)
                    plt.close(browser)
                    self._observation_browser = None

            def turn(step: int) -> None:
                page["index"] = max(
                    0, min((len(labels) - 1) // len(buttons), page["index"] + step)
                )
                refresh()

            for i, button in enumerate(buttons):
                button.on_clicked(lambda _, i=i: select(i))
            back.on_clicked(lambda _: turn(-1))
            forward.on_clicked(lambda _: turn(1))
            refresh()
            if str(mpl.get_backend()).lower() not in {
                "agg",
                "pdf",
                "ps",
                "svg",
                "cairo",
                "template",
            }:
                browser.show()

        def choose_observation(_event: Any) -> None:
            labels = tuple(
                f"{i + 1}: {label}"
                for i, label in enumerate(self._navigation_model.observation_labels)
            )
            open_choices(
                labels, lambda index: self._apply("set_observation_index", index)
            )

        def choose_variable(_event: Any) -> None:
            from faninsar.plotting.viewer.explorer import _variable_options

            panel_model = (
                self._comparison.panel_model(self._desktop_panel_index)
                if hasattr(self._comparison, "panel_model")
                else self.model
            )
            options = _variable_options(panel_model)
            labels = tuple(options)

            def select(index: int) -> None:
                variable, component = options[labels[index]]
                if self._comparison is None and component in {"amplitude_phase", "iq"}:
                    self._apply("set_display_selection", variable, component)
                else:
                    self._select_panel(self._desktop_panel_index, variable, component)

            open_choices(labels, select)

        def choose_looks(_event: Any) -> None:
            choices = self._comparison.looks
            open_choices(
                tuple(map(str, choices)),
                lambda index: self._apply(
                    "set_looks", self._desktop_panel_index, choices[index]
                ),
            )

        if looks is not None:
            self._callback_ids.append((looks, looks.on_clicked(choose_looks)))
        for coord, button in coord_buttons.items():

            def choose_coord(_event: Any, coord: str = coord) -> None:
                values = self._comparison.coordinate_options(coord)
                open_choices(
                    tuple(map(str, values)),
                    lambda index: self._apply(
                        "set_panel", self._desktop_panel_index, **{coord: values[index]}
                    ),
                )

            self._callback_ids.append((button, button.on_clicked(choose_coord)))

        def choose_panel(_event: Any) -> None:
            selections = self._panel_selections()
            labels = tuple(
                f"Panel {index + 1}: {variable or 'Choose variable'}"
                + (f" ({component})" if component else "")
                for index, (variable, component) in enumerate(selections)
            )

            def select(index: int) -> None:
                self._desktop_panel_index = index
                self._sync_desktop_controls()
                self.figure.canvas.draw_idle()

            open_choices(labels, select)

        def add_variable(_event: Any) -> None:
            self._add_panel()
            self._desktop_panel_index = len(self._panel_selections()) - 1
            self._sync_desktop_controls()
            choose_variable(_event)

        def remove_variable(_event: Any) -> None:
            if len(self._panel_selections()) <= 1:
                return
            self._remove_panel(self._desktop_panel_index)
            self._desktop_panel_index = min(
                self._desktop_panel_index, len(self._panel_selections()) - 1
            )
            self._sync_desktop_controls()

        def select_burst(value: str) -> None:
            matches = [
                label for label in self.model.burst_labels if str(label) == value
            ]
            if len(matches) == 1:
                self._apply("set_burst", matches[0])
            else:
                self._desktop_status.set_text("Burst label missing or ambiguous")
                self.figure.canvas.draw_idle()

        def change_reference(_event: Any) -> None:
            if self.model.reference_enabled:
                policy = (
                    "per_image" if self.model.reference_policy == "common" else "common"
                )
                self._apply("set_reference_policy", policy)
                reference.label.set_text("Reference: " + self.model.reference_policy)

        self._callback_ids.extend(
            [
                (observation_choice, observation_choice.on_clicked(choose_observation)),
                (variable, variable.on_clicked(choose_variable)),
                (panel_target, panel_target.on_clicked(choose_panel)),
                (add_panel, add_panel.on_clicked(add_variable)),
                (remove_panel, remove_panel.on_clicked(remove_variable)),
                (burst, burst.on_submit(select_burst)),
                (reference, reference.on_clicked(change_reference)),
            ]
        )
        self._controls = [
            first,
            slider,
            last,
            observation_choice,
            previous,
            following,
            variable,
            panel_target,
            add_panel,
            remove_panel,
            burst,
            reference,
            *([looks] if looks is not None else []),
            *coord_buttons.values(),
        ]
        display_button = Button(
            self.figure.add_axes([0.04, 0.38, 0.18, 0.04]), "Display"
        )
        figure_button = Button(self.figure.add_axes([0.24, 0.38, 0.22, 0.04]), "Figure")
        width = TextBox(
            self.figure.add_axes([0.15, 0.20, 0.14, 0.045]),
            "Width (in) ",
            initial=str(
                (self._desktop_output_size or self.figure.get_size_inches())[0]
            ),
        )
        height = TextBox(
            self.figure.add_axes([0.44, 0.20, 0.14, 0.045]),
            "Height (in) ",
            initial=str(
                (self._desktop_output_size or self.figure.get_size_inches())[1]
            ),
        )
        dpi = TextBox(
            self.figure.add_axes([0.72, 0.20, 0.14, 0.045]),
            "DPI ",
            initial=str(self._export_dpi),
        )
        apply_size = Button(
            self.figure.add_axes([0.36, 0.10, 0.25, 0.045]), "Apply size"
        )
        layout_choice = Button(
            self.figure.add_axes([0.06, 0.32, 0.32, 0.035]), "Layout"
        )
        columns = TextBox(
            self.figure.add_axes([0.58, 0.32, 0.12, 0.035]),
            "Columns ",
            initial=str(self._ncols or ""),
        )
        self._desktop_layout_choice = layout_choice
        self._desktop_columns = columns
        self._desktop_layout_value = self._layout
        spacing = {
            key: TextBox(
                self.figure.add_axes(
                    [
                        0.12 + (index % 3) * 0.30,
                        0.30 - (index // 3) * 0.055,
                        0.12,
                        0.035,
                    ]
                ),
                f"{key} ",
                initial=str(getattr(self.figure.subplotpars, key)),
            )
            for index, key in enumerate(
                ("left", "right", "bottom", "top", "wspace", "hspace")
            )
        }
        self._desktop_spacing = spacing
        observation_button = Button(
            self.figure.add_axes([0.04, 0.36, 0.21, 0.04]), "Observation"
        )
        display_button.ax.set_position([0.27, 0.36, 0.21, 0.04])
        figure_button.ax.set_position([0.50, 0.36, 0.21, 0.04])
        burst.ax.set_position([0.18, 0.115, 0.26, 0.04])
        reference.ax.set_position([0.53, 0.115, 0.27, 0.04])
        self._desktop_tabs = {
            "observation": observation_button,
            "display": display_button,
            "figure": figure_button,
        }

        self._desktop_components = []
        for index in range(2):
            # Positions are synchronized with the current raster axes below.
            palette = Button(self.figure.add_axes([0, 0, 0.1, 0.04]), "Palette")
            flip = Button(self.figure.add_axes([0, 0, 0.1, 0.04]), "Flip")
            mode = Button(self.figure.add_axes([0, 0, 0.1, 0.04]), "Scale")
            minimum = TextBox(self.figure.add_axes([0, 0, 0.1, 0.04]), "Min ")
            maximum = TextBox(self.figure.add_axes([0, 0, 0.1, 0.04]), "Max ")
            apply = Button(self.figure.add_axes([0, 0, 0.1, 0.04]), "Apply")
            reset = Button(self.figure.add_axes([0, 0, 0.1, 0.04]), "Reset")
            title = self.figure.text(0, 0.255, "", fontsize=8)
            controls = [palette, flip, mode, minimum, maximum, apply, reset]
            self._desktop_components.append((controls, title))
            self._controls.extend(controls)

            def selected(i: int = index) -> Any:
                frames = self._frames()
                target = self._desktop_display_index(i)
                return frames[target] if target < len(frames) else None

            def palette_click(_event: Any, i: int = index) -> None:
                frame = selected(i)
                if frame is not None:
                    self._open_palette_browser(panel=self._desktop_display_index(i))

            def reverse_click(_event: Any, i: int = index) -> None:
                frame = selected(i)
                if frame is None:
                    return
                choice = self._palette_choices.get(self._panel_key(frame))
                if choice:
                    family, name, reversed_ = choice[1:]
                else:
                    entry = favorites(frame.role, component=frame.component)[0]
                    family, name, reversed_ = entry.family, entry.name, False
                self.set_palette(
                    family,
                    name,
                    reverse=not reversed_,
                    panel=self._desktop_display_index(i),
                )

            def mode_click(_event: Any, i: int = index) -> None:
                frame = selected(i)
                if frame is not None:
                    current = self._panel_scale_mode(
                        self._desktop_display_index(i), frame
                    )
                    self._apply(
                        "set_scale_mode",
                        "per_frame" if current == "locked" else "locked",
                        panel=self._desktop_display_index(i),
                        component=frame.component,
                    )

            def apply_click(_event: Any, i: int = index) -> None:
                frame = selected(i)
                if frame is None:
                    return
                fields = self._desktop_components[i][0]
                try:
                    self._apply(
                        "set_limits",
                        float(fields[3].text),
                        float(fields[4].text),
                        panel=self._desktop_display_index(i),
                        component=frame.component,
                    )
                except ValueError:
                    self._desktop_status.set_text("Limits must be numbers")
                    self.figure.canvas.draw_idle()

            def reset_click(_event: Any, i: int = index) -> None:
                frame = selected(i)
                if frame is not None:
                    self._apply(
                        "reset_limits",
                        panel=self._desktop_display_index(i),
                        component=frame.component,
                    )

            for control, callback in (
                (palette, palette_click),
                (flip, reverse_click),
                (mode, mode_click),
                (apply, apply_click),
                (reset, reset_click),
            ):
                self._callback_ids.append((control, control.on_clicked(callback)))

        menus = {
            "observation": [
                first,
                previous,
                slider,
                following,
                last,
                observation_choice,
                variable,
                *([looks] if looks is not None else []),
                *coord_buttons.values(),
                panel_target,
                add_panel,
                remove_panel,
                burst,
                reference,
            ],
            "display": [
                *[
                    control
                    for controls, _ in self._desktop_components
                    for control in controls
                ],
            ],
            "figure": [
                width,
                height,
                dpi,
                layout_choice,
                columns,
                apply_size,
                *spacing.values(),
            ],
        }
        self._desktop_menu = "observation"
        self._desktop_menus = menus

        def show_menu(name: str) -> None:
            self._desktop_menu = None if self._desktop_menu == name else name
            self.figure.subplots_adjust(
                bottom=0.16 if self._desktop_menu is None else 0.40
            )
            for menu_name, controls in menus.items():
                for control in controls:
                    _set_control_visible(control, menu_name == self._desktop_menu)
            if name == "figure":
                for control in spacing.values():
                    _set_control_visible(
                        control,
                        self._desktop_menu == "figure"
                        and self._desktop_layout_value == "manual",
                    )
            self._sync_desktop_controls()
            self.figure.canvas.draw_idle()

        def cycle_layout(_event: Any) -> None:
            choices = (None, "tight", "constrained", "manual")
            self._desktop_layout_value = choices[
                (choices.index(self._desktop_layout_value) + 1) % len(choices)
            ]
            layout_choice.label.set_text(
                f"Layout: {self._desktop_layout_value or 'default'}"
            )
            for control in spacing.values():
                _set_control_visible(
                    control,
                    self._desktop_menu == "figure"
                    and self._desktop_layout_value == "manual",
                )
            self.figure.canvas.draw_idle()

        layout_choice.label.set_text(
            f"Layout: {self._desktop_layout_value or 'default'}"
        )

        def apply_figure(_event: Any) -> None:
            try:
                size = (float(width.text), float(height.text))
                if not all(
                    np.isfinite(value) and value > 0
                    for value in (*size, float(dpi.text))
                ):
                    self._desktop_status.set_text(
                        "Output size and DPI must be positive"
                    )
                    return
                if self._desktop_output_size is None:
                    self.figure.set_size_inches(*size)
                    self.figure.set_dpi(float(dpi.text))
                else:
                    self._desktop_output_size = size
                self._export_dpi = float(dpi.text)
                if self._desktop_layout_value == "manual":
                    self._subplots_adjust = {
                        key: float(control.text) for key, control in spacing.items()
                    }
                column_count = int(columns.text) if columns.text.strip() else None
                self._set_figure_layout(self._desktop_layout_value, column_count)
                self._sync_desktop_controls()
                self.figure.canvas.draw_idle()
            except ValueError as error:
                self._desktop_status.set_text(str(error))

        for control in spacing.values():
            self._callback_ids.append((control, control.on_submit(apply_figure)))

        self._desktop_print_figure = self.figure.canvas.print_figure

        def save_plot(*args: Any, **kwargs: Any) -> Any:
            visible = [
                (control, control.ax.get_visible()) for control in self._controls
            ]
            extra = [
                self._desktop_status,
                self._desktop_count,
                *[title for _, title in self._desktop_components],
            ]
            extra_visible = [artist.get_visible() for artist in extra]
            for control, _ in visible:
                _set_control_visible(control, False)
            for artist in extra:
                artist.set_visible(False)
            bottom = self.figure.subplotpars.bottom
            screen_size = self.figure.get_size_inches().copy()
            try:
                if self._desktop_output_size is not None:
                    self.figure.set_size_inches(
                        *self._desktop_output_size, forward=False
                    )
                if kwargs.get("dpi") in (None, "figure"):
                    kwargs["dpi"] = self._export_dpi
                self.figure.subplots_adjust(
                    bottom=self._subplots_adjust.get("bottom", 0.11)
                )
                return self._desktop_print_figure(*args, **kwargs)
            finally:
                self.figure.set_size_inches(*screen_size, forward=False)
                self.figure.subplots_adjust(bottom=bottom)
                for control, state in visible:
                    _set_control_visible(control, state)
                for artist, state in zip(extra, extra_visible, strict=True):
                    artist.set_visible(state)
                self._sync_desktop_controls()
                self.figure.canvas.draw_idle()

        self.figure.canvas.print_figure = save_plot

        self._controls.extend(
            [
                observation_button,
                display_button,
                figure_button,
                width,
                height,
                dpi,
                layout_choice,
                columns,
                apply_size,
                *spacing.values(),
            ]
        )
        self._callback_ids.extend(
            [
                (
                    observation_button,
                    observation_button.on_clicked(lambda _: show_menu("observation")),
                ),
                (
                    display_button,
                    display_button.on_clicked(lambda _: show_menu("display")),
                ),
                (
                    figure_button,
                    figure_button.on_clicked(lambda _: show_menu("figure")),
                ),
                (layout_choice, layout_choice.on_clicked(cycle_layout)),
                (apply_size, apply_size.on_clicked(apply_figure)),
            ]
        )
        for name, controls in menus.items():
            for control in controls:
                _set_control_visible(control, name == self._desktop_menu)
        self._desktop_selectors = (variable, burst, reference)
        self._sync_desktop_controls()
        self._desktop_resize_id = self.figure.canvas.mpl_connect(
            "resize_event", lambda _: self._sync_desktop_controls()
        )

        def close_browser(_event: Any) -> None:
            if getattr(self, "_observation_browser", None) is not None:
                import matplotlib.pyplot as plt

                plt.close(self._observation_browser)
                self._observation_browser = None

        self._desktop_close_id = self.figure.canvas.mpl_connect(
            "close_event", close_browser
        )

    def _open_palette_browser(self, *, panel: int = 0) -> None:
        """Open a backend-neutral, directly selectable palette catalog."""
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, TextBox

        if getattr(self, "_palette_browser", None) is not None:
            for control in self._palette_browser_controls:
                control.disconnect_events()
            plt.close(self._palette_browser)
        figure = plt.figure(figsize=(8, 7))
        self._palette_browser = figure
        entries = catalog()
        families = ("All", *sorted({entry.family for entry in entries}))
        categories = ("All", *sorted({entry.category for entry in entries}))
        selections = [
            (frame.variable, frame.component) if frame is not None else ("", None)
            for frame in self._frames()
        ]
        panels = tuple(range(len(selections)))
        selection = {
            "family": 0,
            "category": 0,
            "panel": min(panel, len(panels) - 1),
            "page": 0,
        }
        search = TextBox(figure.add_axes([0.18, 0.91, 0.75, 0.05]), "Search ")
        family = Button(figure.add_axes([0.05, 0.83, 0.27, 0.05]), "Source: All")
        category = Button(figure.add_axes([0.35, 0.83, 0.27, 0.05]), "Category: All")
        panel = Button(figure.add_axes([0.65, 0.83, 0.30, 0.05]), "Panel: primary")
        previous = Button(figure.add_axes([0.25, 0.04, 0.20, 0.05]), "Previous")
        following = Button(figure.add_axes([0.55, 0.04, 0.20, 0.05]), "Next")
        status = figure.text(0.05, 0.11, "", fontsize=9)
        choices = [
            Button(figure.add_axes([0.08, 0.75 - i * 0.052, 0.84, 0.045]), "")
            for i in range(12)
        ]
        controls = [search, family, category, panel, previous, following, *choices]
        self._palette_browser_controls = controls
        self._palette_browser_entries = []

        def refresh() -> None:
            family_name, category_name = (
                families[selection["family"]],
                categories[selection["category"]],
            )
            matches = list(
                catalog(
                    family=None if family_name == "All" else family_name,
                    category=None if category_name == "All" else category_name,
                    query=search.text,
                )
            )
            max_page = max(0, (len(matches) - 1) // len(choices))
            selection["page"] = min(selection["page"], max_page)
            start = selection["page"] * len(choices)
            self._palette_browser_entries = matches[start : start + len(choices)]
            for index, button in enumerate(choices):
                _set_control_visible(button, index < len(self._palette_browser_entries))
                if index < len(self._palette_browser_entries):
                    entry = self._palette_browser_entries[index]
                    button.label.set_text(
                        f"{entry.family}: {entry.name}  ({entry.category})"
                    )
            family.label.set_text("Source: " + family_name)
            category.label.set_text("Category: " + category_name)
            selected_index = selection["panel"]
            variable, component = selections[selected_index]
            if self._comparison is None:
                panel_label = f"Panel: {component or 'primary'}"
            else:
                label = variable or "Choose variable"
                panel_label = (
                    f"Panel {self._axis_panel_index(selected_index) + 1}: {label}"
                )
                if component:
                    panel_label += f" ({component})"
            panel.label.set_text(panel_label)
            status.set_text(
                f"{len(matches)} maps · page {selection['page'] + 1} / {max_page + 1}"
            )
            figure.canvas.draw_idle()

        def cycle(key: str, values: tuple[Any, ...]) -> None:
            selection[key] = (selection[key] + 1) % len(values)
            selection["page"] = 0
            refresh()

        def move(step: int) -> None:
            selection["page"] = max(0, selection["page"] + step)
            refresh()

        def choose(index: int) -> None:
            if index < len(self._palette_browser_entries):
                entry = self._palette_browser_entries[index]
                self.set_palette(
                    entry.family,
                    entry.name,
                    panel=selection["panel"],
                )

        search.on_submit(lambda _: (selection.update(page=0), refresh()))
        family.on_clicked(lambda _: cycle("family", families))
        category.on_clicked(lambda _: cycle("category", categories))
        panel.on_clicked(lambda _: cycle("panel", panels))
        previous.on_clicked(lambda _: move(-1))
        following.on_clicked(lambda _: move(1))
        for index, button in enumerate(choices):
            button.on_clicked(lambda _, index=index: choose(index))
        refresh()
        if str(mpl.get_backend()).lower() not in {
            "agg",
            "pdf",
            "ps",
            "svg",
            "cairo",
            "template",
        }:
            figure.show()

    def _desktop_display_index(self, index: int) -> int:
        """Map the display controls to a panel when there are many panels."""
        if len(self._frames()) > 2:
            return self._panel_axis_start(self._desktop_panel_index) + index
        return index

    def _panel_scale_mode(self, index: int, frame: Any) -> str:
        """Return the scale mode for a displayed panel."""
        if self._comparison is not None:
            return self._comparison.scale_mode_for(self._axis_panel_index(index))
        return self.model.scale_mode_for(frame.component)

    def _sync_desktop_controls(self) -> None:
        """Synchronize positional navigation and menu visibility."""
        if not hasattr(self, "_desktop_selectors"):
            return
        variable, burst, reference = self._desktop_selectors
        active = self._desktop_menu == "observation"
        labels = self._navigation_model.observation_labels
        for control in self._desktop_menus["observation"]:
            _set_control_visible(control, active and bool(labels))
        _set_control_visible(variable, active)
        from faninsar.plotting.viewer.explorer import _variable_options

        self._desktop_panel_index = min(
            self._desktop_panel_index, len(self._panel_selections()) - 1
        )
        panel_model = (
            self._comparison.panel_model(self._desktop_panel_index)
            if hasattr(self._comparison, "panel_model")
            else self.model
        )
        options = _variable_options(panel_model)
        if self._desktop_looks is not None:
            _set_control_visible(self._desktop_looks, active)
            self._desktop_looks.label.set_text(
                str(self._comparison.panel_looks[self._desktop_panel_index])
            )
        for coord, button in self._desktop_coordinates.items():
            _set_control_visible(button, active)
            value = self._comparison.panel_coordinates[self._desktop_panel_index][coord]
            button.label.set_text(f"{coord.capitalize()}: {value}")
        selections = self._panel_selections()
        self._desktop_panel_index = min(self._desktop_panel_index, len(selections) - 1)
        selected = selections[self._desktop_panel_index]
        self._desktop_panel_target.label.set_text(
            f"Panel {self._desktop_panel_index + 1}"
        )
        for control in (
            self._desktop_panel_target,
            self._desktop_add_panel,
            self._desktop_remove_panel,
        ):
            _set_control_visible(control, active)
        can_remove = active and len(selections) > 1
        self._desktop_remove_panel.set_active(can_remove)
        self._desktop_remove_panel.label.set_alpha(1.0 if can_remove else 0.4)
        label = next(
            (name for name, value in options.items() if value == selected), None
        )
        if label is None and selected[1] is None:
            label = next(
                (
                    name
                    for name, value in options.items()
                    if value == (selected[0], "amplitude_phase")
                ),
                selected[0],
            )
        variable.label.set_text(str(label or "Variable"))
        _set_control_visible(burst, active and bool(self.model.burst_labels))
        _set_control_visible(reference, active and self.model.reference_enabled)
        self._desktop_count.set_visible(active and bool(labels))
        index = self._navigation_model.observation_index or 0
        self._desktop_count.set_text(
            f"{index + 1} / {len(labels)}" if labels else "0 / 0"
        )
        self._desktop_observation_choice.label.set_text(
            str(labels[index]) if labels else "No observations"
        )
        first, previous, following, last = self._desktop_navigation
        for control, enabled in zip(
            (first, previous, following, last),
            (index > 0, index > 0, index < len(labels) - 1, index < len(labels) - 1),
            strict=True,
        ):
            control.set_active(active and enabled)
            control.ax.set_facecolor("0.85" if enabled else "0.93")
            control.label.set_color("black" if enabled else "0.6")
        slider = self._desktop_slider
        slider.set_active(active and len(labels) > 1)
        slider.ax.set_alpha(1.0 if len(labels) > 1 else 0.35)
        tab_y = 0.29 if self._desktop_menu is not None else 0.025
        for i, (name, button) in enumerate(self._desktop_tabs.items()):
            button.ax.set_position([0.04 + i * 0.23, tab_y, 0.21, 0.04])
            chosen = name == self._desktop_menu
            button.color = "#bfd8ee" if chosen else "0.85"
            button.hovercolor = "#a9c9e6" if chosen else "0.95"
            button.ax.set_facecolor(button.color)
            button.label.set_fontweight("bold" if chosen else "normal")
        slider.valmax = max(1, len(labels) - 1)
        slider.ax.set_xlim(slider.valmin, slider.valmax)
        self._syncing = True
        try:
            slider.set_val(index)
        finally:
            self._syncing = False
        frames = self._frames()
        display = self._desktop_menu == "display"
        for i, (controls, title) in enumerate(self._desktop_components):
            panel_index = self._desktop_display_index(i)
            visible = (
                display
                and panel_index < len(frames)
                and frames[panel_index] is not None
                and (len(frames) <= 2 or i == 0)
            )
            title.set_visible(visible)
            for control in controls:
                _set_control_visible(control, visible)
            if not visible:
                continue
            frame = frames[panel_index]
            bounds = self.axes[panel_index].get_position()
            left, width = bounds.x0, bounds.width
            if len(frames) > 2:
                left, width = 0.12, 0.76
            title.set_position((left, 0.255))
            title.set_text(
                f"Panel {panel_index + 1}: {frame.variable}"
                + (f" ({frame.component})" if frame.component else "")
            )
            boxes = (
                (0, 0.205, 0.33),
                (0.35, 0.205, 0.22),
                (0.59, 0.205, 0.41),
                (0.16, 0.14, 0.30),
                (0.66, 0.14, 0.30),
                (0.08, 0.075, 0.38),
                (0.54, 0.075, 0.38),
            )
            for control, (x, y, w) in zip(controls, boxes, strict=True):
                control.ax.set_position([left + x * width, y, w * width, 0.04])
            controls[2].label.set_text(
                "Locked"
                if self._panel_scale_mode(panel_index, frame) == "locked"
                else "Per frame"
            )
            if not controls[3].capturekeystrokes:
                controls[3].set_val(f"{frame.vmin:.5g}")
            if not controls[4].capturekeystrokes:
                controls[4].set_val(f"{frame.vmax:.5g}")

    def close(self) -> None:
        """Disconnect controls and release the owned figure."""
        if self._closed:
            return
        self._closed = True
        if hasattr(self, "_notebook_print_figure"):
            self.figure.canvas.print_figure = self._notebook_print_figure
        if hasattr(self, "_desktop_print_figure"):
            self.figure.canvas.print_figure = self._desktop_print_figure
            self.figure.canvas.mpl_disconnect(self._desktop_resize_id)
            self.figure.canvas.mpl_disconnect(self._desktop_close_id)
        if getattr(self, "_observation_browser", None) is not None:
            import matplotlib.pyplot as plt

            plt.close(self._observation_browser)
            self._observation_browser = None
        for widget, callback in self._widget_observers:
            widget.unobserve(callback, names="value")
        for widget, cid in self._callback_ids:
            widget.disconnect(cid)
        for state in self._panel_states:
            if state["hist_colorbar"] is not None:
                self._remove_hist_colorbar(state["hist_colorbar"])
        for control in self._controls:
            if hasattr(control, "disconnect_events"):
                control.disconnect_events()
        if self.widget is not None:
            # Sections detached by tab switching still own live widget comms.
            seen: set[int] = set()

            def close_widget(widget: Any) -> None:
                if id(widget) in seen:
                    return
                seen.add(id(widget))
                for child in getattr(widget, "children", ()):
                    close_widget(child)
                for attribute in ("layout", "style"):
                    child = getattr(widget, attribute, None)
                    if child is not None:
                        close_widget(child)
                if (widget is not self.figure.canvas or self._owns_figure) and hasattr(
                    widget, "close"
                ):
                    widget.close()

            for section in self._section_contents:
                close_widget(section)
            for controls in self._panel_controls:
                close_widget(controls["selector"])
                close_widget(controls["box"])
            close_widget(self.widget)
        if getattr(self, "_palette_browser", None) is not None:
            import matplotlib.pyplot as plt

            for control in self._palette_browser_controls:
                control.disconnect_events()
            plt.close(self._palette_browser)
        if self._comparison is not None:
            self._comparison.close()
        elif hasattr(self.model, "close"):
            self.model.close()
        if self._local_widget_manager is not None:
            self._local_widget_manager.toolbar.close()
            self._local_widget_manager.destroy()
            self._local_widget_manager = None
        if not self._owns_figure:
            if self.image is not None:
                self.image.remove()
            for marker in self._markers:
                marker.remove()
            self._overflow.remove()
            if self._original_position is not None:
                self.ax.set_position(self._original_position)
        elif "matplotlib.pyplot" in sys.modules:
            import matplotlib.pyplot as plt

            plt.close(self.figure)
        else:
            self.figure.clear()


def _default_palette(role: Any, component: str | None = None) -> tuple[str, str]:
    entry = favorites(role, component=component)[0]
    return entry.family, entry.name


class ProfilePlot:
    """A Matplotlib view of one managed numeric profile.

    Attributes
    ----------
    figure : matplotlib.figure.Figure
        Figure containing the profile.
    ax : matplotlib.axes.Axes
        Axes containing the profile.
    line : matplotlib.lines.Line2D
        Rendered profile.

    """

    def __init__(
        self, array: Any, *, display_name: str | None = None, **kwargs: Any
    ) -> None:
        """Draw one profile using its labeled coordinate and unit."""
        import matplotlib.pyplot as plt

        ax = kwargs.pop("ax", None)
        figsize = kwargs.pop("figsize", None)
        dpi = kwargs.pop("dpi", None)
        self._owns_figure = ax is None
        if ax is None:
            self.figure, self.ax = plt.subplots(
                figsize=figsize, dpi=300 if dpi is None else dpi
            )
        else:
            self.ax = ax
            self.figure = ax.figure
        self._original_labels = (self.ax.get_xlabel(), self.ax.get_ylabel())
        dimension = array.dims[0]
        coordinate = array.coords.get(dimension)
        x = coordinate.values if coordinate is not None else np.arange(array.size)
        values = array.values
        support = getattr(array, "_faninsar_support", None)
        if support is None:
            support = array.coords.get("valid_mask")
        if support is not None and support.dims == array.dims:
            values = np.where(support.values, values, np.nan)
        (self.line,) = self.ax.plot(x, values, **kwargs)
        self.ax.set_xlabel(dimension)
        units = array.attrs.get("units")
        name = display_name if display_name is not None else str(array.name)
        self.ax.set_ylabel(f"{name} ({units})" if units else name)
        self._profile_labels = (self.ax.get_xlabel(), self.ax.get_ylabel())
        self._closed = False

    def close(self) -> None:
        """Remove the profile or close a figure created by the viewer."""
        if self._closed:
            return
        self._closed = True
        if self._owns_figure:
            import matplotlib.pyplot as plt

            plt.close(self.figure)
        else:
            self.line.remove()
            if self.ax.get_xlabel() == self._profile_labels[0]:
                self.ax.set_xlabel(self._original_labels[0])
            if self.ax.get_ylabel() == self._profile_labels[1]:
                self.ax.set_ylabel(self._original_labels[1])


def plot_dataset(
    dataset: Any,
    *,
    variable: str | None = None,
    variables: str | list[str] | None = None,
    compare_coords: str | list[str] | None = None,
    frame_coord: str | None = None,
    ref_points: object = "inherit",
    component: Literal["amplitude_phase", "iq", "amplitude", "phase", "real", "imag"]
    | None = None,
    full_resolution: bool = False,
    interactive: bool | None = None,
    **kwargs: Any,
) -> DatasetPlot | ProfilePlot:
    """Plot a selected leaf Dataset with Matplotlib.

    Parameters
    ----------
    dataset : xarray.Dataset
        A scientific leaf Dataset.
    variable : str or None, optional
        Initial gridded variable.
    variables : str or list of str or None, optional
        Ordered variable names.
    compare_coords : str or list of str or None, optional
        Panel-local comparison coordinates.
    frame_coord : str or None, optional
        Shared frame coordinate.
    ref_points : object, optional
        Inherited, explicit, or disabled reference points.
    component : str or None, optional
        Complex display projection; None selects the default pair.
    full_resolution : bool, default False
        Read all selected pixels rather than a bounded preview.
    interactive : bool or None, optional
        Enable controls where the active environment supports them.
    **kwargs : Any
        Plotting overrides passed to Matplotlib.

    Returns
    -------
    DatasetPlot or ProfilePlot
        Owned plot and controller.

    """
    from .model import FrameModel, resolve_looks_selection

    if variable is not None and variables is not None:
        reject(
            "Use variables, not both variable and variables", ValueError, logger=logger
        )
    if component in {"iq", "amplitude_phase"}:
        reject(
            "Paired component presets were removed; select the complex "
            "variable by name with variables=",
            ValueError,
            logger=logger,
        )
    requested = variables if variables is not None else variable
    names = [requested] if isinstance(requested, str) else requested
    if component is not None and names is not None and len(names) != 1:
        reject("component requires exactly one variable", ValueError, logger=logger)
    profile_names = list(dataset.data_vars) if names is None else names
    if component is None and not (
        profile_names
        and len(profile_names) == 1
        and profile_names[0] in dataset
        and dataset[profile_names[0]].ndim == 1
        and dataset[profile_names[0]].dtype.kind in "iuf"
    ):
        return DatasetPlot(
            dataset,
            variables=requested,
            compare_coords=compare_coords,
            frame_coord=frame_coord,
            ref_points=ref_points,
            full_resolution=full_resolution,
            interactive=interactive,
            **kwargs,
        )
    variable = names[0] if names and len(names) == 1 else None

    dataset, inventory, unavailable_selection = resolve_looks_selection(
        dataset, variable, component
    )
    names = (variable,) if variable is not None else tuple(dataset.data_vars)
    if len(names) == 1 and names[0] in dataset.data_vars:
        array = dataset[names[0]]
        if array.ndim == 1 and array.dtype.kind in "iuf":
            display_name = dataset.attrs.get("_faninsar_display_name")
            if not (
                str(names[0]).lstrip("_") == "faninsar_value__"
                and isinstance(display_name, str)
                and display_name in array.coords
                and display_name in array.dims
            ):
                display_name = None
            return ProfilePlot(array, display_name=display_name, **kwargs)
    model = FrameModel(
        dataset,
        variable=None if unavailable_selection else variable,
        ref_points=ref_points,
        component=component,
        full_resolution=full_resolution,
        _defer_render=unavailable_selection is not None,
    )
    if unavailable_selection is not None:
        model.error = f"{variable} is unavailable on this looks grid"
    return DatasetPlot(
        model,
        interactive=interactive,
        _looks_inventory=inventory if kwargs.get("ax") is None else None,
        _unavailable_selection=unavailable_selection,
        _looks_model_options={
            "ref_points": ref_points,
            "full_resolution": full_resolution,
        },
        **kwargs,
    )
