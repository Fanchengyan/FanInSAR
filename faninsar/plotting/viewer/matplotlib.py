"""Matplotlib display for selected FanInSAR Dataset frames."""

from __future__ import annotations

import base64
import io
import sys
from typing import Any, Literal

import matplotlib as mpl
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.figure import Figure
from matplotlib.transforms import Affine2D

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

logger = setup_logger(__name__)


def _notebook() -> bool:
    """Return whether the current process is a Jupyter kernel."""
    try:
        from IPython import get_ipython
    except ImportError:
        return False
    return getattr(get_ipython(), "kernel", None) is not None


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

    def __init__(
        self, model: Any, *, interactive: bool | None = None, **kwargs: Any
    ) -> None:
        """Create a plot for the model's currently selected frame."""
        self.model = model
        self._initial_variable = model.variable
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
        self._hist_enabled = kwargs.pop("hist_colorbar", True)
        provided_ax = kwargs.pop("ax", None)
        figsize = kwargs.pop("figsize", None)
        self._imshow_kwargs = kwargs
        self._notebook = _notebook()
        self._owns_figure = provided_ax is None
        self._original_position = (
            provided_ax.get_position(original=True).frozen()
            if provided_ax is not None
            else None
        )
        backend = str(mpl.get_backend()).lower()
        self._widget_backend = "ipympl" in backend or backend == "widget"
        noninteractive = backend in {"agg", "pdf", "ps", "svg", "cairo", "template"}
        self._interactive = (
            interactive
            if interactive is not None
            else (self._notebook or not noninteractive)
        )
        self.widget = None
        if provided_ax is not None:
            self.ax = provided_ax
            self.figure = provided_ax.figure
        elif self._notebook and self._widget_backend:
            import matplotlib.pyplot as plt

            with plt.ioff():
                self.figure, self.ax = plt.subplots(figsize=figsize)
        elif self._notebook or not self._interactive or noninteractive:
            from matplotlib.backends.backend_agg import FigureCanvasAgg

            self.figure = Figure(figsize=figsize)
            FigureCanvasAgg(self.figure)
            self.ax = self.figure.subplots()
        else:
            import matplotlib.pyplot as plt

            self.figure, self.ax = plt.subplots(figsize=figsize)
        self.image = None
        self.hist_colorbar = None
        self._overflow = self.ax.text(
            1.01, 1.01, "", transform=self.ax.transAxes, fontsize=8
        )
        self._message = None
        frame = model.current
        if frame is not None and any(value is not None for value in self._limits):
            lo = frame.vmin if self._limits[0] is None else self._limits[0]
            hi = frame.vmax if self._limits[1] is None else self._limits[1]
            frame = self.model.set_limits(lo, hi)
        self._draw_frame(frame)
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

    def _draw_frame(self, frame: Any) -> None:
        """Update owned artists using only a frame already loaded by the model."""
        if frame is None:
            if self.image is not None:
                self.image.set_data(np.full((1, 1), np.nan))
            if self.hist_colorbar is not None:
                self.hist_colorbar.update_data(np.array([]))
            for marker in self._markers:
                marker.remove()
            self._markers.clear()
            self._overflow.set_text("")
            self.ax.set_title(str(getattr(self.model, "error", None) or "No data"))
            self.figure.canvas.draw_idle()
            self._refresh_image_widget()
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
        if self._palette_base is None or self._variable != frame.variable:
            saved = self._palette_choices.get(frame.variable)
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
                self._palette_choices[frame.variable] = (
                    self._palette_base,
                    family,
                    name,
                    False,
                )
            else:
                self._palette_base = resolve_palette(*_default_palette(frame.role))
        cmap = (
            self._palette_base.resampled(CATEGORY_SLOTS)
            if discrete
            else self._palette_base
        )
        self._role = frame.role
        self._variable = frame.variable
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
            if self._hist_enabled:
                self.hist_colorbar = HistColorbar(
                    values.compressed(),
                    self.image,
                    ax=self.ax,
                    label=label,
                    use_gridspec=self._owns_figure,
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
        clipped = [
            "sampled preview (may read all intersecting blocks)"
            if getattr(frame, "sampled", False)
            else "full resolution (may increase I/O and memory)"
        ]
        reference_status = getattr(frame, "reference_status", None)
        if reference_status:
            clipped.append(reference_status)
        if getattr(frame, "clipped_low", False):
            clipped.append("below minimum")
        if getattr(frame, "clipped_high", False):
            clipped.append("above maximum")
        self._overflow.set_text("; ".join(clipped))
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
        self.ax.set_title(frame.title)
        self.figure.canvas.draw_idle()
        self._refresh_image_widget()

    def _refresh_colorbar_ticks(self, frame: Any) -> None:
        """Reapply literal and overflow ticks after mappable callbacks."""
        if self.hist_colorbar is not None:
            if frame.role in {"labels", "mask", "footprint"}:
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
                if low or high:
                    labels = [
                        f"{'▼ ' if low else ''}{frame.vmin:g}",
                        f"{'▲ ' if high else ''}{frame.vmax:g}",
                    ]
                    self.hist_colorbar.set_cbar_ticks([frame.vmin, frame.vmax], labels)
                else:
                    self.hist_colorbar.set_cbar_locator(AutoLocator())
                    self.hist_colorbar.set_cbar_formatter(ScalarFormatter())

    def _refresh_image_widget(self) -> None:
        if getattr(self, "_image_widget", None) is not None:
            buf = io.BytesIO()
            self.figure.savefig(buf, format="png")
            self._image_widget.value = buf.getvalue()

    def _apply(self, method: str, *args: Any) -> None:
        try:
            frame = getattr(self.model, method)(*args)
            self._draw_frame(frame)
            if frame is not None and hasattr(self, "_desktop_palette"):
                choice = self._palette_choices.get(frame.variable)
                if choice is not None:
                    self._desktop_palette = (choice[1], choice[2], choice[3])
                else:
                    entry = favorites(frame.role)[0]
                    self._desktop_palette = (entry.family, entry.name, False)
            if self._message is not None:
                self._message.value = ""
        except (ValueError, IndexError) as error:
            logger.warning("Cannot update viewer: %s", error)
            if self.model.current is None:
                self._draw_frame(None)
            if self._message is not None:
                self._message.value = str(error)
            if hasattr(self, "_desktop_status"):
                self._desktop_status.set_text(str(error))
        self._sync_notebook_controls()
        self._sync_desktop_controls()

    def set_palette(self, family: str, name: str, *, reverse: bool = False) -> None:
        """Change colors without reading the scientific source again.

        Parameters
        ----------
        family : str
            Palette source collection, or ``"custom"`` for a supplied map.
        name : str
            Palette name within the collection.
        reverse : bool, default False
            Reverse the palette.

        Raises
        ------
        ValueError
            If the requested palette is unknown.

        """
        if self.image is None:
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
        self._palette_choices[self.model.variable] = (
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
        if self.model.current is not None:
            self._refresh_colorbar_ticks(self.model.current)
        self.figure.canvas.draw_idle()
        self._refresh_image_widget()

    def _make_notebook_controls(self) -> None:
        try:
            import ipywidgets as widgets
            from IPython.display import display
        except ImportError:
            logger.warning(
                "Install ipywidgets for notebook controls; showing a static figure"
            )
            return
        self._message = widgets.Label(
            value=str(getattr(self.model, "error", None) or "")
        )
        self._variable_widget = widgets.Dropdown(
            options=self.model.variables,
            value=self.model.variable or None,
            description="Variable",
        )
        self._observation_widget = widgets.IntSlider(
            min=0,
            max=max(0, len(self.model.observation_labels) - 1),
            value=self.model.observation_index or 0,
            description="Frame",
            continuous_update=False,
            disabled=not self.model.observation_labels,
        )
        self._label_widget = widgets.Combobox(
            options=tuple(str(v) for v in self.model.observation_labels),
            value=str(self.model.observation)
            if self.model.observation is not None
            else "",
            description="Observation",
            ensure_option=True,
        )
        self._burst_widget = widgets.Dropdown(
            options=[(str(v), i) for i, v in enumerate(self.model.burst_labels)],
            value=0 if self.model.burst_labels else None,
            description="Burst",
            disabled=not self.model.burst_labels,
        )
        self._reference_widget = widgets.Dropdown(
            options=["common", "per_image"],
            value=self.model.reference_policy,
            description="Reference",
            disabled=not self.model.reference_enabled,
        )
        self._scale_widget = widgets.Dropdown(
            options=["locked", "per_frame"],
            value=self.model.scale_mode,
            description="Scale",
        )
        self._component_widget = widgets.Dropdown(
            options=[("None", None), ("Amplitude", "amplitude"), ("Phase", "phase")],
            value=getattr(self.model, "component", None),
            description="Complex",
        )
        self._resolution_widget = widgets.Checkbox(
            value=getattr(self.model, "full_resolution", False),
            description="Full resolution (more I/O)",
        )
        self._low_widget = widgets.FloatText(
            value=float(self.model.current.vmin) if self.model.current else 0,
            description="Min",
        )
        self._high_widget = widgets.FloatText(
            value=float(self.model.current.vmax) if self.model.current else 1,
            description="Max",
        )
        apply_limits = widgets.Button(description="Apply limits")
        reset_limits = widgets.Button(description="Reset limits")
        available = catalog()
        selected = favorites(self.model.current.role if self.model.current else None)[0]
        choice = self._palette_choices.get(self.model.variable)
        selected_name = (
            f"{choice[1]}:{choice[2]}"
            if choice
            else f"{selected.family}:{selected.name}"
        )
        recommended = favorites(self.model.current.role if self.model.current else None)
        palette_names = tuple(
            dict.fromkeys(
                [
                    selected_name,
                    *(f"{p.family}:{p.name}" for p in (*recommended, *available)),
                ]
            )
        )
        self._palette_widget = widgets.Combobox(
            options=palette_names,
            value=selected_name,
            description="Colormap",
            ensure_option=True,
        )
        self._reverse_widget = widgets.Checkbox(value=False, description="Reverse")
        self._image_widget = None
        if self._widget_backend:
            canvas = self.figure.canvas
            canvas.toolbar_visible = True
        else:
            self._image_widget = widgets.Image(format="png")
            canvas = self._image_widget
            self._refresh_image_widget()
        save = widgets.Button(description="Prepare PNG")
        download = widgets.HTML()

        def prepare_download(_button: Any) -> None:
            encoded = base64.b64encode(self._png()).decode("ascii")
            download.value = (
                '<a download="faninsar-plot.png" '
                f'href="data:image/png;base64,{encoded}">Download PNG</a>'
            )

        save.on_click(prepare_download)

        def watch(widget: Any, callback: Any) -> None:
            widget.observe(callback, names="value")
            self._widget_observers.append((widget, callback))

        watch(
            self._variable_widget,
            lambda c: None
            if self._syncing or c["new"] is None
            else self._apply("set_variable", c["new"]),
        )
        watch(
            self._observation_widget,
            lambda c: None
            if self._syncing
            else self._apply("set_observation_index", c["new"]),
        )

        def label_changed(change: Any) -> None:
            if self._syncing:
                return
            matches = [
                i
                for i, value in enumerate(self.model.observation_labels)
                if str(value) == change["new"]
            ]
            if len(matches) == 1:
                self._apply("set_observation_index", matches[0])
            else:
                self._message.value = (
                    "Observation is missing or ambiguous; use the frame control."
                )

        watch(self._label_widget, label_changed)
        watch(
            self._burst_widget,
            lambda c: None
            if self._syncing or c["new"] is None
            else self._apply("set_burst", self.model.burst_labels[c["new"]]),
        )
        watch(
            self._reference_widget,
            lambda c: None
            if self._syncing
            else self._apply("set_reference_policy", c["new"]),
        )
        watch(
            self._scale_widget,
            lambda c: None
            if self._syncing
            else self._apply("set_scale_mode", c["new"]),
        )
        watch(
            self._component_widget,
            lambda c: None if self._syncing else self._apply("set_component", c["new"]),
        )
        watch(
            self._resolution_widget,
            lambda c: None
            if self._syncing
            else self._apply("set_full_resolution", c["new"]),
        )

        def palette_changed(_change: Any) -> None:
            if not self._syncing:
                family, name = self._palette_widget.value.split(":", 1)
                self.set_palette(family, name, reverse=self._reverse_widget.value)

        watch(self._palette_widget, palette_changed)
        watch(self._reverse_widget, palette_changed)
        apply_limits.on_click(
            lambda _: self._apply(
                "set_limits", self._low_widget.value, self._high_widget.value
            )
        )
        reset_limits.on_click(lambda _: self._apply("reset_limits"))
        self._controls = [
            self._variable_widget,
            self._observation_widget,
            self._label_widget,
            self._burst_widget,
            self._reference_widget,
            self._scale_widget,
            self._component_widget,
            self._resolution_widget,
            self._low_widget,
            self._high_widget,
            self._palette_widget,
            self._reverse_widget,
            apply_limits,
            reset_limits,
            save,
        ]
        self.widget = widgets.VBox(
            [
                widgets.HBox([self._variable_widget, self._burst_widget]),
                widgets.HBox([self._observation_widget, self._label_widget]),
                widgets.HBox(
                    [
                        self._reference_widget,
                        self._scale_widget,
                        self._component_widget,
                        self._resolution_widget,
                    ]
                ),
                widgets.HBox(
                    [self._low_widget, self._high_widget, apply_limits, reset_limits]
                ),
                widgets.HBox(
                    [self._palette_widget, self._reverse_widget, save, download]
                ),
                self._message,
                canvas,
            ]
        )
        self._sync_notebook_controls()
        display(self.widget)

    def _sync_notebook_controls(self) -> None:
        if not hasattr(self, "_observation_widget"):
            return
        self._syncing = True
        try:
            self._variable_widget.value = self.model.variable or None
            choice = self._palette_choices.get(self.model.variable)
            if choice is not None and choice[1] is not None:
                qualified = f"{choice[1]}:{choice[2]}"
                if qualified not in self._palette_widget.options:
                    self._palette_widget.options = (
                        qualified,
                        *self._palette_widget.options,
                    )
                self._palette_widget.value = qualified
                self._reverse_widget.value = choice[3]
            elif self.model.current is not None:
                entry = favorites(self.model.current.role)[0]
                qualified = f"{entry.family}:{entry.name}"
                if qualified not in self._palette_widget.options:
                    self._palette_widget.options = (
                        qualified,
                        *self._palette_widget.options,
                    )
                self._palette_widget.value = qualified
                self._reverse_widget.value = False
            self._observation_widget.max = max(
                0, len(self.model.observation_labels) - 1
            )
            self._observation_widget.disabled = not self.model.observation_labels
            self._observation_widget.layout.display = (
                "" if self.model.observation_labels else "none"
            )
            self._label_widget.layout.display = (
                "" if self.model.observation_labels else "none"
            )
            self._variable_widget.layout.display = (
                "" if len(self.model.variables) > 1 else "none"
            )
            self._burst_widget.layout.display = (
                "" if self.model.burst_labels else "none"
            )
            self._reference_widget.layout.display = (
                "" if self.model.reference_enabled else "none"
            )
            self._observation_widget.value = self.model.observation_index or 0
            self._label_widget.options = tuple(
                str(v) for v in self.model.observation_labels
            )
            self._label_widget.value = (
                str(self.model.observation)
                if self.model.observation is not None
                else ""
            )
            if self.model.current is not None:
                self._low_widget.value, self._high_widget.value = (
                    self.model.current.vmin,
                    self.model.current.vmax,
                )
        finally:
            self._syncing = False

    def _png(self) -> bytes:
        buf = io.BytesIO()
        self.figure.savefig(buf, format="png")
        return buf.getvalue()

    def _make_desktop_controls(self) -> None:
        from matplotlib.widgets import Button, TextBox

        self.figure.subplots_adjust(bottom=0.41)
        self._desktop_status = self.figure.text(
            0.03, 0.005, "Variables: " + ", ".join(self.model.variables), fontsize=7
        )
        previous = Button(self.figure.add_axes([0.04, 0.31, 0.10, 0.045]), "Previous")
        following = Button(self.figure.add_axes([0.15, 0.31, 0.10, 0.045]), "Next")
        variable = TextBox(
            self.figure.add_axes([0.40, 0.31, 0.22, 0.045]),
            "Variable ",
            initial=self.model.variable or "",
        )
        observation = TextBox(
            self.figure.add_axes([0.76, 0.31, 0.20, 0.045]),
            "Frame ID ",
            initial=str(self.model.observation or ""),
        )
        burst = TextBox(
            self.figure.add_axes([0.12, 0.23, 0.18, 0.045]),
            "Burst ",
            initial=str(self.model.burst or ""),
        )
        reference = Button(
            self.figure.add_axes([0.34, 0.23, 0.22, 0.045]),
            "Reference: " + self.model.reference_policy,
        )
        scale = Button(
            self.figure.add_axes([0.59, 0.23, 0.18, 0.045]),
            "Scale: " + self.model.scale_mode,
        )
        component = TextBox(
            self.figure.add_axes([0.90, 0.07, 0.08, 0.045]),
            "Component ",
            initial=getattr(self.model, "component", None) or "",
        )
        resolution = Button(
            self.figure.add_axes([0.03, 0.39, 0.20, 0.04]), "Full resolution"
        )
        reverse = Button(self.figure.add_axes([0.80, 0.23, 0.16, 0.045]), "Reverse")
        first = favorites(self.model.current.role if self.model.current else None)[0]
        initial_choice = self._palette_choices.get(self.model.variable)
        initial_family, initial_name, initial_reverse = (
            (initial_choice[1], initial_choice[2], initial_choice[3])
            if initial_choice
            else (first.family, first.name, False)
        )
        palette = TextBox(
            self.figure.add_axes([0.20, 0.15, 0.26, 0.045]),
            "Family:name ",
            initial=f"{initial_family}:{initial_name}",
        )
        search = TextBox(self.figure.add_axes([0.66, 0.15, 0.17, 0.045]), "Find maps ")
        more = Button(self.figure.add_axes([0.85, 0.15, 0.11, 0.045]), "More")
        frame = self.model.current
        low = TextBox(
            self.figure.add_axes([0.12, 0.07, 0.14, 0.045]),
            "Min ",
            initial=str(frame.vmin if frame else 0),
        )
        high = TextBox(
            self.figure.add_axes([0.35, 0.07, 0.14, 0.045]),
            "Max ",
            initial=str(frame.vmax if frame else 1),
        )
        apply_limits = Button(
            self.figure.add_axes([0.52, 0.07, 0.16, 0.045]), "Apply limits"
        )
        reset_limits = Button(
            self.figure.add_axes([0.70, 0.07, 0.16, 0.045]), "Reset limits"
        )
        self._desktop_palette = (initial_family, initial_name, initial_reverse)
        self._desktop_matches = list(catalog())
        self._desktop_page = 0

        def move(step: int) -> None:
            if self.model.observation_index is not None:
                index = max(
                    0,
                    min(
                        len(self.model.observation_labels) - 1,
                        self.model.observation_index + step,
                    ),
                )
                self._apply("set_observation_index", index)

        self._callback_ids.extend(
            [
                (previous, previous.on_clicked(lambda _: move(-1))),
                (following, following.on_clicked(lambda _: move(1))),
                (
                    variable,
                    variable.on_submit(
                        lambda value: self._apply("set_variable", value)
                    ),
                ),
            ]
        )

        def select_label(value: str, labels: tuple[Any, ...], method: str) -> None:
            matches = [label for label in labels if str(label) == value]
            if len(matches) == 1:
                self._apply(method, matches[0])
            else:
                self._desktop_status.set_text(
                    "Label missing or ambiguous; use Previous/Next for observations"
                )
                self.figure.canvas.draw_idle()

        self._callback_ids.extend(
            [
                (
                    observation,
                    observation.on_submit(
                        lambda value: select_label(
                            value, self.model.observation_labels, "set_observation"
                        )
                    ),
                ),
                (
                    burst,
                    burst.on_submit(
                        lambda value: select_label(
                            value, self.model.burst_labels, "set_burst"
                        )
                    ),
                ),
            ]
        )

        def change_reference(_event: Any) -> None:
            if self.model.reference_enabled:
                policy = (
                    "per_image" if self.model.reference_policy == "common" else "common"
                )
                self._apply("set_reference_policy", policy)
                reference.label.set_text("Reference: " + self.model.reference_policy)

        def change_scale(_event: Any) -> None:
            mode = "per_frame" if self.model.scale_mode == "locked" else "locked"
            self._apply("set_scale_mode", mode)
            scale.label.set_text("Scale: " + self.model.scale_mode)

        self._callback_ids.extend(
            [
                (reference, reference.on_clicked(change_reference)),
                (scale, scale.on_clicked(change_scale)),
                (
                    resolution,
                    resolution.on_clicked(
                        lambda _: self._apply(
                            "set_full_resolution",
                            not getattr(self.model, "full_resolution", False),
                        )
                    ),
                ),
                (
                    component,
                    component.on_submit(
                        lambda value: self._apply("set_component", value or None)
                    ),
                ),
            ]
        )

        def choose(value: str) -> None:
            try:
                family, name = value.split(":", 1)
                self.set_palette(family, name)
                self._desktop_palette = (family, name, False)
            except ValueError as error:
                self._desktop_status.set_text(f"Invalid colormap: {error}")
                self.figure.canvas.draw_idle()

        self._callback_ids.append((palette, palette.on_submit(choose)))

        def reverse_palette(_event: Any) -> None:
            family, name, is_reversed = self._desktop_palette
            self.set_palette(family, name, reverse=not is_reversed)
            self._desktop_palette = (family, name, not is_reversed)

        def show_matches(_event: Any) -> None:
            entries = self._desktop_matches
            if not entries:
                self._desktop_status.set_text("No matching colormaps")
            else:
                start = self._desktop_page % len(entries)
                selected = entries[start : start + 5]
                self._desktop_status.set_text(
                    "Maps: "
                    + ", ".join(f"{p.family}:{p.name}" for p in selected)
                    + " (More for next)"
                )
                self._desktop_page = (start + len(selected)) % len(entries)
            self.figure.canvas.draw_idle()

        def search_maps(value: str) -> None:
            self._desktop_matches = [
                p for p in catalog() if value.lower() in f"{p.family}:{p.name}".lower()
            ]
            self._desktop_page = 0
            show_matches(None)

        def set_limits(_event: Any) -> None:
            try:
                self._apply("set_limits", float(low.text), float(high.text))
            except ValueError:
                self._desktop_status.set_text("Limits must be numbers")
                self.figure.canvas.draw_idle()

        self._callback_ids.extend(
            [
                (reverse, reverse.on_clicked(reverse_palette)),
                (search, search.on_submit(search_maps)),
                (more, more.on_clicked(show_matches)),
                (apply_limits, apply_limits.on_clicked(set_limits)),
                (
                    reset_limits,
                    reset_limits.on_clicked(lambda _: self._apply("reset_limits")),
                ),
            ]
        )
        self._controls = [
            previous,
            following,
            variable,
            observation,
            burst,
            reference,
            scale,
            component,
            resolution,
            reverse,
            palette,
            search,
            more,
            low,
            high,
            apply_limits,
            reset_limits,
        ]
        self._desktop_selectors = (
            previous,
            following,
            variable,
            observation,
            burst,
            reference,
        )
        self._sync_desktop_controls()

    def _sync_desktop_controls(self) -> None:
        """Show only selectors applicable to the current selection."""
        if not hasattr(self, "_desktop_selectors"):
            return
        previous, following, variable, observation, burst, reference = (
            self._desktop_selectors
        )
        for control in (previous, following, observation):
            control.ax.set_visible(bool(self.model.observation_labels))
        variable.ax.set_visible(len(self.model.variables) > 1)
        burst.ax.set_visible(bool(self.model.burst_labels))
        reference.ax.set_visible(self.model.reference_enabled)

    def close(self) -> None:
        """Disconnect controls and release the owned figure."""
        if self._closed:
            return
        self._closed = True
        for widget, callback in self._widget_observers:
            widget.unobserve(callback, names="value")
        for widget, cid in self._callback_ids:
            widget.disconnect(cid)
        if self.hist_colorbar is not None:
            self.hist_colorbar.remove()
        for control in self._controls:
            if hasattr(control, "close"):
                control.close()
        if self.widget is not None:
            self.widget.close()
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


def _default_palette(role: Any) -> tuple[str, str]:
    entry = favorites(role)[0]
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
        self._owns_figure = ax is None
        if ax is None:
            self.figure, self.ax = plt.subplots(figsize=figsize)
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
    ref_points: object = "inherit",
    component: Literal["amplitude", "phase"] | None = None,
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
    ref_points : object, optional
        Inherited, explicit, or disabled reference points.
    component : {"amplitude", "phase"} or None, optional
        Explicit projection of complex values.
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
    from .model import FrameModel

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
    return DatasetPlot(
        FrameModel(
            dataset,
            variable=variable,
            ref_points=ref_points,
            component=component,
            full_resolution=full_resolution,
        ),
        interactive=interactive,
        **kwargs,
    )
