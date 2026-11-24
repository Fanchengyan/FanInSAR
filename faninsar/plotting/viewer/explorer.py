"""Optional Panel explorer for selected raster Dataset frames."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from xarray import Dataset

logger = setup_logger(__name__)

_TILES = {
    "OpenStreetMap": (
        "https://tile.openstreetmap.org/{Z}/{X}/{Y}.png",
        "© OpenStreetMap contributors",
    ),
}


def _histogram_data(
    values: np.ndarray, *, categorical: bool
) -> tuple[dict[str, Any], dict[float, str], str]:
    """Build finite-position bars with literal labels and truthful counts."""
    values = np.asarray(values)
    if not values.size:
        return {"left": [], "right": [], "top": []}, {}, "Displayed supported pixels"
    if categorical:
        ids, counts = np.unique(values, return_counts=True)
        if len(ids) <= 128:
            positions = np.arange(len(ids))
            descriptions = [str(value) for value in ids]
            title = "Category ID counts"
        else:
            slots = np.remainder(ids, 128).astype(int)
            positions = np.unique(slots)
            descriptions = []
            grouped = []
            for slot in positions:
                members = ids[slots == slot]
                count = counts[slots == slot].sum()
                label = " / ".join(str(value) for value in members[:2])
                if len(members) > 2:
                    label += f" (+{len(members) - 2})"
                descriptions.append(label)
                grouped.append(count)
            counts = np.asarray(grouped)
            title = "Category ID counts (colliding IDs grouped modulo 128)"
        tick_indices = np.unique(
            np.linspace(0, len(positions) - 1, min(10, len(positions)), dtype=int)
        )
        labels = {float(positions[i]): descriptions[i] for i in tick_indices}
        return (
            {"left": positions - 0.4, "right": positions + 0.4, "top": counts},
            labels,
            title,
        )
    finite = values[np.isfinite(values)].astype(float)
    if not finite.size:
        return {"left": [], "right": [], "top": []}, {}, "Displayed supported pixels"
    minimum, maximum = float(finite.min()), float(finite.max())
    scale = max(abs(minimum), abs(maximum), 1.0)
    normalized = finite / scale
    if normalized.min() == normalized.max():
        return (
            {"left": [-0.4], "right": [0.4], "top": [len(finite)]},
            {0.0: f"{minimum:.8g}"},
            "Displayed supported pixels",
        )
    try:
        counts, edges = np.histogram(normalized, bins=50)
    except ValueError:
        bars, labels, _title = _histogram_data(finite, categorical=True)
        return bars, labels, "Exact value counts (or grouped for many values)"
    positions = np.arange(len(counts))
    indices = np.unique(np.linspace(0, len(counts) - 1, 7, dtype=int))
    labels = {
        float(i): f"{((edges[i] + edges[i + 1]) / 2) * scale:.8g}" for i in indices
    }
    return (
        {"left": positions - 0.5, "right": positions + 0.5, "top": counts},
        labels,
        "Displayed supported pixels (bin centers)",
    )


def _display_grid(
    frame: Any, *, web_mercator: bool, display_values: np.ndarray | None = None
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Transform the cached frame to an axis-aligned display grid."""
    from affine import Affine
    from rasterio.enums import Resampling
    from rasterio.transform import array_bounds, from_bounds
    from rasterio.warp import calculate_default_transform, reproject, transform_bounds

    values = np.asarray(
        frame.values if display_values is None else display_values, dtype=float
    )
    values = np.where(frame.valid_mask, values, np.nan)
    height, width = values.shape
    if frame.transform is None:
        if web_mercator:
            msg = "A georeferenced affine grid is required for a basemap."
            logger.error("%s", msg)
            raise ValueError(msg)
        if frame.extent is None:
            return np.flipud(values), (0.0, float(width), 0.0, float(height))
        return np.flipud(values), frame.extent
    transform = Affine(*frame.transform[:6])
    if frame.crs is None:
        if web_mercator:
            msg = "Radar coordinates cannot be used with a basemap."
            logger.error("%s", msg)
            raise ValueError(msg)
        if transform.b or transform.d:
            corners = [transform * (x, y) for x in (0, width) for y in (0, height)]
            left, right = min(x for x, _ in corners), max(x for x, _ in corners)
            bottom, top = min(y for _, y in corners), max(y for _, y in corners)
            xx, yy = np.meshgrid(
                np.linspace(left, right, width, endpoint=False)
                + (right - left) / (2 * width),
                np.linspace(bottom, top, height, endpoint=False)
                + (top - bottom) / (2 * height),
            )
            inv = ~transform
            cols = np.floor(inv.a * xx + inv.b * yy + inv.c).astype(int)
            rows = np.floor(inv.d * xx + inv.e * yy + inv.f).astype(int)
            inside = (rows >= 0) & (rows < height) & (cols >= 0) & (cols < width)
            result = np.full((height, width), np.nan)
            result[inside] = values[rows[inside], cols[inside]]
            return result, (left, right, bottom, top)
        left, bottom, right, top = array_bounds(height, width, transform)
        result = values[::-1] if transform.e < 0 else values
        result = result[:, ::-1] if transform.a < 0 else result
        return result, (
            min(left, right),
            max(left, right),
            min(bottom, top),
            max(bottom, top),
        )
    from rasterio.crs import CRS

    source_crs = CRS.from_user_input(frame.crs)
    target_crs = CRS.from_epsg(3857) if web_mercator else source_crs
    left, bottom, right, top = array_bounds(height, width, transform)
    if not (transform.b or transform.d) and not web_mercator:
        result = values[::-1] if transform.e < 0 else values
        result = result[:, ::-1] if transform.a < 0 else result
        return result, (
            min(left, right),
            max(left, right),
            min(bottom, top),
            max(bottom, top),
        )
    if transform.b or transform.d:
        corners = [transform * (x, y) for x in (0, width) for y in (0, height)]
        left, right = min(x for x, _ in corners), max(x for x, _ in corners)
        bottom, top = min(y for _, y in corners), max(y for _, y in corners)
    if web_mercator:
        bounds = transform_bounds(
            source_crs, target_crs, left, bottom, right, top, densify_pts=21
        )
        _, out_width, out_height = calculate_default_transform(
            source_crs, target_crs, width, height, left, bottom, right, top
        )
    else:
        bounds = left, bottom, right, top
        out_width, out_height = width, height
    # Keep the transformed buffer within the same bounded preview budget.
    factor = min(1.0, (1_048_576 / max(1, out_width * out_height)) ** 0.5)
    out_width, out_height = (
        max(1, int(out_width * factor)),
        max(1, int(out_height * factor)),
    )
    dst_transform = from_bounds(*bounds, out_width, out_height)
    result = np.full((out_height, out_width), np.nan, dtype=float)
    reproject(
        values,
        result,
        src_transform=transform,
        src_crs=source_crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=target_crs,
        dst_nodata=np.nan,
        resampling=Resampling.nearest,
    )
    return np.flipud(result), (bounds[0], bounds[2], bounds[1], bounds[3])


class DatasetExplorer:
    """Interactive, Python-backed Panel view of a selected Dataset.

    Use ``show()`` in a terminal to start a local Panel server, or display the
    object directly in a supported live notebook. Call ``close()`` afterwards.
    """

    def __init__(
        self, model: Any, *, basemap: str | None = None, cmap: Any = None
    ) -> None:
        """Initialize the explorer around a shared frame model."""
        import panel as pn
        from bokeh.models import ColorBar, ColumnDataSource, LinearColorMapper
        from bokeh.plotting import figure

        self.model = model
        self._initial_variable = model.variable
        self._custom_cmaps: dict[str, Any] = {}
        self._pn = pn
        self._choices: dict[str, tuple[str, bool]] = {}
        self._initial_cmap = cmap
        self._busy = False
        self._closed = False
        self._watchers: list[tuple[Any, Any]] = []
        self._server = None
        self._frame = model.current
        self._categories: np.ndarray | None = None
        self.source = ColumnDataSource(
            data={"image": [], "x": [], "y": [], "dw": [], "dh": []}
        )
        self.markers = ColumnDataSource(data={"x": [], "y": [], "color": []})
        self.hist_source = ColumnDataSource(data={"left": [], "right": [], "top": []})
        self.mapper = LinearColorMapper(
            palette=["#000000", "#ffffff"], low=0, high=1, nan_color="#00000000"
        )
        self.figure = figure(
            width=650,
            height=500,
            tools="pan,wheel_zoom,box_zoom,reset,save",
            active_scroll="wheel_zoom",
        )
        self.figure.image(
            image="image",
            x="x",
            y="y",
            dw="dw",
            dh="dh",
            source=self.source,
            color_mapper=self.mapper,
        )
        self.figure.scatter(
            x="x", y="y", color="color", size=8, marker="cross", source=self.markers
        )
        self.figure.add_layout(ColorBar(color_mapper=self.mapper), "right")
        self.histogram = figure(
            width=650,
            height=150,
            tools="",
            toolbar_location=None,
            title="Displayed supported pixels",
        )
        self.histogram.quad(
            left="left", right="right", bottom=0, top="top", source=self.hist_source
        )
        self.variable = pn.widgets.AutocompleteInput(
            name="Variable",
            options=list(model.variables),
            value=model.variable or "",
            restrict=True,
        )
        self.observation = pn.widgets.AutocompleteInput(
            name="Observation", options=[], restrict=True
        )
        self.timeline = pn.widgets.IntSlider(name="Timeline", start=0, end=1, value=0)
        self.burst = pn.widgets.AutocompleteInput(
            name="Burst", options=[], restrict=True
        )
        self.reference = pn.widgets.Select(
            name="Reference policy",
            options=["common", "per_image"],
            value=model.reference_policy,
        )
        self.component = pn.widgets.Select(
            name="Complex projection",
            options={"None": None, "Amplitude": "amplitude", "Phase": "phase"},
            value=getattr(model, "component", None),
        )
        self.scale = pn.widgets.Select(
            name="Scale",
            options={"Locked": "locked", "Per frame": "per_frame"},
            value=model.scale_mode,
        )
        self.resolution = pn.widgets.Checkbox(
            name="Full resolution (more I/O)",
            value=getattr(model, "full_resolution", False),
        )
        self.minimum = pn.widgets.FloatInput(name="Minimum", value=0)
        self.maximum = pn.widgets.FloatInput(name="Maximum", value=1)
        self.apply_limits = pn.widgets.Button(name="Apply limits")
        self.reset_limits = pn.widgets.Button(name="Reset limits")
        self.colormap = pn.widgets.AutocompleteInput(
            name="Colormap", options=[], restrict=True
        )
        self.reverse = pn.widgets.Checkbox(name="Reverse")
        self.opacity = pn.widgets.FloatSlider(
            name="Opacity", start=0, end=1, value=1, step=0.05
        )
        self.basemap = pn.widgets.Select(
            name="Basemap", options=["None", *_TILES], value=basemap or "None"
        )
        self.status = pn.pane.Markdown("")
        self.tile_notice = pn.pane.Markdown(
            "Basemap tiles disclose viewing extent and IP address "
            "to the selected provider."
        )
        self._tile = None
        controls = pn.Column(
            self.variable,
            self.observation,
            self.timeline,
            self.burst,
            self.reference,
            self.component,
            self.scale,
            self.resolution,
            pn.Row(self.minimum, self.maximum),
            pn.Row(self.apply_limits, self.reset_limits),
            self.colormap,
            self.reverse,
            self.opacity,
            self.basemap,
            self.tile_notice,
            self.status,
            width=320,
        )
        self.panel = pn.Row(controls, pn.Column(self.figure, self.histogram))
        for widget, callback in [
            (self.variable, self._variable),
            (self.observation, self._observation),
            (self.timeline, self._timeline),
            (self.burst, self._burst),
            (self.reference, self._reference),
            (self.component, self._component),
            (self.scale, self._scale),
            (self.resolution, self._resolution),
            (self.colormap, self._color),
            (self.reverse, self._color),
            (self.opacity, self._opacity),
            (self.basemap, self._basemap),
        ]:
            self._watchers.append((widget, widget.param.watch(callback, "value")))
        self._watchers.append(
            (self.apply_limits, self.apply_limits.on_click(self._apply_limits))
        )
        self._watchers.append(
            (self.reset_limits, self.reset_limits.on_click(self._reset_limits))
        )
        self._sync_controls()
        self._refresh()
        if basemap is not None:
            self._set_basemap(basemap)

    def _sync_controls(self) -> None:
        self._busy = True
        try:
            labels = [str(x) for x in self.model.observation_labels]
            self.observation.options = labels
            index = self.model.observation_index
            self.observation.value = (
                labels[index] if labels and index is not None else ""
            )
            self.timeline.end = max(1, len(labels) - 1)
            self.timeline.value = index if labels and index is not None else 0
            self.timeline.disabled = len(labels) < 2
            self.observation.visible = bool(labels)
            self.timeline.visible = bool(labels)
            self.variable.visible = len(self.model.variables) > 1
            bursts = [str(x) for x in self.model.burst_labels]
            self.burst.options = bursts
            self.burst.value = (
                str(self.model.burst) if self.model.burst is not None else ""
            )
            self.burst.visible = bool(bursts)
            self.reference.disabled = not self.model.reference_enabled
            self.reference.visible = self.model.reference_enabled
            self.reference.value = self.model.reference_policy
            self.scale.value = self.model.scale_mode
            self.resolution.value = getattr(self.model, "full_resolution", False)
            self.component.value = getattr(self.model, "component", None)
            if self._frame is not None:
                self.minimum.value, self.maximum.value = (
                    self._frame.vmin,
                    self._frame.vmax,
                )
                from faninsar.plotting.colormaps.picker import catalog, favorites

                entries = (*favorites(self._frame.role), *catalog())
                choices = list(
                    dict.fromkeys(f"{entry.family}.{entry.name}" for entry in entries)
                )
                current = self._choices.get(self._frame.variable)
                if current is None:
                    favorite = favorites(self._frame.role)[0]
                    default = f"{favorite.family}.{favorite.name}"
                    supplied = (
                        self._initial_cmap
                        if self._frame.variable == self._initial_variable
                        else None
                    )
                    if supplied is not None and not isinstance(supplied, str):
                        self._custom_cmaps["Custom"] = supplied
                        supplied = "Custom"
                    elif supplied and ":" in supplied:
                        supplied = supplied.replace(":", ".", 1)
                    elif supplied and "." not in supplied:
                        supplied = f"matplotlib.{supplied}"
                    current = (supplied or default, False)
                if current[0] not in choices:
                    choices = [current[0], *choices]
                self.colormap.options = choices
                self.colormap.value, self.reverse.value = current
        finally:
            self._busy = False

    def _refresh(self) -> None:
        frame = self._frame
        if frame is None:
            self.source.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
            self.markers.data = {"x": [], "y": [], "color": []}
            self.hist_source.data = {"left": [], "right": [], "top": []}
            self.status.object = (
                getattr(self.model, "error", None) or "No data available."
            )
            return
        try:
            role = frame.role
            self._categories = None
            display_values = None
            if role in {"labels", "mask", "footprint"}:
                from faninsar.plotting.colormaps.picker import category_indices

                self._categories = np.array([0, 1])
                display_values = category_indices(
                    frame.values, binary=role in {"mask", "footprint"}
                )
            image, (left, right, bottom, top) = _display_grid(
                frame,
                web_mercator=self.basemap.value != "None",
                display_values=display_values,
            )
            self.source.data = {
                "image": [image],
                "x": [left],
                "y": [bottom],
                "dw": [right - left],
                "dh": [top - bottom],
            }
            self.figure.title.text = frame.title
            self.figure.x_range.start, self.figure.x_range.end = left, right
            self.figure.y_range.start, self.figure.y_range.end = bottom, top
            from bokeh.models import BasicTicker, FixedTicker

            if self._categories is None:
                self.mapper.low, self.mapper.high = frame.vmin, frame.vmax
                clipped_low = getattr(frame, "clipped_low", False)
                clipped_high = getattr(frame, "clipped_high", False)
                if clipped_low or clipped_high:
                    self.figure.right[0].ticker = FixedTicker(
                        ticks=[frame.vmin, frame.vmax]
                    )
                    self.figure.right[0].major_label_overrides = {
                        frame.vmin: f"{'▼ ' if clipped_low else ''}{frame.vmin:g}",
                        frame.vmax: f"{'▲ ' if clipped_high else ''}{frame.vmax:g}",
                    }
                else:
                    self.figure.right[0].ticker = BasicTicker()
                    self.figure.right[0].major_label_overrides = {}
            else:
                self.mapper.low, self.mapper.high = -0.5, 255.5
                from faninsar.plotting.colormaps.picker import category_tick_labels

                ticks = category_tick_labels(
                    frame.values, frame.valid_mask, binary=role in {"mask", "footprint"}
                )
                self.figure.right[0].ticker = FixedTicker(ticks=list(ticks))
                self.figure.right[0].major_label_overrides = ticks
            self.figure.right[0].title = (
                "Color slot (ID modulo 256)"
                if self._categories is not None
                else frame.units or ""
            )
            histogram_error = None
            try:
                data = np.asarray(frame.values)[
                    np.asarray(frame.valid_mask, dtype=bool)
                ]
                data = data[np.isfinite(data)]
                bars, hist_labels, hist_title = _histogram_data(
                    data, categorical=self._categories is not None
                )
                self.hist_source.data = bars
                self.histogram.title.text = hist_title
                self.histogram.xaxis.ticker = FixedTicker(ticks=list(hist_labels))
                self.histogram.xaxis.major_label_overrides = hist_labels
            except Exception as error:
                logger.warning("Cannot display histogram: %s", error)
                self.hist_source.data = {"left": [], "right": [], "top": []}
                histogram_error = f"Histogram unavailable: {error}"
            self._refresh_markers(frame)
            status = [
                "Sampled preview; may read all intersecting source blocks."
                if frame.sampled
                else "Full resolution; may increase I/O and memory."
            ]
            if getattr(frame, "reference_status", None):
                status.append(frame.reference_status)
            if getattr(frame, "clipped_low", False):
                status.append("Clipped: below minimum.")
            if getattr(frame, "clipped_high", False):
                status.append("Clipped: above maximum.")
            if histogram_error:
                status.append(histogram_error)
            self.status.object = " ".join(status)
            self._set_colors()
        except Exception as exc:
            self.source.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
            self.markers.data = {"x": [], "y": [], "color": []}
            self.hist_source.data = {"left": [], "right": [], "top": []}
            self.status.object = f"**Unable to display frame:** {exc}"

    def _refresh_markers(self, frame: Any) -> None:
        if frame.reference_markers is None:
            self.markers.data = {"x": [], "y": [], "color": []}
            return
        x, y, valid = frame.reference_markers
        if self.basemap.value != "None":
            from rasterio.warp import transform

            x, y = transform(frame.crs, "EPSG:3857", list(x), list(y))
        self.markers.data = {
            "x": x,
            "y": y,
            "color": ["green" if item else "red" for item in valid],
        }

    def _set_colors(self) -> None:
        if self._frame is None:
            return
        name = self.colormap.value
        self._choices[self._frame.variable] = (name, self.reverse.value)
        from faninsar.plotting.colormaps.picker import sample_palette

        if name in self._custom_cmaps:
            from matplotlib.colors import to_hex

            cmap = self._custom_cmaps[name]
            if self.reverse.value:
                cmap = cmap.reversed()
            self.mapper.palette = [
                to_hex(color, keep_alpha=True) for color in cmap(np.linspace(0, 1, 256))
            ]
        else:
            family, palette_name = name.split(".", 1)
            self.mapper.palette = sample_palette(
                family, palette_name, reverse=self.reverse.value, size=256
            )

    def _change(self, action: Any, *args: Any) -> None:
        if self._busy or self._closed:
            return
        try:
            self._frame = action(*args)
            self._sync_controls()
            self._refresh()
        except Exception as exc:
            self._frame = None
            self._refresh()
            self.status.object = f"**Unable to display frame:** {exc}"

    def _variable(self, event: Any) -> None:
        self._change(self.model.set_variable, event.new)

    def _observation(self, event: Any) -> None:
        if not self._busy and event.new in self.observation.options:
            self._change(
                self.model.set_observation_index,
                self.observation.options.index(event.new),
            )

    def _timeline(self, event: Any) -> None:
        self._change(self.model.set_observation_index, event.new)

    def _burst(self, event: Any) -> None:
        if not self._busy and event.new in self.burst.options:
            self._change(
                self.model.set_burst,
                self.model.burst_labels[self.burst.options.index(event.new)],
            )

    def _reference(self, event: Any) -> None:
        self._change(self.model.set_reference_policy, event.new)

    def _component(self, event: Any) -> None:
        self._change(self.model.set_component, event.new)

    def _scale(self, event: Any) -> None:
        self._change(self.model.set_scale_mode, event.new)

    def _resolution(self, event: Any) -> None:
        self._change(self.model.set_full_resolution, event.new)

    def _apply_limits(self, _event: Any) -> None:
        self._change(self.model.set_limits, self.minimum.value, self.maximum.value)

    def _reset_limits(self, _event: Any) -> None:
        self._change(self.model.reset_limits)

    def _color(self, _event: Any) -> None:
        if not self._busy and not self._closed:
            self._set_colors()

    def _opacity(self, event: Any) -> None:
        if not self._busy:
            self.figure.renderers[0].glyph.global_alpha = event.new

    def _basemap(self, event: Any) -> None:
        if not self._busy and not self._closed:
            self._set_basemap(event.new)

    def _set_basemap(self, value: str) -> None:
        from bokeh.models import WMTSTileSource

        if value != "None" and (
            value not in _TILES
            or self._frame is None
            or self._frame.crs is None
            or self._frame.transform is None
        ):
            self._busy = True
            self.basemap.value = "None"
            self._busy = False
            self.status.object = (
                "**Basemap unavailable:** a real georeferenced grid is required."
            )
            return
        if self._tile is not None:
            self.figure.renderers.remove(self._tile)
            self._tile = None
        if value != "None":
            url, attribution = _TILES[value]
            self._tile = self.figure.add_tile(
                WMTSTileSource(url=url, attribution=attribution), level="underlay"
            )
        self._refresh()

    def show(self, **kwargs: Any) -> Any:
        """Start a local Panel server and open the interactive view."""
        self._server = self.panel.show(**kwargs)
        return self._server

    def _repr_mimebundle_(self, *args: Any, **kwargs: Any) -> Any:
        return self.panel._repr_mimebundle_(*args, **kwargs)

    def close(self) -> None:
        """Disconnect callbacks and stop the owned local server, if any."""
        if self._closed:
            return
        self._closed = True
        for widget, watcher in self._watchers:
            widget.param.unwatch(watcher)
        self._watchers.clear()
        if self._server is not None:
            self._server.stop()
            self._server = None


def explore_dataset(
    dataset: Dataset,
    *,
    variable: str | None = None,
    ref_points: Any = "inherit",
    basemap: str | None = None,
    full_resolution: bool = False,
    **kwargs: Any,
) -> DatasetExplorer:
    """Explore selected observations interactively using optional Panel dependencies.

    Parameters
    ----------
    dataset : Dataset
        Selected typed Dataset to inspect.
    variable : str, optional
        Initial raster variable.
    ref_points : Points, str or None
        Spatial reference override, or ``'inherit'``.
    basemap : str, optional
        Explicit built-in basemap choice. The default is offline.
    full_resolution : bool, default False
        Read all selected pixels rather than a bounded preview.
    **kwargs
        ``cmap`` supplies the initial colormap. ``component`` selects
        ``"amplitude"`` or ``"phase"`` for complex data.

    Returns
    -------
    DatasetExplorer
        Displayable controller. Python interactions require a live kernel or server.

    """
    try:
        import bokeh  # noqa: F401
        import panel as pn  # noqa: F401
    except ImportError as exc:
        message = "Explorer requires optional dependencies; install FanInSAR[explore]."
        logger.exception(message)
        raise ImportError(message) from exc
    from faninsar.plotting.viewer.model import FrameModel

    if basemap is not None and basemap not in _TILES:
        msg = f"Unknown basemap {basemap!r}; choose one of {list(_TILES)} or None."
        logger.error("%s", msg)
        raise ValueError(msg)
    unexpected = set(kwargs) - {"cmap", "component"}
    if unexpected:
        msg = f"Unexpected explorer options: {sorted(unexpected)}"
        logger.error("%s", msg)
        raise TypeError(msg)
    return DatasetExplorer(
        FrameModel(
            dataset,
            variable=variable,
            ref_points=ref_points,
            component=kwargs.get("component"),
            full_resolution=full_resolution,
        ),
        basemap=basemap,
        cmap=kwargs.get("cmap"),
    )
