"""Optional Panel explorer for selected raster Dataset frames."""

from __future__ import annotations

from collections import Counter
from io import BytesIO
from numbers import Real
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from uuid import uuid4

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


def _variable_options(
    model: Any,
    *,
    single_panel: bool = False,  # noqa: ARG001
) -> dict[str, tuple[str, str | None]]:
    """List actual displayable variables without reading their pixels.

    ``single_panel`` remains accepted for existing viewer callers.
    """
    return {name: (name, None) for name in model.variables}


class DatasetExplorer:
    """Interactive, Python-backed Panel view of a selected Dataset.

    Use ``show()`` in a terminal to start a local Panel server, or display the
    object directly in a supported live notebook. Call ``close()`` afterwards.
    """

    def __init__(
        self,
        model: Any,
        *,
        basemap: str | None = None,
        cmap: Any = None,
        width: int = 650,
        height: int = 500,
        layout: str = "horizontal",
        gap: int | None = None,
        inventory: Any = None,
        model_options: dict[str, Any] | None = None,
        unavailable_selection: tuple[str, Any] | None = None,
        comparison: Any = None,
    ) -> None:
        """Initialize the explorer around a shared frame model."""
        import panel as pn

        from faninsar.plotting.viewer.model import ComparisonModel, MultiLookComparison

        self.model = model
        self.comparison = comparison or (
            MultiLookComparison(model, inventory, model_options or {})
            if inventory is not None
            else ComparisonModel(model)
        )
        if unavailable_selection is not None:
            panel = self.comparison.panels[0]
            panel.variable, panel.component = unavailable_selection
            self.comparison.refresh(indices={0})
        self._initial_variable = (
            unavailable_selection[0] if unavailable_selection else model.variable
        )
        self._custom_cmaps: dict[str, Any] = {}
        self._pn = pn
        self._choices: dict[tuple[str, str | None], tuple[str, bool]] = {}
        self._initial_cmap = cmap
        self._busy = False
        self._closed = False
        self._watchers: list[tuple[Any, Any]] = []
        self._server = None
        self._failed = False
        self._frame = model.current
        self._categories = None
        self._tile = None
        self._variable_choices = _variable_options(model, single_panel=True)
        self.observation = pn.widgets.Select(name="Observation", options={})
        self.timeline = pn.widgets.IntSlider(name="Timeline", start=0, end=1, value=0)
        self.first = pn.widgets.Button(name="|◀", width=48)
        self.previous = pn.widgets.Button(name="◀", width=48)
        self.next = pn.widgets.Button(name="▶", width=48)
        self.last = pn.widgets.Button(name="▶|", width=48)
        self.position = pn.pane.Markdown("")
        self.burst = pn.widgets.AutocompleteInput(
            name="Burst", options=[], restrict=True
        )
        self.reference = pn.widgets.Select(
            name="Reference policy",
            options=["common", "per_image"],
            value=model.reference_policy,
        )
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
        self.width = pn.widgets.IntInput(
            name="Panel width (CSS pixels)", value=width, start=100
        )
        self.height = pn.widgets.IntInput(
            name="Panel height (CSS pixels)", value=height, start=100
        )
        self.gap = pn.widgets.IntInput(
            name="Panel gap (CSS pixels)",
            value=gap if gap is not None else 0,
            start=0,
            css_classes=["explorer-gap"],
        )
        self.export_scale = pn.widgets.FloatInput(
            name="Export pixel scale", value=1, start=0.1
        )
        self.export_download = pn.widgets.FileDownload(
            label="Download PNG",
            filename="faninsar-explorer.png",
            callback=self._download_png,
        )
        self.export_status = pn.pane.Markdown("")
        self._views: list[Any] = []
        add_choices: dict[str, Any] = {"Choose a variable": None}
        add_choices.update(self._variable_choices)
        dataset = getattr(model, "dataset", None)
        self._blank_choices = add_choices
        self.layout = pn.widgets.Select(
            name="Layout",
            options=["Horizontal", "Vertical"],
            value=layout.capitalize(),
            width=135,
            margin=0,
        )
        self.add_panel = pn.widgets.Button(name="+ Add variable", width=125, margin=0)
        self._watchers.append(
            (self.add_panel, self.add_panel.on_click(self._add_panel))
        )
        self._toolbar = pn.FlexBox(
            self.layout,
            self.add_panel,
            flex_wrap="wrap",
            justify_content="flex-end",
            align_items="end",
            sizing_mode="stretch_width",
            margin=(0, 0, 8, 0),
            css_classes=["explorer-toolbar"],
        )
        grid_class = f"explorer-grid-{uuid4().hex}"
        self._panel_grid = pn.FlexBox(
            css_classes=[grid_class],
            sizing_mode="stretch_width",
            flex_wrap="nowrap",
            styles={
                "overflow-x": "auto",
                **({"gap": f"{gap}px"} if gap is not None else {}),
            },
        )
        self.add_panel.jscallback(
            clicks="""
            const find = (root, predicate, found = []) => {
                for (const element of root.querySelectorAll('*')) {
                    if (predicate(element)) found.push(element);
                    if (element.shadowRoot) find(element.shadowRoot, predicate, found);
                }
                return found;
            };
            const grid = find(document, el => el.classList.contains(GRID_CLASS))[0];
            if (!grid || !grid.shadowRoot) return;
            const selectors = () => find(grid.shadowRoot,
                el => el.classList.contains('explorer-variable'));
            const initial = selectors().length;
            const focusWhenReady = () => {
                const items = selectors();
                if (items.length <= initial) return;
                const host = items[items.length - 1];
                const input = host.shadowRoot?.querySelector('select');
                if (!input) return;
                observer.disconnect();
                clearTimeout(cleanup);
                host.scrollIntoView({block: 'nearest', inline: 'nearest'});
                input.focus({preventScroll: true});
            };
            const observer = new MutationObserver(() =>
                requestAnimationFrame(focusWhenReady));
            const cleanup = setTimeout(() => observer.disconnect(), 30000);
            observer.observe(grid.shadowRoot, {childList: true, subtree: true});
            focusWhenReady();
            """.replace("GRID_CLASS", repr(grid_class))
        )
        self._display_grid = pn.FlexBox(sizing_mode="stretch_width", flex_wrap="wrap")
        is_complex = (
            dataset is not None
            and model.variable in dataset
            and np.issubdtype(dataset[model.variable].dtype, np.complexfloating)
        )
        if (
            comparison is None
            and is_complex
            and getattr(model, "component", None)
            in {
                "iq",
                "amplitude_phase",
            }
        ):
            second = "imag" if model.component == "iq" else "phase"
            self.comparison.add_panel(model.variable, second)
        elif (
            comparison is None
            and unavailable_selection
            and getattr(model, "component", None)
            in {
                "iq",
                "amplitude_phase",
            }
        ):
            self.comparison.add_panel()
            panel = self.comparison.panels[-1]
            panel.variable = unavailable_selection[0]
            panel.component = "imag" if model.component == "iq" else "phase"
            self.comparison.refresh(indices={len(self.comparison.panels) - 1})
        for _ in self.comparison.panels:
            self._add_view()
        self.variable = self._views[0].variable
        self._activate(0)
        navigation = pn.Row(
            self.first,
            self.previous,
            self.timeline,
            self.next,
            self.last,
            self.position,
        )
        observation_controls = pn.Column(
            pn.Row(
                self.observation,
                self.burst,
                self.reference,
            ),
            navigation,
        )
        display_controls = pn.Column(self._display_grid)
        figure_controls = pn.Column(
            pn.Card(
                pn.Row(self.width, self.height, self.gap),
                title="Canvas size",
                collapsible=False,
                margin=(0, 0, 8, 0),
            ),
            pn.Card(
                pn.Row(self.opacity, self.basemap),
                self.tile_notice,
                title="Map",
                collapsible=False,
                margin=0,
            ),
        )
        self._tab_contents = [
            observation_controls,
            display_controls,
            figure_controls,
        ]
        self._tab_buttons = [
            pn.widgets.Button(
                name=name,
                sizing_mode="stretch_width",
                min_width=0,
                margin=0,
                stylesheets=[
                    ".bk-btn { border-radius: 4px 4px 0 0 !important; "
                    "border: 1px solid #b8bec7 !important; "
                    "padding: 6px 2px !important; font-size: 12px !important; "
                    "white-space: nowrap; }"
                    ".bk-btn-primary { border-bottom: 3px solid #175aab !important; "
                    "background: white !important; color: #175aab !important; }"
                ],
            )
            for name in ("Observation", "Display", "Figure")
        ]
        self._active_tab = 0
        self._tab_buttons[0].button_type = "primary"
        for index, button in enumerate(self._tab_buttons):
            self._watchers.append(
                (button, button.on_click(lambda _event, i=index: self._toggle_tab(i)))
            )
        for index, content in enumerate(self._tab_contents):
            content.visible = index == 0
        for button, offset in (
            (self.first, "first"),
            (self.previous, "previous"),
            (self.next, "next"),
            (self.last, "last"),
        ):
            self._watchers.append(
                (
                    button,
                    button.on_click(
                        lambda _event, target=offset: self._navigate(target)
                    ),
                )
            )
        self._tab_bar = pn.Row(
            *self._tab_buttons,
            sizing_mode="stretch_width",
            margin=0,
            min_width=0,
            styles={"position": "sticky", "left": "0", "width": "100cqw"},
        )
        self._content = pn.Column(
            self._toolbar,
            self._panel_grid,
            self.status,
            sizing_mode="stretch_width",
            margin=0,
        )
        self.panel = pn.Column(
            self._content,
            self._tab_bar,
            *self._tab_contents,
            sizing_mode="stretch_width",
            margin=0,
            min_width=0,
            styles={
                "min-width": "0",
                "max-width": "100%",
                "container-type": "inline-size",
            },
        )
        for widget, callback in [
            (self.observation, self._observation),
            (self.timeline, self._timeline),
            (self.burst, self._burst),
            (self.reference, self._reference),
            (self.opacity, self._opacity),
            (self.basemap, self._basemap),
            (self.width, self._resize),
            (self.height, self._resize),
            (self.gap, self._gap_changed),
            (self.layout, self._layout_changed),
            (self.export_scale, self._validate_export_controls),
        ]:
            self._watchers.append((widget, widget.param.watch(callback, "value")))
        self._rebuild_panel_layout()
        self._sync_controls()
        self._refresh()
        if basemap is not None:
            self._set_basemap(basemap)

    def _add_view(self) -> None:
        """Create one independent raster panel and its controls."""
        import panel as pn
        from bokeh.models import (
            BoxZoomTool,
            ColumnDataSource,
            CustomJS,
            DataRange1d,
            LinearColorMapper,
        )
        from bokeh.plotting import figure

        from faninsar.plotting.bokeh_colorbar import BokehHistColorbar

        model = self.model
        width, height = self.width.value, self.height.value
        index = len(self._views)
        watcher_start = len(self._watchers)
        source = ColumnDataSource(
            data={"image": [], "x": [], "y": [], "dw": [], "dh": []}
        )
        markers = ColumnDataSource(data={"x": [], "y": [], "color": []})
        mapper = LinearColorMapper(
            palette=["#000000", "#ffffff"], low=0, high=1, nan_color="#00000000"
        )
        figure_options = {
            "width": width,
            "height": height,
            "tools": "pan,wheel_zoom,box_zoom,reset,save",
            "active_scroll": "wheel_zoom",
            "match_aspect": True,
            "min_border_left": 80,
            "min_border_right": 30,
            "min_border_top": 50,
            "min_border_bottom": 50,
        }
        if not index:
            figure_options.update(
                x_range=DataRange1d(range_padding=0),
                y_range=DataRange1d(range_padding=0),
            )
        if index:
            figure_options.update(
                x_range=self._views[0].figure.x_range,
                y_range=self._views[0].figure.y_range,
            )
        plot = figure(**figure_options)
        for tool in plot.toolbar.tools:
            if isinstance(tool, BoxZoomTool):
                tool.match_aspect = True
        if not index:
            fit = CustomJS(
                args={"plot": plot},
                module=True,
                code="""
                let pending = false;
                export default function({plot}) {
                if (pending) return;
                pending = true;
                requestAnimationFrame(() => requestAnimationFrame(() => {
                    pending = false;
                    const w = plot.inner_width, h = plot.inner_height;
                    const x = plot.x_range, y = plot.y_range;
                    const dx = x.end - x.start, dy = y.end - y.start;
                    if (!(w > 0 && h > 0 && dx > 0 && dy > 0)) return;
                    const sx = Math.max(dx, dy * w / h);
                    const sy = Math.max(dy, dx * h / w);
                    if (Math.abs(sx / dx - 1) > 1e-6) {
                        const mid = (x.start + x.end) / 2;
                        x.setv({start: mid - sx / 2, end: mid + sx / 2});
                    }
                    if (Math.abs(sy / dy - 1) > 1e-6) {
                        const mid = (y.start + y.end) / 2;
                        y.setv({start: mid - sy / 2, end: mid + sy / 2});
                    }
                }));
                }
            """,
            )
            resize = CustomJS(
                args={"plot": plot},
                module=True,
                code="""
                let pending = false;
                export default function({plot}) {
                if (pending) return;
                const x = plot.x_range, y = plot.y_range;
                const width = plot.inner_width, height = plot.inner_height;
                if (!(width > 0 && height > 0)) return;
                const scale = Math.max((x.end - x.start) / width,
                                       (y.end - y.start) / height);
                const cx = (x.start + x.end) / 2, cy = (y.start + y.end) / 2;
                pending = true;
                requestAnimationFrame(() => requestAnimationFrame(() => {
                    pending = false;
                    if (!(scale > 0 && plot.inner_width > 0 &&
                          plot.inner_height > 0)) return;
                    const dx = scale * plot.inner_width;
                    const dy = scale * plot.inner_height;
                    x.setv({start: cx - dx / 2, end: cx + dx / 2});
                    y.setv({start: cy - dy / 2, end: cy + dy / 2});
                }));
                }
            """,
            )
            for prop in ("width", "height"):
                plot.js_on_change(prop, resize)
            for axis_range in (plot.x_range, plot.y_range):
                axis_range.js_on_change("start", fit)
                axis_range.js_on_change("end", fit)
        raster = plot.image(
            image="image",
            x="x",
            y="y",
            dw="dw",
            dh="dh",
            source=source,
            color_mapper=mapper,
        )
        if not index:
            plot.x_range.renderers = [raster]
            plot.y_range.renderers = [raster]
        plot.scatter(
            x="x", y="y", color="color", size=8, marker="cross", source=markers
        )
        legend = BokehHistColorbar(mapper=mapper, width=width)
        histogram = legend.figure
        scale = pn.widgets.Select(
            name="Mode",
            options={"Locked": "locked", "Per frame": "per_frame"},
            value=model.scale_mode,
        )
        minimum = pn.widgets.FloatInput(name="Minimum", value=0)
        maximum = pn.widgets.FloatInput(name="Maximum", value=1)
        apply_limits = pn.widgets.Button(name="Apply limits")
        reset_limits = pn.widgets.Button(name="Reset limits")
        family = pn.widgets.Select(name="Source", options=["All"], value="All")
        category = pn.widgets.Select(name="Category", options=["All"], value="All")
        search = pn.widgets.TextInput(name="Search")
        colormap = pn.widgets.Select(name="Name", options=[])
        reverse = pn.widgets.Checkbox(name="Reverse")
        imag_colormap = pn.widgets.Select(name="Imaginary colormap", options=[])
        view = SimpleNamespace(
            source=source,
            markers=markers,
            hist_source=legend.source,
            legend=legend,
            mapper=mapper,
            figure=plot,
            histogram=histogram,
            scale=scale,
            minimum=minimum,
            maximum=maximum,
            apply_limits=apply_limits,
            reset_limits=reset_limits,
            family=family,
            category=category,
            search=search,
            colormap=colormap,
            reverse=reverse,
            imag_colormap=imag_colormap,
            tile=None,
            choices={},
            geometry=None,
        )
        view.display = pn.Column(
            pn.pane.Markdown(""),
            pn.Card(
                family,
                category,
                search,
                colormap,
                reverse,
                imag_colormap,
                title="Colormap",
                collapsible=False,
                margin=(0, 0, 8, 0),
            ),
            pn.Card(
                scale,
                pn.Row(minimum, maximum),
                pn.Row(apply_limits, reset_limits),
                title="Scale",
                collapsible=False,
                margin=0,
            ),
            width=width,
            margin=0,
        )
        for widget in (scale, family, category, search, colormap):
            widget.width = max(60, width - 40)
        minimum.width = maximum.width = max(30, (width - 50) // 2)
        view.variable = pn.widgets.Select(
            name="Variable",
            options=self._blank_choices,
            value=None,
            width=180,
            margin=(0, 5, 0, 0),
            css_classes=["explorer-variable"],
        )

        view.coordinates = {}
        for coordinate in getattr(self.comparison, "compare_coords", ()):
            labels = list(self.comparison.coordinate_options(coordinate))
            if (
                coordinate == "looks"
                and getattr(self.comparison, "inventory", None) is not None
                and len(labels) == 1
            ):
                continue
            selector = pn.widgets.Select(
                name=coordinate.capitalize(),
                options={str(label): label for label in labels},
                value=labels[0],
                width=120,
                margin=(0, 5, 0, 0),
            )
            view.coordinates[coordinate] = selector
            self._watchers.append(
                (
                    selector,
                    selector.param.watch(
                        lambda event, v=view, key=coordinate: self._panel_event(
                            self._views.index(v),
                            lambda e: self._coordinate(key, e),
                            event,
                        ),
                        "value",
                    ),
                )
            )
        view.looks = view.coordinates.get("looks")
        if not hasattr(self.comparison, "compare_coords") and hasattr(
            self.comparison, "looks"
        ):
            view.looks = pn.widgets.Select(
                name="Looks",
                options={str(look): look for look in self.comparison.looks},
                value=self.comparison.panel_looks[index],
                width=120,
                margin=(0, 5, 0, 0),
            )
            self._watchers.append(
                (
                    view.looks,
                    view.looks.param.watch(
                        lambda event, v=view: self._panel_event(
                            self._views.index(v), self._looks, event
                        ),
                        "value",
                    ),
                )
            )

        view.remove = pn.widgets.Button(
            name="Remove panel",
            description="Remove panel",
            width=36,
            margin=0,
            css_classes=["explorer-remove"],
            stylesheets=[
                ".bk-btn { font-size: 0 !important; }"
                ".bk-btn::after { content: '\\00d7'; font-size: 18px; }"
            ],
        )
        view.status = pn.pane.Markdown("")
        plot.sizing_mode = "fixed"
        histogram.sizing_mode = "fixed"
        # A complex variable is one logical panel with two linked scalar axes.
        view.imag_source = ColumnDataSource(
            data={"image": [], "x": [], "y": [], "dw": [], "dh": []}
        )
        view.imag_mapper = LinearColorMapper(
            palette=["#000000", "#ffffff"], low=0, high=1, nan_color="#00000000"
        )
        view.imag_figure = figure(
            width=width,
            height=height,
            tools="pan,wheel_zoom,box_zoom,reset,save",
            active_scroll="wheel_zoom",
            match_aspect=True,
            min_border_left=80,
            min_border_right=30,
            min_border_top=50,
            min_border_bottom=50,
            x_range=plot.x_range,
            y_range=plot.y_range,
        )
        view.imag_figure.image(
            image="image",
            x="x",
            y="y",
            dw="dw",
            dh="dh",
            source=view.imag_source,
            color_mapper=view.imag_mapper,
        )
        view.imag_legend = BokehHistColorbar(mapper=view.imag_mapper, width=width)
        view.imag_visual = pn.Column(
            pn.pane.Bokeh(view.imag_figure),
            pn.pane.Bokeh(view.imag_legend.figure),
            visible=False,
            margin=0,
        )
        view.controls = pn.FlexBox(
            *view.coordinates.values(),
            *([view.looks] if view.looks is not None and not view.coordinates else []),
            view.variable,
            view.remove,
            flex_wrap="nowrap",
            justify_content="space-between",
            align_items="end",
            sizing_mode="stretch_width",
            margin=0,
            css_classes=["explorer-panel-header"],
        )
        view.canvas = pn.Column(
            margin=0,
            width_policy="fixed",
            styles={"flex": "0 0 auto"},
            css_classes=["explorer-panel"],
        )
        view.visual = pn.FlexBox(
            pn.pane.Bokeh(view.figure),
            pn.pane.Bokeh(view.histogram),
            flex_wrap="nowrap",
            margin=0,
            css_classes=["explorer-visual"],
        )
        view.canvas.objects = [
            view.controls,
            pn.Row(view.visual, view.imag_visual),
            view.status,
        ]
        view.display.sizing_mode = "stretch_width"
        view.display.min_width = min(width, 300)
        view.display.max_width = width
        view.display.styles = {"flex": f"1 1 {width}px"}
        self._watchers.append(
            (
                view.variable,
                view.variable.param.watch(
                    lambda event, v=view: self._panel_event(
                        self._views.index(v), self._variable, event
                    ),
                    "value",
                ),
            )
        )
        self._watchers.append(
            (
                view.remove,
                view.remove.on_click(lambda _event, v=view: self._remove_panel(v)),
            )
        )
        self._views.append(view)
        raster.glyph.global_alpha = self.opacity.value
        if self.basemap.value != "None":
            from bokeh.models import WMTSTileSource

            url, attribution = _TILES[self.basemap.value]
            view.tile = plot.add_tile(
                WMTSTileSource(url=url, attribution=attribution), level="underlay"
            )
        for widget, callback in [
            (scale, self._scale),
            (colormap, self._color),
            (imag_colormap, self._imag_color),
            (reverse, self._color),
            (family, self._filter),
            (category, self._filter),
            (search, self._filter),
        ]:
            self._watchers.append(
                (
                    widget,
                    widget.param.watch(
                        lambda event, v=view, cb=callback: self._panel_event(
                            self._views.index(v), cb, event
                        ),
                        "value",
                    ),
                )
            )
        for button, callback in [
            (apply_limits, self._apply_limits),
            (reset_limits, self._reset_limits),
        ]:
            self._watchers.append(
                (
                    button,
                    button.on_click(
                        lambda event, v=view, cb=callback: self._panel_event(
                            self._views.index(v), cb, event
                        )
                    ),
                )
            )
        view.watchers = self._watchers[watcher_start:]

    _view_fields = (
        "source",
        "markers",
        "hist_source",
        "mapper",
        "figure",
        "histogram",
        "legend",
        "scale",
        "minimum",
        "maximum",
        "apply_limits",
        "reset_limits",
        "family",
        "category",
        "search",
        "colormap",
        "reverse",
        "variable",
    )

    def _activate(self, index: int) -> None:
        self._active_index = index
        view = self._views[index]
        for field in self._view_fields:
            setattr(self, field, getattr(view, field))
        self._frame = self.comparison.panels[index].frame
        self._tile = view.tile
        self._choices = view.choices

    def _panel_event(self, index: int, callback: Any, event: Any) -> None:
        if self._busy or self._closed:
            return
        self._activate(index)
        try:
            callback(event)
        finally:
            self._activate(0)

    def _rebuild_panel_layout(self) -> None:
        """Arrange each raster with its legend and variable controls."""
        horizontal = self.layout.value == "Horizontal"
        self._panel_grid.flex_direction = "row" if horizontal else "column"
        for view in self._views:
            view.histogram.width = self.width.value if horizontal else 300
            view.visual.flex_direction = "column" if horizontal else "row"
            axes_count = max(
                1,
                len(
                    getattr(
                        self.comparison.panels[self._views.index(view)], "frames", ()
                    )
                ),
            )
            view.canvas.width = self.width.value * axes_count + (
                0 if horizontal else 300
            )
            view.variable.width = max(50, min(180, view.canvas.width - 40))
            view.remove.disabled = len(self._views) <= 1
        self._panel_grid.objects = [view.canvas for view in self._views]
        self._display_grid.objects = [view.display for view in self._views]
        self.variable = self._views[0].variable

    def _gap_changed(self, event: Any) -> None:
        """Update panel spacing without loading data."""
        if (
            isinstance(event.new, int)
            and not isinstance(event.new, bool)
            and event.new >= 0
        ):
            self._panel_grid.styles = {
                **self._panel_grid.styles,
                "gap": f"{event.new}px",
            }

    def _layout_changed(self, _event: Any) -> None:
        """Change panel arrangement without reloading raster data."""
        if not self._busy and self._valid_dimensions():
            self._rebuild_panel_layout()

    def _add_panel(self, _event: Any = None) -> None:
        """Append an empty panel and focus its selector in the browser."""
        if self._closed:
            return
        self.comparison.add_panel()
        self._add_view()
        self._rebuild_panel_layout()
        self._refresh()

    def _remove_panel(self, view: Any) -> None:
        if len(self._views) <= 1:
            return
        index = self._views.index(view)
        self.comparison.remove_panel(index)
        self._views.pop(index)
        for widget, watcher in view.watchers:
            widget.param.unwatch(watcher)
            self._watchers.remove((widget, watcher))
        if index == 0:
            self._reanchor_ranges(view)
        self._rebuild_panel_layout()
        self._refresh()

    def _reanchor_ranges(self, removed: Any) -> None:
        """Retarget shared range callbacks after removing their anchor plot."""
        from bokeh.models import CustomJS, DataRange1d

        survivors = [
            view
            for view in self._views
            if view.figure.x_range is removed.figure.x_range
            and view.figure.y_range is removed.figure.y_range
        ]
        if not survivors:
            return
        anchor_view = next((view for view in survivors if view.geometry), survivors[0])
        old_x, old_y = removed.figure.x_range, removed.figure.y_range
        anchor = anchor_view.figure
        # Bokeh plot views subscribe to their initial range objects. Replacing
        # those objects leaves surviving views listening to the removed ranges,
        # so keep the shared models and transfer their references instead.
        for axis_range in (old_x, old_y):
            if isinstance(axis_range, DataRange1d):
                axis_range.renderers = [anchor.renderers[0]]
            for callbacks in axis_range.js_property_callbacks.values():
                for callback in callbacks:
                    if callback.args.get("plot") is removed.figure:
                        callback.args = {**callback.args, "plot": anchor}
        if not anchor.js_property_callbacks.get("change:width"):
            resize_callbacks = removed.figure.js_property_callbacks.get(
                "change:width", []
            )
            if resize_callbacks:
                template = resize_callbacks[0]
                resize = CustomJS(
                    args={"plot": anchor}, code=template.code, module=template.module
                )
                for prop in ("width", "height"):
                    anchor.js_on_change(prop, resize)

    def _toggle_tab(self, index: int) -> None:
        self._active_tab = None if self._active_tab == index else index
        for position, content in enumerate(self._tab_contents):
            content.visible = position == self._active_tab
        for position, button in enumerate(self._tab_buttons):
            button.button_type = (
                "primary" if position == self._active_tab else "default"
            )

    def _navigate(self, target: str) -> None:
        count = len(self.comparison.observation_labels)
        index = self.comparison.observation_index
        if not count or index is None:
            return
        destination = {
            "first": 0,
            "previous": max(0, index - 1),
            "next": min(count - 1, index + 1),
            "last": count - 1,
        }[target]
        if destination != index:
            self._change(self.comparison.set_observation_index, destination)

    def _resize(self, _event: Any) -> None:
        self._validate_export_controls(_event)
        if not self._valid_dimensions():
            return
        self._size_observation_controls()
        for view in self._views:
            view.figure.width, view.figure.height = self.width.value, self.height.value
            view.imag_figure.width, view.imag_figure.height = (
                self.width.value,
                self.height.value,
            )
            view.imag_legend.figure.width = self.width.value
            view.display.max_width = self.width.value
            view.display.styles = {"flex": f"1 1 {self.width.value}px"}
            for widget in (
                view.scale,
                view.family,
                view.category,
                view.search,
                view.colormap,
            ):
                widget.width = max(60, self.width.value - 40)
            view.minimum.width = view.maximum.width = max(
                30, (self.width.value - 50) // 2
            )
        self._rebuild_panel_layout()

    def _size_observation_controls(self) -> None:
        """Share the visible raster width among visible navigation controls."""
        if not self._valid_dimensions():
            return
        available = self.width.value * min(2, max(1, len(self._views)))
        selectors = (self.observation, self.burst, self.reference)
        visible = sum(widget.visible for widget in selectors)
        selector_width = min(450, max(80, available // max(visible, 1) - 20))
        for widget in selectors:
            widget.width = selector_width
        self.timeline.width = min(600, max(100, available - 350))

    def _valid_dimensions(self) -> bool:
        return all(
            isinstance(value, int) and not isinstance(value, bool) and value >= 100
            for value in (self.width.value, self.height.value)
        )

    @staticmethod
    def _valid_export_scale(value: Any) -> bool:
        return (
            isinstance(value, Real)
            and not isinstance(value, bool)
            and np.isfinite(value)
            and value > 0
        )

    def _validate_export_controls(self, _event: Any) -> None:
        valid = self._valid_dimensions() and self._valid_export_scale(
            self.export_scale.value
        )
        self.export_download.disabled = not valid
        self.export_status.object = (
            ""
            if valid
            else "Enter valid dimensions and a positive finite export pixel scale."
        )

    def _png_buffer(self, scale_factor: float) -> BytesIO:
        """Render detached copies of visible plots to an in-memory PNG."""
        if not self._valid_export_scale(scale_factor):
            message = "Export pixel scale must be finite and positive."
            logger.error("%s", message)
            raise ValueError(message)
        if not self._valid_dimensions():
            message = "Figure dimensions must be integers of at least 100 pixels."
            logger.error("%s", message)
            raise ValueError(message)
        try:
            import selenium  # noqa: F401
        except ImportError as exc:
            message = (
                "PNG export requires Selenium and a compatible browser driver; "
                "install selenium and chromedriver or geckodriver."
            )
            logger.exception(message)
            raise ImportError(message) from exc
        from bokeh.core.serialization import Deserializer, Serializer
        from bokeh.io.export import get_screenshot_as_png
        from bokeh.layouts import column, row

        # Serialize the plots as one graph so shared ranges remain linked, without
        # reparenting models owned by a live Panel/Bokeh document.
        graphs = []
        panel_sizes = []
        for index, view in enumerate(self._views):
            if not view.canvas.visible or not self.comparison.panels[index].variable:
                continue
            graphs.append([view.figure, view.histogram])
            panel_sizes.append(1)
            if view.imag_visual.visible:
                graphs.append([view.imag_figure, view.imag_legend.figure])
                panel_sizes[-1] = 2
        copies = Deserializer().deserialize(
            Serializer(deferred=False).serialize(graphs)
        )
        # A live range may be anchored to an empty panel that is not exported.
        # Rebind detached ranges and callbacks to exported plots only.
        from bokeh.models import DataRange1d

        exported_figures = [plots[0] for plots in copies]
        seen_ranges: set[int] = set()
        for plot in exported_figures:
            for axis_range in (plot.x_range, plot.y_range):
                if id(axis_range) in seen_ranges:
                    continue
                seen_ranges.add(id(axis_range))
                if isinstance(axis_range, DataRange1d):
                    axis_range.renderers = [
                        candidate.renderers[0]
                        for candidate in exported_figures
                        if candidate.x_range is axis_range
                        or candidate.y_range is axis_range
                    ]
                for callbacks in axis_range.js_property_callbacks.values():
                    for callback in callbacks:
                        if (
                            "plot" in callback.args
                            and callback.args["plot"] not in exported_figures
                        ):
                            callback.args = {**callback.args, "plot": plot}
        for plots in copies:
            # Detached plots need fixed sizing without the responsive parent.
            plots[0].sizing_mode = "fixed"
            plots[0].width, plots[0].height = self.width.value, self.height.value
            plots[1].sizing_mode = "fixed"
            plots[1].width = (
                self.width.value if self.layout.value == "Horizontal" else 300
            )
            # Preserve the live frame gutters while hiding toolbar controls.
            plots[0].toolbar.styles = {"visibility": "hidden"}
        if not copies:
            message = "There are no populated panels to export."
            logger.error("%s", message)
            raise ValueError(message)
        panels = []
        offset = 0
        horizontal = self.layout.value == "Horizontal"
        for count in panel_sizes:
            primary = copies[offset]
            first = column(*primary) if horizontal else row(*primary)
            if count == 2:
                second = column(*copies[offset + 1])
                first = row(first, second, spacing=0)
            panels.append(first)
            offset += count
        layout = (
            row(*panels, spacing=self.gap.value)
            if horizontal
            else column(*panels, spacing=self.gap.value)
        )
        result = get_screenshot_as_png(layout, scale_factor=scale_factor)
        buffer = BytesIO()
        result.save(buffer, format="PNG")
        buffer.seek(0)
        return buffer

    def _download_png(self) -> BytesIO:
        try:
            result = self._png_buffer(self.export_scale.value)
        except Exception as exc:
            logger.warning("Cannot export explorer PNG: %s", exc)
            self.export_status.object = f"**Export failed:** {exc}"
            raise
        else:
            self.export_status.object = "PNG ready for download."
            return result

    def export_png(self, path: str | Path, *, scale_factor: float = 1) -> str:
        """Write the visible panels to a PNG at a trusted local path.

        Parameters
        ----------
        path : str or Path
            Destination PNG path.
        scale_factor : float, default 1
            Positive finite export pixel multiplier relative to CSS dimensions.

        Returns
        -------
        str
            Path to the exported PNG.

        """
        destination = Path(path)
        destination.write_bytes(self._png_buffer(scale_factor).getvalue())
        return str(destination)

    def _filter(self, _event: Any) -> None:
        self._sync_palette_options()

    def _sync_palette_options(self) -> None:
        from faninsar.plotting.colormaps.picker import catalog

        entries = catalog()
        families = sorted({entry.family for entry in entries})
        categories = sorted(
            {getattr(entry, "category", "unknown") for entry in entries}
        )
        was_busy = self._busy
        self._busy = True
        try:
            self.family.options = ["All", *families]
            self.category.options = ["All", *categories]
            choices = [
                f"{entry.family}.{entry.name}"
                for entry in entries
                if (self.family.value in {"All", entry.family})
                and (
                    self.category.value == "All"
                    or getattr(entry, "category", "unknown") == self.category.value
                )
                and self.search.value.lower() in f"{entry.family}.{entry.name}".lower()
            ]
            current = self.colormap.value
            if current and current not in choices:
                choices.insert(0, current)
            self.colormap.options = choices
            self.colormap.value = current
        finally:
            self._busy = was_busy

    def _selected_variable(self) -> tuple[str, str | None] | None:
        """Return the active panel's scientific selection."""
        selection = self.comparison.panels[self._active_index]
        candidates = (
            (selection.variable, selection.component),
            (selection.variable, None),
            ("slc", selection.variable),
        )
        return next(
            (value for value in candidates if value in self._variable_choices.values()),
            None,
        )

    def _sync_controls(self) -> None:
        self._busy = True
        try:
            labels = [str(x) for x in self.comparison.observation_labels]
            # Select values are positions, so duplicate labels remain selectable.
            options: dict[str, int] = {}
            label_counts = Counter(labels)
            for position, label in enumerate(labels):
                display = (
                    label if label_counts[label] == 1 else f"{label} [{position + 1}]"
                )
                while display in options:
                    display = f"{display} [{position + 1}]"
                options[display] = position
            self.observation.options = options
            index = self.comparison.observation_index
            self.observation.value = index if labels and index is not None else None
            self.timeline.end = max(1, len(labels) - 1)
            self.timeline.value = index if labels and index is not None else 0
            self.timeline.disabled = len(labels) < 2
            self.position.visible = bool(labels)
            self.position.object = (
                f"{index + 1} / {len(labels)}"
                if labels and index is not None
                else "0 / 0"
            )
            for button in (self.first, self.previous):
                button.disabled = index is None or index <= 0 or len(labels) < 2
                button.visible = bool(labels)
            for button in (self.next, self.last):
                button.disabled = (
                    index is None or index >= len(labels) - 1 or len(labels) < 2
                )
                button.visible = bool(labels)
            self.observation.visible = bool(labels)
            self.timeline.visible = bool(labels)
            panel_model = (
                self.comparison.panel_model(self._active_index)
                if hasattr(self.comparison, "panel_model")
                else self.model
            )
            if hasattr(self.comparison, "panel_model"):
                self._variable_choices = _variable_options(
                    panel_model, single_panel=True
                )
            selection = self.comparison.panels[self._active_index]
            if selection.variable and not any(
                value[0] == selection.variable
                for value in self._variable_choices.values()
            ):
                self._variable_choices[f"{selection.variable} (unavailable)"] = (
                    selection.variable,
                    selection.component,
                )
            self.variable.visible = bool(self._variable_choices)
            view = self._views[self._active_index]
            if view.looks is not None and not view.coordinates:
                view.looks.value = self.comparison.panel_looks[self._active_index]
            for name, selector in view.coordinates.items():
                selector.value = self.comparison.panel_coordinates[self._active_index][
                    name
                ]
            bursts = [str(x) for x in self.model.burst_labels]
            self.burst.options = bursts
            self.burst.value = (
                str(self.model.burst) if self.model.burst is not None else ""
            )
            self.burst.visible = bool(bursts)
            self.reference.disabled = not self.model.reference_enabled
            self.reference.visible = self.model.reference_enabled
            self.reference.value = self.model.reference_policy
            self._size_observation_controls()
            self.scale.value = (
                self.comparison.scale_mode_for(self._active_index)
                if hasattr(self.comparison, "scale_mode_for")
                else self.model.scale_mode
            )
            selected = self._selected_variable()
            is_blank = not self.comparison.panels[self._active_index].variable
            blank_choices = {"Choose a variable": None}
            blank_choices.update(self._variable_choices)
            self.variable.options = (
                blank_choices if is_blank else self._variable_choices
            )
            self.variable.value = selected if not is_blank else None
            if self._frame is not None:
                self.minimum.value, self.maximum.value = (
                    self._frame.vmin,
                    self._frame.vmax,
                )
                from faninsar.plotting.colormaps.picker import catalog, favorites

                entries = (
                    *favorites(
                        self._frame.role,
                        component=getattr(self._frame, "component", None),
                    ),
                    *catalog(),
                )
                choices = list(
                    dict.fromkeys(f"{entry.family}.{entry.name}" for entry in entries)
                )
                key = (self._frame.variable, getattr(self._frame, "component", None))
                current = self._choices.get(key)
                if current is None:
                    favorite = favorites(
                        self._frame.role,
                        component=getattr(self._frame, "component", None),
                    )[0]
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
                view.imag_colormap.options = choices
                if view.imag_colormap.value not in choices:
                    view.imag_colormap.value = current[0]
                view.imag_colormap.visible = len(getattr(selection, "frames", ())) > 1
                self._sync_palette_options()
        finally:
            self._busy = False

    def _refresh(self) -> None:
        for index, view in enumerate(self._views):
            self._activate(index)
            selection = self.comparison.panels[index]
            label = selection.component or selection.variable or "Choose a variable"
            view.display[0].object = f"**{label}**"
            view.display.visible = bool(selection.variable)
            self._sync_controls()
            self._refresh_one()
            self._imag_color(None)
        if self._valid_dimensions():
            self._size_observation_controls()
        if self._valid_dimensions():
            self._rebuild_panel_layout()
        self._activate(0)

    def _refresh_one(self) -> None:
        frame = self._frame
        view = self._views[self._active_index]
        frames = getattr(self.comparison.panels[self._active_index], "frames", ())
        view.imag_visual.visible = len(frames) > 1
        if len(frames) > 1:
            imaginary = frames[1]
            image, (left, right, bottom, top) = _display_grid(
                imaginary, web_mercator=self.basemap.value != "None"
            )
            view.imag_source.data = {
                "image": [image],
                "x": [left],
                "y": [bottom],
                "dw": [right - left],
                "dh": [top - bottom],
            }
            view.imag_figure.title.text = imaginary.title
            view.imag_figure.x_range = view.figure.x_range
            view.imag_figure.y_range = view.figure.y_range
            view.imag_mapper.low, view.imag_mapper.high = imaginary.vmin, imaginary.vmax
            if not view.imag_colormap.value:
                view.imag_mapper.palette = list(view.mapper.palette)
            view.imag_legend.update(
                imaginary.values,
                valid_mask=imaginary.valid_mask,
                low=imaginary.vmin,
                high=imaginary.vmax,
                label=imaginary.units or "",
            )
        else:
            view.imag_source.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
        if frame is None:
            self.histogram.visible = False
            self.source.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
            self.markers.data = {"x": [], "y": [], "color": []}
            self.hist_source.data = {
                "left": [],
                "right": [],
                "top": [],
                "color": [],
                "label": [],
            }
            self._views[self._active_index].status.object = self.comparison.panels[
                self._active_index
            ].error or (
                "Choose a variable."
                if not self.comparison.panels[self._active_index].variable
                else "No data available."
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
            geometry = (
                left,
                right,
                bottom,
                top,
                str(frame.crs),
                tuple(frame.transform) if frame.transform is not None else None,
                frame.values.shape,
                self.basemap.value,
            )
            view = self._views[self._active_index]
            if geometry != view.geometry:
                from bokeh.models import Range1d

                matching = next(
                    (
                        other
                        for other in self._views
                        if other is not view and other.geometry == geometry
                    ),
                    None,
                )
                if matching is not None:
                    self.figure.x_range = matching.figure.x_range
                    self.figure.y_range = matching.figure.y_range
                elif view.geometry is not None or self._active_index:
                    self.figure.x_range = Range1d(left, right)
                    self.figure.y_range = Range1d(bottom, top)
                view.geometry = geometry
            view.imag_figure.x_range = self.figure.x_range
            view.imag_figure.y_range = self.figure.y_range
            if self._categories is None:
                self.mapper.low, self.mapper.high = frame.vmin, frame.vmax
            else:
                self.mapper.low, self.mapper.high = -0.5, 255.5
            histogram_error = None
            try:
                self.legend.update(
                    frame.values,
                    valid_mask=frame.valid_mask,
                    low=frame.vmin,
                    high=frame.vmax,
                    categorical=self._categories is not None,
                    binary=role in {"mask", "footprint"},
                    label=frame.units or "",
                    clipped_low=getattr(frame, "clipped_low", False),
                    clipped_high=getattr(frame, "clipped_high", False),
                )
                self.histogram.visible = True
            except Exception as error:
                self.histogram.visible = False
                logger.warning("Cannot display histogram: %s", error)
                self.hist_source.data = {
                    "left": [],
                    "right": [],
                    "top": [],
                    "color": [],
                    "label": [],
                }
                histogram_error = f"Histogram unavailable: {error}"
            self._refresh_markers(frame)
            status = (
                ["Sampled preview; may read all intersecting source blocks."]
                if frame.sampled
                else []
            )
            if getattr(frame, "reference_status", None):
                status.append(frame.reference_status)
            if getattr(frame, "clipped_low", False):
                status.append("Clipped: below minimum.")
            if getattr(frame, "clipped_high", False):
                status.append("Clipped: above maximum.")
            if histogram_error:
                status.append(histogram_error)
            self._views[self._active_index].status.object = " ".join(status)
            if self._active_index == 0:
                self.status.object = " ".join(status)
            self._set_colors()
        except Exception as exc:
            self.histogram.visible = False
            self.source.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
            self.markers.data = {"x": [], "y": [], "color": []}
            self.hist_source.data = {
                "left": [],
                "right": [],
                "top": [],
                "color": [],
                "label": [],
            }
            self._views[
                self._active_index
            ].status.object = f"**Unable to display frame:** {exc}"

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
        self._choices[
            (self._frame.variable, getattr(self._frame, "component", None))
        ] = (name, self.reverse.value)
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
        view = self._views[self._active_index]
        if not view.imag_colormap.value:
            view.imag_mapper.palette = list(self.mapper.palette)

    def _imag_color(self, _event: Any) -> None:
        if self._busy or self._closed:
            return
        view = self._views[self._active_index]
        name = view.imag_colormap.value
        if not name:
            return
        from faninsar.plotting.colormaps.picker import sample_palette

        if name in self._custom_cmaps:
            from matplotlib.colors import to_hex

            view.imag_mapper.palette = [
                to_hex(color, keep_alpha=True)
                for color in self._custom_cmaps[name](np.linspace(0, 1, 256))
            ]
        else:
            family, palette = name.split(".", 1)
            view.imag_mapper.palette = sample_palette(family, palette, size=256)

    def _change(self, action: Any, *args: Any, **kwargs: Any) -> None:
        if self._busy or self._closed:
            return
        try:
            self._failed = False
            self._frame = action(*args, **kwargs)
            self._sync_controls()
            self._refresh()
        except Exception as exc:
            self._sync_controls()
            self._refresh()
            self.status.object = f"**Unable to display frame:** {exc}"

    def _coordinate(self, name: str, event: Any) -> None:
        """Update one panel coordinate using its scoped label position."""
        self._change(self.comparison.set_panel, self._active_index, **{name: event.new})

    def _looks(self, event: Any) -> None:
        """Switch one panel to the chosen native grid."""
        self._change(self.comparison.set_looks, self._active_index, event.new)

    def _variable(self, event: Any) -> None:
        if event.new is None:
            return
        name, component = event.new
        self._change(self.comparison.set_selection, self._active_index, name, component)

    def _observation(self, event: Any) -> None:
        if (
            not self._busy
            and event.new is not None
            and event.new != self.comparison.observation_index
        ):
            self._change(self.comparison.set_observation_index, event.new)

    def _timeline(self, event: Any) -> None:
        if event.new != self.comparison.observation_index:
            self._change(self.comparison.set_observation_index, event.new)

    def _burst(self, event: Any) -> None:
        if not self._busy and event.new in self.burst.options:
            self._change(
                self.comparison.set_burst,
                self.model.burst_labels[self.burst.options.index(event.new)],
            )

    def _reference(self, event: Any) -> None:
        self._change(self.comparison.set_reference_policy, event.new)

    def _scale(self, event: Any) -> None:
        self._change(
            self.comparison.set_scale_mode,
            self._active_index,
            event.new,
        )

    def _apply_limits(self, _event: Any) -> None:
        self._change(
            self.comparison.set_limits,
            self._active_index,
            self.minimum.value,
            self.maximum.value,
        )

    def _reset_limits(self, _event: Any) -> None:
        self._change(self.comparison.reset_limits, self._active_index)

    def _color(self, _event: Any) -> None:
        if not self._busy and not self._closed:
            self._set_colors()

    def _opacity(self, event: Any) -> None:
        if not self._busy:
            for view in self._views:
                view.figure.renderers[0].glyph.global_alpha = event.new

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
        for view in self._views:
            if view.tile is not None:
                view.figure.renderers.remove(view.tile)
                view.tile = None
            if value != "None":
                url, attribution = _TILES[value]
                view.tile = view.figure.add_tile(
                    WMTSTileSource(url=url, attribution=attribution), level="underlay"
                )
        self._tile = self._views[0].tile
        self._refresh()

    def set_panel(self, index: int, **coords: Any) -> None:
        """Select panel-local comparison coordinate labels.

        Parameters
        ----------
        index : int
            Zero-based logical panel index.
        **coords
            Coordinate labels to select on that panel.

        """
        self.comparison.set_panel(index, **coords)
        self._refresh()

    def show(self, **kwargs: Any) -> Any:
        """Start a local Panel server and open the interactive view."""
        self._server = self.panel.show(**kwargs)
        return self._server

    def _repr_mimebundle_(self, *args: Any, **kwargs: Any) -> Any:
        if not self._pn.extension._loaded:
            self._pn.extension()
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
        for view in self._views:
            view.source.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
            view.markers.data = {"x": [], "y": [], "color": []}
            view.imag_source.data = {"image": [], "x": [], "y": [], "dw": [], "dh": []}
            view.hist_source.data = {
                "left": [],
                "right": [],
                "top": [],
                "color": [],
                "label": [],
            }
        self._frame = None
        self.comparison.close()


def explore_dataset(
    dataset: Dataset,
    *,
    variable: str | None = None,
    variables: str | list[str] | None = None,
    compare_coords: str | list[str] | None = None,
    frame_coord: str | None = None,
    layout: str = "horizontal",
    gap: int | None = None,
    ref_points: Any = "inherit",
    basemap: str | None = None,
    full_resolution: bool = False,
    width: int = 650,
    height: int = 500,
    **kwargs: Any,
) -> DatasetExplorer:
    """Explore selected observations interactively using optional Panel dependencies.

    Parameters
    ----------
    dataset : Dataset
        Selected typed Dataset to inspect.
    variable : str, optional
        Initial raster variable.
    variables : str or list of str, optional
        Ordered actual variable names, one per logical panel.
    compare_coords : str or list of str, optional
        Coordinates selected independently in each panel.
    frame_coord : str, optional
        Coordinate used for shared positional navigation.
    layout : {"horizontal", "vertical"}
        Panel arrangement.
    gap : int, optional
        Space between logical panels in CSS pixels.
    ref_points : Points, str or None
        Spatial reference override, or ``'inherit'``.
    basemap : str, optional
        Explicit built-in basemap choice. The default is offline.
    full_resolution : bool, default False
        Read all selected pixels rather than a bounded preview.
    width, height : int
        Browser panel dimensions in CSS pixels.
    **kwargs
        ``cmap`` supplies the initial colormap. ``component`` selects
        ``"amplitude_phase"``, ``"iq"``, ``"amplitude"``, ``"phase"``,
        ``"real"`` or ``"imag"`` for complex data.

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
    from faninsar.plotting.viewer.model import build_comparison

    if basemap is not None and basemap not in _TILES:
        msg = f"Unknown basemap {basemap!r}; choose one of {list(_TILES)} or None."
        logger.error("%s", msg)
        raise ValueError(msg)
    unexpected = set(kwargs) - {"cmap", "component"}
    if unexpected:
        msg = f"Unexpected explorer options: {sorted(unexpected)}"
        logger.error("%s", msg)
        raise TypeError(msg)
    if layout not in {"horizontal", "vertical"}:
        message = "layout must be 'horizontal' or 'vertical'."
        logger.error(message)
        raise ValueError(message)
    if gap is not None and (
        isinstance(gap, bool) or not isinstance(gap, int) or gap < 0
    ):
        message = "gap must be a non-negative integer or None."
        logger.error(message)
        raise ValueError(message)
    if variables is not None and variable is not None:
        message = "Use variables or variable, not both."
        logger.error(message)
        raise ValueError(message)
    component = kwargs.get("component")
    if component in {"iq", "amplitude_phase"}:
        message = (
            "Paired component presets were removed; select the complex "
            "variable by name using variables=."
        )
        logger.error(message)
        raise ValueError(message)
    comparison = build_comparison(
        dataset,
        variables=variables if variables is not None else variable,
        compare_coords=compare_coords,
        frame_coord=frame_coord,
        ref_points=ref_points,
        full_resolution=full_resolution,
    )
    if component is not None:
        comparison.set_selection(0, comparison.panels[0].variable, component)
    return DatasetExplorer(
        comparison.model,
        comparison=comparison,
        basemap=basemap,
        cmap=kwargs.get("cmap"),
        width=width,
        height=height,
        layout=layout,
        gap=gap,
    )
