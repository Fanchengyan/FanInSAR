"""Tests for the optional Panel explorer's view and controls."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("panel")
pytest.importorskip("bokeh")

from faninsar.plotting.viewer.explorer import DatasetExplorer, _display_grid


def frame(*, crs=None, transform=(1, 0, 10, 0, -1, 22)):
    return SimpleNamespace(
        values=np.arange(4.0).reshape(2, 2),
        valid_mask=np.array([[True, False], [True, True]]),
        extent=(10, 12, 20, 22),
        crs=crs,
        transform=transform,
        variable="phase",
        role="phase",
        units="rad",
        observation_axis="dates",
        observation="first",
        burst=None,
        title="phase first",
        vmin=0.0,
        vmax=3.0,
        reference_markers=None,
        sampled=False,
    )


class Model:
    def __init__(self, crs=None):
        self.current = frame(crs=crs)
        self.variables = ["phase"]
        self.variable = "phase"
        self.observation_labels = ["first", "second"]
        self.observation_index = 0
        self.burst_labels = []
        self.burst = None
        self.reference_policy = "common"
        self.reference_enabled = True
        self.scale_mode = "locked"
        self.reads = 0

    def set_observation_index(self, index):
        self.observation_index = index
        self.reads += 1
        return self.current

    def set_variable(self, value):
        self.variable = value
        return self.current

    def set_display_selection(self, value, component):
        return self.set_variable(value)

    def set_burst(self, value):
        self.burst = value
        return self.current

    def set_reference_policy(self, value):
        self.reference_policy = value
        return self.current

    def set_scale_mode(self, value):
        self.scale_mode = value
        return self.current

    def set_limits(self, lower, upper):
        self.current.vmin, self.current.vmax = lower, upper
        return self.current

    def reset_limits(self):
        return self.current


@pytest.fixture(autouse=True)
def _control_model_comparison(monkeypatch):
    """Keep lightweight control tests independent of scientific frame loading."""
    from faninsar.plotting.viewer import model as viewer_model

    real_comparison = viewer_model.ComparisonModel

    class ControlComparison:
        def __init__(self, model):
            self.model = model
            self.panels = [
                SimpleNamespace(
                    variable=model.variable,
                    component=None,
                    frame=model.current,
                    error=None,
                )
            ]

        @property
        def observation_labels(self):
            return self.model.observation_labels

        @property
        def observation_index(self):
            return self.model.observation_index

        def close(self):
            pass

        def refresh(self):
            self.panels[0].frame = self.model.current

        def set_observation_index(self, index):
            self.model.set_observation_index(index)
            self.refresh()

        def set_selection(self, index, variable, component):
            self.model.set_display_selection(variable, component)
            self.panels[index].variable = variable
            self.panels[index].component = component
            self.refresh()

        def set_burst(self, value):
            self.model.set_burst(value)
            self.refresh()

        def set_reference_policy(self, value):
            try:
                self.model.set_reference_policy(value)
            except ValueError as error:
                self.panels[0].frame = None
                self.panels[0].error = str(error)
                raise
            self.panels[0].error = None
            self.refresh()

        def set_scale_mode(self, index, value):
            self.model.set_scale_mode(value)
            self.refresh()

        def set_limits(self, index, lower, upper):
            self.model.set_limits(lower, upper)
            self.refresh()

        def reset_limits(self, index):
            self.model.reset_limits()
            self.refresh()

    def make_comparison(model):
        return (
            ControlComparison(model)
            if isinstance(model, Model)
            else real_comparison(model)
        )

    monkeypatch.setattr(viewer_model, "ComparisonModel", make_comparison)


def test_navigation_palette_and_offline_radar():
    model = Model()
    viewer = DatasetExplorer(model)
    try:
        assert viewer._tile is None
        assert len(viewer.source.data["image"]) == 1
        assert np.isnan(viewer.source.data["image"][0][1, 1])
        viewer.timeline.value = 1
        assert model.observation_index == 1
        old_reads = model.reads
        viewer.colormap.value = "matplotlib.gray"
        viewer.reverse.value = True
        assert model.reads == old_reads
        assert viewer.mapper.low == 0.0 and viewer.mapper.high == 3.0
        viewer.basemap.value = "OpenStreetMap"
        assert viewer.basemap.value == "None"
        assert viewer._tile is None
        assert "georeferenced" in viewer.status.object
    finally:
        viewer.close()
    assert not viewer._watchers


def test_display_controls_are_grouped_per_panel() -> None:
    """Keep colormap and scale controls in their labeled component groups."""
    viewer = DatasetExplorer(Model())
    try:
        for view in viewer._views:
            colormap, scale = view.display[1:3]
            assert colormap.title == "Colormap"
            assert list(colormap) == [
                view.family,
                view.category,
                view.search,
                view.colormap,
                view.reverse,
            ]
            assert view.colormap.name == "Name"
            assert scale.title == "Scale"
            assert scale[0] is view.scale
            assert list(scale[1]) == [view.minimum, view.maximum]
            assert list(scale[2]) == [view.apply_limits, view.reset_limits]
    finally:
        viewer.close()


def test_observation_dropdown_and_timeline_stay_in_sync() -> None:
    """Display every selected label and read exactly once per navigation."""
    from bokeh.models import Select

    model = Model()
    model.observation_labels = ["2020-02-01", "2020-01-01", "2020-02-01"]
    viewer = DatasetExplorer(model)
    try:
        rendered = viewer.observation.get_root()
        assert isinstance(rendered, Select)
        assert rendered.options == [
            ("0", "2020-02-01 [1]"),
            ("1", "2020-01-01"),
            ("2", "2020-02-01 [3]"),
        ]
        viewer.observation.value = 2
        assert model.observation_index == viewer.timeline.value == 2
        assert model.reads == 1
        viewer.timeline.value = 1
        assert model.observation_index == viewer.observation.value == 1
        assert model.reads == 2
        viewer._sync_controls()
        assert model.reads == 2
    finally:
        viewer.close()


def test_bottom_tabs_and_boundary_navigation() -> None:
    """Tabs are exclusive and positional controls preserve duplicate observations."""
    model = Model()
    model.observation_labels = ["same", "other", "same"]
    viewer = DatasetExplorer(model)
    try:
        assert viewer._active_tab == 0
        assert not viewer.panel.scroll
        assert viewer.panel.sizing_mode == "stretch_width"
        assert viewer.panel[1] is viewer._tab_bar
        assert viewer._tab_bar.sizing_mode == "stretch_width"
        assert viewer._tab_bar.styles["position"] == "sticky"
        assert all(button.margin == 0 for button in viewer._tab_buttons)
        assert viewer._content.sizing_mode == "stretch_width"
        assert viewer.first.disabled and viewer.previous.disabled
        assert viewer.position.object == "1 / 3"
        viewer._tab_buttons[1].clicks += 1
        assert [content.visible for content in viewer._tab_contents] == [
            False,
            True,
            False,
            False,
        ]
        viewer._tab_buttons[1].clicks += 1
        assert not any(content.visible for content in viewer._tab_contents)
        viewer._tab_buttons[0].clicks += 1
        viewer.next.clicks += 1
        assert (
            viewer.observation.value
            == viewer.timeline.value
            == model.observation_index
            == 1
        )
        viewer.last.clicks += 1
        assert viewer.observation.value == 2 and viewer.position.object == "3 / 3"
        assert viewer.next.disabled and viewer.last.disabled
        viewer.previous.clicks += 1
        viewer.first.clicks += 1
        assert viewer.observation.value == 0 and model.reads == 4
        assert viewer.first.disabled and viewer.previous.disabled
    finally:
        viewer.close()


def test_observation_control_widths_follow_visible_panels_and_selectors() -> None:
    """Visible selectors share raster space and grow for two-panel displays."""
    model = Model()
    model.reference_enabled = False
    viewer = DatasetExplorer(model, width=650)
    try:
        assert not viewer.burst.visible and not viewer.reference.visible
        assert viewer.variable.width == 180
        assert viewer.observation.width == 450
        assert viewer.timeline.width > 0
        viewer.burst.visible = True
        viewer._size_observation_controls()
        assert viewer.variable.width > 0 and viewer.observation.width > 0
    finally:
        viewer.close()


def test_histogram_and_horizontal_colorbar_share_display_range() -> None:
    """Both histogram positions and color strip represent the mapped range."""
    viewer = DatasetExplorer(Model())
    try:
        assert viewer.legend.mapper is viewer.mapper
        assert (viewer.histogram.x_range.start, viewer.histogram.x_range.end) == (0, 1)
        assert min(viewer.hist_source.data["left"]) == 0
        assert max(viewer.hist_source.data["right"]) == 1
        assert sum(viewer.hist_source.data["top"]) == 3
        colors = viewer.hist_source.data["color"]
        np.testing.assert_allclose([colors[0], colors[-1]], [0.03, 2.97])
        viewer.width.value = 500
        assert viewer.histogram.width == 500
    finally:
        viewer.close()


def test_observation_dropdown_preserves_filtered_pair_order() -> None:
    """Pair labels retain the positions of the selected observations."""
    model = Model()
    model.observation_labels = ["20200101_20200201", "20190101_20190301"]
    model.observation_index = 1
    viewer = DatasetExplorer(model)
    try:
        assert viewer.observation.options == {
            "20200101_20200201": 0,
            "20190101_20190301": 1,
        }
        assert viewer.timeline.value == viewer.observation.value == 1
        viewer.observation.value = 0
        assert model.observation_index == viewer.timeline.value == 0
        assert model.reads == 1
    finally:
        viewer.close()


def test_observation_controls_follow_failed_frame_and_empty_inventory() -> None:
    """A failed read preserves selected navigation and empty axes stay hidden."""
    model = Model()

    def fail_read(index):
        model.observation_index = index
        model.reads += 1
        raise ValueError("failed read")

    model.set_observation_index = fail_read
    viewer = DatasetExplorer(model)
    try:
        viewer.observation.value = 1
        assert viewer.timeline.value == viewer.observation.value == 1
        assert model.reads == 1
        assert "failed read" in viewer.status.object
        model.observation_labels = []
        model.observation_index = None
        viewer._sync_controls()
        assert not viewer.observation.visible and not viewer.timeline.visible
        assert viewer.observation.value is None
        assert viewer.timeline.value == 0
        assert model.reads == 1
    finally:
        viewer.close()


def test_notebook_display_initializes_panel_extension(monkeypatch, caplog):
    """Displaying the explorer loads Panel resources before its MIME bundle."""
    import panel as pn

    monkeypatch.setattr(pn.extension, "_loaded", False)
    viewer = DatasetExplorer(Model())
    try:
        bundle = viewer._repr_mimebundle_()
        assert bundle is not None
        assert "requires the panel extension to be loaded" not in caplog.text
    finally:
        viewer.close()


def test_notebook_display_preserves_preloaded_panel_configuration(monkeypatch):
    """Reuse an existing Panel extension without initializing it again."""
    import panel as pn

    monkeypatch.setattr(pn.extension, "_loaded", True)
    monkeypatch.setattr(pn.config, "inline", True)

    viewer = DatasetExplorer(Model())
    extension = Mock(_loaded=True)
    monkeypatch.setattr(pn, "extension", extension)
    try:
        assert viewer._repr_mimebundle_() is not None
        assert pn.config.inline is True
        extension.assert_not_called()
    finally:
        viewer.close()


def test_construction_and_server_do_not_initialize_notebook_extension(monkeypatch):
    """Keep notebook resource initialization out of server and setup paths."""
    import panel as pn

    extension = Mock(_loaded=False)
    monkeypatch.setattr(pn, "extension", extension)
    viewer = DatasetExplorer(Model())
    server = SimpleNamespace(stop=lambda: None)
    monkeypatch.setattr(viewer.panel, "show", lambda **kwargs: server)
    try:
        assert viewer.show() is server
        extension.assert_not_called()
    finally:
        viewer.close()


def test_geographic_basemap_reprojects_cached_pixels():
    model = Model("EPSG:4326")
    viewer = DatasetExplorer(model)
    try:
        viewer.basemap.value = "OpenStreetMap"
        assert viewer._tile.tile_source.url.startswith("https://")
        assert "OpenStreetMap" in viewer._tile.tile_source.attribution
        assert viewer.source.data["x"][0] == pytest.approx(1113194.9079, rel=1e-5)
        assert model.reads == 0
        viewer.basemap.value = "None"
        assert viewer._tile is None
        assert viewer.source.data["x"][0] == pytest.approx(10)
        assert model.reads == 0
    finally:
        viewer.close()


def test_rotated_radar_grid_uses_true_affine_bounds():
    image, bounds = _display_grid(
        frame(transform=(1, 0.1, 10, 0, -1, 22)), web_mercator=False
    )
    assert bounds == pytest.approx((10, 12.2, 20, 22))
    assert np.isfinite(image).any()


def test_mask_false_is_distinct_from_missing():
    model = Model()
    model.current.role = "mask"
    model.current.values = np.array([[False, True], [False, True]])
    viewer = DatasetExplorer(model)
    try:
        image = viewer.source.data["image"][0]
        assert image[0, 0] == 0
        assert image[0, 1] == 255
        assert np.isnan(image[1, 1])
        assert len(viewer.mapper.palette) == 256
        assert viewer.mapper.low == -0.5 and viewer.mapper.high == 255.5
    finally:
        viewer.close()


def test_reference_error_clears_stale_frame_and_allows_recovery():
    model = Model()

    def set_policy(value):
        model.reference_policy = value
        if value == "common":
            raise ValueError("No common reference points")
        return model.current

    model.set_reference_policy = set_policy
    model.reference_policy = "per_image"
    viewer = DatasetExplorer(model)
    try:
        viewer.reference.value = "common"
        assert not viewer.source.data["image"]
        assert "No common reference" in viewer.status.object
        viewer.reference.value = "per_image"
        assert len(viewer.source.data["image"]) == 1
    finally:
        viewer.close()


def test_cross_backend_literal_label_colors_and_overflow():
    from matplotlib.colors import to_hex
    from faninsar.plotting.viewer.matplotlib import DatasetPlot

    model = Model()
    model.current.role = "labels"
    model.current.values = np.array(
        [[-999, 257, 2**55 + 3], [257, 300, 301]], dtype=np.int64
    )
    model.current.valid_mask = np.ones((2, 3), dtype=bool)
    model.current.clipped_high = True
    mpl_view = DatasetPlot(model, interactive=False)
    viewer = DatasetExplorer(model)
    try:
        mapped = np.asarray(mpl_view.image.get_array())
        for row in range(2):
            for col in range(3):
                slot = int(mapped[row, col])
                assert (
                    to_hex(
                        mpl_view.image.cmap(mpl_view.image.norm(slot)), keep_alpha=True
                    )
                    == viewer.mapper.palette[slot]
                )
        assert "above maximum" in viewer.status.object
        assert str(2**55 + 3) in viewer.hist_source.data["label"]
        assert str(2**55 + 3) in [
            tick.get_text() for tick in mpl_view.hist_colorbar.cbar.ax.get_xticklabels()
        ]
        model.current.values = np.arange(400).reshape(20, 20)
        model.current.valid_mask = np.ones((20, 20), dtype=bool)
        mpl_view._draw_frame(model.current)
        viewer._refresh()
        assert len(viewer.source.data["image"]) == 1
        assert mpl_view.image.get_array().shape == (20, 20)
    finally:
        mpl_view.close()
        viewer.close()


def test_public_timeseries_coordinates_match_centers_for_both_directions():
    from faninsar.timeseries.dataset import TimeSeriesDataset

    for x in ([10.0, 20.0], [20.0, 10.0]):
        for y in ([20.0, 30.0], [30.0, 20.0]):
            ds = TimeSeriesDataset(
                {
                    "cumulative_phase": (
                        ("dates", "y", "x"),
                        np.arange(4.0).reshape(1, 2, 2),
                        {"units": "rad"},
                    )
                },
                coords={"dates": ["2020-01-01"], "x": x, "y": y},
            )
            plot = ds.plot(interactive=False)
            explorer = ds.explore()
            try:
                # Pixel centers must transform to the actual x/y coordinates.
                actual = plot.image.get_transform().transform((0.5, 0.5))
                expected = plot.ax.transData.transform((x[0], y[0]))
                np.testing.assert_allclose(actual, expected)
                image = explorer.source.data["image"][0]
                ex, ey = explorer.source.data["x"][0], explorer.source.data["y"][0]
                dx = explorer.source.data["dw"][0] / image.shape[1]
                dy = explorer.source.data["dh"][0] / image.shape[0]
                col = int(round((x[0] - ex) / dx - 0.5))
                row = int(round((y[0] - ey) / dy - 0.5))
                assert image[row, col] == 0
            finally:
                plot.close()
                explorer.close()


def test_public_rotated_radar_uses_affine_for_both_backends():
    from affine import Affine
    from faninsar.timeseries.dataset import TimeSeriesDataset

    n = 8
    raw = np.arange(n * n, dtype=float).reshape(1, n, n)
    ds = TimeSeriesDataset(
        {"cumulative_phase": (("dates", "y", "x"), raw, {"units": "rad"})},
        coords={"dates": ["2020-01-01"], "x": np.arange(n), "y": np.arange(n)},
        attrs={"transform": (2.0, 0.4, 10.0, 0.2, -3.0, 30.0)},
    )
    plot = ds.plot(interactive=False)
    explorer = ds.explore()
    try:
        frame = plot.model.current
        transform = Affine(*frame.transform)
        point = transform * (2.5, 3.5)
        np.testing.assert_allclose(
            plot.image.get_transform().transform((2.5, 3.5)),
            plot.ax.transData.transform(point),
        )
        image = explorer.source.data["image"][0]
        left, bottom = explorer.source.data["x"][0], explorer.source.data["y"][0]
        dx = explorer.source.data["dw"][0] / image.shape[1]
        dy = explorer.source.data["dh"][0] / image.shape[0]
        for row, col in np.argwhere(np.isfinite(image)):
            x, y = left + (col + 0.5) * dx, bottom + (row + 0.5) * dy
            src_col, src_row = (~transform) * (x, y)
            assert (
                image[row, col]
                == frame.values[int(np.floor(src_row)), int(np.floor(src_col))]
            )
    finally:
        plot.close()
        explorer.close()


def test_palette_selection_and_reverse_are_remembered_per_variable():
    from faninsar.plotting.viewer.matplotlib import DatasetPlot

    model = Model()
    model.variables = ["phase", "other"]

    def choose(name):
        model.variable = name
        model.current.variable = name
        return model.current

    model.set_variable = choose
    mpl_view = DatasetPlot(model, interactive=False)
    viewer = DatasetExplorer(model)
    try:
        mpl_view.set_palette("SCM", "bam", reverse=True)
        viewer.colormap.value = "SCM.bam"
        viewer.reverse.value = True
        viewer._change(model.set_variable, "other")
        mpl_view._apply("set_variable", "other")
        mpl_view.set_palette("matplotlib", "gray")
        viewer.colormap.value = "matplotlib.gray"
        viewer._change(model.set_variable, "phase")
        mpl_view._apply("set_variable", "phase")
        assert viewer.colormap.value == "SCM.bam" and viewer.reverse.value
        assert mpl_view._palette_choices["phase"][1:] == ("SCM", "bam", True)
        assert mpl_view.image.get_cmap().name.startswith("bam")
    finally:
        mpl_view.close()
        viewer.close()


def test_public_resolution_option_and_controls():
    from faninsar.timeseries.dataset import TimeSeriesDataset

    data = np.zeros((1, 1025, 1025), dtype=np.float32)
    ds = TimeSeriesDataset(
        {"cumulative_phase": (("dates", "y", "x"), data, {"units": "rad"})},
        coords={"dates": ["2020-01-01"], "x": np.arange(1025), "y": np.arange(1025)},
    )
    plot = ds.plot(interactive=False)
    explorer = ds.explore(full_resolution=True)
    try:
        assert plot.model.current.sampled
        assert "sampled preview" in plot._overflow.get_text()
        assert not explorer.model.current.sampled
        assert "Full resolution" not in explorer.status.object
        assert not hasattr(explorer, "resolution")
        explorer.model.set_full_resolution(False)
        explorer.comparison.refresh()
        explorer._refresh()
        assert explorer.model.current.sampled
        assert "Sampled preview" in explorer.status.object
        plot._apply("set_full_resolution", True)
        assert not plot.model.current.sampled
        assert "full resolution" not in plot._overflow.get_text()
    finally:
        plot.close()
        explorer.close()


def test_large_integer_categories_have_exact_counts_and_literal_tick_labels():
    model = Model()
    model.current.role = "labels"
    ids = np.array([2**55 + 3, 2**55 + 4, 2**55 + 5, 2**55 + 6], dtype=np.int64)
    model.current.values = ids.reshape(2, 2)
    model.current.valid_mask = np.ones((2, 2), dtype=bool)
    viewer = DatasetExplorer(model)
    try:
        assert len(viewer.source.data["image"]) == 1
        np.testing.assert_array_equal(viewer.hist_source.data["top"], [1, 1, 1, 1])
        assert set(viewer.histogram.xaxis.major_label_overrides.values()) == {
            str(i) for i in ids
        }
    finally:
        viewer.close()


def test_category_histogram_keeps_colliding_ids_separate() -> None:
    """Literal IDs sharing a palette slot retain their separate counts."""
    model = Model()
    model.current.role = "labels"
    model.current.values = np.array([[3, 3], [259, 515]])
    model.current.valid_mask = np.ones((2, 2), dtype=bool)
    viewer = DatasetExplorer(model)
    try:
        bars = viewer.hist_source.data
        np.testing.assert_array_equal(bars["top"], [2, 1, 1])
        assert len(set(bars["left"])) == 3
        assert all(
            0 <= left < right <= 1 for left, right in zip(bars["left"], bars["right"])
        )
        assert set(bars["label"]) == {"3", "259", "515"}
    finally:
        viewer.close()


def test_histogram_failure_does_not_clear_scientific_image(monkeypatch):
    model = Model()
    model.current.values = np.array(
        [[1e300, np.nextafter(1e300, np.inf)], [1e300, 1e300]]
    )
    model.current.valid_mask = np.ones((2, 2), dtype=bool)
    viewer = DatasetExplorer(model)
    try:
        assert len(viewer.source.data["image"]) == 1
        assert sum(viewer.hist_source.data["top"]) == 4

        def fail(*args, **kwargs):
            raise ValueError("synthetic histogram error")

        original_update = viewer.legend.update
        monkeypatch.setattr(viewer.legend, "update", fail)
        viewer._refresh()
        assert len(viewer.source.data["image"]) == 1
        assert not viewer.histogram.visible
        assert "Histogram unavailable" in viewer.status.object
        monkeypatch.setattr(viewer.legend, "update", original_update)
        model.current.valid_mask[:] = False
        viewer._refresh()
        assert viewer.histogram.visible
        assert sum(viewer.hist_source.data["top"]) == 0
        assert len(viewer.source.data["image"]) == 1
        viewer._frame = None
        viewer._refresh_one()
        assert not viewer.histogram.visible
        viewer._frame = model.current
        viewer._refresh_one()
        assert viewer.histogram.visible
    finally:
        viewer.close()


def test_colorbar_endpoint_overflow_indicators_change_without_renderer_growth():
    from faninsar.plotting.viewer.matplotlib import DatasetPlot

    model = Model()
    model.current.clipped_low = False
    model.current.clipped_high = False
    mpl_view = DatasetPlot(model, interactive=False)
    viewer = DatasetExplorer(model)
    try:
        renderers = len(viewer.figure.renderers)
        mpl_axes = len(mpl_view.figure.axes)
        callbacks = len(mpl_view.image.callbacks.callbacks.get("changed", {}))
        bars = len(mpl_view.hist_colorbar.hist._histogram_patches)
        for low, high in [
            (True, False),
            (False, True),
            (True, True),
            (False, False),
        ] * 5:
            model.current.clipped_low, model.current.clipped_high = low, high
            mpl_view._draw_frame(model.current)
            viewer._refresh()
            labels = " ".join(
                t.get_text() for t in mpl_view.hist_colorbar.cbar.ax.get_xticklabels()
            )
            bokeh_labels = " ".join(
                viewer.histogram.xaxis.major_label_overrides.values()
            )
            assert "▼" not in labels and "▲" not in labels
            assert len(mpl_view.hist_colorbar.cbar._extend_patches) == int(low) + int(
                high
            )
            assert ("≤" in bokeh_labels) == low
            assert ("≥" in bokeh_labels) == high
            assert len(viewer.figure.renderers) == renderers
            assert len(mpl_view.figure.axes) == mpl_axes
            assert (
                len(mpl_view.image.callbacks.callbacks.get("changed", {})) == callbacks
            )
            assert len(mpl_view.hist_colorbar.hist._histogram_patches) == bars
    finally:
        mpl_view.close()
        viewer.close()


def _public_multilook_inventory(tmp_path, *, extra_pair=False):
    """Create two committed grids with distinct native samples and support."""
    from faninsar.io.storage.ifg_store import write_ifg_artifact
    from tests.stack.test_indexed_stack import _stack_with_ifg

    stack = _stack_with_ifg(tmp_path)
    reference = stack.reference_scene
    secondary = stack._scene_provider()._raw_stores()["20240113"]
    write_ifg_artifact(
        stack.config.work_dir / "ifg" / "ml_2x2" / "20240101_20240113",
        pair=("20240101", "20240113"),
        looks=(2, 2),
        grid_identity=reference.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={
            "primary": reference.write_id,
            "secondary": secondary.write_id,
        },
        complex_ifg=np.full((6, 8), 2, dtype=np.complex64),
        valid_mask=np.ones((6, 8), dtype=bool),
    )
    if extra_pair:
        from faninsar import Pairs
        from faninsar.io.storage.scene_store import write_scene
        from faninsar.stack.catalog import SceneCatalog
        from tests.stack.test_indexed_stack import _S1LocalStack

        day = "20240125"
        safe = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000.SAFE"
        safe.mkdir()
        third = write_scene(
            stack.config.work_dir / "coreg" / day,
            date_id=day,
            reference_id="20240101",
            domain="radar",
            grid_shape=(12, 16),
            units=[
                {
                    "tag": "f0_IW1_b0",
                    "payload": np.ones((12, 16), np.complex64),
                    "row_origin": 0,
                    "col_origin": 0,
                }
            ],
            inputs={"reference": reference.write_id},
        )
        write_ifg_artifact(
            stack.config.work_dir / "ifg" / "ml_1x1" / "20240113_20240125",
            pair=("20240113", "20240125"),
            looks=(1, 1),
            grid_identity=reference.grid_identity,
            filter_name="none",
            filter_parameters={},
            source_manifest_digests={
                "primary": secondary.write_id,
                "secondary": third.write_id,
            },
            complex_ifg=np.full((12, 16), np.exp(1.1j), dtype=np.complex64),
            valid_mask=np.ones((12, 16), dtype=bool),
        )
        stack = _S1LocalStack(
            catalog=SceneCatalog.from_paths(sorted(tmp_path.glob("*.SAFE"))),
            config=stack.config,
            pairs=Pairs.from_names(["20240101_20240113", "20240113_20240125"]),
            misreg_pairs=Pairs.from_names([]),
            reference="20240101",
        )
    return stack.interferograms


def test_public_multilook_titles_show_observation_and_variable(tmp_path):
    """Both viewers keep grid metadata out of the figure title."""
    inventory = _public_multilook_inventory(tmp_path)
    explorer = inventory.explore(ref_points=None)
    try:
        assert explorer.model.current.values.shape == (12, 16)
        assert explorer.figure.title.text == "Wrapped phase | 2024-01-01 to 2024-01-13"
    finally:
        explorer.close()
    plot = inventory.plot(ref_points=None, interactive=False)
    try:
        assert plot.model.current.values.shape == (12, 16)
        assert plot.ax.get_title() == "Wrapped phase | 2024-01-01 to 2024-01-13"
    finally:
        plot.close()
    reordered = inventory.isel(looks=[1, 0])
    plot = reordered.plot(ref_points=None, interactive=False)
    try:
        assert plot.model.current.values.shape == (6, 8)
        np.testing.assert_allclose(plot.model.current.values, 0)
    finally:
        plot.close()
    titles = []
    for looks, shape in (((1, 1), (12, 16)), ((2, 2), (6, 8))):
        leaf = inventory.sel(looks=looks)
        plot = leaf.plot(ref_points=None, interactive=False)
        explorer = leaf.explore(ref_points=None)
        try:
            assert plot.model.current.values.shape == shape
            np.testing.assert_array_equal(
                plot.model.current.values, explorer.model.current.values
            )
            title = plot.model.current.title
            assert title == "Wrapped phase | 2024-01-01 to 2024-01-13"
            assert plot.ax.get_title() == title
            assert explorer.figure.title.text == title
            titles.append(title)
        finally:
            plot.close()
            explorer.close()
    assert titles[0] == titles[1]


def test_public_multilook_first_and_scoped_selection_for_both_viewers(tmp_path):
    """Both entry points honor the selected inventory order and scope."""
    inventory = _public_multilook_inventory(tmp_path)
    for selected, shape in (
        (inventory.isel(looks=[1, 0]), (6, 8)),
        (inventory.sel(looks=[(2, 2)]), (6, 8)),
    ):
        plot = selected.plot(ref_points=None, interactive=False)
        explorer = selected.explore(ref_points=None)
        try:
            assert plot.model.current.values.shape == shape
            assert explorer.model.current.values.shape == shape
            np.testing.assert_array_equal(
                plot.model.current.values, explorer.model.current.values
            )
            if len(selected.coords["looks"]) == 1:
                assert list(explorer._views[0].looks.options.values()) == [(2, 2)]
        finally:
            plot.close()
            explorer.close()


def test_public_multilook_explorer_panels_are_independent_and_lazy(
    tmp_path, monkeypatch
):
    """Each panel uses its native grid and a pending selection reads no pixels."""
    from faninsar.interferograms.layers import ProductLayer

    inventory = _public_multilook_inventory(tmp_path)
    reads = []
    original_read = ProductLayer.read

    def record_read(layer, *args, **kwargs):
        reads.append(layer)
        return original_read(layer, *args, **kwargs)

    monkeypatch.setattr(ProductLayer, "read", record_read)
    explorer = inventory.explore(variable="wrapped_phase", ref_points=None)
    try:
        left = explorer._views[0]
        assert left.controls.objects.index(
            left.looks
        ) + 1 == left.controls.objects.index(left.variable)
        first_look = left.looks.value
        first_frame = explorer.comparison.panels[0].frame
        first_image = np.asarray(left.source.data["image"][0]).copy()
        assert first_frame.values.shape == (12, 16)
        assert not first_frame.valid_mask[0, 0]
        np.testing.assert_allclose(first_frame.values[1:, :], 0.7, rtol=1e-5)
        reads.clear()
        explorer._add_panel()
        right = explorer._views[1]
        assert reads == []
        assert not right.source.data["image"]
        second_look = next(
            value for value in right.looks.options.values() if value != first_look
        )
        right.looks.value = second_look
        assert reads == []
        assert not right.source.data["image"]
        right.variable.value = left.variable.value
        second_frame = explorer.comparison.panels[1].frame
        assert second_frame.values.shape == (6, 8)
        assert second_frame.valid_mask.all()
        np.testing.assert_allclose(second_frame.values, 0)
        np.testing.assert_allclose(right.source.data["image"][0], 0)
        np.testing.assert_array_equal(left.source.data["image"][0], first_image)
        assert first_frame.title == second_frame.title
        assert left.figure.x_range is not right.figure.x_range
        left.looks.value = second_look
        assert left.figure.x_range is right.figure.x_range
        assert explorer.comparison.panels[0].frame.values.shape == (6, 8)
        left.looks.value = first_look
        np.testing.assert_array_equal(left.source.data["image"][0], first_image)
        assert right.looks.value == second_look
    finally:
        explorer.close()


def test_public_multilook_explorer_initial_missing_variable_recovers(
    tmp_path, monkeypatch
):
    """A missing first-grid variable can recover without an initial raster read."""
    from faninsar.interferograms.layers import ProductLayer

    inventory = _public_multilook_inventory(tmp_path).isel(looks=[1, 0])
    reads = []
    original_read = ProductLayer.read

    def record_read(layer, *args, **kwargs):
        reads.append(layer)
        return original_read(layer, *args, **kwargs)

    monkeypatch.setattr(ProductLayer, "read", record_read)
    explorer = inventory.explore(variable="coherence", ref_points=None)
    try:
        view = explorer._views[0]
        assert reads == []
        assert explorer.comparison.panels[0].variable == "coherence"
        assert explorer.comparison.panels[0].error
        assert not view.source.data["image"]
        other_look = next(
            value for value in view.looks.options.values() if value != view.looks.value
        )
        view.looks.value = other_look
        frame = explorer.comparison.panels[0].frame
        assert frame.variable == "coherence"
        np.testing.assert_allclose(frame.values[1:, :], 0.5)
        assert view.variable.value == ("coherence", None)
    finally:
        explorer.close()


def test_public_multilook_explorer_missing_pair_preserves_duplicate_position(tmp_path):
    """Missing pairs remain local while duplicate observation positions survive."""
    inventory = _public_multilook_inventory(tmp_path, extra_pair=True).isel(
        pairs=[1, 0, 1]
    )
    explorer = inventory.explore(variable="wrapped_phase", ref_points=None)
    try:
        view = explorer._views[0]
        first_look = view.looks.value
        other_look = next(
            value for value in view.looks.options.values() if value != first_look
        )
        assert explorer.comparison.observation_index == 0
        np.testing.assert_allclose(
            explorer.comparison.panels[0].frame.values, 1.1, rtol=1e-5
        )
        view.looks.value = other_look
        assert explorer.comparison.observation_index == 0
        assert explorer.comparison.panels[0].error
        explorer.observation.value = 1
        assert explorer.comparison.panels[0].frame.values.shape == (6, 8)
        explorer.observation.value = 2
        assert explorer.comparison.observation_index == 2
        assert explorer.comparison.panels[0].error
        view.looks.value = first_look
        assert explorer.comparison.observation_index == 2
        np.testing.assert_allclose(
            explorer.comparison.panels[0].frame.values, 1.1, rtol=1e-5
        )
    finally:
        explorer.close()


def test_public_multilook_notebook_panels_select_native_grids(tmp_path, monkeypatch):
    """Panel look controls keep native frames independent and pending panels lazy."""
    import IPython.display

    from faninsar.interferograms.layers import ProductLayer
    from faninsar.plotting.viewer import matplotlib as viewer

    inventory = _public_multilook_inventory(tmp_path)
    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *args: None)
    reads = []
    original_read = ProductLayer.read

    def record_read(layer, *args, **kwargs):
        reads.append(layer)
        return original_read(layer, *args, **kwargs)

    monkeypatch.setattr(ProductLayer, "read", record_read)
    plot = inventory.plot(variable="wrapped_phase", ref_points=None, interactive=True)
    try:
        left = plot._panel_controls[0]
        assert left["selector"].children.index(left["looks"]) < left[
            "selector"
        ].children.index(left["variable"])
        first_look = left["looks"].value
        first_image = plot.images[0].get_array().copy()
        assert first_image.shape == (12, 16)
        np.testing.assert_allclose(first_image[1:, :], 0.7, rtol=1e-5)
        reads.clear()
        plot._add_variable.click()
        right = plot._panel_controls[1]
        assert plot.images[1] is None
        assert reads == []
        look_values = [value for _, value in right["looks"].options]
        second_look = next(value for value in look_values if value != first_look)
        right["looks"].value = second_look
        assert plot.images[1] is None
        assert reads == []
        right["variable"].value = left["variable"].value
        assert plot.images[1].get_array().shape == (6, 8)
        np.testing.assert_allclose(plot.images[1].get_array(), 0)
        np.testing.assert_array_equal(plot.images[0].get_array(), first_image)
        assert (
            plot._comparison.panels[0].frame.title
            == plot._comparison.panels[1].frame.title
        )
        assert not plot._comparison.panels[0].frame.valid_mask[0, 0]
        assert plot._comparison.panels[1].frame.valid_mask.all()
        left["looks"].value = second_look
        assert plot.images[0].get_array().shape == (6, 8)
        assert plot.images[1].get_array().shape == (6, 8)
        left["looks"].value = first_look
        np.testing.assert_array_equal(plot.images[0].get_array(), first_image)
        assert right["looks"].value == second_look
    finally:
        plot.close()


def test_public_multilook_missing_variable_recovers(tmp_path, monkeypatch):
    """An unavailable grid clears only its panel and restores it on return."""
    import IPython.display

    from faninsar.plotting.viewer import matplotlib as viewer

    inventory = _public_multilook_inventory(tmp_path)
    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *args: None)
    plot = inventory.plot(variable="coherence", ref_points=None, interactive=True)
    try:
        controls = plot._panel_controls[0]
        first_look = controls["looks"].value
        other_look = next(
            value for _, value in controls["looks"].options if value != first_look
        )
        assert plot.images[0] is not None
        controls["looks"].value = other_look
        assert plot.images[0] is None
        assert plot._comparison.panels[0].error
        assert controls["variable"].options
        controls["looks"].value = first_look
        assert plot.images[0] is not None
        np.testing.assert_allclose(plot.images[0].get_array()[1:, :], 0.5)
    finally:
        plot.close()


def test_public_multilook_initial_missing_variable_recovers(tmp_path, monkeypatch):
    """An initial unavailable variable stays selected without reading a raster."""
    import IPython.display

    from faninsar.interferograms.layers import ProductLayer
    from faninsar.plotting.viewer import matplotlib as viewer

    inventory = _public_multilook_inventory(tmp_path).isel(looks=[1, 0])
    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *args: None)
    reads = []
    original_read = ProductLayer.read

    def record_read(layer, *args, **kwargs):
        reads.append(layer)
        return original_read(layer, *args, **kwargs)

    monkeypatch.setattr(ProductLayer, "read", record_read)
    plot = inventory.plot(variable="coherence", ref_points=None, interactive=True)
    try:
        controls = plot._panel_controls[0]
        assert reads == []
        assert plot.images[0] is None
        assert plot._comparison.panels[0].variable == "coherence"
        assert "unavailable" in plot.axes[0].get_title()
        assert controls["variable"].options
        controls["looks"].value = controls["looks"].options[1][1]
        assert plot.images[0] is not None
        assert plot._comparison.panels[0].variable == "coherence"
        np.testing.assert_allclose(plot.images[0].get_array()[1:, :], 0.5)
        assert controls["variable"].value == ("coherence", None)
    finally:
        plot.close()
    with pytest.raises(ValueError, match="Unknown gridded variable"):
        inventory.plot(variable="not_a_variable", ref_points=None)
    with pytest.raises(ValueError, match="Unknown gridded variable"):
        inventory.sel(looks=(2, 2)).plot(variable="coherence", ref_points=None)
    plot = inventory.plot(variable="coherence", ref_points=None, interactive=False)
    try:
        assert plot.images[0] is None
        assert "unavailable" in plot.axes[0].get_title()
    finally:
        plot.close()


def test_public_multilook_missing_pair_duplicate_navigation(tmp_path, monkeypatch):
    """Repeated pair labels keep their positions across unavailable native grids."""
    import IPython.display

    from faninsar.plotting.viewer import matplotlib as viewer

    inventory = _public_multilook_inventory(tmp_path, extra_pair=True).isel(
        pairs=[1, 0, 1]
    )
    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *args: None)
    plot = inventory.plot(variable="wrapped_phase", ref_points=None, interactive=True)
    try:
        controls = plot._panel_controls[0]
        first_look = controls["looks"].value
        other_look = next(
            value for _, value in controls["looks"].options if value != first_look
        )
        assert plot._navigation_model.observation_index == 0
        np.testing.assert_allclose(plot.images[0].get_array(), 1.1, rtol=1e-5)
        controls["looks"].value = other_look
        assert plot._navigation_model.observation_index == 0
        assert plot.images[0] is None
        assert plot._comparison.panels[0].error
        assert controls["variable"].options
        plot._observation_widget.value = 1
        assert plot._navigation_model.observation_index == 1
        assert plot.images[0].get_array().shape == (6, 8)
        np.testing.assert_allclose(plot.images[0].get_array(), 0)
        plot._observation_widget.value = 2
        assert plot._navigation_model.observation_index == 2
        assert plot.images[0] is None
        controls["looks"].value = first_look
        assert plot._navigation_model.observation_index == 2
        np.testing.assert_allclose(plot.images[0].get_array(), 1.1, rtol=1e-5)
    finally:
        plot.close()


def test_public_complex_pair_controls_reuse_selected_buffer():
    """Pair rendering and widget changes use shared projected scientific state."""
    import dask.array as da
    from dask import delayed
    from faninsar.timeseries.dataset import TimeSeriesDataset

    reads = []
    values = np.array([[[3 + 4j, 1j], [1 - 2j, 0j]]])

    @delayed
    def read():
        reads.append(1)
        return values

    data = da.from_delayed(read(), shape=values.shape, dtype=values.dtype)
    dataset = TimeSeriesDataset(
        {"custom": (("dates", "y", "x"), data)},
        coords={"dates": [1], "y": [1, 0], "x": [0, 1]},
    )
    viewer = dataset.explore(
        variable="custom",
        component="amplitude_phase",
        ref_points=None,
        cmap="gray",
        width=480,
        height=360,
    )
    try:
        first, second = viewer._views
        np.testing.assert_allclose(
            viewer.comparison.panels[0].frame.values, np.abs(values[0])
        )
        np.testing.assert_allclose(
            viewer.comparison.panels[1].frame.values, np.angle(values[0])
        )
        assert first.mapper.palette == second.mapper.palette
        assert first.figure.x_range is second.figure.x_range
        assert first.figure.y_range is second.figure.y_range
        assert first.figure.width == 480 and first.figure.height == 360
        assert len(first.source.data["image"]) == len(second.source.data["image"]) == 1
        assert sum(first.hist_source.data["top"]) == 4
        initial_reads = len(reads)
        second.colormap.value = "matplotlib.viridis"
        second.reverse.value = True
        first.variable.value = ("custom", "real")
        second.variable.value = ("custom", "imag")
        np.testing.assert_allclose(
            viewer.comparison.panels[0].frame.values, values[0].real
        )
        np.testing.assert_allclose(
            viewer.comparison.panels[1].frame.values, values[0].imag
        )
        assert (first.mapper.low, first.mapper.high) == (
            second.mapper.low,
            second.mapper.high,
        )
        first.minimum.value, first.maximum.value = -2, 4
        first.apply_limits.clicks += 1
        assert (
            (first.mapper.low, first.mapper.high)
            == (second.mapper.low, second.mapper.high)
            == (-4, 4)
        )
        first.variable.value = ("custom", "amplitude")
        second.variable.value = ("custom", "phase")
        assert second.colormap.value == "matplotlib.viridis"
        assert second.reverse.value
        assert len(reads) == initial_reads
        viewer.width.value = 500
        assert first.figure.width == second.figure.width == 500
        assert not hasattr(viewer, "resolution")
        assert viewer._active_tab == 0
        assert [content.visible for content in viewer._tab_contents] == [
            True,
            False,
            False,
            False,
        ]
    finally:
        viewer.close()
    assert not viewer._watchers


def test_colormap_control_exposes_all_choices_with_a_default() -> None:
    """The browser receives a dropdown with choices beyond the current palette."""
    from bokeh.models import Select
    from panel.widgets import Select as PanelSelect

    viewer = DatasetExplorer(Model())
    try:
        widget = viewer.colormap
        assert isinstance(widget, PanelSelect)
        rendered = widget.get_root()
        assert isinstance(rendered, Select)
        assert rendered.value == "matplotlib.twilight"
        assert "matplotlib.viridis" in rendered.options
        assert len(rendered.options) > 2
    finally:
        viewer.close()


def test_palette_filters_and_export_options(monkeypatch, tmp_path):
    """Downloads use detached plot copies and leave the live document intact."""
    import io
    import sys

    from bokeh.document import Document
    from bokeh.io import export
    from PIL import Image

    from faninsar.plotting.colormaps.picker import catalog

    viewer = DatasetExplorer(Model())
    try:
        viewer.family.value = "matplotlib"
        category = next(
            entry.category
            for entry in catalog()
            if entry.family == "matplotlib" and entry.name == "viridis"
        )
        viewer.category.value = category
        viewer.search.value = "viridis"
        expected = {
            f"{entry.family}.{entry.name}"
            for entry in catalog(
                family="matplotlib", category=category, query="viridis"
            )
        }
        assert expected
        assert expected <= set(viewer.colormap.options)
        assert not hasattr(viewer, "export_path")
        document = Document()
        document.add_root(viewer.panel.get_root(document))
        original = viewer.figure
        assert original.document is document
        calls = []

        def screenshot(obj, **kwargs):
            calls.append((obj, kwargs))
            return Image.new("RGBA", (4, 3), (255, 0, 0, 255))

        monkeypatch.setitem(sys.modules, "selenium", SimpleNamespace())
        monkeypatch.setattr(export, "get_screenshot_as_png", screenshot)
        viewer.export_scale.value = 2
        payload = viewer.export_download.callback()
        assert isinstance(payload, io.BytesIO)
        assert Image.open(payload).size == (4, 3)
        layout, options = calls[-1]
        exported_figure, exported_histogram = layout.children[0].children
        assert exported_figure is not original
        assert exported_figure.toolbar.styles["visibility"] == "hidden"
        assert exported_figure.sizing_mode == exported_histogram.sizing_mode == "fixed"
        assert exported_figure.width == exported_histogram.width == viewer.width.value
        assert exported_figure.height == viewer.height.value
        assert original.sizing_mode == viewer.histogram.sizing_mode == "fixed"
        assert original.toolbar_location is not None
        assert original.document is document
        viewer.timeline.value = 1
        assert viewer.model.observation_index == 1
        assert options["scale_factor"] == 2
        assert viewer.export_download.filename == "faninsar-explorer.png"
        destination = tmp_path / "view.png"
        assert viewer.export_png(destination, scale_factor=2) == str(destination)
        assert Image.open(destination).size == (4, 3)
        assert original.document is document
        for invalid in (None, "bad", 0, -1, float("nan"), float("inf")):
            with pytest.raises(ValueError, match="finite and positive"):
                viewer.export_png(destination, scale_factor=invalid)
        viewer.export_scale.value = None
        assert viewer.export_download.disabled
        viewer.export_scale.value = 1
        assert not viewer.export_download.disabled
        viewer.width.value = None
        assert viewer.export_download.disabled
        viewer.timeline.value = 0
        assert viewer.model.observation_index == 0
        with pytest.raises(ValueError, match="Figure dimensions"):
            viewer.export_png(destination)
        viewer.width.value = 650
        assert not viewer.export_download.disabled
    finally:
        viewer.close()


def test_iq_defaults_match_signed_matplotlib_palette():
    """Both explorer projections use the same signed palette as Matplotlib."""
    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.colormaps.picker import sample_palette
    from faninsar.plotting.viewer.model import FrameModel

    values = np.arange(12).reshape(3, 4) + 1j * np.arange(12).reshape(3, 4)
    ds = SceneDataset({"slc": (("y", "x"), values)})
    viewer = DatasetExplorer(FrameModel(ds, variable="slc", component="iq"))
    try:
        expected = sample_palette("matplotlib", "RdBu_r")
        assert all(view.mapper.palette == expected for view in viewer._views)
    finally:
        viewer.close()


def test_zoom_survives_display_changes_and_resets_for_new_extent():
    """Bokeh retains user ranges for the same grid and resets for new geometry."""
    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer.model import FrameModel

    values = np.arange(30).reshape(5, 6) + 1j * np.arange(30).reshape(5, 6)
    model = FrameModel(SceneDataset({"slc": (("y", "x"), values)}), variable="slc")
    viewer = DatasetExplorer(model)
    try:
        viewer.figure.x_range.start, viewer.figure.x_range.end = 1, 3
        viewer.figure.y_range.start, viewer.figure.y_range.end = 1, 4
        for component in ("iq", "real", "amplitude_phase"):
            viewer.variable.value = ("slc", component)
            viewer.colormap.value = "matplotlib.plasma"
            assert (viewer.figure.x_range.start, viewer.figure.x_range.end) == (1, 3)
            assert (viewer.figure.y_range.start, viewer.figure.y_range.end) == (1, 4)
        from dataclasses import replace

        model.frames = tuple(
            replace(frame, extent=(10, 16, 20, 25), transform=None)
            for frame in model.frames
        )
        viewer.comparison.panels[0].frame = model.frames[0]
        viewer._refresh()
        assert (viewer.figure.x_range.start, viewer.figure.x_range.end) == (10, 16)
    finally:
        viewer.close()


def test_variable_select_offers_complex_projections_and_independent_rasters():
    """Each independent source remains accessible with unambiguous choices."""
    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer.model import FrameModel

    values = np.ones((2, 2), dtype=complex) * (3 + 4j)
    dataset = SceneDataset(
        {
            "slc": (("y", "x"), values),
            "other": (("y", "x"), values * 2),
            "phase": (("y", "x"), np.ones((2, 2))),
            "wrapped_phase": (("y", "x"), np.full((2, 2), 2.0)),
        }
    )
    viewer = DatasetExplorer(FrameModel(dataset, variable="slc", component="iq"))
    try:
        assert viewer.variable.value == ("slc", "real")
        assert viewer.variable.visible
        assert viewer.variable.options["Phase (slc)"] == ("slc", "phase")
        assert viewer.variable.options["Phase (other)"] == ("other", "phase")
        assert viewer.variable.options["phase"] == ("phase", None)
        assert viewer.variable.options["wrapped_phase"] == ("wrapped_phase", None)
        viewer.variable.value = ("wrapped_phase", None)
        np.testing.assert_allclose(viewer.model.current.values, 2)
        viewer.variable.value = ("other", "amplitude")
        np.testing.assert_allclose(viewer.model.current.values, 10)
    finally:
        viewer.close()


def test_complex_default_shows_one_panel_without_redundant_auto():
    """The automatic complex display starts with one amplitude panel."""
    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer.model import FrameModel

    dataset = SceneDataset({"slc": (("y", "x"), np.ones((2, 2), dtype=complex))})
    viewer = DatasetExplorer(FrameModel(dataset))
    try:
        assert len(viewer._views) == 1
        assert viewer.variable.value == ("slc", "amplitude")
        assert set(viewer.variable.options) == {
            "Amplitude",
            "Phase",
            "Real (I)",
            "Imaginary (Q)",
        }
    finally:
        viewer.close()


def test_independent_phase_with_component_remains_selected():
    """An irrelevant component does not redirect a real raster to an SLC."""
    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer.model import FrameModel

    dataset = SceneDataset(
        {
            "slc": (("y", "x"), np.ones((2, 2), dtype=complex)),
            "phase": (("y", "x"), np.full((2, 2), 4.0)),
        }
    )
    viewer = DatasetExplorer(FrameModel(dataset, variable="phase", component="iq"))
    try:
        assert viewer.variable.value == ("phase", None)
        np.testing.assert_allclose(viewer.model.current.values, 4)
    finally:
        viewer.close()


def test_variable_select_for_single_real_raster_has_no_projections():
    """The sole real variable is visible and has no complex options."""
    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer.model import FrameModel

    dataset = SceneDataset({"phase": (("y", "x"), np.ones((2, 2)))})
    viewer = DatasetExplorer(FrameModel(dataset))
    try:
        assert viewer.variable.visible
        assert viewer.variable.options == {"phase": ("phase", None)}
    finally:
        viewer.close()


def test_source_backed_scene_aliases_keep_one_choice_after_burst_merge(tmp_path):
    """Source-derived scene aliases share one stable projection choice."""
    from tests.interferograms.test_indexed_burst_regressions import _scene_stack

    scene = _scene_stack(tmp_path).scenes.default
    viewer = scene.explore(variable="phase", ref_points=None)
    try:
        assert viewer.model.variable == "phase"
        assert viewer.variable.value == ("phase", None)
        choices = dict(viewer.variable.options)
        assert choices["Phase"] == ("phase", None)
        assert choices["Amplitude"] == ("slc", "amplitude")
        assert "phase" not in choices
        assert "amplitude" not in choices
        viewer.colormap.value = "matplotlib.plasma"
        viewer.minimum.value, viewer.maximum.value = -1, 1
        viewer.apply_limits.clicks += 1
        viewer.variable.value = ("slc", "real")
        assert viewer.model.variable == "slc"
        assert viewer.variable.options == choices
        viewer.variable.value = ("phase", None)
        assert viewer.model.variable == "phase"
        assert viewer.colormap.value == "matplotlib.plasma"
        assert (viewer.model.current.vmin, viewer.model.current.vmax) == (-1, 1)
        assert viewer.variable.options == choices
    finally:
        viewer.close()
