"""Regression tests for independently configured explorer panels."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("panel")

from faninsar.plotting.viewer.explorer import DatasetExplorer
from faninsar.plotting.viewer.model import FrameModel
from faninsar.timeseries.dataset import TimeSeriesDataset


def _dataset() -> TimeSeriesDataset:
    """Return distinct variables and observations on the same grid."""
    return TimeSeriesDataset(
        {
            "phase": (("dates", "y", "x"), np.arange(12).reshape(2, 2, 3)),
            "coherence": (("dates", "y", "x"), np.arange(12).reshape(2, 2, 3) + 20),
        },
        coords={"dates": [1, 2], "y": [0, 1], "x": [0, 1, 2]},
    )


def test_comparison_panels_share_navigation_and_link_ranges() -> None:
    """Adding and removing panels preserves independent variables and shared time."""
    viewer = DatasetExplorer(FrameModel(_dataset(), variable="phase", ref_points=None))
    try:
        assert len(viewer._views) == 1
        viewer.add_panel.clicks += 1
        viewer._views[-1].variable.value = ("phase", None)
        viewer.add_panel.clicks += 1
        viewer._views[-1].variable.value = ("phase", None)
        assert len(viewer._views) == 3
        first, second, third = viewer._views
        second.variable.value = ("coherence", None)
        assert first.variable.value == third.variable.value == ("phase", None)
        assert second.figure.x_range is first.figure.x_range
        assert third.figure.y_range is first.figure.y_range
        first.figure.x_range.start, first.figure.x_range.end = 0.5, 1.5
        assert (second.figure.x_range.start, second.figure.x_range.end) == (0.5, 1.5)
        viewer.observation.value = 1
        assert viewer.timeline.value == viewer.model.observation_index == 1
        np.testing.assert_array_equal(
            first.source.data["image"][0], np.arange(6, 12).reshape(2, 3)
        )
        np.testing.assert_array_equal(
            second.source.data["image"][0], np.arange(26, 32).reshape(2, 3)
        )
        viewer.timeline.value = 0
        assert viewer.observation.value == viewer.model.observation_index == 0
        second.remove.clicks += 1
        assert len(viewer._views) == 2
        assert viewer._views == [first, third]
        assert first.variable.value == third.variable.value == ("phase", None)
        first.remove.clicks += 1
        assert viewer._views == [third]
        assert (third.figure.x_range.start, third.figure.x_range.end) == (0.5, 1.5)
        assert not third.remove.visible
        viewer.add_panel.clicks += 1
        viewer._views[-1].variable.value = ("coherence", None)
        assert viewer._views[1].figure.x_range is third.figure.x_range
    finally:
        viewer.close()


def test_comparison_palette_is_independent() -> None:
    """Choosing a palette for one panel does not alter its neighbor."""
    viewer = DatasetExplorer(FrameModel(_dataset(), variable="phase", ref_points=None))
    try:
        viewer.add_panel.clicks += 1
        viewer._views[-1].variable.value = ("phase", None)
        first, second = viewer._views
        first_palette = list(first.mapper.palette)
        second.colormap.value = "matplotlib.plasma"
        assert first.mapper.palette == first_palette
        assert second.mapper.palette != first_palette
    finally:
        viewer.close()


def test_iq_preset_shares_limits_and_reuses_complex_pixels() -> None:
    """I/Q panels share one symmetric scale without rereading their source."""
    import dask.array as da

    class Source:
        shape = (1, 1, 3)
        ndim = 3
        dtype = np.dtype("complex64")

        def __init__(self) -> None:
            self.reads = 0

        def __getitem__(self, key: tuple[slice, ...]) -> np.ndarray:
            self.reads += 1
            return np.array([[[1 + 4j, 2 - 3j, 5 + 1j]]], dtype=self.dtype)[key]

    source = Source()
    values = da.from_array(
        source,
        chunks=(1, 1, 3),
        asarray=False,
        meta=np.empty((0, 0, 0), dtype="complex64"),
    )
    dataset = TimeSeriesDataset(
        {"signal": (("dates", "y", "x"), values)}, coords={"dates": [1]}
    )
    viewer = DatasetExplorer(
        FrameModel(dataset, variable="signal", component="real", ref_points=None)
    )
    try:
        reads = source.reads
        viewer.add_panel.clicks += 1
        viewer._views[-1].variable.value = ("preset", "signal", "iq")
        real, imaginary = viewer._views[-2:]
        assert real.variable.value == ("signal", "real")
        assert imaginary.variable.value == ("signal", "imag")
        assert (real.mapper.low, real.mapper.high) == (
            imaginary.mapper.low,
            imaginary.mapper.high,
        )
        assert real.mapper.low == -real.mapper.high
        real.minimum.value, real.maximum.value = -2, 3
        real.apply_limits.clicks += 1
        assert (
            (real.mapper.low, real.mapper.high)
            == (imaginary.mapper.low, imaginary.mapper.high)
            == (-3, 3)
        )
        assert source.reads == reads
    finally:
        viewer.close()


def test_missing_observation_clears_only_its_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unavailable data clears its raster while another panel remains current."""
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset

    def availability(_self: SceneDataset, variable: str) -> xr.DataArray:
        return xr.DataArray([True, variable == "phase"], dims="dates")

    monkeypatch.setattr(SceneDataset, "available", availability)
    dataset = SceneDataset(_dataset())
    viewer = DatasetExplorer(FrameModel(dataset, variable="phase", ref_points=None))
    try:
        viewer.add_panel.clicks += 1
        viewer._views[-1].variable.value = ("phase", None)
        first, second = viewer._views
        second.variable.value = ("coherence", None)
        assert second.source.data["image"]
        viewer.timeline.value = 1
        assert first.source.data["image"]
        assert not second.source.data["image"]
        viewer.timeline.value = 0
        assert second.source.data["image"]
    finally:
        viewer.close()


def test_duplicate_scalar_panels_have_independent_limits() -> None:
    """Repeated selections can be scaled independently."""
    viewer = DatasetExplorer(FrameModel(_dataset(), variable="phase", ref_points=None))
    try:
        viewer.opacity.value = 0.4
        viewer.add_panel.clicks += 1
        viewer._views[-1].variable.value = ("phase", None)
        first, second = viewer._views
        assert second.figure.renderers[0].glyph.global_alpha == 0.4
        old_limits = (second.mapper.low, second.mapper.high)
        first.minimum.value, first.maximum.value = -10, 10
        first.apply_limits.clicks += 1
        assert (first.mapper.low, first.mapper.high) == (-10, 10)
        assert (second.mapper.low, second.mapper.high) == old_limits
        removed_watchers = list(first.watchers)
        first.remove.clicks += 1
        assert all(watcher not in viewer._watchers for watcher in removed_watchers)
    finally:
        viewer.close()


def test_explicit_iq_on_real_variable_remains_single_panel() -> None:
    """A real raster ignores an inapplicable pair component."""
    viewer = DatasetExplorer(
        FrameModel(_dataset(), variable="phase", component="iq", ref_points=None)
    )
    try:
        assert len(viewer._views) == 1
        assert viewer.variable.value == ("phase", None)
    finally:
        viewer.close()


def test_pending_panel_is_visible_and_does_not_read_until_selected() -> None:
    """Adding and removing a blank panel must not trigger raster reads."""
    import dask.array as da

    class Source:
        shape = (1, 1, 3)
        ndim = 3
        dtype = np.dtype("float32")

        def __init__(self) -> None:
            self.reads = 0

        def __getitem__(self, key: tuple[slice, ...]) -> np.ndarray:
            self.reads += 1
            return np.array([[[1, 2, 3]]], dtype=self.dtype)[key]

    source = Source()
    values = da.from_array(
        source,
        chunks=(1, 1, 3),
        asarray=False,
        meta=np.empty((0, 0, 0), dtype="float32"),
    )
    dataset = TimeSeriesDataset(
        {"signal": (("dates", "y", "x"), values)}, coords={"dates": [1]}
    )
    viewer = DatasetExplorer(FrameModel(dataset, variable="signal", ref_points=None))
    try:
        first = viewer._views[0]
        reads = source.reads
        viewer.add_panel.clicks += 1
        assert len(viewer._views) == len(viewer.comparison.panels) == 2
        blank = viewer._views[1]
        assert blank.variable.value is None
        assert viewer.comparison.panels[1].frame is None
        assert not blank.source.data["image"]
        assert blank.canvas in viewer._panel_grid.objects
        assert source.reads == reads
        blank.remove.clicks += 1
        assert viewer._views == [first]
        assert source.reads == reads

        viewer.add_panel.clicks += 1
        viewer._views[1].variable.value = ("signal", None)
        assert viewer.comparison.panels[1].frame is not None
        assert viewer._views[1].source.data["image"]
    finally:
        viewer.close()


def test_layout_arranges_panels_and_preserves_state_on_resize() -> None:
    """Horizontal and vertical arrangements retain their configured rasters."""
    viewer = DatasetExplorer(FrameModel(_dataset(), variable="phase", ref_points=None))
    try:
        viewer.add_panel.clicks += 1
        viewer._views[1].variable.value = ("coherence", None)
        assert viewer.layout.value == "Horizontal"
        assert viewer._panel_grid.flex_direction == "row"
        assert viewer._panel_grid.flex_wrap == "nowrap"
        assert viewer._panel_grid.styles["overflow-x"] == "auto"
        for view in viewer._views:
            assert view.canvas[0] is view.controls
            assert view.controls.objects == [view.variable, view.remove]
            assert view.remove.visible
            assert view.canvas[1] is view.visual
            assert view.visual.flex_direction == "column"
            assert [pane.object for pane in view.canvas[1].objects] == [
                view.figure,
                view.histogram,
            ]
        viewer.width.value = 420
        assert all(view.canvas.width == 420 for view in viewer._views)
        viewer.layout.value = "Vertical"
        assert viewer._panel_grid.flex_direction == "column"
        for view in viewer._views:
            assert view.canvas[1] is view.visual
            assert view.visual.flex_direction == "row"
            assert [pane.object for pane in view.canvas[1].objects] == [
                view.figure,
                view.histogram,
            ]
            assert view.canvas.width == 720
        assert [view.variable.value for view in viewer._views] == [
            ("phase", None),
            ("coherence", None),
        ]
        viewer.layout.value = "Horizontal"
        assert all(view.canvas.width == 420 for view in viewer._views)
    finally:
        viewer.close()


def test_export_uses_selected_layout_and_omits_blank_panels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PNG composition follows the layout and excludes pending panels."""
    import sys
    from types import SimpleNamespace

    from bokeh.io import export
    from bokeh.models import Column, Row
    from PIL import Image

    viewer = DatasetExplorer(FrameModel(_dataset(), variable="phase", ref_points=None))
    try:
        viewer.add_panel.clicks += 1
        viewer._views[1].variable.value = ("coherence", None)
        viewer.add_panel.clicks += 1
        captured = []

        def screenshot(layout: Any, **_kwargs: Any) -> Image.Image:
            captured.append(layout)
            return Image.new("RGBA", (4, 3))

        monkeypatch.setitem(sys.modules, "selenium", SimpleNamespace())
        monkeypatch.setattr(export, "get_screenshot_as_png", screenshot)
        viewer.export_download.callback()
        horizontal = captured[-1]
        assert isinstance(horizontal, Row)
        assert len(horizontal.children) == 2
        assert all(isinstance(item, Column) for item in horizontal.children)
        assert all(len(item.children) == 2 for item in horizontal.children)
        viewer.layout.value = "Vertical"
        viewer.export_download.callback()
        vertical = captured[-1]
        assert isinstance(vertical, Column)
        assert len(vertical.children) == 2
        assert all(isinstance(item, Row) for item in vertical.children)
        assert all(len(item.children) == 2 for item in vertical.children)
    finally:
        viewer.close()


def test_removing_anchor_before_filling_blank_retargets_shared_ranges() -> None:
    """A pending survivor retains subscribed ranges and takes their ownership."""
    viewer = DatasetExplorer(FrameModel(_dataset(), variable="phase", ref_points=None))
    try:
        first = viewer._views[0]
        viewer.add_panel.clicks += 1
        survivor = viewer._views[1]
        old_x_range = first.figure.x_range
        old_y_range = first.figure.y_range
        first.remove.clicks += 1
        survivor.variable.value = ("coherence", None)
        assert survivor.figure.x_range is old_x_range
        assert survivor.figure.y_range is old_y_range
        for axis_range in (old_x_range, old_y_range):
            assert axis_range.renderers == [survivor.figure.renderers[0]]
            for callbacks in axis_range.js_property_callbacks.values():
                for callback in callbacks:
                    assert callback.args.get("plot") is survivor.figure
        assert survivor.source.data["image"]
    finally:
        viewer.close()


def test_rejected_pair_can_be_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    """A rejected preset restores the blank selection for a subsequent retry."""
    values = np.array([[[1 + 2j, 3 + 4j]]])
    dataset = TimeSeriesDataset(
        {"signal": (("dates", "y", "x"), values)}, coords={"dates": [1]}
    )
    viewer = DatasetExplorer(
        FrameModel(dataset, variable="signal", component="real", ref_points=None)
    )
    try:
        viewer.add_panel.clicks += 1
        blank = viewer._views[1]
        set_pair = viewer.comparison.set_pair

        def reject(*_args: Any, **_kwargs: Any) -> None:
            message = "temporary failure"
            raise ValueError(message)

        monkeypatch.setattr(viewer.comparison, "set_pair", reject)
        blank.variable.value = ("preset", "signal", "iq")
        assert blank.variable.value is None
        assert len(viewer._views) == 2
        monkeypatch.setattr(viewer.comparison, "set_pair", set_pair)
        blank.variable.value = ("preset", "signal", "iq")
        assert len(viewer._views) == 3
        assert [view.variable.value for view in viewer._views[1:]] == [
            ("signal", "real"),
            ("signal", "imag"),
        ]
    finally:
        viewer.close()


def test_export_retains_configured_panel_with_unavailable_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An unavailable frame still represents a configured comparison panel."""
    import sys
    from types import SimpleNamespace

    import xarray as xr
    from bokeh.io import export
    from PIL import Image

    from faninsar.interferograms.readers._indexed import SceneDataset

    def availability(_self: SceneDataset, variable: str) -> xr.DataArray:
        return xr.DataArray([True, variable == "phase"], dims="dates")

    monkeypatch.setattr(SceneDataset, "available", availability)
    viewer = DatasetExplorer(
        FrameModel(SceneDataset(_dataset()), variable="phase", ref_points=None)
    )
    try:
        viewer.add_panel.clicks += 1
        viewer._views[1].variable.value = ("coherence", None)
        viewer.timeline.value = 1
        assert viewer.comparison.panels[1].frame is None
        captured = []

        def screenshot(layout: Any, **_kwargs: Any) -> Image.Image:
            captured.append(layout)
            return Image.new("RGBA", (4, 3))

        monkeypatch.setitem(sys.modules, "selenium", SimpleNamespace())
        monkeypatch.setattr(export, "get_screenshot_as_png", screenshot)
        viewer.export_download.callback()
        assert len(captured[-1].children) == 2
    finally:
        viewer.close()
