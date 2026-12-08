"""Public explorer comparison controls."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

pytest.importorskip("panel")

from faninsar.plotting.viewer.explorer import DatasetExplorer, explore_dataset
from faninsar.plotting.viewer.model import FrameModel
from faninsar.timeseries.dataset import TimeSeriesDataset


def test_native_phase_role_shared_with_explorer_and_custom_palette() -> None:
    """The explorer uses the shared phase limits and honors a caller palette."""
    dataset = xr.Dataset(
        {"wrapped_phase": (("y", "x"), [[0.1, 0.2]], {"units": "rad"})}
    )
    viewer = explore_dataset(dataset, ref_points=None, cmap="viridis")
    try:
        assert viewer.model.current.role == "circular_phase"
        assert viewer._views[0].mapper.low == -np.pi
        assert viewer._views[0].mapper.high == np.pi
        assert "viridis" in viewer._views[0].colormap.value.lower()
    finally:
        viewer.close()


def test_variable_menu_lists_actual_variables() -> None:
    """Complex sources and independent scalar variables retain their names."""
    dataset = TimeSeriesDataset(
        {
            "signal": (("dates", "y", "x"), np.ones((1, 2, 2), dtype=complex)),
            "quality": (("dates", "y", "x"), np.ones((1, 2, 2))),
        },
        coords={"dates": [1]},
    )
    viewer = DatasetExplorer(FrameModel(dataset, variable="quality", ref_points=None))
    try:
        assert list(viewer.variable.options) == ["signal", "quality"]
        assert viewer.variable.options["signal"] == ("signal", None)
    finally:
        viewer.close()


def test_complex_panel_coordinates_and_shared_frame() -> None:
    """Logical complex panels share their coordinates and frame across I and Q."""
    data = np.arange(24).reshape(2, 2, 2, 3)
    dataset = xr.Dataset(
        {"signal": (("time", "band", "y", "x"), data + 1j * (data + 3))},
        coords={"time": [1, 1], "band": ["a", "b"]},
    )
    viewer = explore_dataset(
        dataset,
        variables=["signal", "signal"],
        compare_coords="band",
        frame_coord="time",
        ref_points=None,
    )
    try:
        first, second = viewer._views
        assert len(viewer._views) == 2
        assert first.imag_visual.visible
        assert second.imag_visual.visible
        np.testing.assert_array_equal(first.source.data["image"][0], data[0, 0])
        np.testing.assert_array_equal(
            first.imag_source.data["image"][0], data[0, 0] + 3
        )
        second.coordinates["band"].value = "b"
        viewer.timeline.value = 1
        assert viewer.observation.value == 1
        np.testing.assert_array_equal(first.source.data["image"][0], data[1, 0])
        np.testing.assert_array_equal(second.source.data["image"][0], data[1, 1])
        assert first.mapper.low == first.imag_mapper.low
        assert first.mapper.high == first.imag_mapper.high
        assert first.mapper.low == -first.mapper.high
        real_palette = list(first.mapper.palette)
        first.imag_colormap.value = "matplotlib.plasma"
        assert list(first.mapper.palette) == real_palette
        assert list(first.imag_mapper.palette) != real_palette
    finally:
        viewer.close()


def test_public_layout_and_no_download_controls() -> None:
    """Layout options change CSS arrangement without exposing an export UI."""
    dataset = TimeSeriesDataset(
        {"quality": (("dates", "y", "x"), np.ones((1, 2, 2)))},
        coords={"dates": [1]},
    )
    viewer = dataset.explore(
        variables="quality", layout="vertical", width=420, height=300, gap=12
    )
    try:
        assert viewer.layout.value == "Vertical"
        assert viewer.width.value == 420
        assert viewer.height.value == 300
        assert viewer._panel_grid.styles["gap"] == "12px"
        viewer.gap.value = 24
        assert viewer._panel_grid.styles["gap"] == "24px"
        assert [button.name for button in viewer._tab_buttons] == [
            "Observation",
            "Display",
            "Figure",
        ]
        assert callable(viewer.export_png)
    finally:
        viewer.close()


def test_layout_changes_do_not_read_rasters() -> None:
    """Changing the visible layout and canvas size uses the rendered pixels."""
    import dask.array as da

    class Source:
        shape = (2, 3)
        ndim = 2
        dtype = np.dtype("float32")

        def __init__(self) -> None:
            self.reads = 0

        def __getitem__(self, key: tuple[slice, ...]) -> np.ndarray:
            self.reads += 1
            return np.arange(6, dtype=self.dtype).reshape(self.shape)[key]

    source = Source()
    values = da.from_array(source, chunks=(2, 3), asarray=False)
    viewer = explore_dataset(xr.Dataset({"quality": (("y", "x"), values)}))
    try:
        reads = source.reads
        viewer.layout.value = "Vertical"
        viewer.width.value = 400
        viewer.height.value = 300
        viewer.gap.value = 25
        assert source.reads == reads
    finally:
        viewer.close()


def test_export_preserves_logical_panel_gap(monkeypatch: pytest.MonkeyPatch) -> None:
    """PNG export uses the selected gap between logical panels, not I/Q axes."""
    import sys
    from types import SimpleNamespace

    from bokeh.io import export
    from PIL import Image

    dataset = xr.Dataset({"signal": (("y", "x"), np.ones((2, 2), dtype=complex))})
    viewer = explore_dataset(dataset, variables=["signal", "signal"], gap=17)
    captured = []

    def screenshot(layout, **_kwargs):
        captured.append(layout)
        return Image.new("RGBA", (4, 3))

    monkeypatch.setitem(sys.modules, "selenium", SimpleNamespace())
    monkeypatch.setattr(export, "get_screenshot_as_png", screenshot)
    try:
        viewer._png_buffer(1)
        layout = captured[-1]
        assert layout.spacing == 17
        assert len(layout.children) == 2
        assert all(panel.spacing == 0 for panel in layout.children)
        assert all(len(panel.children) == 2 for panel in layout.children)
    finally:
        viewer.close()
