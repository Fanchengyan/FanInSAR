"""Regressions for the plot-first notebook viewer layout."""

import numpy as np


def test_notebook_position_navigation_and_panel_layout(monkeypatch):
    """Duplicate dates remain individually selectable and controls follow frames."""
    import IPython.display
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *args: None)
    values = np.array([np.full((3, 4), 1 + 2j), np.full((3, 4), 3 + 4j)])
    ds = SceneDataset.from_dataset(
        xr.Dataset(
            {"slc": (("dates", "y", "x"), values)},
            coords={"dates": ["2020-01-01", "2020-01-01"]},
        )
    )
    plot = ds.plot(interactive=True)
    try:
        assert plot._active_section == 0
        plot._section_buttons[1].click()
        assert plot._active_section == 1
        plot._section_buttons[1].click()
        assert plot._active_section is None
        assert not plot._section_content.children
        assert plot._label_widget.options == (
            ("2020-01-01 [1]", 0),
            ("2020-01-01 [2]", 1),
        )
        plot._label_widget.value = 1
        assert plot.model.observation_index == plot._observation_widget.value == 1
        assert plot._count_widget.value == "2 / 2"
        assert [button.disabled for button in plot._navigation_buttons] == [
            False,
            False,
            True,
            True,
        ]
        assert plot.widget.layout.overflow == "auto hidden"
        assert (
            plot._plot_content.layout.width
            == f"{plot.figure.get_figwidth() * plot._export_dpi:g}px"
        )
        np.testing.assert_allclose(plot.images[0].get_array(), 5)
        plot._navigation_buttons[0].click()
        assert plot._label_widget.value == plot._observation_widget.value == 0
        assert [button.disabled for button in plot._navigation_buttons] == [
            True,
            True,
            False,
            False,
        ]
        plot._navigation_buttons[3].click()
        assert plot._label_widget.value == plot._observation_widget.value == 1
        _assert_columns_centered(plot)
        assert all(c["box"].layout.width == "360.000px" for c in plot._panel_controls)
        plot._width_widget.value = 8
        next(
            control
            for control in plot._controls
            if getattr(control, "description", "") == "Apply figure settings"
        ).click()
        _assert_columns_centered(plot)
        assert plot._plot_content.layout.width == f"{8 * plot._export_dpi:g}px"
        plot._variable_widget.value = ("slc", "phase")
        _assert_columns_centered(plot)
        assert plot._panel_controls[1]["box"].layout.display == "none"
    finally:
        plot.close()


def test_horizontal_histogram_tracks_each_image():
    """Static paired images keep the histogram and color strip below each image."""
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset

    ds = SceneDataset.from_dataset(
        xr.Dataset({"slc": (("y", "x"), np.ones((10, 10)) * (1 + 2j))})
    )
    plot = ds.plot(interactive=False)
    try:
        plot.figure.canvas.draw()
        for ax, hist in zip(plot.axes, plot.hist_colorbars, strict=True):
            raster = ax.get_position()
            strip = hist.cbar.ax.get_position()
            histogram = hist.ax_hist.get_position()
            assert hist.orientation == "horizontal"
            assert np.isclose(raster.x0, strip.x0, atol=0.005)
            assert np.isclose(raster.x1, strip.x1, atol=0.005)
            assert strip.y1 <= histogram.y1 < raster.y0
    finally:
        plot.close()


def test_notebook_hides_empty_navigation_and_closes_detached_sections(monkeypatch):
    """No date axis hides navigation; close releases controls from every tab."""
    import IPython.display
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *args: None)
    ds = SceneDataset.from_dataset(
        xr.Dataset({"slc": (("y", "x"), np.ones((2, 2), complex))})
    )
    plot = ds.plot(interactive=True)
    display_section = plot._section_contents[1]
    palette = plot._panel_controls[0]["palette"]
    assert plot._navigation_row.layout.display == "none"
    assert [button.tooltip for button in plot._navigation_buttons] == [
        "First",
        "Previous",
        "Next",
        "Last",
    ]
    plot.close()
    assert display_section.comm is None
    assert palette.comm is None


def _assert_columns_centered(plot):
    """Measure the browser layout in figure pixels without a widget frontend."""
    figure_width = plot.figure.get_figwidth() * plot._export_dpi
    previous_right = 0.0
    for ax, controls in zip(plot.axes, plot._panel_controls, strict=False):
        layout = controls["box"].layout
        margin = float(layout.margin.split()[-1].removesuffix("px"))
        width = float(layout.width.removesuffix("px"))
        left = previous_right + margin
        expected = figure_width * (ax.get_position().x0 + ax.get_position().x1) / 2
        assert np.isclose(left + width / 2, expected, atol=0.01)
        assert width <= 360
        previous_right = left + width
