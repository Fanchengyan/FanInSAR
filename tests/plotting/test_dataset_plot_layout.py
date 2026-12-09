"""Regressions for the plot-first notebook viewer layout."""

import numpy as np
import pytest


def test_notebook_position_navigation_and_panel_layout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Duplicate dates remain individually selectable and controls follow frames."""
    import IPython.display
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *_args: None)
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
        assert plot._plot_content.layout.width == "100%"
        assert plot._plot_content.layout.max_width.endswith("px")
        assert plot._preview_viewport.layout.height == "auto"
        assert plot._preview_viewport.layout.overflow == "auto hidden"
        assert plot._preview_viewport.layout.justify_content == "flex-start"
        assert plot._preview_canvas.layout.flex == "0 0 auto"
        assert plot._preview_canvas.layout.margin == "0 auto"
        np.testing.assert_allclose(plot.images[0].get_array(), 3)
        np.testing.assert_allclose(plot.images[1].get_array(), 4)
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
        assert all(c["box"].layout.flex == "1 1 340px" for c in plot._panel_controls)
        plot._width_widget.value = 8
        next(
            control
            for control in plot._controls
            if getattr(control, "description", "") == "Apply figure settings"
        ).click()
        assert plot._plot_content.layout.width == "100%"
        assert plot._plot_content.layout.max_width.endswith("px")
        assert plot._panel_selections()[0] == ("slc", None)
    finally:
        plot.close()


def test_horizontal_histogram_tracks_each_image() -> None:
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


def test_notebook_hides_empty_navigation_and_closes_detached_sections(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No date axis hides navigation; close releases controls from every tab."""
    import IPython.display
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *_args: None)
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


def test_notebook_add_select_and_remove_panels(monkeypatch: pytest.MonkeyPatch) -> None:
    """Controls create empty panels and preserve the remaining selection."""
    import IPython.display
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *_args: None)
    dataset = SceneDataset.from_dataset(
        xr.Dataset(
            {
                "first": (("dates", "y", "x"), np.ones((2, 3, 4))),
                "second": (("dates", "y", "x"), np.full((2, 3, 4), 7.0)),
            },
            coords={"dates": ["a", "b"]},
        )
    )
    plot = dataset.plot(variable="first", interactive=True)
    try:
        assert plot._panel_controls[0]["remove"].disabled
        assert plot._panel_controls[0]["remove"].layout.display != "none"
        plot._add_variable.click()
        assert not plot._panel_controls[0]["remove"].disabled
        assert plot._panel_selections() == [("first", None), ("", None)]
        assert plot.images[1] is None
        two_panel_size = plot.figure.get_size_inches().copy()
        plot._add_variable.click()
        three_panel_size = plot.figure.get_size_inches().copy()
        np.testing.assert_allclose(three_panel_size, two_panel_size * [1, 2])
        plot._panel_controls[2]["remove"].click()
        np.testing.assert_allclose(plot.figure.get_size_inches(), two_panel_size)
        plot._panel_controls[1]["variable"].value = ("second", None)
        np.testing.assert_array_equal(plot.images[1].get_array(), 7)
        first, second = plot._panel_controls[:2]
        first["palette"].value = "matplotlib:plasma"
        second["palette"].value = "matplotlib:viridis"
        second["reverse"].value = True
        observer_count = len(plot._widget_observers)
        plot._observation_widget.value = 1
        assert plot._navigation_model.observation_index == 1
        assert first["palette"].value == "matplotlib:plasma"
        assert second["palette"].value == "matplotlib:viridis"
        assert second["reverse"].value
        assert plot.images[0].get_cmap().name == "plasma"
        assert plot.images[1].get_cmap().name == "viridis_r"
        plot._panel_controls[0]["remove"].click()
        assert plot._panel_selections() == [("second", None)]
        np.testing.assert_array_equal(plot.images[0].get_array(), 7)
        for _ in range(3):
            plot._add_variable.click()
            assert len(plot._panel_selector_row.children) == 2
            plot._panel_controls[1]["remove"].click()
            assert len(plot._panel_selector_row.children) == 1
        # A third panel was already allocated and is reused on later additions.
        assert len(plot._widget_observers) == observer_count
    finally:
        plot.close()


def test_notebook_caller_axes_only_offers_single_panels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A caller-owned axis cannot be expanded to a pair or extra panel."""
    import IPython.display
    import matplotlib.pyplot as plt
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *_args: None)
    dataset = SceneDataset.from_dataset(
        xr.Dataset({"slc": (("y", "x"), np.full((2, 2), 1 + 2j))})
    )
    figure, ax = plt.subplots()
    plot = dataset.plot(component="amplitude", ax=ax, interactive=True)
    try:
        variable = plot._panel_controls[0]["variable"]
        assert variable.value == ("slc", "amplitude")
        options = [value for _, value in variable.options]
        assert ("slc", "iq") not in options
        assert ("slc", "amplitude_phase") not in options
        assert plot._add_variable.disabled
        assert plot._panel_selections() == [("slc", "amplitude")]
        assert plot.ax is ax
    finally:
        plot.close()
        plt.close(figure)


def test_notebook_controls_follow_square_raster_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Single and paired controls follow rendered rasters through panel changes."""
    import IPython.display
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *_args: None)
    data = np.arange(400).reshape(20, 20)
    dataset = SceneDataset.from_dataset(
        xr.Dataset({"first": (("y", "x"), data), "second": (("y", "x"), data + 1)})
    )
    plot = dataset.plot(variable="first", interactive=True)

    def check_bounds() -> None:
        plot.figure.canvas.draw()
        renderer = plot.figure.canvas.get_renderer()
        scale = 100 / plot.figure.dpi
        boxes = [ax.get_tightbbox(renderer) for ax in plot.axes]
        left = min(box.x0 for box in boxes) * scale
        right = max(box.x1 for box in boxes) * scale
        canvas_width = plot.figure.get_figwidth() * 100
        content_width = float(plot._plot_content.layout.max_width.removesuffix("px"))
        offset = (content_width - canvas_width) / 2
        controls_left = plot._notebook_control_left
        controls_width = plot._notebook_control_width
        assert controls_width >= right - left
        assert (
            abs(controls_left + controls_width / 2 - (offset + (left + right) / 2)) < 25
        )
        assert plot._top_controls.layout.width == plot._bottom_controls.layout.width
        assert plot._top_controls.layout.margin == plot._bottom_controls.layout.margin
        assert float(
            plot._bottom_controls.layout.max_width.removesuffix("px")
        ) == pytest.approx(controls_width, abs=0.01)

    try:
        check_bounds()
        first_width = plot._notebook_control_width
        plot._add_variable.click()
        plot._panel_controls[1]["variable"].value = ("second", None)
        check_bounds()
        assert plot._notebook_control_width > first_width
        np.testing.assert_array_equal(plot.images[0].get_array(), data)
        np.testing.assert_array_equal(plot.images[1].get_array(), data + 1)
        plot._panel_controls[1]["remove"].click()
        check_bounds()
        assert plot._notebook_control_width == pytest.approx(first_width)
        np.testing.assert_array_equal(plot.images[0].get_array(), data)
    finally:
        plot.close()


def test_notebook_coordinate_selectors_have_room(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Coordinate selectors and Remove remain accessible in a narrow plot."""
    import IPython.display
    import xarray as xr

    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *_args: None)
    dataset = xr.Dataset(
        {"image": (("band", "polarization", "y", "x"), np.ones((2, 2, 3, 4)))},
        coords={"band": [1, 2], "polarization": ["VV", "VH"]},
    )
    plot = viewer.DatasetPlot(
        dataset,
        variables="image",
        compare_coords=["band", "polarization"],
        interactive=True,
    )
    try:
        controls = plot._panel_controls[0]
        assert controls["selector"].layout.flex_flow == "row wrap"
        assert all(
            c.layout.flex == "1 1 160px" for c in controls["coordinates"].values()
        )
        assert controls["variable"].layout.flex == "1 1 160px"
        assert controls["remove"].layout.min_width == "90px"
        assert controls["remove"].disabled
        controls["coordinates"]["band"].value = 2
        assert plot._comparison.panel_coordinates[0]["band"] == 2
    finally:
        plot.close()


def test_notebook_explicit_single_look_remains_selectable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A native explicitly requested singleton coordinate remains visible."""
    import IPython.display
    import xarray as xr

    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *_args: None)
    dataset = xr.Dataset(
        {"image": (("looks", "y", "x"), np.ones((1, 3, 4)))},
        coords={"looks": [2]},
    )
    plot = viewer.DatasetPlot(
        dataset, variables="image", compare_coords="looks", interactive=True
    )
    try:
        controls = plot._panel_controls[0]
        assert controls["coordinates"]["looks"].description == "Looks"
        assert controls["coordinates"]["looks"].value == 2
        assert controls["remove"].disabled
    finally:
        plot.close()
