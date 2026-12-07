"""Desktop viewer navigation and per-component controls."""

from __future__ import annotations

import matplotlib
import numpy as np
import xarray as xr
from matplotlib.backend_bases import MouseEvent
from matplotlib.widgets import Button

from faninsar.interferograms.readers._indexed import SceneDataset
from faninsar.plotting.viewer.matplotlib import DatasetPlot
from faninsar.plotting.viewer.model import FrameModel

matplotlib.use("Agg")


def _click(widget):
    canvas = widget.ax.figure.canvas
    canvas.draw()
    x, y = widget.ax.transAxes.transform((0.5, 0.5))
    for name in ("button_press_event", "button_release_event"):
        canvas.callbacks.process(name, MouseEvent(name, canvas, x, y, button=1))
    assert canvas.mouse_grabber is None


def test_desktop_positional_navigation_tabs_and_component_columns():
    """Duplicate labels select by index and all tabs route mouse events."""
    values = np.arange(60).reshape(3, 4, 5) + 1j * np.arange(60).reshape(3, 4, 5)
    ds = SceneDataset.from_dataset(
        xr.Dataset(
            {
                "slc": (("dates", "y", "x"), values),
                "amplitude": (("dates", "y", "x"), abs(values)),
            },
            coords={"dates": [1, 1, 2]},
        )
    )
    plot = DatasetPlot(ds, variables="slc", interactive=False, figsize=(10, 7))
    plot._make_desktop_controls()
    buttons = {c.label.get_text(): c for c in plot._controls if isinstance(c, Button)}
    try:
        assert plot._desktop_menu == "observation"
        assert plot.model.observation_index == 0
        assert not buttons["|<"].active and not buttons["<"].active
        assert buttons[">"].active and buttons[">|"].active
        _click(buttons[">"])
        assert plot.model.observation_index == 1
        assert plot._desktop_count.get_text() == "2 / 3"
        _click(plot._desktop_observation_choice)
        _click(plot._observation_browser_controls[0])
        assert plot.model.observation_index == 0
        plot._desktop_slider.set_val(2)
        assert plot.model.observation_index == 2
        _click(plot._desktop_slider)
        assert plot.model.observation_index == 1
        _click(buttons[">|"])
        assert plot.model.observation_index == 2
        assert not buttons[">"].active and not buttons[">|"].active
        assert buttons["|<"].active and buttons["<"].active
        _click(buttons["|<"])
        assert plot.model.observation_index == 0
        _click(plot._desktop_variable)
        options = [
            c.label.get_text()
            for c in plot._observation_browser_controls[:10]
            if c.active
        ]
        assert "slc" in options
        assert "I / Q" not in options
        _click(plot._observation_browser_controls[options.index("slc")])
        assert len(plot.images) == 2
        _click(buttons["Display"])
        assert plot._desktop_menu == "display"
        for i, (controls, title) in enumerate(plot._desktop_components):
            assert title.get_visible()
            assert all(control.active for control in controls)
            axis = plot.axes[i].get_position()
            assert abs(controls[0].ax.get_position().x0 - axis.x0) < 1e-6
        left, right = plot._desktop_components
        assert left[1].get_text() == "Panel 1: slc (real)"
        assert right[1].get_text() == "Panel 2: slc (imag)"
        _click(right[0][1])
        assert plot.images[0].get_cmap().name != plot.images[1].get_cmap().name
        assert plot.images[0].get_clim() == plot.images[1].get_clim()
        left[0][3].set_val("-20")
        left[0][4].set_val("20")
        _click(left[0][5])
        assert plot.images[0].get_clim() == (-20, 20)
        assert plot.images[1].get_clim() == (-20, 20)
        plot._select_panel(0, "amplitude", None)
        assert left[1].get_visible()
        assert not right[1].get_visible()
        assert not any(control.active for control in right[0])
        before = plot.figure.subplotpars.bottom
        _click(buttons["Display"])
        assert plot._desktop_menu is None
        assert plot.figure.subplotpars.bottom < before
        assert buttons["Display"].ax.get_position().y0 < 0.05
        assert not any(
            control.active
            for controls, _ in plot._desktop_components
            for control in controls
        )
    finally:
        plot.close()


def test_desktop_programmatic_save_and_popup_cleanup(tmp_path):
    """Saving hides all controls and repeated popup windows are closed."""
    import matplotlib.pyplot as plt
    from PIL import Image

    ds = SceneDataset.from_dataset(
        xr.Dataset(
            {"slc": (("dates", "y", "x"), np.ones((2, 4, 5), dtype=complex))},
            coords={"dates": [1, 2]},
        )
    )
    plot = DatasetPlot(
        FrameModel(ds, variable="slc"), interactive=False, figsize=(10, 7), dpi=100
    )
    plot._make_desktop_controls()
    buttons = {c.label.get_text(): c for c in plot._controls if isinstance(c, Button)}
    try:
        _click(plot._desktop_observation_choice)
        first_window = plot._observation_browser
        _click(plot._desktop_observation_choice)
        assert plot._observation_browser is not first_window
        assert plt.figure(plot._observation_browser.number) is not first_window
        second_window = plot._observation_browser.number
        _click(buttons["Display"])
        before = plot.figure.subplotpars.bottom
        plot.figure.savefig(tmp_path / "display.png", dpi=100)
        assert plot.figure.subplotpars.bottom == before
        assert plot._desktop_menu == "display"
        _click(buttons["Figure"])
        plot.figure.savefig(tmp_path / "export.png", dpi=100)
        with (
            Image.open(tmp_path / "display.png") as first,
            Image.open(tmp_path / "export.png") as second,
        ):
            np.testing.assert_array_equal(np.asarray(first), np.asarray(second))
    finally:
        plot.close()
    assert not plt.fignum_exists(second_window)


def test_desktop_singleton_navigation_and_colorbar_clearance():
    """Singleton navigation is disabled and labels stay above the tab row."""
    ds = SceneDataset.from_dataset(
        xr.Dataset(
            {"slc": (("dates", "y", "x"), np.ones((1, 10, 10), dtype=complex))},
            coords={"dates": [1]},
        )
    )
    plot = DatasetPlot(
        FrameModel(ds, variable="slc"), interactive=False, figsize=(10, 7)
    )
    plot._make_desktop_controls()
    try:
        assert not plot._desktop_slider.active
        assert not any(button.active for button in plot._desktop_navigation)
        plot.figure.canvas.draw()
        renderer = plot.figure.canvas.get_renderer()
        tab_top = plot._desktop_tabs["observation"].ax.get_window_extent(renderer).y1
        for colorbar in plot.hist_colorbars:
            assert colorbar.cbar.ax.get_tightbbox(renderer).y0 > tab_top
        for control in (plot._desktop_selectors[1], plot._desktop_selectors[2]):
            assert control in plot._desktop_menus["observation"]
            assert control not in plot._desktop_menus["display"]
    finally:
        plot.close()


def test_desktop_add_select_and_remove_panel():
    """Panel controls target independent variables and keep navigation shared."""
    ds = SceneDataset.from_dataset(
        xr.Dataset(
            {
                "amplitude": (
                    ("dates", "y", "x"),
                    np.broadcast_to(np.array([1.0, 2.0])[:, None, None], (2, 4, 5)),
                ),
                "coherence": (
                    ("dates", "y", "x"),
                    np.broadcast_to(np.array([0.5, 0.7])[:, None, None], (2, 4, 5)),
                ),
            },
            coords={"dates": [1, 2]},
        )
    )
    plot = DatasetPlot(FrameModel(ds, variable="amplitude"), interactive=False)
    plot._make_desktop_controls()
    try:
        assert plot.figure.subplotpars.bottom == 0.40
        assert not plot._desktop_remove_panel.active
        _click(plot._desktop_add_panel)
        assert plot._desktop_remove_panel.active
        labels = [c.label.get_text() for c in plot._observation_browser_controls[:10]]
        _click(plot._observation_browser_controls[labels.index("coherence")])
        assert plot._panel_selections() == [("amplitude", None), ("coherence", None)]
        _click(plot._desktop_navigation[2])
        assert plot._navigation_model.observation_index == 1
        np.testing.assert_allclose(plot._frames()[0].values, 2.0)
        np.testing.assert_allclose(plot._frames()[1].values, 0.7)
        _click(plot._desktop_tabs["display"])
        assert [title.get_text() for _, title in plot._desktop_components] == [
            "Panel 1: amplitude",
            "Panel 2: coherence",
        ]
        _, second_controls = [item[0] for item in plot._desktop_components]
        second_controls[3].set_val("0.1")
        second_controls[4].set_val("0.9")
        _click(second_controls[5])
        assert plot.images[1].get_clim() == (0.1, 0.9)
        assert plot.images[0].get_clim() != (0.1, 0.9)
        _click(second_controls[1])
        assert plot.images[0].get_cmap().name != plot.images[1].get_cmap().name
        _click(plot._desktop_tabs["observation"])
        _click(plot._desktop_remove_panel)
        assert plot._panel_selections() == [("amplitude", None)]
        assert not plot._desktop_remove_panel.active
    finally:
        plot.close()


def test_desktop_looks_coordinate_precedes_variable():
    """The shared looks selector occupies the slot immediately before Variable."""
    ds = xr.Dataset(
        {"image": (("looks", "y", "x"), np.ones((2, 3, 4)))},
        coords={"looks": [1, 2]},
    )
    plot = DatasetPlot(ds, variables="image", compare_coords="looks", interactive=False)
    plot._make_desktop_controls()
    try:
        looks = plot._desktop_coordinates["looks"]
        assert plot._desktop_looks is None
        assert looks.ax.get_position().x1 < plot._desktop_variable.ax.get_position().x0
        assert looks.ax.get_position().y0 == plot._desktop_variable.ax.get_position().y0
        assert looks.label.get_text().startswith("Looks:")
        _click(looks)
        _click(plot._observation_browser_controls[1])
        assert plot._comparison.panel_coordinates[0]["looks"] == 2
    finally:
        plot.close()
