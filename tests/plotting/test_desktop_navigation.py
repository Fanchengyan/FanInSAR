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
        xr.Dataset({"slc": (("dates", "y", "x"), values)}, coords={"dates": [1, 1, 2]})
    )
    plot = DatasetPlot(
        FrameModel(ds, variable="slc"), interactive=False, figsize=(10, 7)
    )
    plot._make_desktop_controls()
    buttons = {c.label.get_text(): c for c in plot._controls if isinstance(c, Button)}
    try:
        assert plot._desktop_menu == "observation"
        assert plot.model.observation_index == 0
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
        _click(buttons["|<"])
        assert plot.model.observation_index == 0
        _click(plot._desktop_variable)
        options = [
            c.label.get_text()
            for c in plot._observation_browser_controls[:10]
            if c.active
        ]
        assert "slc" not in options
        assert "I / Q" in options
        _click(plot._observation_browser_controls[options.index("I / Q")])
        assert plot.model.component == "iq"
        _click(buttons["Display"])
        assert plot._desktop_menu == "display"
        for i, (controls, title) in enumerate(plot._desktop_components):
            assert title.get_visible()
            assert all(control.active for control in controls)
            axis = plot.axes[i].get_position()
            assert abs(controls[0].ax.get_position().x0 - axis.x0) < 1e-6
        _click(buttons["I / Q"])
        left, right = plot._desktop_components
        assert left[1].get_text() == "real"
        assert right[1].get_text() == "imag"
        _click(right[0][1])
        assert plot.images[0].get_cmap().name != plot.images[1].get_cmap().name
        assert plot.images[0].get_clim() == plot.images[1].get_clim()
        left[0][3].set_val("-20")
        left[0][4].set_val("20")
        _click(left[0][5])
        assert plot.images[0].get_clim() == (-20, 20)
        assert plot.images[1].get_clim() == (-20, 20)
        plot._apply("set_component", "real")
        assert left[1].get_visible()
        assert not right[1].get_visible()
        assert not any(control.active for control in right[0])
        _click(buttons["Display"])
        assert plot._desktop_menu is None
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
        _click(buttons["Export"])
        plot.figure.savefig(tmp_path / "export.png", dpi=100)
        with (
            Image.open(tmp_path / "display.png") as first,
            Image.open(tmp_path / "export.png") as second,
        ):
            np.testing.assert_array_equal(np.asarray(first), np.asarray(second))
    finally:
        plot.close()
    assert not plt.fignum_exists(second_window)
