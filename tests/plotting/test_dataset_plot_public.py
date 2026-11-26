"""Public Dataset plotting regressions across palette updates."""

import numpy as np

from faninsar.timeseries.dataset import TimeSeriesDataset


def test_colorbar_overflow_survives_palette_and_draw():
    values = np.array([[[-1.0, 0.5], [1.0, 3.0]]])
    ds = TimeSeriesDataset(
        {"cumulative_phase": (("dates", "y", "x"), values, {"units": "rad"})},
        coords={"dates": ["2020-01-01"], "y": [0, 1], "x": [0, 1]},
    )
    plot = ds.plot(interactive=False)
    try:
        axes = len(plot.figure.axes)
        callbacks = len(plot.image.callbacks.callbacks.get("changed", {}))
        for lower, upper, low, high in [
            (-0.5, 4.0, True, False),
            (-2.0, 2.0, False, True),
            (0.1, 2.0, True, True),
            (-2.0, 4.0, False, False),
        ]:
            plot._apply("set_limits", lower, upper)
            plot.set_palette("matplotlib", "viridis")
            plot.figure.canvas.draw()
            colorbar_artists = len(plot.hist_colorbar.cbar.ax.get_children())
            histogram_artists = len(plot.hist_colorbar.ax_hist.patches)
            for index in range(25):
                plot.set_palette("matplotlib", "viridis", reverse=bool(index % 2))
                plot.figure.canvas.draw()
                labels = " ".join(
                    t.get_text() for t in plot.hist_colorbar.cbar.ax.get_yticklabels()
                )
                assert ("▼" in labels) == low
                assert ("▲" in labels) == high
                assert len(plot.figure.axes) == axes
                assert (
                    len(plot.image.callbacks.callbacks.get("changed", {})) == callbacks
                )
                assert (
                    len(plot.hist_colorbar.cbar.ax.get_children()) == colorbar_artists
                )
                assert len(plot.hist_colorbar.ax_hist.patches) == histogram_artists
    finally:
        plot.close()


def test_complex_pair_views_and_single_axis():
    """Complex views show one shared selection and reject an undersized axis."""
    import matplotlib.pyplot as plt
    import pytest
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset

    values = np.array([[1 + 1j, -1 + 2j], [0j, 3 - 4j]])
    ds = SceneDataset.from_dataset(
        xr.Dataset({"slc": (("y", "x"), values)}, coords={"y": [0, 1], "x": [0, 1]})
    )
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="two axes"):
        ds.plot(ax=ax, interactive=False)
    assert len(fig.axes) == 1
    plt.close(fig)
    plot = ds.plot(interactive=False, figsize=(8, 4), dpi=120)
    try:
        assert len(plot.images) == 2
        np.testing.assert_allclose(plot.images[0].get_array(), np.abs(values))
        np.testing.assert_allclose(plot.images[1].get_array(), np.angle(values))
        assert tuple(plot.figure.get_size_inches()) == (8, 4)
        assert plot.figure.dpi == 120
        plot._apply("set_component", "iq")
        np.testing.assert_allclose(plot.images[0].get_array(), values.real)
        np.testing.assert_allclose(plot.images[1].get_array(), values.imag)
        assert plot.images[0].get_clim() == plot.images[1].get_clim()
        plot._apply("set_component", "phase")
        assert len(plot.images) == 1
    finally:
        plot.close()


def test_notebook_controls_are_independent_and_filter_palettes(monkeypatch):
    """Notebook menus operate on the selected component and cached frame."""
    import IPython.display
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *args: None)
    ds = SceneDataset.from_dataset(
        xr.Dataset({"slc": (("y", "x"), np.array([[1 + 2j, 2 + 3j]]))})
    )
    plot = ds.plot(interactive=True)
    try:
        plot._panel_widget.value = "phase"
        plot._family_widget.value = "matplotlib"
        plot._search_widget.value = "viridis"
        assert "matplotlib:viridis" in plot._palette_widget.options
        plot._palette_widget.value = "matplotlib:viridis"
        plot._reverse_widget.value = True
        assert plot.images[1].get_cmap().name == "viridis_r"
        assert plot.images[0].get_cmap().name != "viridis_r"
        plot._component_widget.value = "iq"
        assert len(plot.images) == 2
        assert plot.images[0].get_clim() == plot.images[1].get_clim()
    finally:
        plot.close()


def test_desktop_export_hides_controls_and_uses_figure_dpi(tmp_path):
    """Desktop menus save a clean figure with the requested dimensions."""
    import xarray as xr
    from PIL import Image
    from matplotlib.widgets import Button, TextBox

    from faninsar.interferograms.readers._indexed import SceneDataset

    ds = SceneDataset.from_dataset(
        xr.Dataset({"slc": (("y", "x"), np.array([[1 + 2j, 2 + 3j]]))})
    )
    plot = ds.plot(interactive=False, figsize=(8, 4), dpi=120)
    try:
        plot._make_desktop_controls()
        buttons = {
            c.label.get_text(): c for c in plot._controls if isinstance(c, Button)
        }
        path = next(
            c
            for c in plot._controls
            if isinstance(c, TextBox) and c.label.get_text() == "Save as "
        )
        path.set_val(str(tmp_path / "export.png"))
        buttons["Export"]._observers.process("clicked", None)
        buttons["Save figure"]._observers.process("clicked", None)
        with Image.open(tmp_path / "export.png") as image:
            assert image.size == (960, 480)
        assert buttons["Save figure"].ax.get_visible()
    finally:
        plot.close()


def test_desktop_catalog_can_filter_and_select_a_panel():
    """Desktop catalog exposes clickable matching colors for each panel."""
    import xarray as xr
    from matplotlib.widgets import Button

    from faninsar.interferograms.readers._indexed import SceneDataset

    ds = SceneDataset.from_dataset(
        xr.Dataset({"slc": (("y", "x"), np.array([[1 + 2j, 2 + 3j]]))})
    )
    plot = ds.plot(interactive=False)
    try:
        plot._open_palette_browser()
        controls = plot._palette_browser_controls
        controls[0].set_val("viridis")
        controls[3]._observers.process("clicked", None)
        assert controls[3].label.get_text() == "Panel: phase"
        index = next(
            i
            for i, entry in enumerate(plot._palette_browser_entries)
            if (entry.family, entry.name) == ("matplotlib", "viridis")
        )
        button = controls[6 + index]
        assert isinstance(button, Button)
        button._observers.process("clicked", None)
        assert plot.images[1].get_cmap().name == "viridis"
        controls[1]._observers.process("clicked", None)
        assert controls[1].label.get_text() != "Source: All"
        controls[2]._observers.process("clicked", None)
        assert controls[2].label.get_text() != "Category: All"
    finally:
        plot.close()


def test_notebook_export_uses_dpi_set_through_widgets(monkeypatch):
    """Notebook download and preview use the DPI selected in figure settings."""
    import base64
    import io

    import IPython.display
    import ipywidgets as widgets
    import xarray as xr
    from PIL import Image

    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *args: None)
    ds = SceneDataset.from_dataset(
        xr.Dataset({"slc": (("y", "x"), np.array([[1 + 2j, 2 + 3j]]))})
    )
    plot = ds.plot(interactive=True, figsize=(5, 4), dpi=90)
    try:
        with Image.open(io.BytesIO(plot._image_widget.value)) as image:
            assert image.size == (450, 360)
        plot._width_widget.value = 8
        plot._height_widget.value = 6
        plot._dpi_widget.value = 120
        next(
            c
            for c in plot._controls
            if isinstance(c, widgets.Button)
            and c.description == "Apply figure settings"
        ).click()
        with Image.open(io.BytesIO(plot._image_widget.value)) as image:
            assert image.size == (960, 720)
        next(
            c
            for c in plot._controls
            if isinstance(c, widgets.Button) and c.description == "Prepare PNG"
        ).click()
        menus = next(c for c in plot._controls if isinstance(c, widgets.VBox))
        download = menus.children[2].children[0].children[1]
        encoded = download.value.split("base64,", 1)[1].split('"', 1)[0]
        with Image.open(io.BytesIO(base64.b64decode(encoded))) as image:
            assert image.size == (960, 720)
    finally:
        plot.close()


def test_png_uses_logical_dpi_on_high_density_canvas():
    """Device scaling does not inflate exported PNG pixel dimensions."""
    import io

    import xarray as xr
    from PIL import Image

    from faninsar.interferograms.readers._indexed import SceneDataset

    ds = SceneDataset.from_dataset(
        xr.Dataset({"slc": (("y", "x"), np.array([[1 + 2j, 2 + 3j]]))})
    )
    plot = ds.plot(interactive=False, figsize=(5, 4), dpi=100)
    try:
        plot.figure.canvas._set_device_pixel_ratio(2)
        assert plot.figure.dpi == 200
        with Image.open(io.BytesIO(plot._png())) as image:
            assert image.size == (500, 400)
    finally:
        plot.close()
