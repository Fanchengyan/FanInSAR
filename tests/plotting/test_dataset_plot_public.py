"""Public Dataset plotting regressions across palette updates."""

import numpy as np

from faninsar.timeseries.dataset import TimeSeriesDataset


def _missing_ipympl(_figure: object) -> None:
    """Exercise the inline preview when ipympl cannot be imported."""
    raise ImportError


def test_clipped_histogram_counts_remain_visible() -> None:
    """Clipping both ends leaves in-range histogram bars visible."""
    values = np.array([[[-1.0, 0.5], [1.0, 3.0]]])
    ds = TimeSeriesDataset(
        {"cumulative_phase": (("dates", "y", "x"), values, {"units": "rad"})},
        coords={"dates": ["2020-01-01"], "y": [0, 1], "x": [0, 1]},
    )
    plot = ds.plot(interactive=False)
    try:
        plot._apply("set_limits", 0.1, 2.0)
        plot.figure.canvas.draw()
        counts = [p.get_height() for p in plot.hist_colorbar.hist._histogram_patches]
        lower, upper = sorted(plot.hist_colorbar.ax_hist.get_ylim())
        assert sum(counts) == 2
        assert lower <= min(count for count in counts if count > 0)
        assert max(counts) <= upper
    finally:
        plot.close()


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
            counts = [
                p.get_height() for p in plot.hist_colorbar.hist._histogram_patches
            ]
            limits = sorted(plot.hist_colorbar.ax_hist.get_ylim())
            assert max(counts) <= limits[1]
            colorbar_artists = len(plot.hist_colorbar.cbar.ax.get_children())
            histogram_artists = len(plot.hist_colorbar.ax_hist.patches)
            for index in range(25):
                plot.set_palette("matplotlib", "viridis", reverse=bool(index % 2))
                plot.figure.canvas.draw()
                labels = " ".join(
                    t.get_text() for t in plot.hist_colorbar.cbar.ax.get_xticklabels()
                )
                assert "▼" not in labels and "▲" not in labels
                bar = plot.hist_colorbar.cbar
                assert len(bar._extend_patches) == int(low) + int(high)
                for patch in bar._extend_patches:
                    vertices = patch.get_transform().transform(
                        patch.get_path().vertices
                    )
                    bbox = bar.ax.get_window_extent()
                    endpoint = bbox.x0 if vertices[:, 0].min() < bbox.x0 else bbox.x1
                    assert np.count_nonzero(np.isclose(vertices[:, 0], endpoint)) == 2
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
    import ipywidgets as widgets
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(viewer, "_ipympl_canvas", _missing_ipympl)
    monkeypatch.setattr(IPython.display, "display", lambda *args: None)
    ds = SceneDataset.from_dataset(
        xr.Dataset({"slc": (("y", "x"), np.array([[1 + 2j, 2 + 3j]]))})
    )
    plot = ds.plot(interactive=True)
    try:
        assert plot._preview_viewport.children == (plot._image_widget,)
        assert plot._active_section == 0
        assert tuple(b.description for b in plot._section_buttons) == (
            "Observation",
            "Display",
            "Figure",
            "Export",
        )
        left, right = plot._panel_controls
        assert left["variable"].value == ("slc", "amplitude")
        assert right["variable"].value == ("slc", "phase")
        for controls in (left, right):
            colormap, scale = controls["box"].children[1:3]
            assert colormap.children[0].value == "<strong>Colormap</strong>"
            assert colormap.children[1:] == tuple(
                controls[name]
                for name in ("family", "category", "search", "palette", "reverse")
            )
            assert controls["palette"].description == "Name"
            assert scale.children[0].value == "<strong>Scale</strong>"
            assert scale.children[1] is controls["scale"]
            assert scale.children[2].children == (controls["low"], controls["high"])
        assert isinstance(left["palette"], widgets.Dropdown)
        assert len(left["palette"].options) > 100
        original = plot.images[0].get_cmap().name
        left["search"].value = "viridis"
        assert plot.images[0].get_cmap().name == original
        assert all("viridis" in value.lower() for value in left["palette"].options)
        left["search"].value = "no_such_palette_xyz"
        assert not left["palette"].options
        left["search"].value = ""
        right["family"].value = "matplotlib"
        right["search"].value = "viridis"
        primary_colors = plot.images[0].to_rgba(plot.images[0].get_array()).copy()
        phase_colors = plot.images[1].to_rgba(plot.images[1].get_array()).copy()
        right["palette"].value = "matplotlib:viridis"
        assert not np.array_equal(
            plot.images[1].to_rgba(plot.images[1].get_array()), phase_colors
        )
        np.testing.assert_array_equal(
            plot.images[0].to_rgba(plot.images[0].get_array()), primary_colors
        )
        right["reverse"].value = True
        assert plot.images[1].get_cmap().name == "viridis_r"
        assert plot.images[0].get_cmap().name != "viridis_r"
        plot._panel_controls[0]["variable"].value = ("slc", "iq")
        assert len(plot.images) == 3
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
    """Notebook previews stay screen-sized while downloads use output settings."""
    import base64
    import io

    import IPython.display
    import ipywidgets as widgets
    import xarray as xr
    from PIL import Image

    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(viewer, "_ipympl_canvas", _missing_ipympl)
    monkeypatch.setattr(IPython.display, "display", lambda *args: None)
    ds = SceneDataset.from_dataset(
        xr.Dataset({"slc": (("y", "x"), np.array([[1 + 2j, 2 + 3j]]))})
    )
    plot = ds.plot(interactive=True, figsize=(5, 4), dpi=90)
    try:
        with Image.open(io.BytesIO(plot._image_widget.value)) as image:
            assert image.size == (875, 700)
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
            assert image.size == (933, 700)
        np.testing.assert_allclose(plot.figure.get_size_inches(), (28 / 3, 7))
        default_out = io.BytesIO()
        plot.figure.savefig(default_out, format="png")
        with Image.open(default_out) as image:
            assert image.size == (960, 720)
        out = io.BytesIO()
        plot.figure.savefig(out, format="png", dpi=200)
        with Image.open(out) as image:
            assert image.size == (1600, 1200)
        np.testing.assert_allclose(plot.figure.get_size_inches(), (28 / 3, 7))
        apply = next(
            c
            for c in plot._controls
            if isinstance(c, widgets.Button)
            and c.description == "Apply figure settings"
        )
        plot._width_widget.value = float("nan")
        apply.click()
        assert plot._notebook_output_size == (8, 6)
        assert plot._message.value == "Output size and DPI must be positive"
        plot._width_widget.value = 8
        plot._dpi_widget.value = float("inf")
        apply.click()
        assert plot._export_dpi == 120
        plot._dpi_widget.value = 120
        next(
            c
            for c in plot._controls
            if isinstance(c, widgets.Button) and c.description == "Prepare PNG"
        ).click()
        download = plot._download_widget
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


def test_default_dpi_for_raster_and_profile_and_owned_axis():
    """New figures default to 300 DPI; existing axes retain their figure DPI."""
    import matplotlib.pyplot as plt
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset

    raster = SceneDataset.from_dataset(xr.Dataset({"a": (("y", "x"), np.ones((2, 2)))}))
    plot = raster.plot(interactive=False, figsize=(4, 3))
    profile = SceneDataset.from_dataset(xr.Dataset({"a": (("x",), np.ones(2))}))
    line = profile.plot(figsize=(4, 3), dpi=175)
    fig, ax = plt.subplots(dpi=90)
    owned = raster.plot(interactive=False, ax=ax)
    try:
        assert plot.figure.dpi == 300
        assert plot._export_dpi == 300
        assert line.figure._original_dpi == 175
        assert owned.figure._original_dpi == 90
        assert owned._export_dpi == 90
    finally:
        plot.close()
        line.close()
        owned.close()
        plt.close(fig)
