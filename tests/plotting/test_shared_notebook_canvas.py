"""Tests for the shared figure-local notebook canvas."""

from __future__ import annotations

from typing import TYPE_CHECKING, Never

import matplotlib.pyplot as plt
import pytest

import faninsar
from faninsar._options import notebook_ipympl_enabled
from faninsar.plotting import _canvas, close_figure

if TYPE_CHECKING:
    from matplotlib.figure import Figure


def test_option_setter_and_nested_context() -> None:
    """Standalone and nested settings restore the previous state."""
    faninsar.set_options(notebook_ipympl=True)
    with faninsar.set_options(notebook_ipympl=False):
        assert not notebook_ipympl_enabled()
        with faninsar.set_options(notebook_ipympl=True):
            assert notebook_ipympl_enabled()
        assert not notebook_ipympl_enabled()
    assert notebook_ipympl_enabled()
    with pytest.raises(TypeError):
        faninsar.set_options(notebook_ipympl=1)


def test_nested_plot_publishes_each_owned_figure_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Nested calls publish only after the outer function completes."""
    pytest.importorskip("ipympl")
    monkeypatch.setattr(_canvas, "in_notebook", lambda: True)
    shown = []
    monkeypatch.setattr(_canvas, "_publish", shown.append)
    existing = plt.figure()
    original_numbers = plt.get_fignums()

    @_canvas.notebook_plot
    def inner() -> Figure:
        return _canvas.new_figure()

    @_canvas.notebook_plot
    def outer() -> tuple[Figure, Figure]:
        first = inner()
        assert not shown
        return first, _canvas.new_figure()

    try:
        figures = outer()
        assert shown == list(figures)
        assert plt.get_fignums() == original_numbers
        for figure in figures:
            canvas = figure.canvas
            close_figure(figure.subplots())
            assert canvas.comm is None
        assert plt.fignum_exists(existing.number)
    finally:
        plt.close(existing)


def test_failure_closes_local_figures(monkeypatch: pytest.MonkeyPatch) -> None:
    """An exception closes widgets created before the plotting failure."""
    pytest.importorskip("ipympl")
    monkeypatch.setattr(_canvas, "in_notebook", lambda: True)
    created = []

    @_canvas.notebook_plot
    def plot() -> Never:
        created.append(_canvas.new_figure())
        raise RuntimeError

    with pytest.raises(RuntimeError):
        plot()
    assert created[0].canvas.comm is None


def test_missing_ipympl_publishes_png(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing widgets use an unregistered Agg figure and PNG output."""
    from IPython import display
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    monkeypatch.setattr(_canvas, "in_notebook", lambda: True)
    shown = []
    monkeypatch.setattr(display, "display", shown.append)

    def missing(_figure: Figure) -> Never:
        raise ImportError

    monkeypatch.setattr(_canvas, "ipympl_manager", missing)

    @_canvas.notebook_plot
    def plot() -> Figure:
        return _canvas.new_figure()

    figure = plot()
    try:
        assert isinstance(figure.canvas, FigureCanvasAgg)
        assert isinstance(shown[0], display.Image)
        assert shown[0].data.startswith(b"\x89PNG")
    finally:
        _canvas.close_figure(figure)


def test_option_disabled_uses_pyplot(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disabling notebook widgets leaves creation to the active backend."""
    monkeypatch.setattr(_canvas, "in_notebook", lambda: True)
    with faninsar.set_options(notebook_ipympl=False):
        figure = _canvas.new_figure()
    try:
        assert plt.fignum_exists(figure.number)
    finally:
        close_figure(figure)


def test_high_dpi_preview_and_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """A 300 DPI figure has a manageable preview and full-sized export."""
    import io

    from PIL import Image

    pytest.importorskip("ipympl")
    monkeypatch.setattr(_canvas, "in_notebook", lambda: True)
    figure = _canvas.new_figure(figsize=(12, 8), dpi=300)
    try:
        assert figure.canvas.layout.width == "100%"
        assert figure.canvas.layout.max_width == "100%"
        assert figure.canvas.layout.max_height == "700px"
        assert figure.canvas.layout.overflow == "auto"
        assert tuple(figure.get_size_inches()) == (12, 8)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png")
        assert Image.open(buffer).size == (3600, 2400)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png", dpi=80)
        assert Image.open(buffer).size == (960, 640)
        figure.set_size_inches(8, 5)
        figure.set_dpi(val=200)
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png")
        assert Image.open(buffer).size == (1600, 1000)
        assert tuple(figure.get_size_inches()) == (8, 5)
        assert figure.dpi == 200
        figure.canvas._set_device_pixel_ratio(2)
        assert figure.dpi == 400
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png")
        assert Image.open(buffer).size == (1600, 1000)
        figure.set_dpi(250)
        with pytest.raises((TypeError, ValueError)):
            figure.set_dpi(val="invalid")
        assert figure._original_dpi == 250
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png")
        assert Image.open(buffer).size == (2000, 1250)
    finally:
        close_figure(figure)


def test_static_profile_is_published(monkeypatch: pytest.MonkeyPatch) -> None:
    """The public profile path publishes a PNG for explicit static mode."""
    import numpy as np
    import xarray as xr
    from IPython import display
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(_canvas, "in_notebook", lambda: True)
    shown = []
    monkeypatch.setattr(display, "display", shown.append)
    dataset = SceneDataset.from_dataset(xr.Dataset({"profile": ("x", np.arange(4))}))
    profile = dataset.plot(interactive=False)
    try:
        assert isinstance(profile.figure.canvas, FigureCanvasAgg)
        assert len(shown) == 1
        assert isinstance(shown[0], display.Image)
    finally:
        profile.close()


def test_local_widget_resources_are_released(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeated close and failed draws release canvas, toolbar and layouts."""
    pytest.importorskip("ipympl")
    from ipywidgets.widgets.widget import _instances

    monkeypatch.setattr(_canvas, "in_notebook", lambda: True)
    warmup = _canvas.new_figure()
    close_figure(warmup)
    before = set(_instances)
    for _ in range(5):
        figure = _canvas.new_figure()
        canvas = figure.canvas
        manager = figure._faninsar_canvas_manager
        layouts = manager._faninsar_owned_layouts
        close_figure(figure)
        close_figure(figure)
        assert canvas.comm is None
        assert manager.toolbar.comm is None
        assert all(layout.comm is None for layout in layouts)
    assert set(_instances) == before

    @_canvas.notebook_plot
    def fail() -> Never:
        _canvas.new_figure()
        raise RuntimeError

    with pytest.raises(RuntimeError):
        fail()
    assert set(_instances) == before


def test_agg_fallback_close_clears_unregistered_figure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The local Agg fallback clears artists even with pyplot imported."""
    monkeypatch.setattr(_canvas, "in_notebook", lambda: True)

    def missing(_figure: Figure) -> Never:
        raise ImportError

    monkeypatch.setattr(_canvas, "ipympl_manager", missing)
    figure = _canvas.new_figure()
    figure.subplots().plot([1, 2])
    assert figure.axes
    close_figure(figure)
    assert not figure.axes
    close_figure(figure)


def test_close_subfigure_axes_closes_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """An Axes nested in a SubFigure identifies the owned root canvas."""
    pytest.importorskip("ipympl")
    monkeypatch.setattr(_canvas, "in_notebook", lambda: True)
    figure = _canvas.new_figure()
    canvas = figure.canvas
    axis = figure.subfigures().subplots()
    close_figure(axis)
    assert canvas.comm is None


def test_dataset_viewer_releases_owned_widgets(monkeypatch: pytest.MonkeyPatch) -> None:
    """Closing a raster controller also releases its local widget manager."""
    import numpy as np
    import xarray as xr
    from ipywidgets.widgets.widget import _instances

    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer import matplotlib as viewer

    pytest.importorskip("ipympl")
    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    dataset = SceneDataset.from_dataset(
        xr.Dataset({"a": (("y", "x"), np.ones((3, 3)))})
    )
    warmup = dataset.plot()
    warmup.close()
    before = set(_instances)
    for _ in range(2):
        plot = dataset.plot()
        plot.close()
    assert set(_instances) == before
