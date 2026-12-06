"""Regression tests for locally owned notebook canvases."""

import io
import os
import subprocess
import sys

import numpy as np
import pytest
import xarray as xr
from matplotlib.figure import Figure

from faninsar.interferograms.readers._indexed import SceneDataset
from faninsar.plotting.viewer import matplotlib as viewer


def _dataset() -> SceneDataset:
    """Create a small real-valued raster dataset."""
    return SceneDataset.from_dataset(
        xr.Dataset({"raster": (("y", "x"), np.arange(100).reshape(10, 10))})
    )


def test_ipympl_first_import_does_not_change_matplotlib_globals() -> None:
    """The first ipympl import preserves backend, style, and pyplot figures."""
    pytest.importorskip("ipympl")
    script = """
import io
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from faninsar.interferograms.readers._indexed import SceneDataset
from faninsar.plotting.viewer import matplotlib as viewer
import IPython.display
viewer._notebook = lambda: True
IPython.display.display = lambda *_args: None
existing = plt.figure()
backend = mpl.get_backend()
settings = {key: repr(value) for key, value in mpl.rcParams.items()}
figures = plt.get_fignums()
ds = SceneDataset.from_dataset(xr.Dataset({"raster": (("y", "x"), np.ones((10, 10)))}))
plot = ds.plot(interactive=True)
assert type(plot.figure.canvas).__module__.startswith("ipympl.")
assert plot.figure.canvas.toolbar_visible
assert plot.figure.canvas.toolbar is not None
assert mpl.get_backend() == backend
assert {key: repr(value) for key, value in mpl.rcParams.items()} == settings
assert plt.get_fignums() == figures
assert plt.fignum_exists(existing.number)
buffer = io.BytesIO()
plot.figure.savefig(buffer, format="png")
assert buffer.getvalue().startswith(b"\\x89PNG")
canvas = plot.figure.canvas
plot.close()
assert canvas.comm is None
assert plt.get_fignums() == figures
plt.close(existing)
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_ipympl_canvas_height_remains_intrinsic_when_resized(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Leave room for the toolbar while preserving the requested PNG size."""
    pytest.importorskip("ipympl")
    import IPython.display
    from PIL import Image

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *_args: None)
    plot = _dataset().plot(interactive=True)
    try:
        assert plot._widget_backend
        assert plot.figure.canvas.header_visible is False
        assert plot.figure.canvas.layout.height is None

        plot._add_variable.click()
        assert len(plot._panel_selections()) == 2
        assert plot.figure.canvas.layout.height is None

        plot._width_widget.value = 8
        plot._height_widget.value = 6
        plot._dpi_widget.value = 80
        next(
            control
            for control in plot._controls
            if getattr(control, "description", "") == "Apply figure settings"
        ).click()
        assert plot.figure.canvas.layout.height is None
        assert Image.open(io.BytesIO(plot._png())).size == (640, 480)
    finally:
        plot.close()


def test_caller_ipympl_canvas_retains_header_visibility(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A supplied canvas keeps its owner's header visibility setting."""
    pytest.importorskip("ipympl")
    import IPython.display

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *_args: None)
    figure = Figure()
    manager = viewer._ipympl_canvas(figure)
    canvas = figure.canvas
    canvas.header_visible = True
    plot = _dataset().plot(ax=figure.subplots(), interactive=True)
    try:
        assert plot.figure.canvas is canvas
        assert canvas.header_visible is True
    finally:
        plot.close()
        manager.toolbar.close()
        canvas.close()


def test_notebook_missing_ipympl_falls_back_to_inline_image(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing ipympl retains usable image controls and PNG export."""
    import IPython.display
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *_args: None)

    def missing(_figure: Figure) -> None:
        raise ImportError

    monkeypatch.setattr(viewer, "_ipympl_canvas", missing)
    plot = _dataset().plot(interactive=True)
    try:
        assert isinstance(plot.figure.canvas, FigureCanvasAgg)
        assert not plot._widget_backend
        assert bytes(plot._image_widget.value).startswith(b"\x89PNG")
        buffer = io.BytesIO()
        plot.figure.savefig(buffer, format="png")
        assert buffer.getvalue().startswith(b"\x89PNG")
    finally:
        plot.close()


def test_caller_axis_and_static_notebook_do_not_create_widget_canvas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Existing caller canvases and explicitly static plots stay untouched."""
    import IPython.display
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *_args: None)

    def unexpected(_figure: Figure) -> None:
        raise AssertionError

    monkeypatch.setattr(viewer, "_ipympl_canvas", unexpected)
    figure, ax = plt.subplots()
    canvas = figure.canvas
    plot = _dataset().plot(ax=ax, interactive=True)
    static = _dataset().plot(interactive=False)
    try:
        assert plot.ax is ax
        assert plot.figure.canvas is canvas
        assert isinstance(static.figure.canvas, FigureCanvasAgg)
        assert static.widget is None
    finally:
        plot.close()
        static.close()
        assert figure.canvas is canvas
        assert plt.fignum_exists(figure.number)
        plt.close(figure)
