"""Viewer histogram layout and cached-data regressions."""

from __future__ import annotations

import io

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask import delayed
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from PIL import Image

from faninsar.interferograms.readers._indexed import SceneDataset
from faninsar.timeseries.dataset import TimeSeriesDataset


def _dataset() -> SceneDataset:
    return SceneDataset.from_dataset(
        xr.Dataset({"image": (("y", "x"), np.arange(120.0).reshape(10, 12))})
    )


@pytest.mark.parametrize("kind", ["dataset", "array"])
@pytest.mark.parametrize("location", ["left", "right", "top", "bottom"])
def test_public_hist_options(kind: str, location: str) -> None:
    """Both managed entry points apply every supplied colorbar setting."""
    dataset = _dataset()
    source = dataset if kind == "dataset" else dataset["image"]
    options = dict(
        location=location,
        log=True,
        shrink=0.7,
        fraction=0.15,
        pad=0.07,
        hist_fraction=0.6,
    )
    view = source.plot(interactive=False, hist_colorbar_kwargs=options)
    try:
        view.figure.canvas.draw()
        bar = view.hist_colorbar
        for name, expected in options.items():
            assert getattr(bar, name) == expected
        raster, legend = view.ax.get_position(), bar.ax.get_position()
        if location == "left":
            assert legend.x1 <= raster.x0
        elif location == "right":
            assert legend.x0 >= raster.x1
        elif location == "top":
            assert legend.y0 >= raster.y1
        else:
            assert legend.y1 <= raster.y0
    finally:
        view.close()


@pytest.mark.parametrize("layout", [None, "manual", "constrained"])
def test_repeated_restyle_restores_layout_and_preserves_zoom(
    layout: str | None,
) -> None:
    """Changing sides repeatedly does not shrink axes or alter the view limits."""
    view = _dataset().plot(interactive=False, layout=layout, figsize=(7, 5), dpi=100)
    try:
        view.ax.set_xlim(2, 8)
        view.ax.set_ylim(7, 2)
        view.figure.canvas.draw()
        original = view.ax.get_position().bounds
        count = len(view.figure.axes)
        for location in ("left", "right", "top", "bottom", "left", "bottom"):
            view._set_hist_colorbar_settings(0, location=location)
            view.figure.canvas.draw()
            assert len(view.figure.axes) == count
            np.testing.assert_allclose(view.ax.get_xlim(), (2, 8))
            np.testing.assert_allclose(view.ax.get_ylim(), (7, 2))
        np.testing.assert_allclose(view.ax.get_position().bounds, original, atol=0.01)
        view._set_hist_colorbar_settings(0, show=False)
        view._set_hist_colorbar_settings(0, show=True)
        view.figure.canvas.draw()
        assert len(view.figure.axes) == count
        np.testing.assert_allclose(view.ax.get_position().bounds, original, atol=0.01)
    finally:
        view.close()


def test_restyle_is_cached_and_frame_navigation_keeps_settings() -> None:
    """Visual changes do not execute a lazy read; navigation retains settings."""
    reads: list[int] = []

    @delayed
    def read(index: int) -> np.ndarray:
        reads.append(index)
        return np.full((4, 5), index + 1.0)

    data = da.stack(
        [da.from_delayed(read(i), shape=(4, 5), dtype=float) for i in range(2)]
    )
    ds = TimeSeriesDataset(
        {"phase": (("dates", "y", "x"), data, {"units": "rad"})},
        coords={"dates": [1, 2]},
    )
    view = ds["phase"].plot(interactive=False, ref_points=None)
    try:
        initial_reads = list(reads)
        for changes in (
            {"location": "right"},
            {"log": True},
            {"show": False},
            {"show": True},
        ):
            view._set_hist_colorbar_settings(0, **changes)
        assert reads == initial_reads
        view._apply("set_observation_index", 1)
        assert 1 in reads
        assert view._hist_colorbar_settings(0)["location"] == "right"
        assert view.hist_colorbar.location == "right"
        assert view.hist_colorbar.log
        np.testing.assert_allclose(view.image.get_array(), 2)
    finally:
        view.close()


def test_caller_axis_layout_and_export() -> None:
    """Restyling preserves caller-owned neighboring axes and output dimensions."""
    figure = Figure(figsize=(8, 4), dpi=100)
    FigureCanvasAgg(figure)
    ax, neighbor = figure.subplots(1, 2)
    initial = ax.get_position(original=True).bounds
    neighbor_position = neighbor.get_position(original=True).bounds
    view = _dataset().plot(ax=ax, interactive=False)
    try:
        for location in ("right", "top", "left", "bottom"):
            view._set_hist_colorbar_settings(0, location=location)
        figure.canvas.draw()
        np.testing.assert_allclose(
            neighbor.get_position(original=True).bounds, neighbor_position
        )
        output = io.BytesIO()
        figure.savefig(output, format="png")
        with Image.open(output) as image:
            assert image.size == (800, 400)
        assert view.hist_colorbar.ax.get_position().y1 <= ax.get_position().y0
    finally:
        view.close()
    np.testing.assert_allclose(ax.get_position(original=True).bounds, initial)
    assert figure.axes == [ax, neighbor]


@pytest.mark.parametrize(
    "changes",
    [
        {"location": "middle"},
        {"log": "yes"},
        {"shrink": float("nan")},
        {"fraction": float("inf")},
        {"pad": -0.1},
        {"hist_fraction": 1.0},
        {"fraction": 0.8, "pad": 0.3},
        {"unknown": 1},
    ],
)
def test_invalid_restyle_preserves_artists_and_settings(changes: dict) -> None:
    """Invalid changes are atomic and leave the rendered state intact."""
    view = _dataset().plot(interactive=False)
    try:
        settings = view._hist_colorbar_settings(0)
        colorbar = view.hist_colorbar
        axes = tuple(view.figure.axes)
        with pytest.raises(ValueError):
            view._set_hist_colorbar_settings(0, **changes)
        assert view._hist_colorbar_settings(0) == settings
        assert view.hist_colorbar is colorbar
        assert tuple(view.figure.axes) == axes
    finally:
        view.close()


def test_notebook_hist_controls_share_iq_and_preserve_other_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Widget changes affect one logical panel and survive frame navigation."""
    import IPython.display

    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(IPython.display, "display", lambda *_args: None)
    data = np.arange(40.0).reshape(2, 4, 5)
    dataset = SceneDataset.from_dataset(
        xr.Dataset(
            {
                "slc": (("dates", "y", "x"), data + 1j * (data + 2)),
                "amplitude": (("dates", "y", "x"), data + 10),
            },
            coords={"dates": [1, 2]},
        )
    )
    view = dataset.plot(variable="slc", interactive=True)
    try:
        view._add_variable.click()
        view._panel_controls[1]["variable"].value = ("amplitude", None)
        first, second = view._panel_controls[:2]
        original_limits = [image.get_clim() for image in view.images]
        first["hist"]["location"].value = "right"
        assert [bar.location for bar in view.hist_colorbars] == [
            "right",
            "right",
            "bottom",
        ]
        first["hist"]["show"].value = False
        assert view.hist_colorbars[:2] == (None, None)
        assert view.hist_colorbars[2] is not None
        first["hist"]["show"].value = True
        assert [bar.location for bar in view.hist_colorbars] == [
            "right",
            "right",
            "bottom",
        ]
        assert [image.get_clim() for image in view.images] == original_limits
        assert second["hist"]["location"].value == "bottom"
        view._observation_widget.value = 1
        assert view._navigation_model.observation_index == 1
        assert view._label_widget.value == 1
        assert [bar.location for bar in view.hist_colorbars] == [
            "right",
            "right",
            "bottom",
        ]
        np.testing.assert_array_equal(view.images[0].get_array(), data[1])
    finally:
        view.close()
