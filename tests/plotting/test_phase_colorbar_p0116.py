"""Role-aware phase colorbars and standalone label regressions."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator

from faninsar.interferograms.readers._indexed import SceneDataset
from faninsar.plotting import HistColorbar
from faninsar.plotting.formatters import AutoPiLocator, PiFormatter


@pytest.mark.parametrize(
    "role", ["circular_phase", "linear_phase", "cumulative_phase", "residual_phase"]
)
@pytest.mark.parametrize("as_array", [False, True])
def test_phase_role_ticks_and_clipping(role: str, as_array: bool) -> None:
    """Radian phase roles retain adaptive ticks and overflow on both ends."""
    values = np.array([[-np.pi, -1.0], [1.0, np.pi]])
    ds = SceneDataset.from_dataset(
        xr.Dataset(
            {"sample": (("y", "x"), values, {"faninsar:role": role, "units": "rad"})}
        )
    )
    obj = ds["sample"] if as_array else ds
    view = obj.plot(interactive=False, vmin=-2, vmax=2)
    try:
        view.figure.canvas.draw()
        bar = view.hist_colorbar.cbar
        assert isinstance(bar.locator, AutoPiLocator)
        assert isinstance(bar.formatter, PiFormatter)
        assert bar.extend == "both"
        assert len(bar._extend_patches) == 2
        assert view.image.get_clim() == (-2, 2)
        assert any("π" in t.get_text() for t in bar.ax.get_xticklabels())
        count = len(view.figure.axes)
        view.set_palette("matplotlib", "viridis")
        view.figure.canvas.draw()
        assert len(view.figure.axes) == count
        assert bar.extend == "both"
        assert isinstance(bar.locator, AutoPiLocator)
    finally:
        view.close()


def test_complex_phase_and_ordinary_radian_data() -> None:
    """Only a phase projection, not ordinary radian-valued data, uses π ticks."""
    ds = SceneDataset.from_dataset(
        xr.Dataset(
            {
                "slc": (("y", "x"), np.array([[1j, -1j], [1 + 1j, -1 + 1j]])),
                "angle": (
                    ("y", "x"),
                    np.array([[-3.0, -1.0], [1.0, 3.0]]),
                    {"units": "rad"},
                ),
            }
        )
    )
    phase = ds.plot(variable="slc", component="phase", interactive=False)
    ordinary = ds.plot(variable="angle", interactive=False)
    try:
        phase.figure.canvas.draw()
        ordinary.figure.canvas.draw()
        assert isinstance(phase.hist_colorbar.cbar.locator, AutoPiLocator)
        assert isinstance(ordinary.hist_colorbar.cbar.locator, FixedLocator)
    finally:
        phase.close()
        ordinary.close()


@pytest.mark.parametrize("orientation", ["vertical", "horizontal"])
def test_standalone_labels_survive_redraw(orientation: str) -> None:
    """Both public label APIs and the compatibility aliases survive updates."""
    fig, ax = plt.subplots()
    image = ax.imshow([[-2.0, 0.0], [1.0, 3.0]], vmin=-1, vmax=2)
    bar = HistColorbar(
        [-2.0, 0.0, 1.0, 3.0], image, ax=ax, orientation=orientation, extend="both"
    )
    try:
        bar.set_cbar_label("Phase (rad)")
        bar.set_hist_label("Pixel count")
        for method in (False, True):
            if method:
                bar.set_label("Phase (rad)", which="cbar")
                bar.set_label("Pixel count", which="hist")
            bar.update_data([-2.0, 0.0, 1.0, 3.0])
            fig.canvas.draw()
            assert (
                bar.cbar.ax.get_ylabel() == "Phase (rad)"
                if orientation == "vertical"
                else bar.cbar.ax.get_xlabel() == "Phase (rad)"
            )
            assert (
                bar.ax_hist.get_xlabel() == "Pixel count"
                if orientation == "vertical"
                else bar.ax_hist.get_ylabel() == "Pixel count"
            )
            assert len(bar.cbar._extend_patches) == 2
    finally:
        bar.remove()
        plt.close(fig)


def test_variable_switch_replaces_phase_formatter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The public notebook selector restores ordinary ticks and phase ticks."""
    import IPython.display

    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    monkeypatch.setattr(
        viewer, "_ipympl_canvas", lambda _figure: (_ for _ in ()).throw(ImportError())
    )
    monkeypatch.setattr(IPython.display, "display", lambda *_args: None)
    ds = SceneDataset.from_dataset(
        xr.Dataset(
            {
                "phase": (
                    ("y", "x"),
                    [[-3.0, -1.0], [1.0, 3.0]],
                    {"faninsar:role": "linear_phase", "units": "rad"},
                ),
                "ordinary": (("y", "x"), [[0.0, 1.0], [2.0, 3.0]], {"units": "rad"}),
            }
        )
    )
    view = ds.plot(variable="phase", interactive=True)
    try:
        selector = view._panel_controls[0]["variable"]
        count = len(view.figure.axes)
        for selected, locator in [
            (("ordinary", None), FixedLocator),
            (("phase", None), AutoPiLocator),
        ]:
            selector.value = selected
            view.figure.canvas.draw()
            assert isinstance(view.hist_colorbar.cbar.locator, locator)
            assert len(view.figure.axes) == count
    finally:
        view.close()
