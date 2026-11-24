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
