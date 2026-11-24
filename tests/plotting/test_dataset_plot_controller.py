"""Focused tests for the Dataset Matplotlib controller and colorbar lifecycle."""

from types import SimpleNamespace

import matplotlib
import numpy as np

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from faninsar.plotting import HistColorbar
from faninsar.plotting.colormaps.picker import catalog, resolve_palette, sample_palette
from faninsar.plotting.viewer.matplotlib import DatasetPlot


class Model:
    """A tiny frame model that records scientific reads."""

    def __init__(self):
        self.variables = ("phase",)
        self.variable = "phase"
        self.observation_labels = ("a", "b")
        self.observation_index = 0
        self.observation = "a"
        self.burst_labels = ()
        self.burst = None
        self.reference_policy = "common"
        self.reference_enabled = False
        self.scale_mode = "locked"
        self.reads = 0
        self.current = self.frame(0)

    def frame(self, index):
        self.reads += 1
        return SimpleNamespace(
            values=np.arange(12).reshape(3, 4) + index,
            valid_mask=np.ones((3, 4), dtype=bool),
            extent=None,
            transform=None,
            variable="phase",
            role="phase",
            vmin=0.0,
            vmax=12.0,
            units="rad",
            title=str(index),
            reference_markers=None,
        )

    def set_observation_index(self, index):
        self.observation_index = index
        self.observation = self.observation_labels[index]
        self.current = self.frame(index)
        return self.current


def test_palette_updates_do_not_read_or_change_limits():
    model = Model()
    plot = DatasetPlot(model, interactive=False)
    original_reads = model.reads
    axes = len(plot.figure.axes)
    patches = len(plot.hist_colorbar.ax_hist.patches)
    callbacks = len(plot.image.callbacks.callbacks.get("changed", {}))
    for _ in range(50):
        plot.set_palette("SCM", "bam")
        plot.set_palette("matplotlib", "viridis", reverse=True)
    assert model.reads == original_reads
    assert plot.image.get_clim() == (0.0, 12.0)
    assert len(plot.figure.axes) == axes
    assert len(plot.hist_colorbar.ax_hist.patches) <= patches
    assert len(plot.image.callbacks.callbacks.get("changed", {})) == callbacks
    plot._apply("set_observation_index", 1)
    assert model.reads == original_reads + 1
    assert len(plot.hist_colorbar.ax_hist.patches) <= patches
    plot.close()
    assert not plot.image.callbacks.callbacks.get("changed", {})
    plot.close()


def test_hist_colorbar_updates_and_removal_disconnect():
    fig, ax = plt.subplots()
    data = np.arange(100).reshape(10, 10)
    image = ax.imshow(data)
    bar = HistColorbar(data, image, ax=ax)
    size = len(bar.ax_hist.patches)
    for _ in range(10):
        image.set_clim(10, 90)
        image.set_cmap("plasma")
        bar.update_data(data + 1)
    assert len(bar.ax_hist.patches) == size
    bar.remove()
    image.set_cmap("viridis")
    plt.close(fig)


def test_qualified_palette_collision_and_samples():
    entries = {(p.family, p.name) for p in catalog()}
    assert ("GMT", "gray") in entries
    assert ("cmocean", "gray") in entries
    assert resolve_palette("SCM", "bam").name == "bam"
    assert len(sample_palette("SCM", "bam", reverse=True, size=16)) == 16


def test_mask_values_and_missing_support_are_distinct():
    model = Model()
    model.current.role = "mask"
    model.current.values = np.array([[False, True], [False, True]])
    model.current.valid_mask = np.array([[True, True], [False, True]])
    plot = DatasetPlot(model, interactive=False)
    mapped = plot.image.cmap(plot.image.norm(np.array([0, 255])))
    assert not np.array_equal(mapped[0], mapped[1])
    assert np.ma.getmaskarray(plot.image.get_array())[1, 0]
    plot.set_palette("matplotlib", "viridis")
    assert plot.image.get_clim() == (-0.5, 255.5)
    plot.close()


def test_literal_labels_affine_overflow_and_palette_per_variable():
    model = Model()
    frame = model.current
    frame.role = "labels"
    frame.values = np.array([[-999, 257, 2**55 + 3], [257, 300, 301]], dtype=np.int64)
    frame.valid_mask = np.ones(frame.values.shape, dtype=bool)
    frame.transform = (2, 0.5, 10, 0.25, -3, 20)
    frame.clipped_low = True
    plot = DatasetPlot(model, interactive=False)
    expected = plot.ax.transData.transform((12.5, 17.25))
    np.testing.assert_allclose(plot.image.get_transform().transform((1, 1)), expected)
    assert plot.image.get_array()[0, 1] == 1
    assert plot.image.get_array()[0, 2] == 3
    assert "below minimum" in plot._overflow.get_text()
    plot.set_palette("SCM", "bam", reverse=True)
    model.variable = frame.variable = "other"
    plot._draw_frame(frame)
    plot.set_palette("matplotlib", "gray")
    model.variable = frame.variable = "phase"
    plot._draw_frame(frame)
    assert plot.image.get_cmap().name.startswith("bam")
    assert plot._palette_choices["phase"][3]
    plot.close()


def test_unprojected_complex_rejected():
    model = Model()
    model.current.values = np.ones((3, 4), dtype=complex)
    import pytest

    with pytest.raises(ValueError, match="explicit"):
        DatasetPlot(model, interactive=False)


def test_masked_large_integer_histogram_and_literal_ticks():
    model = Model()
    model.current.role = "labels"
    model.current.values = np.array([[2**55 + 3, 257], [-999, 513]], dtype=np.int64)
    model.current.valid_mask = np.array([[True, False], [True, True]])
    plot = DatasetPlot(model, interactive=False)
    try:
        assert np.ma.getmaskarray(plot.image.get_array())[0, 1]
        assert sorted(plot.hist_colorbar.data.tolist()) == [1, 3, 25]
        tick_labels = [
            tick.get_text() for tick in plot.hist_colorbar.cbar.ax.get_yticklabels()
        ]
        assert str(2**55 + 3) in tick_labels
        assert "513" in tick_labels
        assert "257" not in " ".join(tick_labels)
        assert plot.hist_colorbar.cbar.ax.get_ylabel() == "Color slot (ID modulo 256)"
    finally:
        plot.close()
