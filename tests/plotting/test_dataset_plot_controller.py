"""Focused tests for the Dataset Matplotlib controller and colorbar lifecycle."""

from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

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


@pytest.mark.parametrize("location", ["left", "right", "top", "bottom"])
@pytest.mark.parametrize("log", [False, True])
def test_hist_extensions_remain_attached_and_aligned_after_resize(
    location: str,
    log: bool,
) -> None:
    """Extensions and histogram stay aligned through redraws and resize."""
    fig, ax = plt.subplots()
    data = np.arange(100).reshape(10, 10)
    image = ax.imshow(data, vmin=10, vmax=90)
    bar = HistColorbar(data, image, ax=ax, location=location, log=log)
    try:
        for extend in ("both", "min", "max", "neither", "both"):
            bar._set_extend(extend)
            for size in ((6, 4), (9, 5)):
                fig.set_size_inches(*size)
                fig.canvas.draw()
                axis = 1 if location in ("left", "right") else 0
                bbox = bar.ax_cbar.get_window_extent()
                hist_bbox = bar.ax_hist.get_window_extent()
                ends = (bbox.y0, bbox.y1) if axis else (bbox.x0, bbox.x1)
                hist_ends = (
                    (hist_bbox.y0, hist_bbox.y1)
                    if axis
                    else (hist_bbox.x0, hist_bbox.x1)
                )
                np.testing.assert_allclose(ends, hist_ends, atol=0.01)
                assert (
                    len(bar.cbar._extend_patches)
                    == {"both": 2, "min": 1, "max": 1, "neither": 0}[extend]
                )
                for patch in bar.cbar._extend_patches:
                    coords = patch.get_transform().transform(patch.get_path().vertices)[
                        :, axis
                    ]
                    assert any(
                        np.count_nonzero(np.isclose(coords, end)) == 2 for end in ends
                    )
                assert all(not p.get_fill() for p in bar.hist._extend_patches)
                counts = [
                    p.get_width() if axis else p.get_height()
                    for p in bar.hist._histogram_patches
                ]
                limits = sorted(
                    bar.ax_hist.get_xlim() if axis else bar.ax_hist.get_ylim()
                )
                assert max(counts) <= limits[1]
                assert min(count for count in counts if count > 0) >= limits[0]
                assert (
                    sum(
                        p.get_width() if axis else p.get_height()
                        for p in bar.hist._histogram_patches
                    )
                    == 81
                )
    finally:
        bar.remove()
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
            tick.get_text() for tick in plot.hist_colorbar.cbar.ax.get_xticklabels()
        ]
        assert str(2**55 + 3) in tick_labels
        assert "513" in tick_labels
        assert "257" not in " ".join(tick_labels)
        assert plot.hist_colorbar.cbar.ax.get_xlabel() == "Color slot (ID modulo 256)"
    finally:
        plot.close()


def test_pair_panels_share_navigation_and_keep_independent_colormaps():
    model = Model()
    first = model.current
    first.component = "amplitude"
    second = model.frame(0)
    second.component = "phase"
    second.role = "wrapped_phase"
    model.frames = (first, second)
    plot = DatasetPlot(model, interactive=False, cmap="viridis")
    try:
        assert len(plot.images) == 2
        assert all(image.get_cmap().name == "viridis" for image in plot.images)
        plot.set_palette("matplotlib", "plasma", component="phase", reverse=True)
        assert plot.images[0].get_cmap().name == "viridis"
        assert plot.images[1].get_cmap().name == "plasma_r"
        plot.axes[0].set_xlim(1, 2)
        assert plot.axes[1].get_xlim() == (1, 2)
    finally:
        plot.close()


def test_desktop_hidden_controls_ignore_real_mouse_events(tmp_path):
    """Menu switches prevent overlapping hidden widgets from grabbing clicks."""
    from matplotlib.backend_bases import MouseEvent
    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer.model import FrameModel

    ds = SceneDataset(
        {"slc": (("y", "x"), np.ones((5, 6)) + 1j * np.arange(30).reshape(5, 6))}
    )
    plot = DatasetPlot(
        FrameModel(ds, variable="slc"), interactive=False, figsize=(10, 7), dpi=100
    )
    plot._make_desktop_controls()
    controls = {
        control.label.get_text(): control
        for control in plot._controls
        if hasattr(control, "label")
    }

    def click(widget):
        canvas = widget.ax.figure.canvas
        canvas.draw()
        x, y = widget.ax.transAxes.transform((0.5, 0.5))
        for event in ("button_press_event", "button_release_event"):
            canvas.callbacks.process(event, MouseEvent(event, canvas, x, y, button=1))
        assert canvas.mouse_grabber is None

    try:
        click(controls["Figure"])
        controls["Width (in) "].set_val("8")
        controls["Height (in) "].set_val("6")
        controls["DPI "].set_val("120")
        click(controls["Apply size"])
        np.testing.assert_allclose(plot.figure.get_size_inches(), [8, 6])
        assert plot.figure.dpi == 120
        click(controls["Export"])
        output = tmp_path / "export.png"
        controls["Save as "].set_val(str(output))
        click(controls["Save figure"])
        from PIL import Image

        with Image.open(output) as image:
            assert image.size == (960, 720)
        assert controls["Save as "].active and controls["Save figure"].active
        assert not controls["Apply size"].active
        click(controls["Display"])
        assert not controls["Save as "].active and not controls["Save figure"].active
    finally:
        plot.close()


def test_iq_signed_palette_and_overflow_do_not_overlap_titles():
    """Signed projections share the diverging palette; status stays below titles."""
    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer.model import FrameModel

    values = np.arange(100).reshape(10, 10) + 1j * np.arange(100).reshape(10, 10)
    ds = SceneDataset({"slc": (("y", "x"), values)})
    for figsize in ((10, 5), (8, 6), (5, 4)):
        model = FrameModel(ds, variable="slc", component="iq")
        plot = DatasetPlot(model, interactive=False, figsize=figsize, dpi=120)
        try:
            assert [image.cmap.name for image in plot.images] == ["RdBu_r", "RdBu_r"]
            plot.figure.canvas.draw()
            for index, state in enumerate(plot._panel_states):
                status = state["_overflow"]
                if status.get_text():
                    assert status.get_text() not in state["ax"].title.get_text()
                    assert status.get_visible() == (index == 0)
        finally:
            plot.close()


def test_zoom_survives_projection_and_palette_changes():
    """The same raster keeps user zoom across panel reconstruction."""
    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer.model import FrameModel

    values = np.arange(30).reshape(5, 6) + 1j * np.arange(30).reshape(5, 6)
    model = FrameModel(SceneDataset({"slc": (("y", "x"), values)}), variable="slc")
    plot = DatasetPlot(model, interactive=False)
    try:
        plot.ax.set_xlim(1, 3)
        plot.ax.set_ylim(4, 2)
        for component in ("iq", "real", "amplitude_phase"):
            plot._apply("set_component", component)
            plot.set_palette("matplotlib", "plasma")
            np.testing.assert_allclose(plot.ax.get_xlim(), (1, 3))
            np.testing.assert_allclose(plot.ax.get_ylim(), (4, 2))
    finally:
        plot.close()


def test_comparison_preserves_axes_view_and_independent_panel_settings() -> None:
    """Adding, configuring and removing panels preserves independent settings."""
    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer.model import FrameModel

    dataset = SceneDataset(
        {
            "first": (("y", "x"), np.arange(30, dtype=float).reshape(5, 6)),
            "second": (("y", "x"), np.arange(30, dtype=float).reshape(5, 6) * 2),
        }
    )
    plot = DatasetPlot(FrameModel(dataset, variable="first"), interactive=False)
    try:
        original_ax = plot.ax
        original_ax.set_xlim(1, 3)
        plot._add_panel()
        assert plot.axes[0] is original_ax
        assert plot._frames()[1] is None
        plot._select_panel(1, "second", None)
        assert plot.axes[0].get_xlim() == (1, 3)
        assert plot.axes[1].get_xlim() == (1, 3)
        plot.set_palette("matplotlib", "plasma", panel=1)
        assert plot.images[1].get_cmap().name == "plasma"
        assert plot.images[0].get_cmap().name != "plasma"
        plot._apply("set_limits", 2, 8, panel=1)
        assert plot.images[1].get_clim() == (2, 8)
        assert plot.images[0].get_clim() != (2, 8)
        plot.axes[1].set_xlim(2, 4)
        assert plot.axes[0].get_xlim() == (2, 4)
        plot._remove_panel(1)
        assert plot.ax is original_ax
        assert plot.ax.get_xlim() == (2, 4)
    finally:
        plot.close()


def test_inserting_pair_preserves_following_panel() -> None:
    """A pair inserted before an existing panel retains its artists and palette."""
    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer.model import FrameModel

    dataset = SceneDataset(
        {
            "slc": (("y", "x"), np.ones((4, 5), dtype=complex) * (1 + 2j)),
            "other": (("y", "x"), np.arange(20, dtype=float).reshape(4, 5)),
        }
    )
    plot = DatasetPlot(FrameModel(dataset, variable="other"), interactive=False)
    try:
        plot._add_panel()
        plot._select_panel(1, "other", None)
        plot.set_palette("matplotlib", "plasma", panel=1)
        ax = plot.axes[1]
        plot._select_panel(0, "slc", "iq")
        assert len(plot.axes) == 3
        assert plot.axes[2] is ax
        assert plot.images[2].get_cmap().name == "plasma"
        assert plot._panel_selections() == [
            ("slc", "real"),
            ("slc", "imag"),
            ("other", None),
        ]
    finally:
        plot.close()
