"""Public Matplotlib controller comparison and native save behavior."""

import numpy as np
import pytest
import xarray as xr

from faninsar.plotting.viewer.matplotlib import DatasetPlot


def test_ordered_complex_panels_coordinates_layout_and_filename(tmp_path):
    dataset = xr.Dataset(
        {
            "current": (("time", "member", "y", "x"), np.ones((2, 2, 4, 5), complex)),
            "amplitude": (("time", "member", "y", "x"), np.ones((2, 2, 4, 5))),
        },
        coords={"time": ["first", "second"], "member": ["a", "b"]},
    )
    view = DatasetPlot(
        dataset,
        variables=["current", "amplitude", "current"],
        compare_coords="member",
        frame_coord="time",
        ncols=2,
        layout="manual",
        subplots_adjust={"wspace": 0.5},
        interactive=False,
    )
    try:
        assert len(view.axes) == 5
        assert [item[0] for item in view._panel_selections()] == [
            "current",
            "amplitude",
            "current",
        ]
        assert view.figure.subplotpars.wspace == 0.5
        view.set_panel(1, member="b")
        assert view._comparison.panel_coordinates[1]["member"] == "b"
        assert view._comparison.panel_coordinates[0]["member"] == "a"
        first = view.figure.canvas.get_default_filename()
        second = view.figure.canvas.get_default_filename()
        assert first != second and "member-b" in first and "obs-first" in first
        path = tmp_path / "explicit-name.png"
        view.figure.savefig(path)
        assert path.exists()
    finally:
        view.close()


def test_figure_layout_validation_and_caller_axes():
    import matplotlib.pyplot as plt

    dataset = xr.Dataset({"a": (("y", "x"), np.ones((4, 5)))})
    fig, ax = plt.subplots()
    try:
        original = fig.canvas.get_default_filename
        with pytest.raises(ValueError, match="Caller-owned"):
            DatasetPlot(dataset, ax=ax, layout="tight", interactive=False)
        view = DatasetPlot(dataset, ax=ax, interactive=False)
        assert fig.canvas.get_default_filename == original
        view.close()
        with pytest.raises(ValueError, match="requires"):
            DatasetPlot(dataset, subplots_adjust={"wspace": 0.1}, interactive=False)
        with pytest.raises(ValueError, match="positive"):
            DatasetPlot(dataset, ncols=0, interactive=False)
    finally:
        plt.close(fig)


def test_public_type_notebook_figure_controls_use_cached_frames(monkeypatch):
    """Figure controls change layout without reading the selected data again."""
    import faninsar as fi
    from faninsar.plotting.viewer import matplotlib as viewer

    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    dataset = xr.Dataset(
        {"a": (("y", "x"), np.ones((4, 5))), "b": (("y", "x"), np.ones((4, 5)))}
    )
    view = fi.DatasetPlot(dataset, variables=["a", "b"], interactive=True)
    try:
        assert type(view) is fi.DatasetPlot
        assert str(type(view)) == "<class 'faninsar.DatasetPlot'>"
        assert "faninsar.DatasetPlot" in repr(view)
        assert view._spacing_widgets["wspace"].layout.display == "none"
        monkeypatch.setattr(
            view._comparison, "refresh", lambda **_: pytest.fail("layout reread")
        )
        view._layout_widget.value = "manual"
        view._spacing_widgets["wspace"].value = 0.75
        view._columns_widget.value = 1
        next(
            c
            for c in view._controls
            if getattr(c, "description", "") == "Apply figure settings"
        ).click()
        assert view.figure.subplotpars.wspace == 0.75
        assert (
            view.axes[1]
            .get_subplotspec()
            .get_topmost_subplotspec()
            .get_gridspec()
            .ncols
            == 1
        )
        view._layout_widget.value = "constrained"
        next(
            c
            for c in view._controls
            if getattr(c, "description", "") == "Apply figure settings"
        ).click()
        assert (
            view.figure.get_layout_engine().__class__.__name__
            == "ConstrainedLayoutEngine"
        )
        assert view._spacing_widgets["wspace"].layout.display == "none"
    finally:
        view.close()


def test_desktop_figure_layout_and_spacing_use_cached_frames(monkeypatch):
    """Desktop figure settings update the axes grid and preserve manual spacing."""
    from matplotlib.widgets import Button

    dataset = xr.Dataset(
        {"a": (("y", "x"), np.ones((4, 5))), "b": (("y", "x"), np.ones((4, 5)))}
    )
    view = DatasetPlot(dataset, variables=["a", "b"], interactive=False)
    try:
        view._make_desktop_controls()
        controls = {
            c.label.get_text(): c for c in view._controls if isinstance(c, Button)
        }
        controls["Figure"]._observers.process("clicked", None)
        assert not view._desktop_spacing["wspace"].ax.get_visible()
        for _ in range(3):
            view._desktop_layout_choice._observers.process("clicked", None)
        assert view._desktop_spacing["wspace"].ax.get_visible()
        monkeypatch.setattr(
            view._comparison, "refresh", lambda **_: pytest.fail("layout reread")
        )
        view._desktop_columns.set_val("1")
        view._desktop_spacing["wspace"].set_val("0.8")
        controls["Apply size"]._observers.process("clicked", None)
        assert view.figure.subplotpars.wspace == 0.8
        assert (
            view.axes[1]
            .get_subplotspec()
            .get_topmost_subplotspec()
            .get_gridspec()
            .ncols
            == 1
        )
        assert view._layout == "manual"
    finally:
        view.close()


def test_layout_engine_switch_rebuilds_colorbars_without_rereading(
    monkeypatch, tmp_path
):
    """Both layout engine directions retain axes, limits, and valid colorbars."""
    dataset = xr.Dataset(
        {
            "a": (("y", "x"), np.arange(20).reshape(4, 5)),
            "b": (("y", "x"), np.ones((4, 5))),
        }
    )
    view = DatasetPlot(dataset, variables=["a", "b"], interactive=False)
    try:
        axes = view.axes
        axes[0].set_xlim(0.5, 2.5)
        axes[0].set_ylim(2.5, 0.5)
        limits = (axes[0].get_xlim(), axes[0].get_ylim())
        count = len(view.figure.axes)
        monkeypatch.setattr(
            view._comparison, "refresh", lambda **_: pytest.fail("layout reread")
        )
        for layout, expected in (
            ("tight", "TightLayoutEngine"),
            ("constrained", "ConstrainedLayoutEngine"),
            ("tight", "TightLayoutEngine"),
            ("manual", None),
            ("constrained", "ConstrainedLayoutEngine"),
            (None, None),
        ):
            view._set_figure_layout(layout, 2)
            view.figure.canvas.draw()
            engine = view.figure.get_layout_engine()
            assert (type(engine).__name__ if engine else None) == expected
            assert view.axes == axes
            assert (axes[0].get_xlim(), axes[0].get_ylim()) == limits
            assert len(view.figure.axes) == count
            assert all(
                item.figure is view.figure for ax in axes for item in ax._colorbars
            )
        output = tmp_path / "native.png"
        view.figure.savefig(output)
        assert output.exists()
    finally:
        view.close()
