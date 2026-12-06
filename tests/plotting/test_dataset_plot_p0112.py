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
