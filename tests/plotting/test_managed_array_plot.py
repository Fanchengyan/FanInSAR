"""Managed array plots retain the selection-aware raster viewer contract."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask import delayed
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from faninsar.interferograms.readers._indexed import SceneDataset
from faninsar.timeseries.dataset import TimeSeriesDataset


def test_managed_array_uses_caller_axes_and_cleans_only_owned_artists() -> None:
    """Two views keep their caller's figure, axes, and independent layout."""
    ds = TimeSeriesDataset(
        {
            "cumulative_phase": (
                ("dates", "y", "x"),
                np.arange(8.0).reshape(2, 2, 2),
                {"units": "rad", "faninsar:role": "cumulative_phase"},
            )
        },
        coords={"dates": [1, 2], "y": [0, 1], "x": [0, 1]},
    )
    fig = Figure()
    FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)
    original = [ax.get_position(original=True).bounds for ax in axes]
    first = ds["cumulative_phase"].isel(dates=0).plot(ax=axes[0], interactive=False)
    second = ds["cumulative_phase"].isel(dates=1).plot(ax=axes[1], interactive=False)
    assert first.hist_colorbar is not None
    assert second.hist_colorbar is not None
    assert first.model.observation_axis is None
    assert first.image.axes is axes[0]
    assert first.hist_colorbar.ax_cbar.get_xlabel() == "rad"
    assert first.model.current.role == "cumulative_phase"
    fig.canvas.draw()
    assert first.hist_colorbar.ax.get_position().x1 <= axes[1].get_position().x0
    first.close()
    assert axes[0] in fig.axes
    assert axes[1] in fig.axes
    assert second.image in axes[1].images
    assert axes[0].get_position(original=True).bounds == pytest.approx(original[0])
    second.close()
    assert axes[1].get_position(original=True).bounds == pytest.approx(original[1])
    assert len(fig.axes) == 2


def test_managed_array_plot_overrides() -> None:
    """Explicit limits and colors apply to the selected raster and histogram."""
    ds = TimeSeriesDataset(
        {"cumulative_phase": (("y", "x"), [[-1.0, 0.0], [1.0, 2.0]], {"units": "rad"})}
    )
    view = ds["cumulative_phase"].plot(
        cmap="viridis", vmin=-2, vmax=3, interactive=False
    )
    assert view.image.get_cmap().name == "viridis"
    assert view.image.get_clim() == (-2, 3)
    assert view.hist_colorbar.cbar.mappable is view.image
    view.close()


def test_managed_array_reads_only_selected_observation() -> None:
    """Opening and changing frames do not read unvisited observations."""
    reads: list[int] = []

    @delayed
    def read(index: int) -> np.ndarray:
        reads.append(index)
        return np.full((2, 2), index, dtype=float)

    data = da.stack(
        [da.from_delayed(read(i), shape=(2, 2), dtype=float) for i in range(3)]
    )
    ds = TimeSeriesDataset(
        {"cumulative_phase": (("dates", "y", "x"), data, {"units": "rad"})},
        coords={"dates": [3, 1, 2], "y": [0, 1], "x": [0, 1]},
    )
    array = ds["cumulative_phase"]
    native = array.to_xarray()
    assert isinstance(native.data, da.Array)
    assert reads == []
    view = array.plot(ref_points=None, interactive=False)
    assert set(reads) == {0}
    assert view.model.observation_labels == (3, 1, 2)
    view._apply("set_observation_index", 2)
    assert set(reads) == {0, 2}
    view.close()


def test_nonspatial_owned_and_plain_xarray_plotting() -> None:
    """A nonspatial managed view is explicit while ordinary xarray is unchanged."""
    ds = TimeSeriesDataset(
        {"quality": ("dates", ["good", "poor"])}, coords={"dates": [1, 2]}
    )
    view = ds["quality"].plot(interactive=False)
    assert view.image is None
    assert "No eligible spatial raster" in view.ax.get_title()
    view.close()
    with pytest.raises(AttributeError, match="to_xarray"):
        ds["quality"].plot.line()
    plain = xr.DataArray([1.0, 2.0], dims="dates")
    assert len(plain.plot()) == 1


def test_managed_profile_uses_coordinates_units_and_caller_axes() -> None:
    """A numeric profile is an owned line with labeled coordinates and units."""
    ds = TimeSeriesDataset(
        {
            "los_displacement": (
                ("dates", "y", "x"),
                [[[1.0]], [[2.0]]],
                {"units": "mm"},
            )
        },
        coords={"dates": [2, 1], "y": [0], "x": [0]},
    )
    fig = Figure()
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_xlabel("Original x")
    ax.set_ylabel("Original y")
    (existing_line,) = ax.plot([0, 1], [0, 1])
    view = ds["los_displacement"].isel(y=0, x=0).plot(ax=ax, color="red")
    np.testing.assert_array_equal(view.line.get_xdata(), [2, 1])
    np.testing.assert_array_equal(view.line.get_ydata(), [1, 2])
    assert ax.get_xlabel() == "dates"
    assert ax.get_ylabel() == "los_displacement (mm)"
    assert view.line.get_color() == "red"
    view.close()
    assert ax in fig.axes
    assert list(ax.lines) == [existing_line]
    assert ax.get_xlabel() == "Original x"
    assert ax.get_ylabel() == "Original y"


def test_managed_coordinate_profile_displays_coordinate_name() -> None:
    """Coordinate adapters keep their public names out of the internal seam."""
    ds = TimeSeriesDataset(coords={"x": ("x", [2.0, 1.0], {"units": "m"})})
    for coordinate in (ds["x"], ds.coords["x"]):
        view = coordinate.plot(interactive=False)
        assert view.ax.get_xlabel() == "x"
        assert view.ax.get_ylabel() == "x (m)"
        view.close()


def test_managed_profile_uses_variable_specific_support() -> None:
    """A line masks only its own unsupported samples."""
    ds = SceneDataset.from_dataset(
        xr.Dataset(
            {"a": ("dates", [1.0, 2.0, 3.0]), "b": ("dates", [4.0, 5.0, 6.0])},
            coords={"dates": [1, 2, 3]},
        )
    )
    ds._faninsar_supports = {
        "a": xr.DataArray([True, False, True], dims="dates", coords=ds.coords),
        "b": xr.DataArray([False, True, True], dims="dates", coords=ds.coords),
    }
    view = ds["a"].plot(interactive=False)
    np.testing.assert_allclose(view.line.get_ydata(), [1, np.nan, 3], equal_nan=True)
    view.close()
