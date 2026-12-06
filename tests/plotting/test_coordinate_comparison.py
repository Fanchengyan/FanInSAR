"""Scientific selection contracts shared by public dataset viewers."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from faninsar.plotting.viewer.model import build_comparison


def test_ordered_complex_and_static_panels_use_independent_coordinates() -> None:
    """Each requested variable produces a logical panel with scoped selections."""
    values = np.arange(2 * 2 * 2 * 3).reshape(2, 2, 2, 3)
    dataset = xr.Dataset(
        {
            "signal": (("time", "band", "y", "x"), values + 1j * values),
            "static": (("y", "x"), np.ones((2, 3))),
        },
        coords={"time": [10, 10], "wavelength": ("band", [7, 5])},
    )
    comparison = build_comparison(
        dataset,
        variables=["signal", "static", "signal"],
        compare_coords="wavelength",
        frame_coord="time",
    )
    assert [len(panel.frames) for panel in comparison.panels] == [2, 1, 2]
    comparison.set_panel(0, wavelength=5)
    comparison.set_observation_index(1)
    np.testing.assert_array_equal(comparison.panels[0].frames[0].values, values[1, 1])
    np.testing.assert_array_equal(comparison.panels[2].frames[0].values, values[1, 0])
    assert comparison.panels[1].frame is not None
    comparison.close()


def test_native_spatial_fallback_and_first_variable_default() -> None:
    """Native datasets retain input order and accept regular geographic axes."""
    dataset = xr.Dataset(
        {
            "first": (("latitude", "longitude"), np.ones((2, 3))),
            "phase": (("latitude", "longitude"), np.zeros((2, 3))),
        }
    )
    comparison = build_comparison(dataset)
    assert comparison.panels[0].variable == "first"
    assert comparison.panels[0].frame is not None
    assert comparison.observation_labels == ()
    comparison.close()


@pytest.mark.parametrize("labels", [[1, 1], [1, np.nan], ["a", None]])
def test_invalid_comparison_labels_rejected(labels: list[object]) -> None:
    """Coordinate selection rejects duplicate and missing comparison labels."""
    dataset = xr.Dataset(
        {"v": (("band", "y", "x"), np.ones((2, 2, 2)))}, coords={"band": labels}
    )
    with pytest.raises(ValueError, match="unique nonempty"):
        build_comparison(dataset, compare_coords="band")


def test_reject_unresolved_dimension_and_empty_selectors() -> None:
    """Unspecified non-spatial dimensions and empty selectors are errors."""
    dataset = xr.Dataset({"v": (("band", "y", "x"), np.ones((2, 2, 2)))})
    with pytest.raises(ValueError, match="unresolved"):
        build_comparison(dataset)
    with pytest.raises(ValueError, match="variables"):
        build_comparison(dataset, variables=[])
    with pytest.raises(ValueError, match="compare_coords"):
        build_comparison(dataset, compare_coords=[])


def test_panel_scales_persist_through_frame_and_coordinate_changes() -> None:
    """Manual limits and policies belong to the logical panel, including I/Q."""
    dataset = xr.Dataset(
        {
            "z": (
                ("time", "member", "y", "x"),
                np.arange(16).reshape(2, 2, 2, 2) * (1 + 1j),
            )
        },
        coords={"time": [0, 1], "member": [0, 1]},
    )
    comparison = build_comparison(
        dataset, variables=["z", "z"], compare_coords="member", frame_coord="time"
    )
    comparison.set_limits(1, -2, 3)
    comparison.set_scale_mode(1, "per_frame")
    comparison.set_observation_index(1)
    comparison.set_panel(1, member=1)
    assert comparison.scale_mode_for(1) == "per_frame"
    assert [(f.vmin, f.vmax) for f in comparison.panels[1].frames] == [(-3, 3)] * 2
    assert comparison.scale_mode_for(0) == "locked"
    comparison.reset_limits(1)
    assert comparison.panels[1].frames[0].vmax != 3
    comparison.close()


def test_failed_panel_selection_keeps_previous_selection() -> None:
    """A selection failing dimension validation leaves the previous view intact."""
    dataset = xr.Dataset(
        {
            "good": (("y", "x"), np.ones((2, 2))),
            "bad": (("extra", "y", "x"), np.ones((2, 2, 2))),
        }
    )
    comparison = build_comparison(dataset, variables="good")
    previous = comparison.panels[0].frame
    with pytest.raises(ValueError, match="unresolved"):
        comparison.set_selection(0, "bad")
    assert comparison.panels[0].variable == "good"
    assert comparison.panels[0].frame is previous
    comparison.close()


def test_native_multilook_unavailable_and_duplicate_positions(tmp_path) -> None:
    """Different native grids preserve unavailable observations and positions."""
    from tests.plotting.test_dataset_explorer import _public_multilook_inventory

    inventory = _public_multilook_inventory(tmp_path, extra_pair=True).isel(
        pairs=[1, 0, 1]
    )
    comparison = build_comparison(inventory, variables="wrapped_phase", ref_points=None)
    assert comparison.panels[0].frame.values.shape == (12, 16)
    comparison.set_panel(0, looks=comparison.looks[1])
    assert comparison.panels[0].frame is None
    comparison.set_observation_index(1)
    assert comparison.panels[0].frame.values.shape == (6, 8)
    comparison.set_observation_index(2)
    assert comparison.panels[0].frame is None
    comparison.set_panel(0, looks=comparison.looks[0])
    np.testing.assert_allclose(comparison.panels[0].frame.values, 1.1, rtol=1e-5)
    comparison.close()


def test_datetime_coordinate_and_spatial_role_validation() -> None:
    """Dates retain ordered labels while spatial coordinates cannot navigate."""
    dataset = xr.Dataset(
        {"v": (("time", "latitude", "longitude"), np.ones((2, 2, 3)))},
        coords={
            "time": np.array(["2020-01-02", "2020-01-01"], dtype="datetime64[D]"),
            "latitude": [1, 2],
            "longitude": [3, 4, 5],
        },
    )
    comparison = build_comparison(dataset, frame_coord="time")
    assert comparison.observation_labels == tuple(dataset.time.values)
    comparison.set_observation_index(1)
    assert comparison.panels[0].frame is not None
    comparison.close()
    with pytest.raises(ValueError, match="comparison dimension"):
        build_comparison(dataset, compare_coords="latitude", frame_coord="time")
    with pytest.raises(ValueError, match="non-spatial"):
        build_comparison(dataset, frame_coord="longitude")
    bad = dataset.assign_coords(
        time=[np.datetime64("NaT"), np.datetime64("2020-01-01")]
    )
    with pytest.raises(ValueError, match="null"):
        build_comparison(bad, frame_coord="time")


def test_lat_lon_and_auxiliary_spatial_coords_cannot_navigate() -> None:
    """Recognized geographic axes remain spatial even with auxiliary coordinates."""
    dataset = xr.Dataset(
        {"v": (("time", "lat", "lon"), np.ones((2, 2, 3)))},
        coords={"time": [0, 1], "lat": [10, 20], "lon": [30, 40, 50]},
    )
    for name in ("lat", "lon"):
        with pytest.raises(ValueError, match="non-spatial"):
            build_comparison(dataset, frame_coord=name)
        with pytest.raises(ValueError, match="comparison dimension"):
            build_comparison(dataset, compare_coords=name, frame_coord="time")
    view = build_comparison(dataset, frame_coord="time")
    assert view.panels[0].frame.values.shape == (2, 3)
    view.close()
    auxiliary = dataset.rename({"lat": "row", "lon": "col"}).assign_coords(
        latitude=("row", [10, 20]), longitude=("col", [30, 40, 50])
    )
    with pytest.raises(ValueError, match="non-spatial"):
        build_comparison(auxiliary, frame_coord="row")


def test_managed_scalar_frame_and_empty_categorical_array() -> None:
    """Scalar observations do not create frame selectors and empty views survive."""
    from faninsar.plotting.viewer.managed import array_as_dataset
    from faninsar.timeseries.dataset import TimeSeriesDataset

    dataset = TimeSeriesDataset(
        {
            "v": (("dates", "y", "x"), np.ones((2, 2, 2))),
            "quality": ("dates", ["good", "poor"]),
        },
        coords={"dates": [1, 2], "x": [0, 1], "y": [0, 1]},
    )
    comparison = build_comparison(array_as_dataset(dataset["v"].isel(dates=0)))
    assert comparison.observation_labels == ()
    assert comparison.panels[0].frame is not None
    comparison.close()
    comparison = build_comparison(array_as_dataset(dataset["quality"]))
    assert comparison.panels[0].frame is None
    assert "No eligible spatial raster" in comparison.panels[0].error
    comparison.close()


def test_selection_restores_variable_scale_and_resolution() -> None:
    """Switching a panel variable retains its scales and resolution policy."""
    dataset = xr.Dataset(
        {
            "first": (("y", "x"), np.ones((2, 2))),
            "second": (("y", "x"), np.ones((2, 2)) * 2),
        }
    )
    comparison = build_comparison(dataset, variables="first")
    comparison.set_limits(0, -1, 1)
    comparison.set_scale_mode(0, "per_frame")
    comparison.set_selection(0, "second")
    comparison.set_selection(0, "first")
    assert (comparison.panels[0].frame.vmin, comparison.panels[0].frame.vmax) == (-1, 1)
    assert comparison.scale_mode_for(0) == "per_frame"
    comparison.set_full_resolution(True)
    assert comparison.panel_model(0).full_resolution
    comparison.set_selection(0, "second")
    assert comparison.panel_model(0).full_resolution
    comparison.close()


def test_scalar_complex_selection_survives_coordinate_and_frame_changes() -> None:
    """Legacy scalar projections remain scalar across panel and frame updates."""
    values = np.arange(1, 17).reshape(2, 2, 2, 2) * (3 + 4j)
    dataset = xr.Dataset(
        {
            "z": (("time", "band", "y", "x"), values),
            "real_variable": (("y", "x"), np.ones((2, 2))),
        },
        coords={"time": [0, 1], "band": ["a", "b"]},
    )
    comparison = build_comparison(
        dataset, variables="z", compare_coords="band", frame_coord="time"
    )
    assert len(comparison.panels[0].frames) == 2
    for component, expected in (
        ("amplitude", np.abs),
        ("phase", np.angle),
        ("real", np.real),
        ("imag", np.imag),
    ):
        comparison.set_selection(0, "z", component)
        assert len(comparison.panels[0].frames) == 1
        comparison.set_panel(0, band="b")
        comparison.set_observation_index(1)
        np.testing.assert_allclose(
            comparison.panels[0].frame.values, expected(values[1, 1])
        )
        comparison.set_panel(0, band="a")
        comparison.set_observation_index(0)
    for invalid in ("iq", "amplitude_phase", "unknown"):
        with pytest.raises(ValueError, match="scalar projection"):
            comparison.set_selection(0, "z", invalid)
    with pytest.raises(ValueError, match="requires a complex variable"):
        comparison.set_selection(0, "real_variable", "amplitude")
    assert comparison.panels[0].variable == "z"
    assert comparison.panels[0].component == "imag"
    comparison.set_selection(0, "z", None)
    assert len(comparison.panels[0].frames) == 2
    comparison.close()


def test_public_defaults_and_viewer_menus_exclude_non_rasters(monkeypatch) -> None:
    """Both actual viewers show only variables with eligible raster dimensions."""
    import faninsar as fi
    from faninsar.plotting.viewer import matplotlib as viewer
    from faninsar.plotting.viewer.managed import MetadataDataset

    dataset = xr.Dataset(
        {
            "quality": (("time", "band"), np.ones((2, 3))),
            "image": (("time", "y", "x"), np.ones((2, 3, 4))),
            "other": (("time", "y", "x"), np.full((2, 3, 4), 2.0)),
            "text": (("time", "y", "x"), np.full((2, 3, 4), "bad")),
            "unresolved": (("time", "band", "y", "x"), np.ones((2, 3, 3, 4))),
        },
        coords={"time": [0, 1], "band": [0, 1, 2]},
    )
    monkeypatch.setattr(viewer, "_notebook", lambda: True)
    plot = fi.DatasetPlot(dataset=dataset, frame_coord="time", interactive=True)
    explorer = MetadataDataset(dataset).explore(frame_coord="time")
    try:
        assert plot.model.variable == explorer.model.variable == "image"
        plot_options = dict(plot._panel_controls[0]["variable"].options)
        explorer_options = explorer.variable.options
        assert {v[0] for v in plot_options.values() if v} == {"image", "other"}
        assert {v[0] for v in explorer_options.values()} == {"image", "other"}
        with pytest.raises(ValueError, match="unresolved or ambiguous"):
            fi.DatasetPlot(dataset=dataset, variables="quality", frame_coord="time")
        with pytest.raises(ValueError, match="unresolved or ambiguous"):
            fi.DatasetPlot(dataset=dataset, variables="text", frame_coord="time")
    finally:
        plot.close()
        explorer.close()


def test_public_signature_and_synthetic_spatial_dimensions() -> None:
    """Public constructor and managed accessors advertise current controls."""
    import inspect

    import faninsar as fi
    from faninsar.plotting.viewer.accessor import (
        DatasetPlotAccessor,
        DatasetViewerMixin,
    )
    from faninsar.plotting.viewer.managed import ArrayPlotAccessor, ArrayViewerMixin

    constructor = inspect.signature(fi.DatasetPlot)
    assert next(iter(constructor.parameters)) == "dataset"
    assert constructor.parameters["dataset"].annotation != inspect.Parameter.empty
    plot_params = {
        "variables",
        "compare_coords",
        "frame_coord",
        "layout",
        "ncols",
        "subplots_adjust",
        "figsize",
        "dpi",
    }
    explore_params = {
        "variables",
        "compare_coords",
        "frame_coord",
        "layout",
        "width",
        "height",
        "gap",
    }
    for method in (DatasetPlotAccessor.__call__, ArrayPlotAccessor.__call__):
        parameters = inspect.signature(method).parameters
        assert plot_params <= set(parameters)
        assert "variable" not in parameters and "component" not in parameters
    for method in (DatasetViewerMixin.explore, ArrayViewerMixin.explore):
        parameters = inspect.signature(method).parameters
        assert explore_params <= set(parameters)
        assert "variable" not in parameters and "component" not in parameters
    dataset = xr.Dataset(
        {
            "quality": (("time", "band"), np.ones((2, 3))),
            "image": (("time", "row", "column"), np.ones((2, 1, 4))),
        },
        coords={"time": [1, 2]},
    )
    plot = fi.DatasetPlot(dataset=dataset, frame_coord="time", interactive=False)
    try:
        assert plot.model.variable == "image"
        assert plot.model.current.values.shape == (1, 4)
    finally:
        plot.close()
