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
