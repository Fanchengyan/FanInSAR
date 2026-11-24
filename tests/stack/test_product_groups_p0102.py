"""Named product group and immutable snapshot integration tests."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from tests.stack.test_indexed_stack import _stack_with_ifg


def test_scene_group_snapshots_reopen_and_reject_partial_writes(tmp_path):
    """Published versions are pinned and selected leaves cannot publish updates."""
    stack = _stack_with_ifg(tmp_path)
    group = stack.scenes
    assert group is stack.scenes
    assert list(group) == []
    source = group.default
    first = stack.add_scenes("corrected", source)
    assert group.corrected.identical(first)
    values = xr.zeros_like(first.slc)
    updated = first.add_variable("corrected_phase", values)
    assert "corrected_phase" not in first
    assert "corrected_phase" in updated
    assert "corrected_phase" in group["corrected"]
    with pytest.raises(ValueError, match="complete bound"):
        updated.isel(dates=[0]).add_variable("partial", values.isel(dates=[0]))
    with pytest.raises(RuntimeError, match="conflict"):
        first.add_variable("stale", values)
    assert "corrected" in stack.children["scenes"].children
    with pytest.raises(ValueError):
        stack.add_scenes("sel", source)


def test_manual_timeseries_and_units(tmp_path):
    """Manual publication covers all data and enforces displacement units."""
    stack = _stack_with_ifg(tmp_path)
    data = xr.Dataset(
        {"los_displacement": ("dates", np.array([1.0, 2.0]))}, coords={"dates": [1, 2]}
    )
    with pytest.raises(ValueError, match="mm"):
        stack.add_timeseries("trial", data)
    data.los_displacement.attrs["units"] = "mm"
    with stack.add_timeseries("trial", like=data) as writer:
        for region in writer["los_displacement"].regions():
            writer["los_displacement"][region] = data.los_displacement.data[region]
    leaf = stack.timeseries.trial
    np.testing.assert_array_equal(leaf.los_displacement.values, [1, 2])
    assert leaf.los_displacement.attrs["units"] == "mm"
