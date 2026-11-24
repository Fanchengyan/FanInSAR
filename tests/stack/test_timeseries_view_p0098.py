"""Tests for the committed Stack time-series view."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from faninsar import Pairs
from faninsar.data.query.points import Points
from faninsar.network._legacy_network import _Network as Network
from faninsar.processing.errors import InvalidProcessingStateError
from faninsar.stack.session import Stack
from faninsar.timeseries import TimeSeries
from tests.stack.test_reference_points import _stack, _write_geo_unwrapped

if TYPE_CHECKING:
    from pathlib import Path


def test_network_timeseries_roundtrip_and_rebind(tmp_path: Path) -> None:
    """Network retains scientific results through binding and reopening."""
    stack = _stack(tmp_path, dates=("20240101", "20240113"))
    _write_geo_unwrapped(stack, {"20240101_20240113": np.ones((1, 1))})
    result = stack.invert_timeseries()
    stack._refresh_network()
    network = stack._legacy_network
    assert network is not None
    stack._refresh_network()
    assert stack._legacy_network is network
    for view in (
        network,
        Stack.open(stack.config.work_dir)._legacy_network,
        Network.open(stack.config.work_dir),
    ):
        assert view is not None
        assert isinstance(view.timeseries, TimeSeries)
        np.testing.assert_equal(
            view.timeseries.phase_cumulative_rad, result.phase_cumulative_rad
        )
    assert stack.timeseries.default is not None


def test_network_rebind_hides_stale_and_surfaces_corruption(tmp_path: Path) -> None:
    """Network binding shares Stack's freshness and integrity checks."""
    stack = _stack(tmp_path, dates=("20240101", "20240113"))
    _write_geo_unwrapped(stack, {"20240101_20240113": np.ones((1, 1))})
    stack.invert_timeseries()
    unwrap_item = (
        stack.config.work_dir / "ifg/ml_1x1/20240101_20240113/unwrap/item.json"
    )
    original = unwrap_item.read_text()
    item = json.loads(original)
    item["properties"]["faninsar:write_id"] = "changed"
    unwrap_item.write_text(json.dumps(item))
    with pytest.raises(KeyError, match="No default"):
        _ = stack.timeseries.default
    assert Network.open(stack.config.work_dir).timeseries is None
    unwrap_item.write_text(original)
    item_path = stack.config.work_dir / "timeseries/item.json"
    item = json.loads(item_path.read_text())
    item["assets"]["timeseries"]["href"] = "missing.zarr"
    item_path.write_text(json.dumps(item))
    with pytest.raises((InvalidProcessingStateError, FileNotFoundError)):
        Network.open(stack.config.work_dir)


def test_committed_view_reference_selection_and_staleness(tmp_path: Path) -> None:
    """Reopen preserves the applied datum and only checks consumed pairs."""
    stack = _stack(tmp_path)
    phases = {
        "20240101_20240113": np.ones((2, 2), dtype=np.float32),
        "20240113_20240125": np.full((2, 2), 2, dtype=np.float32),
        "20240101_20240125": np.full((2, 2), 3, dtype=np.float32),
    }
    _write_geo_unwrapped(stack, phases)
    with pytest.raises(KeyError, match="No default"):
        _ = stack.timeseries.default
    stack.set_ref_points(Points([[10.5, 49.5]], crs="EPSG:4326"))
    result = stack.invert_timeseries(
        pairs=Pairs.from_names(["20240101_20240113", "20240113_20240125"])
    )
    assert result.to_dataset().attrs["validity_status"] == "available"
    stack.set_ref_points(None)
    view = stack.timeseries.default
    assert view is not None
    assert view.attrs["reference"]["policy"] == "common"
    assert view.attrs["validity_status"] == "available"
    assert (
        view.los_displacement.isel(dates=[2, 0]).attrs["reference"]["policy"]
        == "common"
    )
    with pytest.raises(AttributeError):
        stack.timeseries = None
    reopened = Stack.open(stack.config.work_dir)
    assert reopened.timeseries.default is not None
    detached = stack.invert_timeseries(pair_phases=phases, ref_points=None)
    assert detached.to_dataset().attrs["reference"] is None
    assert stack.timeseries.default.attrs["reference"]["policy"] == "common"
    item_path = stack.config.work_dir / "ifg/ml_1x1/20240101_20240113/unwrap/item.json"
    item = json.loads(item_path.read_text())
    item["properties"]["faninsar:write_id"] = "changed"
    item_path.write_text(json.dumps(item))
    with pytest.raises(KeyError, match="No default"):
        _ = stack.timeseries.default


def test_corrupt_committed_product_is_not_absence(tmp_path: Path) -> None:
    """A committed product with a missing payload surfaces an integrity error."""
    stack = _stack(tmp_path, dates=("20240101", "20240113"))
    _write_geo_unwrapped(stack, {"20240101_20240113": np.ones((1, 1))})
    stack.invert_timeseries()
    item_path = stack.config.work_dir / "timeseries/item.json"
    item = json.loads(item_path.read_text())
    item["assets"]["timeseries"]["href"] = "missing.zarr"
    item_path.write_text(json.dumps(item))
    with pytest.raises((InvalidProcessingStateError, FileNotFoundError)):
        _ = stack.timeseries.default


def test_ion_branch_visibility(tmp_path: Path) -> None:
    """A corrected product is checked against its corrected unwrap branch."""
    from tests.stack.test_p0080_ion_correction import (
        _IdentityUnwrapper,
        _stack_with_ifg,
        _write_ion,
    )

    stack = _stack_with_ifg(tmp_path, phase=0.4)
    _write_ion(stack, looks=(1, 1), shape=(2, 2), screen=0.1)
    stack.apply_ionosphere_correction(ion_multilook=(1, 1))
    stack.unwrap(_IdentityUnwrapper(), source="complex_ion")
    stack.invert_timeseries(phase="unwrapped_ion")
    assert stack.timeseries.default is not None
    stack._legacy_network.invert(phase="unwrapped_ion")
    assert stack.timeseries.default is not None


def test_stack_reads_its_unitless_legacy_product(tmp_path: Path) -> None:
    """A Stack can reopen its own legacy canonical result with bound inputs."""
    import zarr

    from faninsar.timeseries.io import read_timeseries

    stack = _stack(tmp_path, dates=("20240101", "20240113"))
    _write_geo_unwrapped(stack, {"20240101_20240113": np.ones((1, 1))})
    result = stack.invert_timeseries()
    path = stack.config.work_dir / "timeseries"
    group = zarr.open_group(str(path / "timeseries.zarr"), mode="a")
    metadata = dict(group.attrs["metadata"])
    metadata.pop("displacement_unit")
    group.attrs["metadata"] = metadata
    with pytest.raises(InvalidProcessingStateError, match="trusted_legacy_m"):
        read_timeseries(path)
    np.testing.assert_allclose(
        stack.timeseries.default.los_displacement, result.los_displacement
    )
    np.testing.assert_allclose(
        Stack.open(stack.config.work_dir).timeseries.default.los_displacement,
        result.los_displacement,
    )
