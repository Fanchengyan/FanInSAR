"""Capability discovery and support propagation on typed raster views."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr

from faninsar.network.readers._indexed import SceneDataset, _ProductDataArray
from tests.network.test_indexed_burst_regressions import _scene_stack

if TYPE_CHECKING:
    from pathlib import Path


def test_capabilities_follow_physical_selection(tmp_path: Path) -> None:
    """Only qualified spatial layouts offer direct scientific methods."""
    array = _scene_stack(tmp_path).scenes.amplitude.isel(dates=0)
    assert hasattr(array, "merge_bursts")
    assert hasattr(array, "geocode")
    point = array.isel(y=0, x=0)
    assert not hasattr(point, "merge_bursts")
    assert not hasattr(point, "geocode")
    assert "merge_bursts" not in dir(point)
    assert "geocode" not in dir(point)
    incompatible = array.isel(bursts=0, drop=True) + array.isel(bursts=1, drop=True)
    assert not hasattr(incompatible, "merge_bursts")
    assert not hasattr(incompatible, "geocode")
    dropped = array.where(array.x < 4, drop=True)
    assert dropped.valid_mask.sizes == dropped.sizes
    assert hasattr(dropped, "merge_bursts")
    merged = array.merge_bursts()
    assert not hasattr(merged, "merge_bursts")


def test_binary_source_identity_uses_layout_generation(tmp_path: Path) -> None:
    """Matching committed layouts work across roots; different commits do not."""
    array = _scene_stack(tmp_path).scenes.amplitude.isel(dates=0)
    source = copy.copy(array._faninsar_source)
    path, generation = source._layout_generation
    source._layout_generation = (path.parent / "copied-layout", generation)
    source._stack = SimpleNamespace(
        config=SimpleNamespace(work_dir=tmp_path / "other-root")
    )
    equivalent = _ProductDataArray.from_array(
        array, source=source, support=array.valid_mask
    )
    assert hasattr(array + equivalent, "merge_bursts")
    source._layout_generation = (path, "different-generation")
    assert not hasattr(array + equivalent, "merge_bursts")


def test_geographic_binary_supports_are_per_variable() -> None:
    """Compatible geographic variables intersect their individual masks."""
    data = xr.Dataset(
        {"a": (("y", "x"), np.ones((2, 3))), "b": (("y", "x"), np.ones((2, 3)))},
        coords={"y": [1, 0], "x": [0, 1, 2]},
    ).rio.write_crs("EPSG:4326")
    first = xr.DataArray(
        [[True, False, True], [True, True, True]],
        dims=("y", "x"),
        coords={"y": [1, 0], "x": [0, 1, 2]},
    )
    second = xr.DataArray(
        [[True, True, False], [True, True, True]], dims=("y", "x"), coords=first.coords
    )
    left = SceneDataset.from_dataset(data, supports={"a": first, "b": second})
    right = SceneDataset.from_dataset(data, supports={"a": second, "b": first})
    result = left + right
    for name in ("a", "b"):
        np.testing.assert_array_equal(result[name].valid_mask, first & second)
        assert not hasattr(result[name], "geocode")
        assert not hasattr(result[name], "merge_bursts")


def test_where_drop_and_callable_other_preserve_native_values() -> None:
    """Masking keeps xarray values and aligns support with dropped labels."""
    plain = xr.DataArray(
        np.arange(6).reshape(2, 3),
        dims=("y", "x"),
        coords={"y": [0, 1], "x": [0, 1, 2]},
    )
    support = xr.ones_like(plain, dtype=bool)
    array = _ProductDataArray.from_array(plain, support=support)
    actual = array.where(lambda item: item.x > 0, drop=True)
    expected = plain.where(lambda item: item.x > 0, drop=True)
    xr.testing.assert_equal(actual.variable, expected.variable)
    assert actual.valid_mask.sizes == actual.sizes
    np.testing.assert_array_equal(actual.valid_mask, np.ones((2, 2), dtype=bool))
    actual = array.where(lambda item: item.x > 0, other=lambda item: item + 10)
    expected = plain.where(lambda item: item.x > 0, other=lambda item: item + 10)
    xr.testing.assert_equal(actual.variable, expected.variable)


def test_dataset_where_drop_aligns_each_support() -> None:
    """Dataset masking retains selected shapes and independent support."""
    data = xr.Dataset(
        {"a": (("y", "x"), np.ones((2, 3))), "b": (("y", "x"), np.ones((2, 3)))},
        coords={"y": [0, 1], "x": [0, 1, 2]},
    )
    supports = {name: xr.ones_like(data[name], dtype=bool) for name in data}
    view = SceneDataset.from_dataset(data, supports=supports)
    result = view.where(lambda item: item.x > 0, drop=True)
    for name in result:
        assert result[name].valid_mask.sizes == result[name].sizes


def test_drop_preserves_remaining_support() -> None:
    """Dropping variables and coordinates keeps support aligned."""
    data = xr.Dataset(
        {"a": (("y", "x"), np.ones((2, 3))), "b": (("y", "x"), np.ones((2, 3)))},
        coords={"y": [0, 1], "x": [0, 1, 2]},
    )
    supports = {name: xr.ones_like(data[name], dtype=bool) for name in data}
    view = SceneDataset.from_dataset(data, supports=supports)
    result = view.drop_vars("b").a.drop_sel(x=0)
    assert result.valid_mask.sizes == result.sizes
    np.testing.assert_array_equal(result.valid_mask.x.values, result.x.values)


def test_relabelled_physical_coordinates_fail_closed(tmp_path: Path) -> None:
    """Changing pixel or burst identities removes both direct and legacy operations."""
    import pytest

    from faninsar.processing.errors import InvalidProcessingStateError

    stack = _scene_stack(tmp_path)
    dataset = stack.scenes.isel(dates=0)
    array = dataset.amplitude
    for original in (array, dataset):
        for dimension in ("x", "y"):
            changed = original.assign_coords(
                {dimension: original.coords[dimension] + 10}
            )
            assert not hasattr(changed, "merge_bursts")
            assert not hasattr(changed, "geocode")
            assert not hasattr(changed.isel({dimension: slice(0, 2)}), "merge_bursts")
            with pytest.raises(InvalidProcessingStateError):
                changed.fis.merge_bursts()
        changed = original.reset_index("bursts").assign_coords(
            burst_id=("bursts", ["wrong1", "wrong2"])
        )
        assert not hasattr(changed, "merge_bursts")
        assert not hasattr(changed, "geocode")
        with pytest.raises(InvalidProcessingStateError):
            changed.fis.merge_bursts()
    changed = array.merge_bursts().isel(x=slice(0, 4)).assign_coords(x=np.arange(1, 5))
    assert not hasattr(changed, "merge_bursts")
    assert not hasattr(changed, "geocode")
    with pytest.raises(InvalidProcessingStateError):
        changed.fis.merge_bursts()
    with pytest.raises(InvalidProcessingStateError):
        changed.fis.geocode()
