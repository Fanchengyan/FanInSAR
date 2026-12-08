"""Optional and shared support for managed raster arrays."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask import delayed

from faninsar.interferograms.readers._indexed import InSARDataArray, SceneDataset
from faninsar.processing.errors import InvalidProcessingStateError
from tests.interferograms.test_indexed_burst_regressions import _scene_stack

if TYPE_CHECKING:
    from pathlib import Path


def test_optional_and_shared_support_selection() -> None:
    """Shared masks follow selection and remain available after variable selection."""
    data = xr.Dataset(
        {
            "a": (("time", "x"), np.ones((2, 3))),
            "b": (("time", "x"), np.zeros((2, 3))),
            "valid_mask": (("time", "x"), [[True, False, True], [False, True, True]]),
        },
        coords={"time": [1, 2], "x": [10, 20, 30]},
    )
    view = SceneDataset.from_dataset(data)
    assert InSARDataArray.from_array(data.a).valid_mask is None
    np.testing.assert_array_equal(view.a.valid_mask, data.valid_mask)
    np.testing.assert_array_equal(
        view.sel(time=2).a.valid_mask, data.valid_mask.sel(time=2)
    )
    np.testing.assert_array_equal(view[["a"]].a.valid_mask, data.valid_mask)


def test_external_support_survives_compute_and_takes_precedence() -> None:
    """Computing retains lazy per-variable masks and their distinct values."""
    data = xr.Dataset(
        {"a": ("x", da.ones(3, chunks=3)), "valid_mask": ("x", [True, True, True])},
        coords={"x": [1, 2, 3]},
    )
    mask = xr.DataArray(
        da.from_array([True, False, True], chunks=3), dims="x", coords={"x": [1, 2, 3]}
    )
    view = SceneDataset.from_dataset(data, supports={"a": mask})
    for array in (
        view.a.compute(),
        view.compute().a,
        view.isel(x=slice(1, None)).compute().a,
    ):
        assert not isinstance(array.valid_mask.data, da.Array)
    np.testing.assert_array_equal(view.compute().a.valid_mask, [True, False, True])
    np.testing.assert_array_equal(
        view.compute().load().a.valid_mask, [True, False, True]
    )
    np.testing.assert_array_equal(
        view.isel(x=slice(1, None)).compute().a.valid_mask, [False, True]
    )
    loaded = SceneDataset.from_dataset(data, supports={"a": mask})
    assert loaded.load() is loaded
    assert not isinstance(loaded.a.valid_mask.data, da.Array)
    np.testing.assert_array_equal(loaded.a.valid_mask, [True, False, True])


def test_invalid_shared_and_explicit_support_are_rejected() -> None:
    """A supplied mask must be boolean and match the target labels."""
    data = xr.Dataset(
        {"a": ("x", [1, 2]), "valid_mask": ("x", [0, 1])}, coords={"x": [1, 2]}
    )
    with pytest.raises(InvalidProcessingStateError):
        _ = SceneDataset.from_dataset(data).a
    wrong = xr.DataArray([True, False], dims="x", coords={"x": [2, 3]})
    with pytest.raises(InvalidProcessingStateError):
        SceneDataset.from_dataset(data, supports={"a": wrong})


def test_source_compute_freezes_support(tmp_path: Path) -> None:
    """Source-backed compute and in-place load materialize independent support."""
    view = _scene_stack(tmp_path).scenes.default.isel(dates=0)[["amplitude"]]
    computed = view.compute()
    assert not isinstance(computed.amplitude.data, da.Array)
    assert not isinstance(computed.amplitude.valid_mask.data, da.Array)
    array = view.amplitude
    assert array.load() is array
    assert not isinstance(array.data, da.Array)
    assert not isinstance(array.valid_mask.data, da.Array)
    np.testing.assert_array_equal(array.valid_mask, computed.amplitude.valid_mask)
    assert view.load() is view
    assert not isinstance(view.amplitude.valid_mask.data, da.Array)


def test_spatial_mask_is_shared_and_computed_once() -> None:
    """Compatible variables reference the same spatial mask, including lazily."""
    mask = np.array([[True, False], [False, True]])
    data = xr.Dataset(
        {
            "a": (("time", "y", "x"), np.ones((3, 2, 2))),
            "b": (("time", "y", "x"), np.ones((3, 2, 2))),
            "valid_mask": (("y", "x"), mask),
        }
    )
    view = SceneDataset.from_dataset(data)
    assert np.shares_memory(view.a.valid_mask.data, view.valid_mask.data)
    assert np.shares_memory(view.b.valid_mask.data, view.valid_mask.data)
    assert not np.shares_memory(view.a.data, data.a.data)
    assert not np.shares_memory(view.valid_mask.data, data.valid_mask.data)
    reads = []

    @delayed
    def read_mask() -> np.ndarray:
        reads.append(1)
        return mask

    data["valid_mask"] = (("y", "x"), da.from_delayed(read_mask(), (2, 2), bool))
    lazy = SceneDataset.from_dataset(data)
    assert not reads
    computed = lazy.compute(scheduler="single-threaded")
    assert reads == [1]
    assert np.shares_memory(computed.a.valid_mask.data, computed.valid_mask.data)
    assert np.shares_memory(computed.b.valid_mask.data, computed.valid_mask.data)


def test_support_follows_rename_transpose_and_copy() -> None:
    """Label-preserving transformations keep their aligned support."""
    values = xr.DataArray(np.ones((2, 3)), dims=("y", "x"))
    support = xr.DataArray([[True, False, True], [False, True, True]], dims=("y", "x"))
    array = InSARDataArray.from_array(values, support=support)
    transposed = array.transpose("x", "y")
    np.testing.assert_array_equal(transposed.valid_mask, support.transpose("x", "y"))
    renamed = array.rename({"x": "column"})
    assert renamed.valid_mask.dims == ("y", "column")
    np.testing.assert_array_equal(array.copy().valid_mask, support)
