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
    assert InSARDataArray.from_array(data.a)._faninsar_support is None
    np.testing.assert_array_equal(view.a._faninsar_support, data.valid_mask)
    np.testing.assert_array_equal(
        view.sel(time=2).a._faninsar_support, data.valid_mask.sel(time=2)
    )
    np.testing.assert_array_equal(view[["a"]].a._faninsar_support, data.valid_mask)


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
        assert not isinstance(array._faninsar_support.data, da.Array)
    np.testing.assert_array_equal(
        view.compute().a._faninsar_support, [True, False, True]
    )
    np.testing.assert_array_equal(
        view.compute().load().a._faninsar_support, [True, False, True]
    )
    np.testing.assert_array_equal(
        view.isel(x=slice(1, None)).compute().a._faninsar_support, [False, True]
    )
    loaded = SceneDataset.from_dataset(data, supports={"a": mask})
    assert loaded.load() is loaded
    assert not isinstance(loaded.a._faninsar_support.data, da.Array)
    np.testing.assert_array_equal(loaded.a._faninsar_support, [True, False, True])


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
    assert not isinstance(computed.amplitude._faninsar_support.data, da.Array)
    array = view.amplitude
    assert array.load() is array
    assert not isinstance(array.data, da.Array)
    assert not isinstance(array._faninsar_support.data, da.Array)
    np.testing.assert_array_equal(
        array._faninsar_support, computed.amplitude._faninsar_support
    )
    assert view.load() is view
    assert not isinstance(view.amplitude._faninsar_support.data, da.Array)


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
    assert np.shares_memory(view.a._faninsar_support.data, view.valid_region.data)
    assert np.shares_memory(view.b._faninsar_support.data, view.valid_region.data)
    assert not np.shares_memory(view.a.data, data.a.data)
    assert not np.shares_memory(view.valid_region.data, data.valid_mask.data)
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
    assert np.shares_memory(
        computed.a._faninsar_support.data, computed.valid_region.data
    )
    assert np.shares_memory(
        computed.b._faninsar_support.data, computed.valid_region.data
    )


def test_support_follows_rename_transpose_and_copy() -> None:
    """Label-preserving transformations keep their aligned support."""
    values = xr.DataArray(np.ones((2, 3)), dims=("y", "x"))
    support = xr.DataArray([[True, False, True], [False, True, True]], dims=("y", "x"))
    array = InSARDataArray.from_array(values, support=support)
    transposed = array.transpose("x", "y")
    np.testing.assert_array_equal(
        transposed._faninsar_support, support.transpose("x", "y")
    )
    renamed = array.rename({"x": "column"})
    assert renamed._faninsar_support.dims == ("y", "column")
    np.testing.assert_array_equal(array.copy()._faninsar_support, support)


def test_observation_support_projects_to_spatial_region() -> None:
    """Public area is the spatial union while values retain exact support."""
    mask = np.array([[[True, False], [False, False]], [[False, True], [False, False]]])
    values = np.arange(8.0).reshape(2, 2, 2)
    source = xr.Dataset(
        {
            "a": (("time", "y", "x"), da.from_array(values, chunks=(1, 2, 2))),
            "valid_mask": (("time", "y", "x"), da.from_array(mask, chunks=(1, 2, 2))),
        }
    )
    view = SceneDataset.from_dataset(source)
    assert not hasattr(view, "valid_mask")
    assert not hasattr(view.a, "valid_mask")
    assert view.valid_region.dims == ("y", "x")
    assert isinstance(view.valid_region.data, da.Array)
    np.testing.assert_array_equal(view.valid_region.compute(), mask.any(axis=0))
    np.testing.assert_array_equal(view.a._faninsar_support.compute(), mask)
    np.testing.assert_allclose(
        view.a.compute(), np.where(mask, values, np.nan), equal_nan=True
    )
    for mean in (view.mean("time").a, view.a.mean("time")):
        np.testing.assert_array_equal(mean.valid_region.compute(), mask.any(axis=0))
        np.testing.assert_allclose(
            mean.compute(), [[0, 5], [np.nan, np.nan]], equal_nan=True
        )


def test_direct_construction_projects_region_and_preserves_selection() -> None:
    """Direct construction retains the same global area through pair selection."""
    from faninsar.interferograms import InterferogramDataset

    mask = np.array([[[True, False]], [[False, True]]])
    coords = {
        "pairs": ["a", "b"],
        "y": [0],
        "x": [0, 1],
        "valid_region": (("pairs", "y", "x"), da.from_array(mask, chunks=(1, 1, 2))),
    }
    values = np.arange(4.0).reshape(2, 1, 2)
    array = InSARDataArray(values, dims=("pairs", "y", "x"), coords=coords)
    dataset = InterferogramDataset(
        {"coherence": (("pairs", "y", "x"), values)}, coords=coords
    )
    for view in (array, dataset, dataset.coherence):
        assert view.valid_region.dims == ("y", "x")
        assert isinstance(view.valid_region.data, da.Array)
        np.testing.assert_array_equal(view.valid_region.compute(), [[True, True]])
        np.testing.assert_array_equal(
            view.sel(pairs="a").valid_region.compute(), [[True, True]]
        )
        assert "valid_region" in repr(view)
        assert "valid_region" in view._repr_html_()
    expected = np.where(mask, values, np.nan)
    np.testing.assert_allclose(array.compute(), expected, equal_nan=True)
    np.testing.assert_allclose(dataset.coherence.compute(), expected, equal_nan=True)


def test_dataset_construction_promotes_region_data_variable() -> None:
    """Canonical boolean region data is exposed as a spatial coordinate."""
    from faninsar.interferograms import InterferogramDataset

    mask = np.array([[[True, False]], [[False, True]]])
    data_vars = {
        "coherence": (("pairs", "y", "x"), np.arange(4.0).reshape(2, 1, 2)),
        "valid_region": (("pairs", "y", "x"), da.from_array(mask, chunks=(1, 1, 2))),
    }
    native = xr.Dataset(data_vars)
    for view in (
        InterferogramDataset(data_vars),
        InterferogramDataset.from_dataset(native),
    ):
        assert "valid_region" in view.coords
        assert "valid_region" not in view.data_vars
        assert view.valid_region.dims == ("y", "x")
        assert isinstance(view.valid_region.data, da.Array)
        np.testing.assert_array_equal(view.valid_region.compute(), [[True, True]])
        np.testing.assert_array_equal(view.coherence._faninsar_support.compute(), mask)
        np.testing.assert_allclose(
            view.coherence.compute(),
            np.where(mask, native.coherence, np.nan),
            equal_nan=True,
        )
