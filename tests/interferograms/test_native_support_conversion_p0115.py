"""Native conversion preserves variable-specific pixel support."""

from __future__ import annotations

from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
import xarray as xr

import faninsar as fi
from faninsar.interferograms import SceneDataset
from faninsar.interferograms.readers._indexed import InSARDataArray
from faninsar.plotting.viewer.explorer import explore_dataset

if TYPE_CHECKING:
    from pathlib import Path


def _assert_native_viewers(
    dataset: xr.Dataset, variable: str, values: np.ndarray, support: np.ndarray
) -> None:
    """Both public viewers display the same supported pixels."""
    expected = np.where(support, values, np.nan)
    plot = fi.DatasetPlot(
        dataset, variables=variable, interactive=False, ref_points=None
    )
    try:
        assert plot.model.current is not None
        np.testing.assert_allclose(plot.model.current.values, expected, equal_nan=True)
        np.testing.assert_allclose(
            np.ma.filled(plot.image.get_array(), np.nan), expected, equal_nan=True
        )
    finally:
        plot.close()
    explorer = explore_dataset(dataset, variable=variable, ref_points=None)
    try:
        assert explorer.model.current is not None
        np.testing.assert_allclose(
            explorer.model.current.values, expected, equal_nan=True
        )
        np.testing.assert_allclose(
            explorer._views[0].source.data["image"][0], expected, equal_nan=True
        )
    finally:
        explorer.close()


def test_native_array_explicit_support_overrides_conflicting_coordinate() -> None:
    """Explicit support wins without modifying the source or materializing it."""
    values = da.from_array(np.arange(4.0).reshape(2, 2), chunks=(1, 2))
    old = np.array([[False, True], [True, True]])
    chosen = np.array([[True, False], [True, True]])
    raw = xr.DataArray(
        values,
        dims=("y", "x"),
        name="phase",
        coords={"valid_mask": (("y", "x"), old)},
        attrs={"units": "rad"},
    )
    support = xr.DataArray(da.from_array(chosen, chunks=(1, 2)), dims=("y", "x"))
    managed = InSARDataArray.from_array(raw, role="circular_phase", support=support)
    native = managed.to_xarray()
    assert type(native) is xr.DataArray
    assert native.name == raw.name
    assert "valid_region" not in native.coords
    assert isinstance(native.data, da.Array)
    np.testing.assert_allclose(
        native.compute(), [[0.0, np.nan], [2.0, 3.0]], equal_nan=True
    )
    assert "valid_mask" not in native.coords
    np.testing.assert_array_equal(raw.coords["valid_mask"], old)
    assert raw.attrs == {"units": "rad"}
    _assert_native_viewers(
        native.to_dataset(), "phase", np.arange(4.0).reshape(2, 2), chosen
    )


def test_native_dataset_preserves_distinct_and_absent_support(tmp_path: Path) -> None:
    """Distinct masks and an unmasked variable remain isolated through NetCDF."""
    values = np.arange(4.0).reshape(2, 2)
    lazy = da.from_array(values, chunks=(1, 2))
    first = np.array([[True, False], [True, True]])
    second = np.array([[False, True], [True, True]])
    raw = xr.Dataset(dict.fromkeys(("a", "b", "c"), (("y", "x"), lazy)))
    supports = {
        "a": xr.DataArray(da.from_array(first, chunks=(1, 2)), dims=("y", "x")),
        "b": xr.DataArray(da.from_array(second, chunks=(1, 2)), dims=("y", "x")),
    }
    managed = SceneDataset.from_dataset(raw, supports=supports)
    before = {name: dict(managed[name].attrs) for name in managed.data_vars}
    native = managed.to_xarray()
    assert {name: dict(managed[name].attrs) for name in managed.data_vars} == before
    assert type(native) is xr.Dataset
    assert set(native.data_vars) == {"a", "b", "c"}
    assert isinstance(native.a.data, da.Array)
    assert not any(name.endswith("valid_mask") for name in native.coords)
    assert set(raw.variables) == {"a", "b", "c"}
    assert all(not raw[name].attrs for name in raw.data_vars)
    expected = {"a": first, "b": second, "c": np.ones((2, 2), dtype=bool)}
    for name, mask in expected.items():
        _assert_native_viewers(native, name, values, mask)
    path = tmp_path / "native.nc"
    native.to_netcdf(path)
    with xr.open_dataset(path) as reopened:
        assert set(reopened.data_vars) == {"a", "b", "c"}
        for name, mask in expected.items():
            _assert_native_viewers(reopened, name, values, mask)


def test_native_dataset_shared_support_and_variable_override() -> None:
    """A variable-specific override does not change shared support for peers."""
    values = np.arange(4.0).reshape(2, 2)
    shared = np.array([[True, False], [True, True]])
    override = np.array([[False, True], [True, True]])
    raw = xr.Dataset(
        {
            "a": (("y", "x"), values),
            "b": (("y", "x"), values),
            "valid_mask": (("y", "x"), shared),
        }
    )
    managed = SceneDataset.from_dataset(
        raw, supports={"a": xr.DataArray(override, dims=("y", "x"))}
    )
    native = managed.to_xarray()
    assert set(native.data_vars) == {"a", "b"}
    assert "valid_region" not in native.coords
    np.testing.assert_array_equal(raw.valid_mask, shared)
    _assert_native_viewers(native, "a", values, override)
    _assert_native_viewers(native, "b", values, shared)


def test_native_roundtrip_keeps_values_outside_shared_region() -> None:
    """An explicit independent support must not fall back to the shared region."""
    shared = np.array([[False, True], [True, True]])
    values = np.array([[0.0, 1.0], [2.0, 3.0]])
    raw = xr.Dataset(
        {"a": (("y", "x"), values)},
        coords={"valid_region": (("y", "x"), shared)},
    )
    independent = xr.DataArray(np.ones((2, 2), dtype=bool), dims=("y", "x"))
    managed = SceneDataset.from_dataset(raw, supports={"a": independent})
    native = managed.to_xarray()
    assert native.a.attrs["faninsar:valid_mask"] == ""
    reopened = SceneDataset.from_dataset(native)
    for view in (reopened, reopened.isel(y=slice(None))):
        assert view.a._faninsar_support is None
        np.testing.assert_array_equal(view.a, values)
        np.testing.assert_array_equal(view.valid_region, shared)
        assert view.a.values[0, 0] == 0.0


def test_native_support_names_reuse_coordinates_and_avoid_collisions() -> None:
    """Existing names and equivalent support coordinates remain intact."""
    from faninsar.core.xarray_support import native_dataset_with_supports

    first = xr.DataArray(da.from_array([True, False], chunks=2), dims="x")
    second = xr.DataArray(da.from_array([False, True], chunks=2), dims="x")
    raw = xr.Dataset(
        {"a": ("x", [1, 2]), "b": ("x", [3, 4]), "b_valid_mask": ("x", [5, 6])},
        coords={"existing_support": first},
    )
    native = native_dataset_with_supports(raw, {"a": first, "b": second})
    assert native.a.attrs["faninsar:valid_mask"] == "existing_support"
    assert native.b.attrs["faninsar:valid_mask"] == "b_valid_mask_2"
    xr.testing.assert_equal(native.b_valid_mask.variable, raw.b_valid_mask.variable)
    np.testing.assert_array_equal(native.coords["b_valid_mask_2"], second)


def test_native_viewers_honor_legacy_support_reference() -> None:
    """An external legacy reference takes priority over the shared fallback."""
    values = np.arange(4.0).reshape(2, 2)
    chosen = np.array([[True, False], [True, True]])
    dataset = xr.Dataset(
        {"a": (("y", "x"), values, {"faninsar:valid_mask": "local"})},
        coords={
            "local": (("y", "x"), chosen),
            "valid_mask": (("y", "x"), [[False, True], [True, True]]),
        },
    )
    _assert_native_viewers(dataset, "a", values, chosen)


def test_timeseries_native_support_keeps_residual_override() -> None:
    """Shared and residual supports remain distinct after native conversion."""
    from faninsar.timeseries.dataset import TimeSeriesDataset

    values = np.arange(4.0).reshape(2, 2)
    shared = np.array([[True, False], [True, True]])
    residual = np.array([[False, True], [True, True]])
    source = TimeSeriesDataset(
        {
            "cumulative_phase": (("y", "x"), values, {"units": "rad"}),
            "residual_phase": (("y", "x"), values, {"units": "rad"}),
            "valid_mask": (("y", "x"), shared),
            "residual_valid_mask": (("y", "x"), residual),
        }
    )
    before = {name: dict(source[name].attrs) for name in source.data_vars}
    native = source.to_xarray()
    assert set(native.data_vars) == set(source.data_vars)
    assert {name: dict(source[name].attrs) for name in source.data_vars} == before
    _assert_native_viewers(native, "cumulative_phase", values, shared)
    _assert_native_viewers(native, "residual_phase", values, residual)


def test_native_reduced_mask_is_fraction_not_support() -> None:
    """A mean of mask samples remains numeric data and is not reused as support."""
    source = SceneDataset(
        {
            "a": (("dates", "y", "x"), [[[1.0, 2.0]], [[3.0, 4.0]]]),
            "valid_mask": (("dates", "y", "x"), [[[True, False]], [[False, True]]]),
        }
    )
    native = source.mean("dates").to_xarray()
    np.testing.assert_allclose(native.valid_mask, [[0.5, 0.5]])
    _assert_native_viewers(
        native, "a", np.array([[2.0, 3.0]]), np.ones((1, 2), dtype=bool)
    )


def test_native_source_backed_support_is_lazy(tmp_path: Path) -> None:
    """Conversion carries physical source support without executing its graph."""
    from dask.callbacks import Callback

    from tests.interferograms.test_indexed_burst_regressions import _scene_stack

    source = _scene_stack(tmp_path).scenes.default.isel(dates=0)[["amplitude"]]
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        native = source.to_xarray()
    assert not tasks
    assert set(native.data_vars) == {"amplitude"}
    assert isinstance(native.amplitude.data, da.Array)
    assert "valid_region" in native.coords
    selected = source.amplitude
    assert selected._faninsar_support is not None
    # Observe both paths after leaving the no-computation assertion.
    np.testing.assert_allclose(
        native.amplitude.compute(), selected.compute(), equal_nan=True
    )


def test_native_ifg_reuses_lazy_support_for_derived_variables(tmp_path: Path) -> None:
    """One physical IFG mask supports its derived variables without duplication."""
    from dask.callbacks import Callback

    from tests.stack.test_indexed_stack import _stack_with_ifg

    source = _stack_with_ifg(tmp_path).interferograms.default
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        native = source.to_xarray()
        text_repr = repr(native)
        html_repr = native._repr_html_()
    assert not tasks
    for representation in (text_repr, html_repr):
        assert "valid_region" in representation
        assert "shared_valid_mask" not in representation
        assert "__faninsar_valid_mask" not in representation
    variables = ("complex", "wrapped_phase", "amplitude", "coherence")
    assert all(isinstance(native[name].data, da.Array) for name in variables)
    assert all(
        native[name].attrs.get("faninsar:valid_mask") in (None, "")
        for name in variables
    )
    assert isinstance(native.valid_region.data, da.Array)
    assert not any(name.startswith("__faninsar_valid_mask") for name in native.coords)
    expected = source.valid_region.compute().values
    np.testing.assert_array_equal(native.valid_region.compute(), expected)
    for name in variables:
        np.testing.assert_allclose(
            native[name].compute(), source[name].compute(), equal_nan=True
        )


def test_native_uint64_support_survives_extraction_and_netcdf(tmp_path: Path) -> None:
    """Exact labels and independently missing zeros remain distinguishable."""
    from faninsar.core.xarray_support import native_dataset_with_supports

    values = np.array([[0, 0], [2**63 + 1, 2**63 + 3]], dtype=np.uint64)
    support = xr.DataArray([[True, False], [True, True]], dims=("y", "x"))
    dataset = xr.Dataset({"labels": (("y", "x"), values)})
    native = native_dataset_with_supports(dataset, {"labels": support})
    selected = native.labels
    reference = selected.attrs["faninsar:valid_mask"]
    assert selected.dtype == np.uint64
    np.testing.assert_array_equal(selected, values)
    np.testing.assert_array_equal(selected.coords[reference], support)
    path = tmp_path / "labels.nc"
    selected.to_dataset().to_netcdf(path, engine="h5netcdf")
    with xr.open_dataset(path, engine="h5netcdf") as reopened:
        assert reopened.labels.dtype == np.uint64
        np.testing.assert_array_equal(reopened.labels, values)
        np.testing.assert_array_equal(reopened.coords[reference], support)


def test_native_selected_ifg_keeps_distinct_coherence_support(tmp_path: Path) -> None:
    """A cropped IFG retains an independently persisted coherence mask."""
    from dask.callbacks import Callback

    from faninsar.io.storage.ifg_store import write_ifg_artifact
    from tests.stack.test_indexed_stack import SHAPE, _stack_with_ifg

    stack = _stack_with_ifg(tmp_path)
    reference = stack.reference_scene
    secondary = stack._scene_provider()._raw_stores()["20240113"]
    support = np.ones(SHAPE, dtype=bool)
    support[0, 0] = False
    coherence_support = support.copy()
    coherence_support[1, 1] = False
    coherence = np.full(SHAPE, 0.5, dtype=np.float32)
    coherence[1, 2] = 0.0
    write_ifg_artifact(
        stack.config.work_dir / "ifg" / "ml_1x1" / "20240101_20240113",
        pair=("20240101", "20240113"),
        looks=(1, 1),
        grid_identity=reference.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={
            "primary": reference.write_id,
            "secondary": secondary.write_id,
        },
        complex_ifg=np.full(SHAPE, np.exp(0.7j), dtype=np.complex64),
        coherence=coherence,
        valid_mask=support,
        coherence_valid_mask=coherence_support,
        replace_existing=True,
    )
    source = stack.interferograms.default.sel(pairs=["20240101_20240113"]).isel(
        y=slice(0, 3), x=slice(0, 3)
    )
    tasks = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        native = source.to_xarray()
    assert not tasks
    for view in (source, source.coherence, native, native.coherence):
        assert view.coords["valid_region"].dims == ("y", "x")
        assert not hasattr(view, "valid_mask")
        averaged = view.mean("pairs")
        assert averaged.coords["valid_region"].dims == ("y", "x")
        np.testing.assert_array_equal(averaged.valid_region.compute(), support[:3, :3])
    np.testing.assert_allclose(
        source.coherence.mean("pairs").compute(),
        native.coherence.mean("pairs").compute(),
        equal_nan=True,
    )
    variables = ("complex", "wrapped_phase", "amplitude")
    assert not any(name.startswith("__faninsar_valid_mask") for name in native.coords)
    assert set(native.coords) - set(source.coords) == set()
    assert isinstance(native.valid_region.data, da.Array)
    np.testing.assert_array_equal(native.valid_region.compute(), support[:3, :3])
    sampled = native.isel(y=[0, 2], x=[1, 2])
    np.testing.assert_array_equal(
        sampled.valid_region.compute(), support[:3, :3][[0, 2]][:, [1, 2]]
    )
    assert np.isnan(native.coherence.compute().values[0, 1, 1])
    assert native.coherence.compute().values[0, 1, 2] == 0.0
    for name in (*variables, "coherence"):
        for key, value in source[name].attrs.items():
            assert native[name].attrs[key] == value
        np.testing.assert_allclose(
            native[name].compute(), source[name].compute(), equal_nan=True
        )
