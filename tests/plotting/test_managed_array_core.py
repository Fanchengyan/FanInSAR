"""Public managed array conversion and current-value viewer contracts."""

import dask.array as da
import numpy as np
import xarray as xr

from faninsar.interferograms.readers._indexed import InSARDataArray
from faninsar.plotting.viewer.accessor import trusted_full_view
from faninsar.plotting.viewer.managed import array_as_dataset
from faninsar.timeseries.dataset import TimeSeriesDataset


def test_timeseries_array_selection_and_native_conversion():
    data = da.from_array(np.arange(24).reshape(2, 3, 4), chunks=(1, 3, 4))
    ds = TimeSeriesDataset(
        {"phase": (("dates", "y", "x"), data, {"units": "rad"})},
        coords={"dates": [1, 2], "y": [0, 1, 2], "x": [0, 1, 2, 3]},
        attrs={"domain": "radar"},
    )
    array = ds["phase"].isel(y=slice(1, None))
    assert isinstance(array, InSARDataArray)
    adapted = array_as_dataset(array)
    assert isinstance(adapted, TimeSeriesDataset)
    full = trusted_full_view(adapted)
    assert full is not ds and full.sizes["y"] == 3
    full.attrs["domain"] = "other"
    assert ds.attrs["domain"] == "radar"
    assert adapted["phase"].data is array.data
    converted = array.to_xarray()
    assert type(converted) is xr.DataArray
    assert isinstance(converted.data, da.Array)
    assert converted.name == "phase" and converted.attrs["units"] == "rad"
    converted.attrs["units"] = "other"
    assert array.attrs["units"] == "rad"
    plain = ds.to_xarray()
    assert type(plain) is xr.Dataset and type(plain["phase"]) is xr.DataArray
    plain.attrs["domain"] = "other"
    assert ds.attrs["domain"] == "radar"
    assert isinstance(plain["phase"].data, da.Array)
    assert isinstance(array.to_dataset(), TimeSeriesDataset)
    assert isinstance(ds.to_dataarray(), InSARDataArray)
    assert isinstance(ds.to_array(), InSARDataArray)


def test_derived_array_never_reuses_full_view():
    ds = TimeSeriesDataset({"phase": (("y", "x"), np.ones((3, 4)))})
    derived = ds["phase"] + 2
    adapted = array_as_dataset(derived)
    assert trusted_full_view(adapted) is adapted
    np.testing.assert_array_equal(adapted["phase"], np.full((3, 4), 3))


def test_native_array_preserves_supported_mask():
    raw = xr.DataArray([1, 2], dims="x", name="phase")
    support = xr.DataArray([True, False], dims="x")
    managed = InSARDataArray.from_array(raw, support=support)
    result = managed.to_xarray()
    assert type(result) is xr.DataArray
    reference = result.attrs["faninsar:valid_mask"]
    np.testing.assert_array_equal(result.coords[reference], [True, False])


def test_roundtrip_plot_and_changed_metadata_invalidate_full_view():
    ds = TimeSeriesDataset(
        {"phase": (("y", "x"), np.ones((2, 3)))}, coords={"y": [0, 1]}
    )
    array = ds["phase"]
    assert isinstance(ds.coords["y"], InSARDataArray)
    assert isinstance(ds["y"], InSARDataArray)
    assert type(ds.coords["y"].to_xarray()) is xr.DataArray
    coordinate_plot = ds.coords["y"].plot(interactive=False)
    assert coordinate_plot.ax is not None
    coordinate_plot.close()
    assert isinstance(ds.data_vars["phase"], InSARDataArray)
    for managed in (array.to_dataset(), ds.to_dataarray()):
        plot = managed.plot(interactive=False)
        assert plot.model.error is None
        plot.close()
    stacked = ds.to_dataarray()
    assert "variable" in stacked.to_dataset(name="stacked").dims
    split = stacked.to_dataset(dim="variable")
    assert list(split.data_vars) == ["phase"]
    plot = split.plot(interactive=False)
    assert plot.model.error is None
    plot.close()
    array.attrs["units"] = "changed"
    adapted = array_as_dataset(array)
    assert trusted_full_view(adapted) is adapted


def test_shared_region_is_managed_and_false_remains_valid():
    raw = xr.DataArray(np.ones((2, 2)), dims=("y", "x"), name="phase")
    support = xr.DataArray([[True, False], [False, True]], dims=("y", "x"))
    array = InSARDataArray.from_array(raw, support=support, valid_region=support)
    mask = array.valid_region
    assert isinstance(mask, InSARDataArray)
    assert mask.role == "mask"
    assert type(mask.to_xarray()) is xr.DataArray
    plot = mask.plot(interactive=False)
    assert plot.model.current.role == "mask"
    np.testing.assert_array_equal(plot.model.current.values, support.values)
    assert plot.model.current.valid_mask.all()
    plot.close()


def test_mask_with_independent_support_is_not_self_masked():
    from faninsar.interferograms.readers._indexed import SceneDataset

    values = np.array([[False, True], [True, False]])
    support = xr.DataArray([[True, True], [False, True]], dims=("y", "x"))
    ds = SceneDataset.from_dataset(
        xr.Dataset({"valid_mask": (("y", "x"), values, {"faninsar:role": "mask"})}),
        supports={"valid_mask": support},
    )
    plot = ds["valid_mask"].plot(interactive=False)
    np.testing.assert_array_equal(plot.model.current.values, values)
    np.testing.assert_array_equal(plot.model.current.valid_mask, support.values)
    plot.close()


def test_renamed_dataset_keeps_effective_support():
    raw = xr.DataArray(np.ones((2, 2)), dims=("y", "x"), name="phase")
    support = xr.DataArray([[True, False], [True, True]], dims=("y", "x"))
    array = InSARDataArray.from_array(raw, support=support)
    renamed = array.to_dataset(name="renamed")
    np.testing.assert_array_equal(renamed["renamed"]._faninsar_support, support)
    plot = renamed.plot(variable="renamed", interactive=False)
    np.testing.assert_array_equal(plot.model.current.valid_mask, support)
    plot.close()


def test_timeseries_shared_support_stays_factored_on_publication(tmp_path):
    from faninsar.stack.product_groups import _with_supports
    from tests.stack.test_indexed_stack import _stack_with_ifg

    values = np.arange(8.0).reshape(2, 2, 2)
    mask = np.array([[True, False], [True, True]])
    ds = TimeSeriesDataset(
        {"cumulative_phase": (("dates", "y", "x"), values, {"units": "rad"})},
        coords={
            "dates": ["2024-01-01", "2024-01-13"],
            "valid_mask": (("y", "x"), mask),
        },
    )
    prepared, aliases = _with_supports(ds)
    assert not any(
        name.startswith("__faninsar_support_") for name in prepared.data_vars
    )
    assert prepared.valid_region.dims == ("y", "x")
    assert not aliases
    stack = _stack_with_ifg(tmp_path)
    stack.add_timeseries("shared", ds)
    reopened = stack.timeseries["shared"]
    np.testing.assert_allclose(
        reopened["cumulative_phase"].values,
        np.where(mask, values, np.nan),
        equal_nan=True,
    )
    np.testing.assert_array_equal(reopened["cumulative_phase"]._faninsar_support, mask)
