"""FanInSAR titles preserve xarray's native display layouts."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import xarray as xr
from dask.callbacks import Callback

from faninsar.core.xarray_support import SUPPORT_REFERENCE
from faninsar.interferograms import (
    BurstGeoDataArray,
    BurstRadarDataArray,
    GeoDataArray,
    InSARDataArray,
    RadarDataArray,
)
from faninsar.timeseries import TimeSeriesDataset
from tests.interferograms.test_indexed_collections import _stack_with_bursts
from tests.stack.test_indexed_stack import _stack_with_ifg

if TYPE_CHECKING:
    from pathlib import Path


class CustomerArray(InSARDataArray):
    """A downstream subclass inherits the display contract."""

    __slots__ = ()


class CustomerTimeSeries(TimeSeriesDataset):
    """A downstream time-series subclass inherits the display contract."""

    __slots__ = ()


def _assert_native_layout(
    view: xr.DataArray | xr.Dataset, native: xr.DataArray | xr.Dataset
) -> None:
    """Check the full metadata structure against a native reference view."""
    owned_name = f"faninsar.{type(view).__name__}"
    for options in ({}, {"display_style": "text"}, {"display_default_indexes": True}):
        with xr.set_options(**options):
            text = repr(view)
            html = view._repr_html_()
            assert owned_name in text
            assert owned_name in html
            for dimension in native.sizes:
                assert str(dimension) in text
                assert str(dimension) in html
            for name in native.coords:
                assert str(name) in text
                assert str(name) in html
            if isinstance(native, xr.Dataset):
                assert "Data variables" in text
                assert "Data variables" in html
                for name in native.variables:
                    assert str(name) in text
                    assert str(name) in html
            if native.attrs:
                assert "Attributes" in text
                assert "Attributes" in html
                for name in native.attrs:
                    assert str(name) in text
                    assert str(name) in html
            if options.get("display_style") != "text":
                assert "xr-sections" in html
                assert "xr-header" in html
                assert "<style>" in html


@pytest.mark.parametrize(
    "array_type",
    [
        InSARDataArray,
        RadarDataArray,
        GeoDataArray,
        BurstRadarDataArray,
        BurstGeoDataArray,
        CustomerArray,
    ],
)
def test_array_native_display_and_escaped_name(
    array_type: type[InSARDataArray],
) -> None:
    """All array subclasses retain data, attributes, and escaped names."""
    literal = f"xarray.{array_type.__name__}"
    view = array_type(
        [literal],
        dims="x",
        coords={"x": [0]},
        name="<name & value>",
        attrs={"literal": literal},
    )
    native = xr.DataArray(
        view.data, dims=view.dims, coords=view.coords, name=view.name, attrs=view.attrs
    )
    _assert_native_layout(view, native)
    assert "&lt;name &amp; value&gt;" in view._repr_html_()
    assert literal in repr(view)
    assert literal in view._repr_html_()
    assert repr(native).startswith("<xarray.DataArray ")
    assert "<div class='xr-obj-type'>xarray.DataArray</div>" in native._repr_html_()


@pytest.mark.parametrize("dataset_type", [TimeSeriesDataset, CustomerTimeSeries])
def test_timeseries_native_display(dataset_type: type[TimeSeriesDataset]) -> None:
    """Time-series titles do not rewrite matching data or attributes."""
    literal = f"xarray.{dataset_type.__name__}"
    view = dataset_type(
        {"value": ("x", [literal])}, coords={"x": [0]}, attrs={"literal": literal}
    )
    native = xr.Dataset(data_vars=view.data_vars, coords=view.coords, attrs=view.attrs)
    _assert_native_layout(view, native)
    assert literal in repr(view)
    assert literal in view._repr_html_()
    assert repr(native).startswith("<xarray.Dataset>")


def test_product_datasets_preserve_native_lazy_layout(tmp_path: Path) -> None:
    """Scene and interferogram displays match their native lazy projections."""
    scene_root = tmp_path / "scene"
    scene_root.mkdir()
    ifg_root = tmp_path / "ifg"
    ifg_root.mkdir()
    for view in (
        _stack_with_bursts(scene_root).scenes.default,
        _stack_with_ifg(ifg_root).interferograms.default,
    ):
        native = xr.Dataset(
            data_vars={name: view.variables[name] for name in view.data_vars},
            coords=xr.Coordinates(
                {name: view.variables[name] for name in view.coords},
                indexes=dict(view.xindexes),
            ),
            attrs=view.attrs,
        )
        converted = view.to_xarray()
        extra_coords = set(converted.coords) - set(view.coords)
        references = {
            variable.attrs.get(SUPPORT_REFERENCE)
            for variable in converted.data_vars.values()
        }
        assert extra_coords
        assert extra_coords <= references
        assert set(native.data_vars) == set(view.data_vars) == set(converted.data_vars)
        assert set(native.coords) == set(view.coords)
        assert set(native.xindexes) == set(view.xindexes)
        assert native.attrs == view.attrs == converted.attrs
        tasks = []
        with Callback(pretask=lambda key, *_, tasks=tasks: tasks.append(key)):
            _assert_native_layout(view, native)
            text, html = repr(view), view._repr_html_()
        assert not tasks
        for name in extra_coords:
            assert name not in text
            assert name not in html
