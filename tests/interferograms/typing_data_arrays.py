"""Static contracts for the public Network DataArray types.

Run with ``pyright tests/interferograms/typing_data_arrays.py``.
"""

from typing import Any, assert_type

import xarray as xr

from faninsar.interferograms import (
    BurstGeoDataArray,
    BurstMixin,
    BurstRadarDataArray,
    GeoDataArray,
    InSARDataArray,
    RadarDataArray,
)
from faninsar.stack import Stack


def check_public_array_types(
    stack: Stack,
    array: InSARDataArray,
    radar: RadarDataArray,
    geo: GeoDataArray,
    burst: BurstRadarDataArray,
    burst_geo: BurstGeoDataArray,
) -> None:
    """Check narrowing, known operations, and conservative selections."""
    assert_type(stack.scenes.amplitude, InSARDataArray)
    assert_type(stack.scenes["amplitude"], InSARDataArray)
    assert_type(stack.interferograms.coherence, InSARDataArray)
    if isinstance(array, BurstRadarDataArray):
        assert_type(array, BurstRadarDataArray)
    if isinstance(array, BurstMixin):
        array.merge_bursts()
    assert_type(radar.geocode(), GeoDataArray)
    assert_type(burst.geocode(), GeoDataArray)
    assert_type(burst.merge_bursts(), BurstRadarDataArray)
    assert_type(burst_geo.merge_bursts(), BurstGeoDataArray)
    assert_type(burst.isel(dates=0), BurstRadarDataArray)
    assert_type((burst.isel(dates=0) * 2).merge_bursts().geocode(), GeoDataArray)
    assert_type(burst + 1, BurstRadarDataArray)
    selected = burst.isel(dates=[0])
    assert_type(selected, InSARDataArray)
    if isinstance(selected, BurstRadarDataArray):
        assert_type((selected * 2).merge_bursts().geocode(), GeoDataArray)
    assert_type(burst.isel(dates=[]), InSARDataArray)
    assert_type(burst.isel(dates=[]).merge_bursts, None)
    assert_type(burst.isel(dates=slice(0, 0)).merge_bursts, None)
    assert_type(burst.sel(dates=slice("a", "b")).merge_bursts, None)
    assert_type(burst + burst, InSARDataArray)
    assert_type(burst + xr.Dataset(), xr.Dataset)
    assert_type(burst.sel(dates=xr.DataArray([0], dims="points")), InSARDataArray)
    assert_type(burst.isel(dates=xr.DataArray([0], dims="points")), InSARDataArray)
    assert_type(burst - burst, InSARDataArray)
    assert_type(burst * burst, InSARDataArray)
    assert_type(burst / burst, InSARDataArray)
    assert_type(burst.sel(y=0, x=0), InSARDataArray)
    assert_type(burst.drop_isel(bursts=[0, 1]), InSARDataArray)
    assert_type(burst.drop_sel(bursts=["a"]), InSARDataArray)
    assert_type(burst.transpose().merge_bursts, None)
    assert_type(burst.assign_coords(x=[0]).merge_bursts, None)
    assert_type(burst.reset_index("bursts").merge_bursts, None)
    assert_type(burst.set_index(x="x").merge_bursts, None)
    assert_type(burst.swap_dims({"x": "x"}).merge_bursts, None)
    assert_type(burst.rename({"x": "col"}).merge_bursts, None)
    assert_type(burst.astype("float32").merge_bursts, None)
    assert_type(burst.copy().merge_bursts, None)
    assert_type(burst.roll(x=1, roll_coords=True).merge_bursts, None)
    assert_type(burst.sortby("x", ascending=False).merge_bursts, None)
    assert_type(burst.fillna(0).merge_bursts, None)
    assert_type(burst.expand_dims(extra=[1]).merge_bursts, None)
    assert_type(burst.reindex(x=[1, 0]).merge_bursts, None)
    assert_type(burst.reindex_like(burst).merge_bursts, None)
    assert_type(burst.stack(pixel=("y", "x")).merge_bursts, None)
    assert_type(burst.squeeze().merge_bursts, None)
    assert_type(burst.interp(x=[0]).merge_bursts, None)
    assert_type(burst.interp_like(burst).merge_bursts, None)
    assert_type(burst.drop_indexes("x").merge_bursts, None)
    assert_type(burst.where(burst > 0), InSARDataArray)
    assert_type(burst.chunk({"x": 2}), InSARDataArray)
    point = burst.isel(y=0, x=0)
    assert_type(point, InSARDataArray)
    assert_type(point.geocode, None)
    assert_type(point.merge_bursts, None)
    assert_type(geo.geocode, None)
    assert_type(geo.other_coordinate, Any)
