"""Static contracts for the public Network DataArray types.

Run with ``pyright tests/network/typing_data_arrays.py``.
"""

from typing import Any, assert_type

from faninsar.network import (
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
    assert_type(burst + 1, BurstRadarDataArray)
    assert_type((burst.isel(dates=[0]) * 2).merge_bursts().geocode(), GeoDataArray)
    assert_type(burst + burst, InSARDataArray)
    assert_type(burst - burst, InSARDataArray)
    assert_type(burst * burst, InSARDataArray)
    assert_type(burst / burst, InSARDataArray)
    assert_type(burst.sel(y=0, x=0), InSARDataArray)
    point = burst.isel(y=0, x=0)
    assert_type(point, InSARDataArray)
    assert_type(point.geocode, None)
    assert_type(point.merge_bursts, None)
    assert_type(geo.geocode, None)
    assert_type(geo.other_coordinate, Any)
