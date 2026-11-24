"""Contract tests for labeled time-series results (P0098)."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from faninsar.timeseries import (
    SpatialMetadata,
    TimeSeries,
    TimeSeriesDataset,
    invert_unwrapped_pairs,
)
from faninsar.timeseries.io import read_timeseries, write_timeseries_product

if TYPE_CHECKING:
    from pathlib import Path


def _result() -> TimeSeries:
    return invert_unwrapped_pairs(
        {
            "20200101_20200102": np.array([[1.0, np.nan]]),
            "20200102_20200103": np.array([[2.0, np.nan]]),
            "20200101_20200103": np.array([[3.0, np.nan]]),
        },
        wavelength_m=0.056,
    )


def test_subclass_display_uses_runtime_type_and_native_summary() -> None:
    """Owned subclasses retain their name in text and notebook displays."""

    class DerivedTimeSeriesDataset(TimeSeriesDataset):
        __slots__ = ()

    view = DerivedTimeSeriesDataset({"value": ("x", [1, 2])})
    title = "faninsar.DerivedTimeSeriesDataset"
    assert repr(view).startswith(f"<{title}>")
    assert "value" in repr(view)
    html = view._repr_html_()
    assert title in html
    assert "xarray.DerivedTimeSeriesDataset" not in html
    assert "value" in html
    with xr.set_options(display_style="text"):
        html = view._repr_html_()
    assert f"&lt;{title}&gt;" in html
    assert "value" in html


def test_in_memory_view_carries_dates_reference_and_validity() -> None:
    """Selections preserve labels, applied reference, units, and support."""
    result = replace(
        _result(),
        spatial=SpatialMetadata(
            domain="geo",
            shape=(1, 2),
            grid_identity="grid",
            crs="EPSG:4326",
            transform=(2.0, 0.0, 10.0, 0.0, -2.0, 50.0),
        ),
        metadata={**_result().metadata, "reference": {"policy": "common"}},
    )
    dataset = result.to_dataset()
    selected = dataset.isel(dates=[2, 0])
    assert selected.los_displacement.attrs["units"] == "mm"
    assert selected.attrs["reference"] == {"policy": "common"}
    np.testing.assert_array_equal(
        selected.dates.values,
        np.array(["2020-01-03", "2020-01-01"], dtype="datetime64[ns]"),
    )
    np.testing.assert_array_equal(dataset.valid_mask.values, [[True, False]])
    np.testing.assert_array_equal(
        selected.los_displacement.valid_mask.values, [[True, False]]
    )
    np.testing.assert_array_equal(dataset.x.values, [11.0, 13.0])
    np.testing.assert_array_equal(dataset.y.values, [49.0])
    np.testing.assert_allclose(
        dataset.los_displacement.diff("dates"),
        np.diff(result.displacement_cumulative_m, axis=0) * 1000,
        rtol=1e-6,
    )
    assert dataset.sel(dates="2020-01-02").sizes["x"] == 2


def test_flat_unknown_validity_and_reopen(tmp_path: Path) -> None:
    """Unknown support stays unknown after canonical round-trip."""
    result = _result()
    flat = replace(
        result,
        phase_increments_rad=result.phase_increments_rad.reshape(2, 2),
        phase_cumulative_rad=result.phase_cumulative_rad.reshape(3, 2),
        residual_phase_pairs_rad=result.residual_phase_pairs_rad.reshape(3, 2),
        displacement_increments_m=result.displacement_increments_m.reshape(2, 2),
        displacement_cumulative_m=result.displacement_cumulative_m.reshape(3, 2),
        valid_pixel_mask=None,
    )
    view = flat.to_dataset()
    assert view.los_displacement.dims == ("dates", "pixels")
    assert view.attrs["validity_status"] == "unknown"
    assert "valid_mask" not in view
    path = write_timeseries_product(result, tmp_path / "timeseries")
    reopened = read_timeseries(path).to_dataset()
    assert reopened.attrs["validity_status"] == "available"
    np.testing.assert_array_equal(reopened.valid_mask, result.valid_pixel_mask)


def test_phase_only_and_conflicting_grid() -> None:
    """Phase units are truthful and conflicting grid shape is rejected."""
    result = replace(
        _result(), displacement_cumulative_m=None, displacement_increments_m=None
    )
    assert result.to_dataset().cumulative_phase.attrs["units"] == "rad"
    assert result.los_displacement is None
    assert "los_displacement" not in result.to_dataset()
    with pytest.raises(ValueError, match="shape"):
        replace(
            result,
            spatial=SpatialMetadata(domain="radar", shape=(3, 3), grid_identity="bad"),
        ).to_dataset()


def test_detached_nsbas_does_not_infer_validity_from_reference_epoch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An NSBAS zero reference is not proof that any pixel is valid."""
    from importlib import import_module

    from faninsar import Pairs
    from faninsar.network._legacy_network import _Network as Network
    from faninsar.processing.interferometry.contracts import InterferogramStack

    pairs = Pairs.from_names(["20200101_20200102", "20200102_20200103"])
    stack = InterferogramStack.from_unwrapped(
        "test", pairs, np.array([[1.0, np.nan], [2.0, np.nan]])
    )
    monkeypatch.setattr(
        import_module("faninsar.timeseries.invert"),
        "invert",
        lambda *_args, **_kwargs: (
            np.array([[1.0, np.nan], [2.0, np.nan]]),
            None,
            np.zeros((2, 2)),
            None,
        ),
    )
    network = Network.__new__(Network)
    monkeypatch.setattr(Network, "_persist_result", lambda _self, result, **_: result)
    result = network._run_nsbas(stack, model=None)
    view = result.to_dataset()
    assert view.cumulative_phase.values[0, 1] == 0
    assert view.attrs["validity_status"] == "unknown"
    assert "valid_mask" not in view


def test_millimetres_remain_lazy_and_match_result_view() -> None:
    """Views preserve lazy data, sign, missing values, and datum metadata."""
    import dask.array as da

    original = _result()
    values = da.from_array(
        np.array([[[0.0, np.nan]], [[-0.001, 0.002]], [[0.003, -0.004]]]),
        chunks=(1, 1, 2),
    )
    result = replace(
        original,
        displacement_cumulative_m=values,
        metadata={**original.metadata, "reference": {"policy": "common"}},
    )
    dataset = result.to_dataset()
    assert isinstance(dataset.los_displacement.data, da.Array)
    xr.testing.assert_identical(result.los_displacement, dataset.los_displacement)
    np.testing.assert_allclose(
        dataset.los_displacement.compute(), values.compute() * 1000, equal_nan=True
    )
    assert dataset.los_displacement.attrs["displacement_unit"] == "mm"
    assert dataset.attrs["reference"] == {"policy": "common"}
    assert dataset.cumulative_phase.attrs["units"] == "rad"


def test_repeated_canonical_round_trip_scales_once(tmp_path: Path) -> None:
    """Legacy metre arrays remain metres over repeated read and write cycles."""
    result = _result()
    expected = result.los_displacement.values
    for index in range(2):
        path = write_timeseries_product(result, tmp_path / str(index))
        result = read_timeseries(path)
        np.testing.assert_allclose(
            result.los_displacement.values, expected, equal_nan=True
        )
        np.testing.assert_allclose(
            result.displacement_cumulative_m * 1000, expected, equal_nan=True
        )


def test_conflicting_legacy_unit_is_rejected(tmp_path: Path) -> None:
    """A canonical metre-named field cannot claim a millimetre unit."""
    import zarr

    from faninsar.processing.errors import InvalidProcessingStateError

    path = write_timeseries_product(_result(), tmp_path / "invalid")
    group = zarr.open_group(str(path / "timeseries.zarr"), mode="a")
    group.attrs["metadata"] = {"displacement_unit": "mm"}
    with pytest.raises(InvalidProcessingStateError, match="conflicting units"):
        read_timeseries(path)


def test_unitless_legacy_requires_explicit_trust(tmp_path: Path) -> None:
    """The public reader accepts legacy metres only with explicit provenance trust."""
    import zarr

    from faninsar.processing.errors import InvalidProcessingStateError

    original = _result()
    path = write_timeseries_product(original, tmp_path / "legacy")
    group = zarr.open_group(str(path / "timeseries.zarr"), mode="a")
    metadata = dict(group.attrs["metadata"])
    metadata.pop("displacement_unit")
    group.attrs["metadata"] = metadata
    with pytest.raises(InvalidProcessingStateError, match="trusted_legacy_m"):
        read_timeseries(path)
    trusted = read_timeseries(path, trusted_legacy_m=True)
    np.testing.assert_allclose(
        trusted.los_displacement, original.los_displacement, equal_nan=True
    )
    rewritten = write_timeseries_product(trusted, tmp_path / "rewritten")
    np.testing.assert_allclose(
        read_timeseries(rewritten).los_displacement,
        original.los_displacement,
        equal_nan=True,
    )
