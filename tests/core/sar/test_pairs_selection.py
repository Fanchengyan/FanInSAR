"""Regression tests for standalone pair selection and xarray conversion."""

# ruff: noqa: INP001

import numpy as np
import pytest
import xarray as xr

from faninsar import Pair, Pairs


@pytest.fixture
def pairs() -> Pairs:
    """Return an unsorted inventory with repeated observations."""
    return Pairs.from_names(
        [
            "20200113_20200125",
            "20200101_20200113",
            "20200113_20200125",
            "20200101_20200125",
        ]
    )


def test_select_dates_requires_both_endpoints(pairs: Pairs) -> None:
    """Select rows only when both endpoints are selected."""
    assert pairs.sel(dates="20200113").names.tolist() == []
    assert pairs.sel(dates=["20200113"]).names.tolist() == []
    expected = ["20200113_20200125", "20200113_20200125"]
    assert pairs.sel(dates=["20200113", "20200125"]).names.tolist() == expected
    assert pairs.sel(dates=slice("20200113", "20200125")).names.tolist() == expected
    assert pairs.isel(dates=slice(1, 3)).names.tolist() == expected
    assert pairs.isel(dates=[False, True, True]).names.tolist() == expected
    assert len(pairs["20200113"]) == 3  # Legacy incident-edge lookup.
    assert pairs.sel(dates=slice(None, "20200113")).names.tolist() == [
        "20200101_20200113"
    ]
    assert (
        pairs.isel(dates=pairs.dates.year == 2020).names.tolist()
        == pairs.names.tolist()
    )
    assert pairs.isel(dates=[2, 0, 2]).names.tolist() == ["20200101_20200125"]
    assert pairs.sel(dates=["20200125", "20200101", "20200125"]).names.tolist() == [
        "20200101_20200125"
    ]


def test_select_pairs_preserves_order_and_multiplicity(pairs: Pairs) -> None:
    """Preserve row order and repeated observations."""
    name = "20200113_20200125"
    expected = [name, name, "20200101_20200113", name, name]
    result = pairs.sel(pairs=[name, "20200101_20200113", name])
    assert isinstance(result, Pairs)
    assert result.names.tolist() == expected
    assert pairs.isel(pairs=[2, 0, 2]).names.tolist() == [name, name, name]
    assert isinstance(pairs.sel(pairs=name), Pairs)
    assert isinstance(pairs.isel(pairs=0), Pairs)


def test_combined_filters_use_original_axes(pairs: Pairs) -> None:
    """Resolve combined selectors against their original axes."""
    result = pairs.isel(pairs=[3, 2, 0, 1, 2], dates=[1, 2])
    assert result.names.tolist() == ["20200113_20200125"] * 3
    result = pairs.sel(
        pairs=["20200101_20200125", "20200113_20200125"],
        dates=["20200113", "20200125"],
    )
    assert result.names.tolist() == ["20200113_20200125"] * 2


def test_selector_errors_and_empty_results(pairs: Pairs) -> None:
    """Reject invalid selectors and retain empty results."""
    with pytest.raises(KeyError):
        pairs.sel(dates="20200201")
    with pytest.raises(KeyError):
        pairs.sel(pairs="20200201_20200213")
    with pytest.raises((IndexError, ValueError)):
        pairs.isel(dates=[True, False])
    with pytest.raises((IndexError, ValueError)):
        pairs.isel(pairs=[True, False])
    assert pairs.sel(dates=[]).values.shape == (0, 2)
    assert pairs.isel(pairs=[]).values.shape == (0, 2)
    assert Pairs([]).sel(dates=[]).values.shape == (0, 2)
    with pytest.raises(TypeError):
        pairs.sel("20200113")
    with pytest.raises(TypeError):
        pairs.isel(0)


def test_to_xarray_has_labeled_detached_values(pairs: Pairs) -> None:
    """Project current coordinates into a detached array."""
    array = pairs.to_xarray()
    assert type(array) is xr.DataArray
    assert array.dims == ("pairs", "primary-secondary")
    assert array.coords["pairs"].values.tolist() == pairs.names.tolist()
    assert array.coords["primary-secondary"].values.tolist() == ["primary", "secondary"]
    assert "dates" not in array.dims
    np.testing.assert_array_equal(array.coords["primary"].values, pairs.values[:, 0])
    np.testing.assert_array_equal(array.coords["secondary"].values, pairs.values[:, 1])
    np.testing.assert_array_equal(array.coords["days"].values, [12, 12, 12, 24])
    assert pairs.values.dtype == np.dtype("datetime64[D]")
    array.values[0, 0] = np.datetime64("2019-12-31")
    assert pairs.values[0, 0] == np.datetime64("2020-01-13")
    pairs.values[0, 0] = np.datetime64("2020-01-12")
    updated = pairs.to_xarray()
    assert updated.coords["pairs"].values[0] == "20200112_20200125"
    assert updated.coords["primary"].values[0] == np.datetime64("2020-01-12")
    assert updated.coords["days"].values[0] == 13
    assert array.coords["pairs"].values[0] == "20200113_20200125"


def test_empty_to_xarray() -> None:
    """Convert an empty inventory with its labeled axes."""
    array = Pairs([]).to_xarray()
    assert type(array) is xr.DataArray
    assert array.shape == (0, 2)
    assert array.dims == ("pairs", "primary-secondary")
    assert all(
        array.coords[name].size == 0
        for name in ("pairs", "primary", "secondary", "days")
    )


def test_date_filtered_html_keeps_domain_sections(pairs: Pairs) -> None:
    """Retain the domain renderer on an independently selected inventory."""
    selected = pairs.sel(dates=slice(None, "20200113"))
    html = selected._repr_html_()
    assert "faninsar.Pairs&lt;pairs=1,dates=2&gt;" in html
    assert "Pairs" in html


def test_typed_and_reverse_selectors(pairs: Pairs) -> None:
    """Accept typed pair labels and reverse positional and date slices."""
    label = Pair.from_name("20200113_20200125")
    assert pairs.sel(pairs=label).names.tolist() == ["20200113_20200125"] * 2
    labels = Pairs.from_names(["20200101_20200113", "20200113_20200125"])
    assert pairs.sel(pairs=labels).names.tolist() == [
        "20200101_20200113",
        "20200113_20200125",
        "20200113_20200125",
    ]
    assert (
        pairs.isel(pairs=slice(None, None, -1)).names.tolist()
        == pairs.names[::-1].tolist()
    )
    compact = pairs.sel(dates=["20200101", "20200125"])
    dashed = pairs.sel(dates=["2020-01-01", "2020-01-25"])
    assert compact.names.tolist() == dashed.names.tolist() == ["20200101_20200125"]
    assert (
        pairs.sel(dates=slice("20200125", "20200101", -1)).names.tolist()
        == pairs.names.tolist()
    )


def test_date_mask_after_values_mutation(pairs: Pairs) -> None:
    """Resolve both axes from current values after a direct array mutation."""
    pairs.values[0, 0] = np.datetime64("2019-12-31")
    axis = np.unique(pairs.values)
    selected = pairs.isel(pairs=[2, 0, 1], dates=axis >= np.datetime64("2020-01-01"))
    assert selected.names.tolist() == ["20200113_20200125", "20200101_20200113"]


def test_iterable_and_xarray_label_selectors(pairs: Pairs) -> None:
    """Accept non-array iterables and native xarray pair coordinates."""
    date_keys = {"20200113": None, "20200125": None}.keys()
    assert pairs.sel(dates=date_keys).names.tolist() == ["20200113_20200125"] * 2
    assert pairs.isel(dates={1, 2}).names.tolist() == ["20200113_20200125"] * 2
    labels = pairs.to_xarray().coords["pairs"]
    assert pairs.sel(pairs=labels.isel(pairs=1)).names.tolist() == ["20200101_20200113"]
    assert pairs.sel(pairs=labels.isel(pairs=[1, 0])).names.tolist() == [
        "20200101_20200113",
        "20200113_20200125",
        "20200113_20200125",
    ]
