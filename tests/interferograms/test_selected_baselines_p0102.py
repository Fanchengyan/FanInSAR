"""Measured selected baseline graph behavior."""

import numpy as np

from faninsar import Baselines, Pairs


def test_bound_baselines_keep_selection_and_missing_measurements() -> None:
    """A missing baseline is not fitted and cannot produce a plotted edge."""
    graph = Pairs.from_names(["20200101_20200102", "20200102_20200103"])
    original = Baselines(graph.dates, np.array([2.0, 5.0, np.nan]))
    bound = original.sel(pairs=graph)
    np.testing.assert_allclose(
        bound.to_pair_wise(graph).to_numpy(), [3.0, np.nan], equal_nan=True
    )
    plot = bound.plot()
    assert len(plot.pairs_collection.get_segments()) == 1
    assert original._pairs is None


def test_bound_baselines_select_acquisitions() -> None:
    """Only dates belonging to the selected graph are plotted."""
    graph = Pairs.from_names(["20200101_20200102", "20200102_20200103"])
    selected = Pairs.from_names(["20200102_20200103"])
    bound = Baselines(graph.dates, np.array([0, 3, 8])).sel(pairs=selected)
    assert len(bound.dates) == 2
    assert bound.to_pair_wise(selected).iloc[0] == 5
    assert len(bound.plot().pairs_collection.get_segments()) == 1


def test_selected_baselines_follow_requested_pair_rows() -> None:
    """Reordered and repeated reads preserve baseline signs and multiplicity."""
    graph = Pairs.from_names(
        ["20200101_20200102", "20200102_20200103", "20200101_20200103"]
    )
    selected = graph[[2, 0, 2]]
    baselines = Baselines(graph.dates, np.array([0, 3, 8])).sel(pairs=selected)
    np.testing.assert_array_equal(
        baselines.to_pair_wise(selected).to_numpy(), [8, 3, 8]
    )


def test_unbound_pair_selection_and_position_error() -> None:
    """Explicit pair labels can bind an unbound object, including unknown dates."""
    import pytest

    baseline = Baselines(
        np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[D]"), [2, 5]
    )
    pairs = Pairs.from_names(["20200102_20200103"])
    selected = baseline.sel(pairs=pairs)
    assert selected.pairs.names.tolist() == pairs.names.tolist()
    np.testing.assert_allclose(selected.values, [5, np.nan], equal_nan=True)
    assert baseline.pairs is None
    with pytest.raises((ValueError, KeyError)):
        baseline.isel(pairs=[0])


def test_bound_pair_selection_requires_existing_labels() -> None:
    """An existing graph cannot silently acquire absent pair labels."""
    import pytest

    pairs = Pairs.from_names(["20200101_20200102"])
    baseline = Baselines(pairs.dates, [0, 2], pairs)
    with pytest.raises(KeyError):
        baseline.sel(pairs=Pairs.from_names(["20200101_20200103"]))


def test_joint_date_pair_selection_intersects_and_retains_reference() -> None:
    """Joint selections retain requested dates and only complete selected edges."""
    graph = Pairs.from_names(["20200101_20200102", "20200102_20200103"])
    baseline = Baselines(graph.dates, [2, 5, 9], graph, reference_date="2020-01-01")
    selected = baseline.sel(dates=["2020-01-02", "2020-01-03"], pairs=graph)
    np.testing.assert_allclose(selected.values, [5, 9])
    assert selected.reference_date == np.datetime64("2020-01-01")
    assert selected.pairs.names.tolist() == ["20200102_20200103"]
    indexed = baseline.isel(dates=[1, 2], pairs=[0, 1])
    np.testing.assert_allclose(indexed.values, [5, 9])
    assert indexed.pairs.names.tolist() == selected.pairs.names.tolist()


def test_label_and_position_selection_forms() -> None:
    """Scalar, slice, mask and repeated selectors retain requested observations."""
    graph = Pairs.from_names(
        ["20200101_20200102", "20200102_20200103", "20200101_20200103"]
    )
    baseline = Baselines(graph.dates, [0, 3, 8], graph, reference_date="2020-01-01")
    scalar = baseline.sel(dates="2020-01-02")
    assert scalar.dates.strftime("%Y%m%d").tolist() == ["20200102"]
    np.testing.assert_allclose(scalar.values, [3])
    assert len(scalar.pairs) == 0
    sliced = baseline.sel(dates=slice("2020-01-02", "2020-01-03"))
    np.testing.assert_allclose(sliced.values, [3, 8])
    assert sliced.pairs.names.tolist() == ["20200102_20200103"]
    masked = baseline.isel(dates=[True, False, True], pairs=[False, False, True])
    np.testing.assert_allclose(masked.values, [0, 8])
    assert masked.pairs.names.tolist() == ["20200101_20200103"]
    reordered = baseline.sel(pairs=[graph.names[2], graph.names[0], graph.names[2]])
    assert reordered.pairs.names.tolist() == [
        graph.names[2],
        graph.names[0],
        graph.names[2],
    ]
    np.testing.assert_allclose(reordered.values, [0, 3, 8])
    assert reordered.reference_date == np.datetime64("2020-01-01")
    scalar_pair = baseline.isel(pairs=1)
    assert scalar_pair.pairs.names.tolist() == [graph.names[1]]
    np.testing.assert_allclose(scalar_pair.values, [3, 8])
