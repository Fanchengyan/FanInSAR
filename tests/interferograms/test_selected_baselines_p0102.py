"""Measured selected baseline graph behavior."""

import numpy as np

from faninsar import Baselines, Pairs


def test_bound_baselines_keep_selection_and_missing_measurements() -> None:
    """A missing baseline is not fitted and cannot produce a plotted edge."""
    graph = Pairs.from_names(["20200101_20200102", "20200102_20200103"])
    original = Baselines(graph.dates, np.array([2.0, 5.0, np.nan]))
    bound = original.bind(graph)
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
    bound = Baselines(graph.dates, np.array([0, 3, 8])).bind(selected)
    assert len(bound.dates) == 2
    assert bound.to_pair_wise(selected).iloc[0] == 5
    assert len(bound.plot().pairs_collection.get_segments()) == 1


def test_selected_baselines_follow_requested_pair_rows() -> None:
    """Reordered and repeated reads preserve baseline signs and multiplicity."""
    graph = Pairs.from_names(
        ["20200101_20200102", "20200102_20200103", "20200101_20200103"]
    )
    selected = graph[[2, 0, 2]]
    baselines = Baselines(graph.dates, np.array([0, 3, 8])).bind(selected)
    np.testing.assert_array_equal(
        baselines.to_pair_wise(selected).to_numpy(), [8, 3, 8]
    )
