"""Public baseline plotting contracts from PROPOSAL-0114."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from faninsar import Baselines, Pairs

if TYPE_CHECKING:
    from collections.abc import Iterator


def test_selected_union_nodes_and_custom_pair_order() -> None:
    """Only selected endpoints appear, and retained data follows input order."""
    baseline = Baselines(pd.date_range("2020-01-01", periods=5), np.arange(5))
    pairs = Pairs(
        np.array(
            [["2020-01-03", "2020-01-04"], ["2020-01-01", "2020-01-02"]],
            dtype="datetime64[D]",
        ),
        sort=False,
    )
    removed = Pairs.from_names(["20200102_20200103"])
    result = baseline.plot(pairs, [0.8, 0.2], pairs_removed=removed, cmap="viridis")
    np.testing.assert_array_equal(
        result.acq_collection.get_offsets()[:, 1], [0, 1, 2, 3]
    )
    np.testing.assert_array_equal(result.pairs_collection.get_array(), [0.8, 0.2])
    assert len(result.pairs_removed_lines) == 1
    plt.close(result.fig)


def test_duplicate_values_and_removed_overlap() -> None:
    """Ambiguous retained duplicates fail, while removed duplicates are ignored."""
    import pytest

    baseline = Baselines(pd.date_range("2020-01-01", periods=3), np.arange(3))
    pairs = Pairs(
        np.array([["2020-01-01", "2020-01-02"]] * 2, dtype="datetime64[D]"), sort=False
    )
    with pytest.raises(ValueError, match=r"20200101_20200102.*deduplicate"):
        baseline.plot(pairs, [0.2, 0.9])
    result = baseline.plot(pairs, [np.nan, np.nan], cmap="viridis")
    assert len(result.pairs_collection.get_segments()) == 1
    assert result.colorbar is None
    plt.close(result.fig)
    result = baseline.plot(pairs, [0.2, 0.9], pairs_removed=pairs)
    assert result.pairs_collection is None
    assert len(result.pairs_removed_lines) == 1
    plt.close(result.fig)


def test_gap_axis_and_legacy_positional_arguments() -> None:
    """Removed-only endpoints cannot shift the interval coverage axis."""
    from matplotlib.dates import date2num

    baseline = Baselines(pd.date_range("2020-01-01", periods=4), np.arange(4))
    pairs = Pairs.from_names(["20200101_20200103"])
    removed = Pairs.from_names(["20200102_20200104"])
    fig, ax = plt.subplots()
    result = baseline.plot(
        pairs, None, ax, None, True, True, (12, 4), pairs_removed=removed
    )
    assert result.ax is ax
    assert [segment[0, 0] for segment in result.gaps_lines.get_segments()] == [
        date2num(pd.Timestamp("2020-01-04"))
    ]
    plt.close(fig)
    result = baseline.plot(Pairs([]), removed)
    assert len(result.gaps_lines.get_segments()) == 1
    plt.close(result.fig)


def test_spatial_finite_values_and_labels() -> None:
    """Signed measured differences and nonfinite data drive the color scale."""
    baseline = Baselines(pd.date_range("2020-01-01", periods=4), np.array([3, 1, 8, 9]))
    pairs = Pairs.from_names(["20200101_20200102", "20200102_20200103"])
    result = baseline.plot(pairs, "spatial", cmap="viridis")
    np.testing.assert_array_equal(result.pairs_collection.get_array(), [-2, 7])
    assert result.colorbar.ax_cbar.get_ylabel() == "Perpendicular baseline (m)"
    plt.close(result.fig)
    result = baseline.plot(pairs, [np.nan, 0.5], cmap="viridis")
    result.fig.canvas.draw()
    assert result.colorbar is not None
    assert len(result.pairs_collection.get_colors()) == 2
    plt.close(result.fig)


def test_input_validation_and_empty_pairs() -> None:
    """Reject malformed inputs and preserve explicit empty and legacy calls."""
    import pytest

    baseline = Baselines(pd.date_range("2020-01-01", periods=2), np.arange(2))
    pairs = Pairs.from_names(["20200101_20200102"])
    with pytest.raises(ValueError, match="pairs are required"):
        baseline.plot()
    with pytest.raises(ValueError, match="one-dimensional"):
        baseline.plot(pairs, [[1]])
    with pytest.raises(ValueError, match="numeric pair values"):
        baseline.plot(pairs, ["not numeric"])
    with pytest.raises(ValueError, match="both"):
        baseline.plot(pairs, pairs, pairs_removed=pairs)
    result = baseline.plot(Pairs([]))
    assert len(result.acq_collection.get_offsets()) == 0
    plt.close(result.fig)


def test_metadata_is_read_before_array_conversion_and_override() -> None:
    """Metadata determines the label even when conversion consumes the source."""

    class Values:
        name = "ignored"

        def __init__(self) -> None:
            self.attrs = {"long_name": "Coherence", "units": "1"}

        def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
            self.attrs = {}
            return np.array([0.2, 0.8], dtype=dtype)

    baseline = Baselines(pd.date_range("2020-01-01", periods=3), np.arange(3))
    pairs = Pairs.from_names(["20200101_20200102", "20200102_20200103"])
    result = baseline.plot(pairs, Values(), cmap="viridis")
    assert result.colorbar.ax_cbar.get_ylabel() == "Coherence (1)"
    result.set_colorbar_label("Custom")
    assert result.colorbar.ax_cbar.get_ylabel() == "Custom"
    plt.close(result.fig)


def test_missing_endpoints_and_disconnected_network() -> None:
    """Finite selected nodes remain visible even if their edge is unavailable."""
    from matplotlib.dates import date2num

    baseline = Baselines(
        pd.date_range("2020-01-01", periods=5), np.array([0, 1, np.nan, 3, 4])
    )
    pairs = Pairs.from_names(["20200101_20200102", "20200103_20200104"])
    result = baseline.plot(pairs)
    np.testing.assert_array_equal(result.acq_collection.get_offsets()[:, 1], [0, 1, 3])
    assert len(result.pairs_collection.get_segments()) == 1
    assert [segment[0, 0] for segment in result.gaps_lines.get_segments()] == [
        date2num(pd.Timestamp("2020-01-03")),
        date2num(pd.Timestamp("2020-01-04")),
    ]
    plt.close(result.fig)


def test_custom_metadata_fallbacks_and_temporal_default() -> None:
    """Infer labels without duplicating units and keep the fluent override."""

    class Values:
        def __init__(self, name: str | None, attrs: dict[str, str]) -> None:
            self.name = name
            self.attrs = attrs

        def __array__(self, dtype: object = None, copy: object = None) -> np.ndarray:
            return np.array([0.2], dtype=dtype)

    baseline = Baselines(pd.date_range("2020-01-01", periods=2), np.arange(2))
    pairs = Pairs.from_names(["20200101_20200102"])
    for data, expected in [
        (Values("quality", {"long_name": "  ", "units": "m"}), "quality (m)"),
        (Values(None, {"long_name": "Distance (m)", "units": "m"}), "Distance (m)"),
        (Values(None, {}), "Pair value"),
        ("temporal", "Temporal baseline (days)"),
    ]:
        result = baseline.plot(pairs, data, cmap="viridis")
        assert result.colorbar.ax_cbar.get_ylabel() == expected
        plt.close(result.fig)
    result = baseline.plot(pairs, (value for value in [0.2]), cmap="viridis")
    np.testing.assert_array_equal(result.pairs_collection.get_array(), [0.2])
    plt.close(result.fig)
    result = baseline.plot(pairs)
    assert result.colorbar is None
    plt.close(result.fig)


def test_reusable_iterable_pair_values() -> None:
    """Accept reusable iterables without requiring an array protocol."""

    class Values:
        def __iter__(self) -> Iterator[float]:
            return iter([0.2, 0.8])

    baseline = Baselines(pd.date_range("2020-01-01", periods=3), np.arange(3))
    pairs = Pairs.from_names(["20200101_20200102", "20200102_20200103"])
    result = baseline.plot(pairs, Values(), cmap="viridis")
    np.testing.assert_array_equal(result.pairs_collection.get_array(), [0.2, 0.8])
    plt.close(result.fig)
