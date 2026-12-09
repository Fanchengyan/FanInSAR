"""Public baseline plotting contracts from PROPOSAL-0114."""

from __future__ import annotations

from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from faninsar import Baselines, Pairs

if TYPE_CHECKING:
    from collections.abc import Iterator

    import pytest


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


def test_plot_uses_current_pair_values_without_scalar_iteration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plot current endpoints in order without constructing one Pair per edge."""
    from matplotlib.dates import date2num

    dates = pd.date_range("2020-01-01", periods=5)
    baseline = Baselines(dates, np.array([0, 1, 2, 3, 4]))
    pairs = Pairs.from_names(["20200101_20200102", "20200102_20200103"])
    pairs.values[0] = np.array(["2020-01-03", "2020-01-05"], dtype="datetime64[D]")

    def no_iteration(_self: Pairs) -> None:
        message = "plot must process pair arrays in batches"
        raise AssertionError(message)

    monkeypatch.setattr(Pairs, "__iter__", no_iteration)
    result = baseline.plot(pairs, "spatial", cmap="viridis")
    np.testing.assert_array_equal(result.pairs_collection.get_array(), [2, 1])
    segments = result.pairs_collection.get_segments()
    np.testing.assert_allclose(
        segments[0], [[date2num(dates[2]), 2], [date2num(dates[4]), 4]]
    )
    np.testing.assert_allclose(
        segments[1], [[date2num(dates[1]), 1], [date2num(dates[2]), 2]]
    )
    plt.close(result.fig)


def test_conflicting_duplicate_values_fail_before_missing_endpoint_filter() -> None:
    """Missing measurements do not hide conflicting custom edge values."""
    import pytest

    dates = pd.date_range("2020-01-01", periods=2)
    baseline = Baselines(dates, np.array([0, np.nan]))
    pairs = Pairs(
        np.array([["2020-01-01", "2020-01-02"]] * 2, dtype="datetime64[D]"),
        sort=False,
    )
    with pytest.raises(ValueError, match="Conflicting values"):
        baseline.plot(pairs, [0.1, 0.2])


def test_mutated_reversed_endpoints_preserve_coordinate_semantics() -> None:
    """Reversed mutable rows still plot earlier to later and cover intervals."""
    from matplotlib.dates import date2num

    dates = pd.date_range("2020-01-01", periods=4)
    baseline = Baselines(dates, np.array([0, 1, 4, 9]))
    pairs = Pairs.from_names(["20200101_20200103"])
    pairs.values[0] = pairs.values[0, ::-1]
    removed = Pairs.from_names(["20200102_20200104"])
    result = baseline.plot(pairs, "spatial", pairs_removed=removed, cmap="viridis")
    np.testing.assert_array_equal(result.pairs_collection.get_array(), [4])
    np.testing.assert_allclose(
        result.pairs_collection.get_segments()[0],
        [[date2num(dates[0]), 0], [date2num(dates[2]), 4]],
    )
    assert [line[0, 0] for line in result.gaps_lines.get_segments()] == [
        date2num(dates[3])
    ]
    plt.close(result.fig)
    result = baseline.plot(pairs, cmap="viridis")
    np.testing.assert_array_equal(result.pairs_collection.get_array(), [-2])
    plt.close(result.fig)


def test_removed_edges_batch_preserves_individual_datetime_lines(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Batch removed edges while preserving individual editable date lines."""
    from matplotlib.dates import date2num

    dates = pd.date_range("2020-01-01", periods=4)
    baseline = Baselines(dates, np.arange(4))
    removed = Pairs.from_names(["20200101_20200103", "20200102_20200104"])
    fig, ax = plt.subplots()
    original_plot = ax.plot
    shapes = []

    def capture_plot(x: np.ndarray, y: np.ndarray, **kwargs: object) -> list:
        shapes.append((x.shape, y.shape))
        return original_plot(x, y, **kwargs)

    monkeypatch.setattr(ax, "plot", capture_plot)
    result = baseline.plot(Pairs([]), removed, ax, plot_gaps=False, legend=False)
    assert shapes == [((2, 2), (2, 2))]
    for line, row in zip(result.pairs_removed_lines, removed.values, strict=True):
        assert line.get_xdata().dtype == object
        assert isinstance(line.get_xdata()[0], pd.Timestamp)
        np.testing.assert_array_equal(
            line.get_xdata(), pd.DatetimeIndex(row).to_numpy(dtype=object)
        )
        np.testing.assert_array_equal(line.get_ydata(), baseline.series.loc[row])
        assert line.get_color() == "r"
        assert line.get_linestyle() == "--"
    result.pairs_removed_lines[0].set_color("green")
    assert result.pairs_removed_lines[1].get_color() == "r"
    lower, upper = date2num(dates[[0, -1]])
    margin = (upper - lower) * ax.margins()[0]
    np.testing.assert_allclose(ax.get_xlim(), [lower - margin, upper + margin])
    plt.close(fig)
