"""Notebook publication and external-axes contracts for domain plots."""

from __future__ import annotations

from collections.abc import Iterator  # noqa: TC003
from typing import TYPE_CHECKING, Never

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
from shapely.geometry import box

from faninsar.core import Baselines, Pairs
from faninsar.core.dates import DaySpan
from faninsar.data.query.polygons import Polygons
from faninsar.interferograms.readers.scene_bursts import SceneBurstCollection
from faninsar.missions.s1.s1search import S1Search
from faninsar.plotting import _canvas
from faninsar.plotting.burst_footprints import plot_burst_footprints
from faninsar.stack.bursts import BurstDataArray

if TYPE_CHECKING:
    from matplotlib.figure import Figure


@pytest.fixture
def notebook(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[Figure]]:
    """Capture publication using the notebook's optional-dependency fallback."""
    published: list[Figure] = []
    monkeypatch.setattr(_canvas, "in_notebook", lambda: True)
    monkeypatch.setattr(_canvas, "notebook_ipympl_enabled", lambda: True)

    def unavailable(_figure: Figure) -> Never:
        raise ImportError

    monkeypatch.setattr(_canvas, "ipympl_manager", unavailable)
    monkeypatch.setattr(_canvas, "_publish", lambda figure: published.append(figure))
    yield published
    for figure in published:
        _canvas.close_figure(figure)


@pytest.fixture
def footprints() -> gpd.GeoDataFrame:
    """Return one drawable footprint with both public label conventions."""
    return gpd.GeoDataFrame(
        {
            "burst": ["IW1"],
            "burst_id": ["physical-1"],
            "absolute_burst_id": [42],
            "geometry": [box(0, 0, 1, 1)],
        },
        crs="EPSG:4326",
    )


def test_pairs_dummy_baseline_publishes_after_final_label(
    notebook: list[Figure], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dummy baselines work on pandas 3 and publish once after delegation."""
    published_labels: list[str] = []

    def publish(figure: Figure) -> None:
        notebook.append(figure)
        published_labels.append(figure.axes[0].get_ylabel())

    monkeypatch.setattr(_canvas, "_publish", publish)
    pairs = Pairs.from_names(["20200101_20200113", "20200113_20200125"])
    result = pairs.plot()
    assert notebook == [result.ax.figure]
    assert result.ax.get_ylabel() == "Perpendicular baseline (dummy)"
    assert published_labels == ["Perpendicular baseline (dummy)"]
    assert len(result.pairs_collection.get_segments()) == 2


def test_baselines_and_dayspan_external_axes(notebook: list[Figure]) -> None:
    """Caller-owned axes are returned unchanged and are never published."""
    pairs = Pairs.from_names(["20200101_20200113", "20200113_20200125"])
    baselines = Baselines(pairs.dates, np.array([0.0, 1.0, 2.0]))
    fig, (ax1, ax2) = plt.subplots(1, 2)
    try:
        assert baselines.plot(pairs, ax=ax1).ax is ax1
        assert DaySpan([6, 6, 12]).plot(ax2).figure is fig
        assert notebook == []
    finally:
        plt.close(fig)


def test_dayspan_owned_publication(notebook: list[Figure]) -> None:
    """Positional figure sizing and histogram data survive migration."""
    ax = DaySpan([6, 6, 12]).plot(None, (7, 3))
    assert notebook == [ax.figure]
    assert tuple(ax.figure.get_size_inches()) == (7, 3)
    assert [bar.get_height() for bar in ax.patches] == [2, 1]


def test_geographic_plots_owned_and_external(
    notebook: list[Figure], footprints: gpd.GeoDataFrame
) -> None:
    """GeoPandas kwargs and caller-owned axes retain their normal meaning."""
    polygons = Polygons(footprints[["geometry"]])
    ax = polygons.plot(figsize=(7, 3), alpha=0.4)
    assert notebook == [ax.figure]
    assert tuple(ax.figure.get_size_inches()) == (7, 3)
    assert ax.collections[0].get_alpha() == 0.4

    fig, external = plt.subplots()
    try:
        assert polygons.plot(ax=external, figsize=(9, 9)) is external
        assert plot_burst_footprints(footprints, ax=external) is external
        assert S1Search(()).plot(ax=external) is external
        assert notebook == [ax.figure]
    finally:
        plt.close(fig)


def test_burst_wrappers_and_search_publish_once(
    notebook: list[Figure], footprints: gpd.GeoDataFrame
) -> None:
    """Nested burst renderers publish only at the outer public call."""
    collection = object.__new__(SceneBurstCollection)
    collection._footprints_cache = footprints
    ax = collection.plot()
    assert notebook == [ax.figure]

    values = np.empty(1, dtype=object)
    values[0] = footprints.geometry.iloc[0]
    bursts = BurstDataArray(values, dims="bursts", coords={"bursts": ["physical-1"]})
    ax2 = bursts.plot()
    assert notebook == [ax.figure, ax2.figure]
    assert any(t.get_text() == "physical-1" for t in ax2.texts)

    ax3 = S1Search(()).plot()
    assert notebook == [ax.figure, ax2.figure, ax3.figure]


def test_empty_burst_does_not_publish(
    notebook: list[Figure], footprints: gpd.GeoDataFrame
) -> None:
    """An unplottable footprint fails before creating or publishing a figure."""
    with pytest.raises(ValueError, match="no plottable"):
        plot_burst_footprints(footprints.iloc[:0])
    assert notebook == []
