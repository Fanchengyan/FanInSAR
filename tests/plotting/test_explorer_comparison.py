"""Regression tests for independently configured explorer panels."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("panel")

from faninsar.plotting.viewer.explorer import DatasetExplorer
from faninsar.plotting.viewer.model import FrameModel
from faninsar.timeseries.dataset import TimeSeriesDataset


def _dataset() -> TimeSeriesDataset:
    """Return distinct variables and observations on the same grid."""
    return TimeSeriesDataset(
        {
            "phase": (("dates", "y", "x"), np.arange(12).reshape(2, 2, 3)),
            "coherence": (("dates", "y", "x"), np.arange(12).reshape(2, 2, 3) + 20),
        },
        coords={"dates": [1, 2], "y": [0, 1], "x": [0, 1, 2]},
    )


def test_comparison_panels_share_navigation_and_link_ranges() -> None:
    """Adding and removing panels preserves independent variables and shared time."""
    viewer = DatasetExplorer(FrameModel(_dataset(), variable="phase", ref_points=None))
    try:
        assert len(viewer._views) == 1
        viewer.preset.value = ("phase", None)
        viewer.add_panel.clicks += 1
        viewer.preset.value = ("phase", None)
        viewer.add_panel.clicks += 1
        assert len(viewer._views) == 3
        first, second, third = viewer._views
        second.variable.value = ("coherence", None)
        assert first.variable.value == third.variable.value == ("phase", None)
        assert second.figure.x_range is first.figure.x_range
        assert third.figure.y_range is first.figure.y_range
        first.figure.x_range.start, first.figure.x_range.end = 0.5, 1.5
        assert (second.figure.x_range.start, second.figure.x_range.end) == (0.5, 1.5)
        viewer.observation.value = 1
        assert viewer.timeline.value == viewer.model.observation_index == 1
        np.testing.assert_array_equal(
            first.source.data["image"][0], np.arange(6, 12).reshape(2, 3)
        )
        np.testing.assert_array_equal(
            second.source.data["image"][0], np.arange(26, 32).reshape(2, 3)
        )
        viewer.timeline.value = 0
        assert viewer.observation.value == viewer.model.observation_index == 0
        second.remove.clicks += 1
        assert len(viewer._views) == 2
        assert viewer._views == [first, third]
        assert first.variable.value == third.variable.value == ("phase", None)
        first.remove.clicks += 1
        assert viewer._views == [third]
        assert (third.figure.x_range.start, third.figure.x_range.end) == (0.5, 1.5)
        viewer.preset.value = ("coherence", None)
        viewer.add_panel.clicks += 1
        assert viewer._views[1].figure.x_range is third.figure.x_range
    finally:
        viewer.close()


def test_comparison_palette_is_independent() -> None:
    """Choosing a palette for one panel does not alter its neighbor."""
    viewer = DatasetExplorer(FrameModel(_dataset(), variable="phase", ref_points=None))
    try:
        viewer.preset.value = ("phase", None)
        viewer.add_panel.clicks += 1
        first, second = viewer._views
        first_palette = list(first.mapper.palette)
        second.colormap.value = "matplotlib.plasma"
        assert first.mapper.palette == first_palette
        assert second.mapper.palette != first_palette
    finally:
        viewer.close()


def test_iq_preset_shares_limits_and_reuses_complex_pixels() -> None:
    """I/Q panels share one symmetric scale without rereading their source."""
    import dask.array as da

    class Source:
        shape = (1, 1, 3)
        ndim = 3
        dtype = np.dtype("complex64")

        def __init__(self) -> None:
            self.reads = 0

        def __getitem__(self, key: tuple[slice, ...]) -> np.ndarray:
            self.reads += 1
            return np.array([[[1 + 4j, 2 - 3j, 5 + 1j]]], dtype=self.dtype)[key]

    source = Source()
    values = da.from_array(
        source,
        chunks=(1, 1, 3),
        asarray=False,
        meta=np.empty((0, 0, 0), dtype="complex64"),
    )
    dataset = TimeSeriesDataset(
        {"signal": (("dates", "y", "x"), values)}, coords={"dates": [1]}
    )
    viewer = DatasetExplorer(
        FrameModel(dataset, variable="signal", component="real", ref_points=None)
    )
    try:
        reads = source.reads
        viewer.preset.value = ("preset", "signal", "iq")
        viewer.add_panel.clicks += 1
        real, imaginary = viewer._views[-2:]
        assert real.variable.value == ("signal", "real")
        assert imaginary.variable.value == ("signal", "imag")
        assert (real.mapper.low, real.mapper.high) == (
            imaginary.mapper.low,
            imaginary.mapper.high,
        )
        assert real.mapper.low == -real.mapper.high
        real.minimum.value, real.maximum.value = -2, 3
        real.apply_limits.clicks += 1
        assert (
            (real.mapper.low, real.mapper.high)
            == (imaginary.mapper.low, imaginary.mapper.high)
            == (-3, 3)
        )
        assert source.reads == reads
    finally:
        viewer.close()


def test_missing_observation_clears_only_its_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unavailable data clears its raster while another panel remains current."""
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset

    def availability(_self: SceneDataset, variable: str) -> xr.DataArray:
        return xr.DataArray([True, variable == "phase"], dims="dates")

    monkeypatch.setattr(SceneDataset, "available", availability)
    dataset = SceneDataset(_dataset())
    viewer = DatasetExplorer(FrameModel(dataset, variable="phase", ref_points=None))
    try:
        viewer.preset.value = ("phase", None)
        viewer.add_panel.clicks += 1
        first, second = viewer._views
        second.variable.value = ("coherence", None)
        assert second.source.data["image"]
        viewer.timeline.value = 1
        assert first.source.data["image"]
        assert not second.source.data["image"]
        viewer.timeline.value = 0
        assert second.source.data["image"]
    finally:
        viewer.close()


def test_duplicate_scalar_panels_have_independent_limits() -> None:
    """Repeated selections can be scaled independently."""
    viewer = DatasetExplorer(FrameModel(_dataset(), variable="phase", ref_points=None))
    try:
        viewer.opacity.value = 0.4
        viewer.preset.value = ("phase", None)
        viewer.add_panel.clicks += 1
        first, second = viewer._views
        assert second.figure.renderers[0].glyph.global_alpha == 0.4
        old_limits = (second.mapper.low, second.mapper.high)
        first.minimum.value, first.maximum.value = -10, 10
        first.apply_limits.clicks += 1
        assert (first.mapper.low, first.mapper.high) == (-10, 10)
        assert (second.mapper.low, second.mapper.high) == old_limits
        removed_watchers = list(first.watchers)
        first.remove.clicks += 1
        assert all(watcher not in viewer._watchers for watcher in removed_watchers)
    finally:
        viewer.close()


def test_explicit_iq_on_real_variable_remains_single_panel() -> None:
    """A real raster ignores an inapplicable pair component."""
    viewer = DatasetExplorer(
        FrameModel(_dataset(), variable="phase", component="iq", ref_points=None)
    )
    try:
        assert len(viewer._views) == 1
        assert viewer.variable.value == ("phase", None)
    finally:
        viewer.close()
