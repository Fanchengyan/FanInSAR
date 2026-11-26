"""Viewer display of qualified physical burst selections."""

from __future__ import annotations

import numpy as np
import pytest

from tests.interferograms.test_indexed_burst_regressions import (
    FIRST_ID,
    _scene_stack,
    _write_burst_ifgs,
)


@pytest.mark.parametrize("family", ["scene", "ifg"])
@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("frontend", ["plot", "explore"])
def test_public_viewer_merges_selected_physical_bursts(
    tmp_path, family, array, frontend
):
    """Both public viewers use the committed merge on selected samples."""
    if frontend == "explore":
        pytest.importorskip("panel")
    stack = _scene_stack(tmp_path)
    if family == "ifg":
        _write_burst_ifgs(stack)
        view = stack.interferograms.default
        variable = "complex"
    else:
        view = stack.scenes.default.sel(dates=[np.datetime64("2024-01-13")])
        variable = "slc"
    if array:
        view = view[variable]
    options = {"component": "amplitude", "ref_points": None}
    if not array:
        options["variable"] = variable
    result = getattr(view, frontend)(**options)
    try:
        frame = result.model.current
        assert frame is not None, result.model.error
        assert frame.title == (
            "SLC | 2024-01-13 | amplitude"
            if family == "scene"
            else "Interferogram | 2024-01-01 to 2024-01-13 | amplitude"
        )
        np.testing.assert_allclose(frame.values[:, :8], 1.0)
        np.testing.assert_allclose(frame.values[:, 8:], 2.0)
        assert not result.model.burst_labels
    finally:
        result.close()

    selected = view.sel(bursts=[FIRST_ID])
    result = getattr(selected, frontend)(**options)
    try:
        frame = result.model.current
        assert frame is not None, result.model.error
        np.testing.assert_allclose(frame.values[:, :8], 1.0)
        assert not frame.valid_mask[:, 8:].any()
    finally:
        result.close()


def test_selected_date_and_burst_do_not_read_inactive_sources(tmp_path, monkeypatch):
    """Display reads only the selected observation and physical burst."""
    from faninsar.interferograms.layers import ProductLayer

    stack = _scene_stack(tmp_path)
    view = stack.scenes.default.sel(
        dates=[np.datetime64("2024-01-13")], bursts=[FIRST_ID]
    )
    reads = []
    original = ProductLayer.read

    def read(layer, window=None):
        reads.append((str(layer.source.path), layer.name, layer._scene_selection))
        return original(layer, window=window)

    monkeypatch.setattr(ProductLayer, "read", read)
    result = view["slc"].plot(component="amplitude", ref_points=None)
    try:
        assert result.model.current is not None
        assert reads
        assert all("20240113" in path for path, _, _ in reads)
        assert all(name in {"slc", "valid_mask"} for _, name, _ in reads)
        assert all(selection is not None and len(selection) == 1 for _, _, selection in reads)
    finally:
        result.close()


def test_scalar_observation_remains_in_title(tmp_path):
    """A scalar selected date remains visible even after its axis is removed."""
    stack = _scene_stack(tmp_path)
    view = stack.scenes.default.sel(dates=np.datetime64("2024-01-13"))["slc"]
    result = view.plot(component="amplitude", ref_points=None)
    try:
        assert result.model.current.title == "SLC | 2024-01-13 | amplitude"
    finally:
        result.close()


def test_unqualified_bursts_remain_selectable_with_named_variable():
    """An arbitrary burst axis and a same-named variable are not a merge method."""
    from faninsar.interferograms.readers._indexed import SceneDataset

    view = SceneDataset(
        {"merge_bursts": (("bursts", "y", "x"), np.ones((2, 2, 2)))},
        coords={"bursts": ["a", "b"]},
    )
    result = view.plot(variable="merge_bursts", ref_points=None)
    try:
        assert result.model.burst_labels == ("a", "b")
        assert result.model.set_burst("b") is not None
    finally:
        result.close()
