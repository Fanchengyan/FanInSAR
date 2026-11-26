"""Qualified modified arrays retain their samples in both viewers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

from tests.interferograms.test_indexed_burst_regressions import (
    _scene_stack,
    _write_burst_ifgs,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("family", ["scene", "ifg"])
@pytest.mark.parametrize("frontend", ["plot", "explore"])
def test_viewer_merges_modified_array_values_and_support(
    tmp_path: Path,
    family: Literal["scene", "ifg"],
    frontend: Literal["plot", "explore"],
) -> None:
    """Viewer output matches the current array's explicit physical merge."""
    if frontend == "explore":
        pytest.importorskip("panel")
    stack = _scene_stack(tmp_path)
    if family == "ifg":
        _write_burst_ifgs(stack)
        source = stack.interferograms.default["complex"]
    else:
        source = stack.scenes.default["slc"]
    original = source.values.copy()
    current = (source * 3).where(source.x < 12)
    expected = current.merge_bursts()
    options = {"component": "amplitude", "ref_points": None}
    actual_view = getattr(current, frontend)(**options)
    expected_view = getattr(expected, frontend)(**options)
    try:
        for index in range(len(actual_view.model.observation_labels) or 1):
            if actual_view.model.observation_labels:
                actual_view.model.set_observation_index(index)
                expected_view.model.set_observation_index(index)
            actual = actual_view.model.current
            reference = expected_view.model.current
            assert actual is not None
            assert reference is not None
            np.testing.assert_allclose(actual.values, reference.values, equal_nan=True)
            np.testing.assert_array_equal(actual.valid_mask, reference.valid_mask)
            np.testing.assert_allclose(actual.values[:, :8], 3)
            np.testing.assert_allclose(actual.values[:, 8:12], 6)
            assert not actual.valid_mask[:, 12:].any()
        np.testing.assert_allclose(source.values, original, equal_nan=True)
    finally:
        actual_view.close()
        expected_view.close()


@pytest.mark.parametrize("family", ["scene", "metadata"])
@pytest.mark.parametrize("array", [False, True])
def test_complex_name_without_pairs_is_not_an_interferogram(
    family: Literal["scene", "metadata"], array: bool
) -> None:
    """Complex-valued variables require pair evidence for the IFG title."""
    from faninsar.interferograms.readers._indexed import SceneDataset
    from faninsar.plotting.viewer.managed import MetadataDataset

    cls = SceneDataset if family == "scene" else MetadataDataset
    dataset = cls({"complex": (("y", "x"), np.ones((2, 2), dtype=complex))})
    view = dataset["complex"] if array else dataset
    options = {"component": "amplitude", "ref_points": None}
    if not array:
        options["variable"] = "complex"
    plot = view.plot(**options)
    try:
        assert plot.model.current is not None
        assert plot.model.current.title == "Complex | amplitude"
    finally:
        plot.close()
