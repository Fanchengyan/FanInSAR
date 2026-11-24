"""Conditional default product access and publication regressions."""

# ruff: noqa: INP001

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from faninsar import VariableRole
from faninsar.interferograms.readers._indexed import InterferogramDataset, SceneDataset
from faninsar.stack.product_groups import ProductGroup
from faninsar.stack.session import Stack
from faninsar.timeseries.dataset import TimeSeriesDataset
from tests.stack.test_indexed_stack import _stack_with_ifg
from tests.stack.test_reference_points import _stack, _write_geo_unwrapped

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture(params=["scenes", "interferograms", "timeseries"])
def family_stack(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[Stack, str]:
    """Create committed defaults using each family's public workflow."""
    family = request.param
    if family == "timeseries":
        stack = _stack(tmp_path, dates=("20240101", "20240113"))
        _write_geo_unwrapped(stack, {"20240101_20240113": np.ones((1, 1))})
        stack.invert_timeseries()
    else:
        stack = _stack_with_ifg(tmp_path)
    return stack, family


def test_default_and_named_family_states(family_stack: tuple[Stack, str]) -> None:
    """A named commit switches only its family and keeps default selection."""
    stack, family = family_stack
    expected = {
        "scenes": SceneDataset,
        "interferograms": InterferogramDataset,
        "timeseries": TimeSeriesDataset,
    }[family]
    leaf = getattr(stack, family)
    assert isinstance(leaf, expected)
    assert isinstance(leaf, xr.Dataset)
    assert leaf.default is leaf
    dim = "pairs" if family == "interferograms" else "dates"
    selected = leaf.isel({dim: [0]})
    label = leaf[dim].values[0]
    assert leaf.sel({dim: label}).identical(leaf.default.sel({dim: label}))
    assert isinstance(selected, expected)
    with pytest.raises(AttributeError):
        _ = selected.default
    detached = expected(leaf)
    with pytest.raises(AttributeError):
        _ = detached.default

    other_family = "interferograms" if family == "scenes" else "scenes"
    other_before = getattr(stack, other_family)
    named = getattr(stack, f"add_{family}")("saved", leaf)
    group = getattr(stack, family)
    assert isinstance(group, ProductGroup)
    assert group.saved.identical(named)
    with pytest.raises(AttributeError):
        _ = named.default
    assert group.default.identical(leaf)
    assert group.sel({dim: label}).identical(leaf.sel({dim: label}))
    assert group.isel({dim: [0]}).identical(selected)
    assert isinstance(getattr(stack, other_family), type(other_before))
    assert leaf.default is leaf
    assert set(stack.children[family].children) >= {"default", "saved"}

    if family == "timeseries":
        reopened = Stack.open(stack.config.work_dir)
        assert isinstance(reopened.timeseries, ProductGroup)
        assert reopened.timeseries["saved"].identical(named)
    else:
        reopened = ProductGroup(group._root, family, lambda: None)
        assert reopened["saved"].identical(named)


def test_empty_and_named_only_family_states(
    family_stack: tuple[Stack, str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An absent default returns a group before and after a named commit."""
    stack, family = family_stack
    source = getattr(stack, family)
    group = stack._product_group(family)
    monkeypatch.setattr(group, "_default", lambda: None)
    assert getattr(stack, family) is group
    with pytest.raises(KeyError, match="No default"):
        _ = group.default
    monkeypatch.undo()
    named = getattr(stack, f"add_{family}")("saved", source)
    monkeypatch.setattr(group, "_default", lambda: None)
    assert getattr(stack, family) is group
    assert group.saved.identical(named)
    with pytest.raises(KeyError, match="No default"):
        _ = group.default
    with pytest.raises(KeyError, match="No default"):
        group.isel({"y": slice(0, 1)})


def test_default_variable_and_failed_transaction_do_not_switch(tmp_path: Path) -> None:
    """Publishing a variable keeps a leaf; incomplete named writes stay hidden."""
    stack = _stack_with_ifg(tmp_path)
    original = stack.scenes
    updated = original.add_variable("default", original.phase, role=VariableRole.PHASE)
    current = stack.scenes
    assert isinstance(current, SceneDataset)
    assert current.default is current
    assert current["default"].identical(updated["default"])
    assert "default" not in original
    assert isinstance(stack.interferograms, InterferogramDataset)
    reopened = ProductGroup(
        stack._product_group("scenes")._root, "scenes", lambda: None
    )
    assert reopened.default["default"].identical(current["default"])
    with (
        pytest.raises(ValueError, match="Incomplete coverage"),
        stack.add_scenes("unfinished", like=current),
    ):
        assert isinstance(stack.scenes, SceneDataset)
    assert isinstance(stack.scenes, SceneDataset)
    assert "unfinished" not in stack._product_group("scenes")
    with pytest.raises(ValueError, match="colliding"):
        stack.add_scenes("sel", current)
    named = stack.add_scenes("saved", current)
    assert named.default.identical(named["default"])
    assert named.default is not named
    selected = current.isel(dates=[0])
    assert selected.default.identical(selected["default"])
    assert selected.default is not selected


def test_viewer_receives_stack_for_direct_and_group_leaves(tmp_path: Path) -> None:
    """Plot real default and named leaves with their owning Stack context."""
    stack = _stack_with_ifg(tmp_path)
    direct = stack.scenes
    viewer = direct.plot(variable="phase", interactive=False)
    try:
        assert viewer.model.session is stack
    finally:
        viewer.close()
    stack.add_scenes("saved", direct)
    group = stack.scenes
    for leaf in (group.default, group["saved"]):
        viewer = leaf.plot(variable="phase", interactive=False)
        try:
            assert viewer.model.session is stack
        finally:
            viewer.close()
