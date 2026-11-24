"""Public Stack entry points expose committed independent looks grids."""

# ruff: noqa: INP001

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest

from faninsar.core import Look
from faninsar.io.storage.ifg_store import write_ifg_artifact
from faninsar.stack.product_groups import ProductGroup
from tests.stack.test_indexed_stack import _stack_with_ifg

if TYPE_CHECKING:
    from pathlib import Path


def test_default_and_snapshot_expose_committed_looks(tmp_path: Path) -> None:
    """Expose true index labels while keeping distinct raster grids separate."""
    stack = _stack_with_ifg(tmp_path)
    reference = stack.reference_scene
    secondary = stack._scene_provider()._raw_stores()["20240113"]
    write_ifg_artifact(
        stack.config.work_dir / "ifg" / "ml_2x2" / "20240101_20240113",
        pair=("20240101", "20240113"),
        looks=(2, 2),
        grid_identity=reference.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={
            "primary": reference.write_id,
            "secondary": secondary.write_id,
        },
        complex_ifg=np.full((6, 8), 2, dtype=np.complex64),
        valid_mask=np.ones((6, 8), dtype=bool),
    )
    inventory = stack.interferograms
    assert inventory.sizes["looks"] == 2
    assert inventory.xindexes["looks"].values == (Look(1, 1), Look(2, 2))
    assert not inventory.data_vars
    assert not any(name.startswith("available_") for name in inventory.variables)
    assert inventory.available("complex").values.tolist() == [[True], [True]]
    for index, look, shape in [(0, (1, 1), (12, 16)), (1, (2, 2), (6, 8))]:
        scalar = inventory.isel(looks=index)
        assert "looks" not in scalar.dims
        assert scalar.xindexes["looks"].values == (Look(*look),)
        assert scalar.complex.shape[-2:] == shape
        assert inventory.sel(looks=look).complex.shape[-2:] == shape
        vector = inventory.sel(looks=[look])
        assert vector.sizes["looks"] == 1
        assert vector.isel(looks=0).complex.shape[-2:] == shape
    reversed_view = inventory.isel(looks=[1, 0])
    assert reversed_view.xindexes["looks"].values == (Look(2, 2), Look(1, 1))
    assert reversed_view.sel(looks=(2, 2)).complex.shape[-2:] == (6, 8)
    saved = stack.add_interferograms("saved", inventory)
    reopened = ProductGroup(stack.interferograms._root, "interferograms", lambda: None)[
        "saved"
    ]
    for view in (saved, reopened, stack.interferograms.default):
        assert not view.data_vars
        assert not any(name.startswith("available_") for name in view.variables)
        assert view.available("complex").values.tolist() == [[True], [True]]
        assert view.xindexes["looks"].values == (Look(1, 1), Look(2, 2))
        assert view.sel(looks=(2, 2)).complex.shape[-2:] == (6, 8)
    tree = stack.children["interferograms"]
    for node in (tree.children["default"], tree.children["saved"]):
        assert not node.dataset.data_vars
        assert "looks" in node.dataset.dims
        assert "pairs" in node.dataset.coords
    for display in (repr(stack), stack._repr_html_()):
        assert "available_complex" not in display
        assert "available_coherence" not in display


def test_single_committed_look_is_scalar(tmp_path: Path) -> None:
    """A single committed grid remains directly accessible as a scalar leaf."""
    stack = _stack_with_ifg(tmp_path)
    view = stack.interferograms
    assert "looks" not in view.dims
    assert view.xindexes["looks"].values == (Look(1, 1),)
    assert view.complex.shape[-2:] == (12, 16)
    assert view.sel(looks=(1, 1)).looks == Look(1, 1)
    with pytest.raises(ValueError, match="looks"):
        view.isel(looks=0)
    shutil.rmtree(stack.config.work_dir / "ifg" / "ml_1x1")
    reference = stack.reference_scene
    secondary = stack._scene_provider()._raw_stores()["20240113"]
    write_ifg_artifact(
        stack.config.work_dir / "ifg" / "ml_2x2" / "20240101_20240113",
        pair=("20240101", "20240113"),
        looks=(2, 2),
        grid_identity=reference.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={
            "primary": reference.write_id,
            "secondary": secondary.write_id,
        },
        complex_ifg=np.full((6, 8), 2, dtype=np.complex64),
        valid_mask=np.ones((6, 8), dtype=bool),
    )
    view = stack.interferograms
    assert "looks" not in view.dims
    assert view.xindexes["looks"].values == (Look(2, 2),)
    np.testing.assert_array_equal(view.complex.values, 2)
