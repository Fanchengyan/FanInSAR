"""Public Stack entry points expose committed independent looks grids."""

# ruff: noqa: INP001

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from faninsar.core import Look
from faninsar.io.storage.ifg_store import write_ifg_artifact
from faninsar.stack.product_groups import ProductGroup
from tests.stack.test_indexed_stack import _stack_with_ifg

if TYPE_CHECKING:
    from pathlib import Path


def test_multilook_coherence_mean_requires_scalar_look(tmp_path: Path) -> None:
    """Direct pair reductions explain how to select an independent grid."""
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
        complex_ifg=np.ones((6, 8), dtype=np.complex64),
        coherence=np.full((6, 8), 0.75, dtype=np.float32),
        valid_mask=np.ones((6, 8), dtype=bool),
    )
    ifg = stack.interferograms
    with pytest.raises(ValueError) as exc_info:
        ifg.coherence.mean(dim="pairs")
    assert type(exc_info.value) is ValueError
    message = str(exc_info.value)
    assert ".sel(looks=(1, 1))" in message
    assert "(1, 1)" in message
    assert "(2, 2)" in message

    for looks, shape, expected in [((1, 1), (12, 16), 0.5), ((2, 2), (6, 8), 0.75)]:
        result = ifg.sel(looks=looks).coherence.mean(dim="pairs")
        assert result.shape == shape
        np.testing.assert_allclose(result.values[1:, 1:], expected)


def test_default_and_snapshot_expose_committed_looks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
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
    assert {"complex", "wrapped_phase", "amplitude", "valid_mask"} <= set(
        inventory.data_vars
    )
    assert {"x", "y"}.isdisjoint(inventory.dims)
    assert {"x", "y"}.isdisjoint(inventory.coords)
    assert not any(name.startswith("available_") for name in inventory.variables)
    assert inventory.available("complex").values.tolist() == [[True], [True]]
    for index, look, shape in [(0, (1, 1), (12, 16)), (1, (2, 2), (6, 8))]:
        scalar = inventory.isel(looks=index)
        assert "looks" not in scalar.dims
        assert scalar.xindexes["looks"].values == (Look(*look),)
        assert scalar.complex.shape[-2:] == shape
        assert inventory.sel(looks=look).complex.shape[-2:] == shape
        xr.testing.assert_equal(inventory.complex.sel(looks=look), scalar.complex)
        xr.testing.assert_equal(inventory.complex.isel(looks=index), scalar.complex)
        xr.testing.assert_equal(
            inventory.sel(looks=[look]).complex.sel(looks=look), scalar.complex
        )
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
        assert "complex" in view.data_vars
        assert {"x", "y"}.isdisjoint(view.dims)
        assert {"x", "y"}.isdisjoint(view.coords)
        assert not any(name.startswith("available_") for name in view.variables)
        assert view.available("complex").values.tolist() == [[True], [True]]
        assert view.xindexes["looks"].values == (Look(1, 1), Look(2, 2))
        assert view.sel(looks=(2, 2)).complex.shape[-2:] == (6, 8)
    tree = stack.children["interferograms"]
    for node in (tree.children["default"], tree.children["saved"]):
        assert "complex" in node.dataset.data_vars
        assert "looks" in node.dataset.dims
        assert "pairs" in node.dataset.coords
    from faninsar.interferograms.layers import ProductLayer

    def forbidden(*_args: object, **_kwargs: object) -> object:
        message = "rendering must not read raster samples"
        raise AssertionError(message)

    monkeypatch.setattr(ProductLayer, "read", forbidden)
    for view in (inventory, saved, reopened, stack.interferograms.default, stack):
        for display in (repr(view), view._repr_html_()):
            assert "complex" in display
            assert "complex64" in display
            assert "per-look rasters" in display
            assert "_GridRasterReference" not in display
            assert "available_complex" not in display
            assert "available_coherence" not in display


def test_inventory_display_reports_each_native_dtype() -> None:
    """Show raster dtypes and summaries while keeping object references native."""
    from faninsar.interferograms.readers._indexed import (
        InterferogramDataset,
        build_look_inventory,
    )
    from faninsar.plotting.render._metadata import project_display
    from faninsar.plotting.render.formatting import render_text
    from faninsar.plotting.render.formatting_html import render_html

    def leaf(dtype: str) -> InterferogramDataset:
        return InterferogramDataset.from_dataset(
            xr.Dataset(
                {"complex": (("pairs", "y", "x"), np.zeros((1, 2, 2), dtype))},
                coords={"pairs": ["20240101_20240113"]},
            )
        )

    inventory = build_look_inventory(
        {(1, 1): leaf("complex64"), (2, 2): leaf("complex128")}
    )
    assert inventory.complex.dtype == np.dtype("object")
    assert xr.Dataset(inventory).complex.dtype == np.dtype("object")
    assert "object" in repr(xr.Dataset(inventory))
    for view in (inventory, inventory.complex):
        for display in (repr(view), view._repr_html_()):
            assert "complex64" in display and "complex128" in display
            assert "per-look rasters" in display
            assert "_GridRasterReference" not in display
    selected = inventory.sel(looks=[(2, 2)])
    for display in (repr(selected), selected._repr_html_()):
        assert "complex128" in display
        assert "complex64" not in display
    tree = xr.DataTree.from_dict({"/inventory": xr.Dataset(inventory)})
    model = project_display(tree, title="faninsar.Stack")
    for display in (render_text(model), render_html(model)):
        assert "complex64" in display and "complex128" in display
        assert "per-look rasters" in display
        assert "_GridRasterReference" not in display


def test_inventory_display_rejects_untrusted_dtype_metadata() -> None:
    """Never invoke arbitrary metadata methods when building a display."""
    from faninsar.plotting.render._metadata import project_display
    from faninsar.plotting.render.formatting import render_text
    from faninsar.plotting.render.formatting_html import render_html

    class Hostile:
        def __str__(self) -> str:
            raise AssertionError("untrusted metadata must not be stringified")

        def __repr__(self) -> str:
            raise AssertionError("untrusted metadata must not be represented")

    data = np.empty(1, dtype=object)
    data[0] = Hostile()
    view = xr.Dataset({"v": ("looks", data)})
    view.v.attrs["faninsar:grid_dtypes"] = ((Hostile(), Hostile()),)
    model = project_display(view, title="faninsar.Dataset")
    assert model.node.data_vars[0].dtype == "object"
    assert "Hostile" in render_text(model)
    assert "Hostile" in render_html(model)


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
