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


def test_inventory_baseline_uses_union_and_pair_order(tmp_path: Path) -> None:
    """Disjoint grid selections retain measured values and requested graph order."""
    from faninsar import Pairs
    from faninsar.interferograms.readers._indexed import build_look_inventory
    from faninsar.io.storage.scene_store import write_scene
    from faninsar.stack import StackConfig
    from faninsar.stack.catalog import SceneCatalog
    from tests.stack.test_indexed_stack import SHAPE, _S1LocalStack

    days = ("20240101", "20240113", "20240125")
    pair_names = ["20240101_20240113", "20240113_20240125"]
    paths = []
    for day in days:
        path = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000.SAFE"
        path.mkdir()
        paths.append(path)
    stack = _S1LocalStack(
        catalog=SceneCatalog.from_paths(paths),
        config=StackConfig(work_dir=tmp_path / "work", multilook=(1, 1), device="cpu"),
        pairs=Pairs.from_names(pair_names),
        misreg_pairs=Pairs.from_names([]),
        reference=days[0],
    )
    stores = {}
    for day, baseline in zip(days, (0.0, 3.0, 8.0), strict=True):
        stores[day] = write_scene(
            stack.config.work_dir / "coreg" / day,
            date_id=day,
            reference_id=days[0],
            domain="radar",
            grid_shape=SHAPE,
            units=[
                {
                    "tag": "f0_IW1_b0",
                    "payload": np.ones(SHAPE, np.complex64),
                    "row_origin": 0,
                    "col_origin": 0,
                }
            ],
            inputs={} if day == days[0] else {"reference": stores[days[0]].write_id},
            properties={"faninsar:baseline_perpendicular_m": baseline},
        )
    for look, shape in [((1, 1), SHAPE), ((2, 2), (6, 8))]:
        for pair_name in pair_names:
            primary, secondary = pair_name.split("_")
            write_ifg_artifact(
                stack.config.work_dir / "ifg" / f"ml_{look[0]}x{look[1]}" / pair_name,
                pair=(primary, secondary),
                looks=look,
                grid_identity=stores[days[0]].grid_identity,
                filter_name="none",
                filter_parameters={},
                source_manifest_digests={
                    "primary": stores[primary].write_id,
                    "secondary": stores[secondary].write_id,
                },
                complex_ifg=np.ones(shape, dtype=np.complex64),
                valid_mask=np.ones(shape, dtype=bool),
            )
    full = stack.interferograms
    inventory = build_look_inventory(
        {
            (1, 1): full.sel(looks=(1, 1), pairs=[pair_names[0]]),
            (2, 2): full.sel(looks=(2, 2), pairs=[pair_names[1]]),
        }
    )
    tampered = inventory.assign_coords(pairs=pair_names[::-1])
    with pytest.raises(RuntimeError, match="qualified physical source"):
        _ = tampered.baseline
    with pytest.raises(RuntimeError, match="qualified physical source"):
        _ = tampered.sel(pairs=[pair_names[0]]).baseline
    selected = inventory.sel(pairs=[pair_names[1], pair_names[0], pair_names[1]])
    baseline = selected.baseline
    assert baseline._pairs.names.tolist() == selected.pairs.names.tolist()
    np.testing.assert_array_equal(
        baseline.to_pair_wise(selected.pairs).to_numpy(), [5, 3, 5]
    )
    for look in ((1, 1), (2, 2)):
        narrowed = selected.sel(looks=[look])
        np.testing.assert_array_equal(
            narrowed.baseline.to_pair_wise(narrowed.pairs).to_numpy(), [5, 3, 5]
        )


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
    for view in (
        inventory,
        inventory.sel(looks=[(2, 2)]),
        inventory.sel(looks=(2, 2)),
        inventory.isel(pairs=[0, 0]),
    ):
        baseline = view.baseline
        assert baseline._pairs.names.tolist() == view.pairs.names.tolist()
        np.testing.assert_allclose(baseline.values, [0, np.nan], equal_nan=True)

    tampered = inventory.assign_coords(pairs=["20240101_20240201"])
    with pytest.raises(RuntimeError, match="qualified physical source"):
        _ = tampered.baseline

    assert inventory.sizes["looks"] == 2
    assert inventory.xindexes["looks"].values == (Look(1, 1), Look(2, 2))
    assert {"complex", "wrapped_phase", "amplitude"} <= set(inventory.data_vars)
    assert {"valid_mask", "valid_region"}.isdisjoint(inventory.variables)
    assert {"x", "y"}.isdisjoint(inventory.dims)
    assert {"x", "y"}.isdisjoint(inventory.coords)
    assert not any(name.startswith("available_") for name in inventory.variables)
    assert inventory.available("complex").values.tolist() == [[True], [True]]
    for index, look, shape in [(0, (1, 1), (12, 16)), (1, (2, 2), (6, 8))]:
        scalar = inventory.isel(looks=index)
        assert "looks" not in scalar.dims
        assert scalar.xindexes["looks"].values == (Look(*look),)
        assert scalar.complex.shape[-2:] == shape
        assert scalar.valid_region.dims == ("y", "x")
        assert scalar.valid_region.shape == shape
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
        assert {"valid_mask", "valid_region"}.isdisjoint(view.variables)
        assert not any(name.startswith("available_") for name in view.variables)
        assert view.available("complex").values.tolist() == [[True], [True]]
        assert view.xindexes["looks"].values == (Look(1, 1), Look(2, 2))
        assert view.sel(looks=(2, 2)).complex.shape[-2:] == (6, 8)
        for look in ((1, 1), (2, 2)):
            assert view.sel(looks=look).valid_region.dims == ("y", "x")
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
