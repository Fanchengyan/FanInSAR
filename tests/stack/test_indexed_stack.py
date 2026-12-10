"""Stack facade integration tests for indexed scenes and interferograms."""

# ruff: noqa: INP001

from __future__ import annotations

import shutil
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from faninsar import Pairs
from faninsar.core import Look
from faninsar.io.storage.ifg_store import write_ifg_artifact
from faninsar.io.storage.scene_store import write_scene
from faninsar.stack import StackConfig
from faninsar.stack.catalog import SceneCatalog
from tests.support.local_stack import LocalStack

if TYPE_CHECKING:
    from pathlib import Path

SHAPE = (12, 16)


class _S1LocalStack(LocalStack):
    """Fixture Stack bound to the Sentinel-1 mission vocabulary."""

    _sensor_registry_key = "sentinel1"


def _stack_with_ifg(tmp_path: Path, *, coherence: bool = True) -> _S1LocalStack:
    """Build a two-date Stack with committed scenes and one merged IFG."""
    paths = []
    for day in ("20240101", "20240113"):
        safe = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000.SAFE"
        safe.mkdir()
        paths.append(safe)
    stack = _S1LocalStack(
        catalog=SceneCatalog.from_paths(paths),
        config=StackConfig(
            work_dir=tmp_path / "work",
            multilook=(1, 1),
            device="cpu",
        ),
        pairs=Pairs.from_names(["20240101_20240113"]),
        misreg_pairs=Pairs.from_names([]),
        reference="20240101",
    )
    reference = write_scene(
        stack.config.work_dir / "coreg" / "20240101",
        date_id="20240101",
        reference_id="20240101",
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
    )
    secondary = write_scene(
        stack.config.work_dir / "coreg" / "20240113",
        date_id="20240113",
        reference_id="20240101",
        domain="radar",
        grid_shape=SHAPE,
        units=[
            {
                "tag": "f0_IW1_b0",
                "payload": np.full(SHAPE, 2 + 1j, np.complex64),
                "row_origin": 0,
                "col_origin": 0,
            }
        ],
        inputs={"reference": reference.write_id},
    )
    valid = np.ones(SHAPE, dtype=bool)
    valid[0, 0] = False
    write_ifg_artifact(
        stack.config.work_dir / "ifg" / "ml_1x1" / "20240101_20240113",
        pair=("20240101", "20240113"),
        looks=(1, 1),
        grid_identity=reference.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={
            "primary": reference.write_id,
            "secondary": secondary.write_id,
        },
        complex_ifg=np.full(SHAPE, np.exp(0.7j), dtype=np.complex64),
        coherence=(np.full(SHAPE, 0.5, dtype=np.float32) if coherence else None),
        valid_mask=valid,
    )
    return stack


def test_stack_interferograms_is_an_indexed_dataset(tmp_path: Path) -> None:
    """Pairs are a dimension with native endpoint and Reference coordinates."""
    stack = _stack_with_ifg(tmp_path)
    view = stack.interferograms.default
    assert isinstance(view, xr.Dataset)
    assert view.sizes == {"pairs": 1, "y": 12, "x": 16}
    assert {"complex", "wrapped_phase", "amplitude", "coherence"} <= set(view.data_vars)
    assert "valid_region" in view.coords
    assert view.coords["primary"].values[0] == np.datetime64("2024-01-01", "ns")
    assert view.coords["secondary"].values[0] == np.datetime64("2024-01-13", "ns")
    assert view.coords["reference"].values == np.datetime64("2024-01-01", "ns")
    assert view.coords["pairs"].values.tolist() == ["20240101_20240113"]
    assert bool(view.available("coherence").values[0]) is True
    values = view.isel(pairs=0, y=slice(0, 2), x=slice(0, 2))
    assert values["complex"].values[1, 1] == np.complex64(np.exp(0.7j))
    assert np.isnan(values["complex"].values[0, 0].real)
    np.testing.assert_allclose(values["wrapped_phase"].values[1, 1], 0.7, rtol=1e-5)
    np.testing.assert_allclose(values["amplitude"].values[1, 1], 1.0, rtol=1e-5)
    np.testing.assert_allclose(values["coherence"].values[1, 1], 0.5, rtol=1e-5)
    np.testing.assert_array_equal(
        values["valid_region"].values,
        [[False, True], [True, True]],
    )


def test_stack_interferogram_rejects_corrupt_integer_support(tmp_path: Path) -> None:
    """Public indexed reads reject a native support asset with integer dtype."""
    from faninsar.io.storage._zarr_stac import write_zarr_array
    from faninsar.io.storage.product import open_product
    from faninsar.processing.errors import InvalidProcessingStateError

    stack = _stack_with_ifg(tmp_path)
    root = stack.config.work_dir / "ifg" / "ml_1x1" / "20240101_20240113"
    product = open_product(root, kind="ifg")
    write_zarr_array(product.asset_path("valid_mask"), np.ones(SHAPE, np.uint8))

    with pytest.raises(
        InvalidProcessingStateError, match="support layer must have boolean dtype"
    ):
        stack.interferograms.default.isel(pairs=0, y=0, x=0).complex.compute()


def test_stack_interferogram_native_selection_and_export(tmp_path: Path) -> None:
    """Scalar pair selection and double-bracket export stay same-family."""
    stack = _stack_with_ifg(tmp_path)
    view = stack.interferograms.default
    scalar = view.sel(pairs="20240101_20240113")
    assert scalar.sizes == {"y": 12, "x": 16}
    assert scalar["complex"].dims == ("y", "x")
    selected = view[["complex", "coherence"]]
    assert isinstance(selected, xr.Dataset)
    assert list(selected.data_vars) == ["complex", "coherence"]
    report = selected.sel(pairs="20240101_20240113").to_cog(path=tmp_path / "export")
    assert report.complete
    assert {path.name for path in report.paths} == {
        "complex_20240101-20240113_radar.cog.tif",
        "coherence_20240101-20240113_radar.cog.tif",
    }
    assert {path.parent.name for path in report.paths} == {"20240101_20240113"}


def test_stack_status_and_coreg_paths_use_private_providers(tmp_path: Path) -> None:
    """Internal consumers keep complete product semantics after the public swap."""
    stack = _stack_with_ifg(tmp_path)
    paths = stack.coreg_paths
    assert set(paths) == {"20240101", "20240113"}
    assert all(path.is_dir() for path in paths.values())
    provider = stack._scene_provider()
    assert list(provider) == ["20240101", "20240113"]
    assert list(provider["20240101"].store.units)
    report = stack.status()
    assert report["scenes"]["committed"] == ["20240101", "20240113"]
    assert report["interferograms"]["committed"] == ["20240101_20240113"]
    assert report["interferograms"]["missing"] == []
    assert stack._interferogram_provider().pairs.to_names().tolist() == [
        "20240101_20240113"
    ]


def test_stack_public_scenes_has_no_date_keying(tmp_path: Path) -> None:
    """The public view is a Dataset: date keys raise instead of returning stores."""
    stack = _stack_with_ifg(tmp_path)
    view = stack.scenes.default
    with pytest.raises(KeyError):
        view["20240101"]
    assert "dates" in view.dims
    assert "slc" in view.data_vars


def test_ifg_optional_coherence_is_never_fabricated(tmp_path: Path) -> None:
    """No committed coherence means no coherence variable or presence coord."""
    stack = _stack_with_ifg(tmp_path, coherence=False)
    view = stack.interferograms.default
    assert "coherence" not in view.data_vars
    assert "available_coherence" not in view.coords
    np.testing.assert_array_equal(view.available("coherence").values, [False])
    np.testing.assert_array_equal(view.available("unwrapped_phase").values, [False])
    with pytest.raises(KeyError):
        view.available("unknown_layer")
    assert "complex" in view.data_vars


def test_ifg_window_read_is_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tiny pair window reads only that spatial window."""
    from faninsar.interferograms.layers import ProductLayer

    stack = _stack_with_ifg(tmp_path)
    view = stack.interferograms.default
    windows: list[tuple[int, int, int, int] | None] = []
    original = ProductLayer.read

    def _record(
        self: ProductLayer, window: tuple[int, int, int, int] | None = None
    ) -> np.ndarray:
        windows.append(window)
        return original(self, window)

    monkeypatch.setattr(ProductLayer, "read", _record)
    values = view.isel(pairs=0, y=slice(2, 4), x=slice(3, 6)).complex.values
    assert values.shape == (2, 3)
    assert windows
    for window in windows:
        assert window is not None
        assert window[1] - window[0] <= 12
        assert window[3] - window[2] <= 16


def test_ifg_drop_true_binding_survives_export(tmp_path: Path) -> None:
    """A scalar pair drop=True selection exports the same committed pair."""
    stack = _stack_with_ifg(tmp_path)
    narrow = stack.interferograms.sel(pairs="20240101_20240113", drop=True)[["complex"]]
    assert narrow.dims == {"y": 12, "x": 16}
    report = narrow.to_cog(path=tmp_path / "export")
    assert report.complete
    assert report.paths[0].name == "complex_20240101-20240113_radar.cog.tif"


def test_empty_workspace_returns_native_empty_datasets(tmp_path: Path) -> None:
    """Empty groups expose a clear missing-default error."""
    paths = []
    for day in ("20240101", "20240113"):
        safe = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000.SAFE"
        safe.mkdir()
        paths.append(safe)
    stack = _S1LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "empty",
        pairs=Pairs.from_names(["20240101_20240113"]),
        multilook=(1, 1),
    )
    for group in (stack.scenes, stack.interferograms, stack.timeseries):
        assert list(group) == []
        with pytest.raises(KeyError, match="No default"):
            _ = group.default


def test_pair_endpoints_keep_reference_outside_pair(tmp_path: Path) -> None:
    """Reference stays the Stack registration date even when it is no endpoint."""
    paths = []
    for day in ("20240101", "20240113", "20240125"):
        safe = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000.SAFE"
        safe.mkdir()
        paths.append(safe)
    stack = _S1LocalStack(
        catalog=SceneCatalog.from_paths(paths),
        config=StackConfig(
            work_dir=tmp_path / "work",
            multilook=(1, 1),
            device="cpu",
        ),
        pairs=Pairs.from_names(["20240113_20240125"]),
        misreg_pairs=Pairs.from_names([]),
        reference="20240101",
    )
    write_ids: dict[str, str] = {}
    for day in ("20240101", "20240113", "20240125"):
        product = write_scene(
            stack.config.work_dir / "coreg" / day,
            date_id=day,
            reference_id="20240101",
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
            inputs=({} if day == "20240101" else {"reference": write_ids["20240101"]}),
        )
        write_ids[day] = product.write_id
    write_ifg_artifact(
        stack.config.work_dir / "ifg" / "ml_1x1" / "20240113_20240125",
        pair=("20240113", "20240125"),
        looks=(1, 1),
        grid_identity=stack.reference_scene.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={
            "primary": write_ids["20240113"],
            "secondary": write_ids["20240125"],
        },
        complex_ifg=np.full(SHAPE, np.exp(0.2j), dtype=np.complex64),
        coherence=np.full(SHAPE, 0.9, dtype=np.float32),
        valid_mask=np.ones(SHAPE, dtype=bool),
    )
    view = stack.interferograms.default
    assert view.coords["pairs"].values.tolist() == ["20240113_20240125"]
    assert view.coords["primary"].values[0] == np.datetime64("2024-01-13", "ns")
    assert view.coords["secondary"].values[0] == np.datetime64("2024-01-25", "ns")
    assert view.coords["reference"].values == np.datetime64("2024-01-01", "ns")


def test_stack_interferograms_switch_committed_looks(tmp_path: Path) -> None:
    """Select independent committed grids from an empty default view."""
    stack = _stack_with_ifg(tmp_path)
    default_product = stack.config.work_dir / "ifg" / "ml_1x1" / "20240101_20240113"
    shutil.rmtree(default_product)
    reference = stack.reference_scene
    secondary = stack._scene_provider()._raw_stores()["20240113"]
    for looks, shape, value in [((2, 3), (4, 8), 2), ((4, 2), (6, 4), 4)]:
        write_ifg_artifact(
            stack.config.work_dir
            / "ifg"
            / f"ml_{looks[0]}x{looks[1]}"
            / "20240101_20240113",
            pair=("20240101", "20240113"),
            looks=looks,
            grid_identity=reference.grid_identity,
            filter_name="none",
            filter_parameters={},
            source_manifest_digests={
                "primary": reference.write_id,
                "secondary": secondary.write_id,
            },
            complex_ifg=np.full(shape, value, dtype=np.complex64),
            valid_mask=np.ones(shape, dtype=bool),
        )
    (stack.config.work_dir / "ifg" / "ml_9x9").mkdir()
    view = stack.interferograms.default
    assert list(view.looks) == [Look(2, 3), Look(4, 2)]
    assert view.available_looks == [Look(2, 3), Look(4, 2)]
    first = view.sel(looks=(2, 3))
    assert first.looks == Look(2, 3)
    assert first.sel(looks=Look(2, 3)).looks == Look(2, 3)
    np.testing.assert_array_equal(first.complex.sel(looks=(2, 3)).values, 2)
    with pytest.raises(KeyError):
        first.complex.sel(looks=(4, 2))
    assert first.sizes == {"pairs": 1, "y": 4, "x": 8}
    np.testing.assert_array_equal(first.complex.values, 2)
    with pytest.raises(KeyError):
        first.sel(looks=(4, 2))
    second = view.sel({"looks": (4, 2), "pairs": "20240101_20240113"})
    assert second.looks == Look(4, 2)
    assert second.sizes == {"y": 6, "x": 4}
    np.testing.assert_array_equal(second.complex.values, 4)
    cropped = view.sel(
        looks=(2, 3), pairs="20240101_20240113", y=slice(1, 2), x=slice(2, 3)
    )
    assert cropped.sizes == {"y": 2, "x": 2}
    np.testing.assert_array_equal(cropped.complex.values, 2)
    with pytest.raises(KeyError):
        view.sel(looks=(9, 9))
    with pytest.raises(KeyError):
        first.isel(y=slice(1, 2)).sel(looks=(4, 2))
    first["complex"] = first["complex"] * 2
    with pytest.raises(KeyError):
        first.sel(looks=(4, 2))
    assert view.sel(looks=[]).sizes["looks"] == 0
    assert view.sel(looks=[(2, 3)]).sizes["looks"] == 1
    inventory = stack.interferograms.sel(looks=[(4, 2), (2, 3)])
    assert inventory.coords["looks"].values.tolist() == [(4, 2), (2, 3)]
    assert inventory.available("complex").values.tolist() == [[True], [True]]
    assert stack.interferograms.isel(looks=-1).looks == Look(4, 2)
    assert stack.interferograms.isel(looks=[-1]).sizes["looks"] == 1
    assert stack.interferograms.sel(looks=Look(2, 3)).looks == Look(2, 3)
    assert first.pairs is first.coords["pairs"].xindexes["pairs"]
    assert first.indexes["pairs"].tolist() == ["20240101_20240113"]
    with pytest.raises(ValueError, match="unique"):
        view.isel(looks=[0, 0])
    with pytest.raises(ValueError, match="unique"):
        view.sel(looks=[(2, 3), (2, 3)])
    with pytest.raises(ValueError, match=r".+"):
        first.isel(looks=0)
