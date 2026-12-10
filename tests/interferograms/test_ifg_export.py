"""Public indexed IFG Dataset COG export and private provider export tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from faninsar import Pairs
from faninsar.io.storage.scene_store import write_scene
from tests.support.local_stack import LocalStack

if TYPE_CHECKING:
    from pathlib import Path

SHAPE = (16, 24)
PAIR = "20240101_20240113"


def _ifg_stack(tmp_path: Path) -> LocalStack:
    """Build a one-pair Stack with committed scenes and an IFG product."""
    from faninsar.io.storage.ifg_store import write_ifg_artifact
    from faninsar.stack import StackConfig
    from faninsar.stack.catalog import SceneCatalog

    paths = []
    for day in ("20240101", "20240113"):
        safe = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000.SAFE"
        safe.mkdir()
        paths.append(safe)
    stack = LocalStack(
        catalog=SceneCatalog.from_paths(paths),
        config=StackConfig(
            work_dir=tmp_path / "work",
            multilook=(1, 1),
            device="cpu",
        ),
        pairs=Pairs.from_names([PAIR]),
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
                "payload": np.ones(SHAPE, np.complex64),
                "row_origin": 0,
                "col_origin": 0,
            }
        ],
        inputs={"reference": reference.write_id},
    )
    write_ifg_artifact(
        stack.config.work_dir / "ifg" / "ml_1x1" / PAIR,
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
        coherence=np.full(SHAPE, 0.5, dtype=np.float32),
        valid_mask=np.ones(SHAPE, dtype=bool),
    )
    return stack


def _public_pair(stack: LocalStack) -> xr.Dataset:
    """Return the public Dataset view narrowed to the committed pair."""
    view = stack.interferograms.default.sel(pairs=PAIR)
    assert isinstance(view, xr.Dataset)
    return view


def _pair_product_dir(stack: LocalStack) -> Path:
    """Return the committed IFG product directory for the fixture pair."""
    return stack.config.work_dir / "ifg" / "ml_1x1" / PAIR


def test_ifg_view_to_cog_reports_and_skips_before_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A selected Dataset writes one file per variable and skips by existence."""
    import rasterio

    from faninsar.interferograms.layers import ProductLayer

    stack = _ifg_stack(tmp_path)
    view = _public_pair(stack)[["complex", "wrapped_phase"]]
    assert isinstance(view["complex"], xr.DataArray)
    assert callable(view["complex"].fis.to_cog)
    root = tmp_path / "export"

    report = view.fis.to_cog(path=root)
    assert report.complete
    assert len(report.paths) == 2
    names = {path.name for path in report.paths}
    assert names == {
        "complex_20240101-20240113_radar.cog.tif",
        "wrapped_phase_20240101-20240113_radar.cog.tif",
    }
    assert {path.parent.name for path in report.paths} == {PAIR}
    with rasterio.open(
        next(path for path in report.paths if path.name.startswith("complex"))
    ) as dataset:
        np.testing.assert_allclose(
            dataset.read(1),
            np.full(SHAPE, np.exp(0.7j), dtype=np.complex64),
            rtol=1e-5,
        )

    reads = 0
    original = ProductLayer.read

    def _count(self: ProductLayer, window: object = None) -> object:
        nonlocal reads
        reads += 1
        return original(self, window)

    monkeypatch.setattr(ProductLayer, "read", _count)
    second = view.fis.to_cog(path=root)
    assert [item.status for item in second.items] == ["skipped", "skipped"]
    assert second.complete
    assert reads == 0


def test_ifg_view_custom_mask_is_additional_exclusion(tmp_path: Path) -> None:
    """A custom bool plane intersects the persisted valid_mask."""
    import rasterio

    stack = _ifg_stack(tmp_path)
    view = _public_pair(stack)[["complex"]]
    custom = np.ones(SHAPE, dtype=bool)
    custom[0, 0] = False

    report = view.fis.to_cog(path=tmp_path / "masked", mask=custom)
    assert report.items[0].status == "written"
    with rasterio.open(report.paths[0]) as dataset:
        embedded = dataset.read_masks(1).astype(bool)
    assert not embedded[0, 0]
    assert embedded[1, 1]


def test_selected_uint64_components_keep_exact_labels_through_cog(
    tmp_path: Path,
) -> None:
    """A selected public leaf and its COG retain labels above float precision."""
    import rasterio

    from faninsar.io.storage.ifg_store import (
        InterferogramArtifactStore,
        write_unwrapped_artifact,
    )

    stack = _ifg_stack(tmp_path)
    store = InterferogramArtifactStore.open(_pair_product_dir(stack))
    labels = np.zeros(SHAPE, dtype=np.uint64)
    labels[0, 0] = np.uint64(2**53 + 1)
    support = np.ones(SHAPE, dtype=bool)
    support[0, 1] = False
    product = write_unwrapped_artifact(
        store.root,
        unwrapped_phase=np.zeros(SHAPE, dtype=np.float32),
        connected_components=labels,
        method="test",
        method_parameters={},
        ifg_manifest_digest=store.write_id,
        extra_layers={"valid_mask": support},
    )

    assert product.assets["connected_components"]["faninsar:dtype"] == "uint64"
    selected = _public_pair(stack)[["connected_components"]]
    assert "valid_region" in selected.coords
    components = selected.connected_components
    component_support = components._faninsar_support
    assert components.dtype == np.dtype(np.uint64)
    assert components.values[0, 0] == np.uint64(2**53 + 1)
    assert component_support.values[0, 0]
    assert not component_support.values[0, 1]

    report = selected[["connected_components"]].fis.to_cog(path=tmp_path / "export")
    with rasterio.open(report.paths[0]) as dataset:
        assert dataset.dtypes == ("uint64",)
        assert dataset.read(1)[0, 0] == np.uint64(2**53 + 1)
        assert not dataset.read_masks(1).astype(bool)[0, 1]


def test_ifg_view_missing_optional_is_not_a_public_data_var(tmp_path: Path) -> None:
    """Uncommitted unwrap is absent from public data_vars, not a silent export."""
    stack = _ifg_stack(tmp_path)
    view = _public_pair(stack)
    assert "unwrapped_phase" not in view.data_vars
    with pytest.raises(KeyError):
        view[["complex", "unwrapped_phase"]]


def test_raw_ifg_view_missing_optional_is_per_target_failure(tmp_path: Path) -> None:
    """A known optional layer that is not committed fails only its target."""
    stack = _ifg_stack(tmp_path)
    view = stack._interferogram_provider()[PAIR]

    report = view.to_cog(
        path=tmp_path / "export",
        layers=("complex", "unwrapped_phase"),
    )
    statuses = {item.target: item.status for item in report.items}
    assert statuses[f"{PAIR}/complex"] == "written"
    assert statuses[f"{PAIR}/unwrapped_phase"] == "failed"
    assert report.outcome == "partial"


def test_ifg_view_unknown_and_empty_requests_are_programmer_errors(
    tmp_path: Path,
) -> None:
    """Unknown names and an empty request raise before any write."""
    stack = _ifg_stack(tmp_path)
    view = _public_pair(stack)
    with pytest.raises(KeyError):
        view[["nope"]]
    with pytest.raises((KeyError, TypeError, ValueError)):
        view.fis.to_cog(path=tmp_path / "x", layers="nope")
    empty = view[[]]
    with pytest.raises(Exception, match="at least one"):
        empty.fis.to_cog(path=tmp_path / "x")
    with pytest.raises(Exception, match=r"exact \.tif"):
        view[["complex", "wrapped_phase"]].fis.to_cog(path=tmp_path / "x.cog.tif")


def test_ifg_view_exact_file_and_default_root(tmp_path: Path) -> None:
    """One variable may name an exact file; default sits beside the pair Zarr."""
    stack = _ifg_stack(tmp_path)
    view = _public_pair(stack)[["complex"]]

    exact = tmp_path / "one.cog.tif"
    report = view.fis.to_cog(path=exact)
    assert report.paths == (exact,)

    default = view.fis.to_cog()
    assert default.paths[0].parent == _pair_product_dir(stack)
    assert default.paths[0].name == "complex_20240101-20240113_radar.cog.tif"


def test_ifg_collection_groups_once_and_preserves_failures(tmp_path: Path) -> None:
    """The collection applies the pair directory once and reports per target."""
    import rasterio

    stack = _ifg_stack(tmp_path)
    root = tmp_path / "batch"
    report = stack.interferograms.default[["wrapped_phase"]].fis.to_cog(path=root)

    assert report.complete
    written = report.paths[0]
    assert written == (root / PAIR / "wrapped_phase_20240101-20240113_radar.cog.tif")
    assert rasterio.open(written).count == 1

    second = stack.interferograms.default[["wrapped_phase"]].fis.to_cog(path=root)
    assert second.items[0].status == "skipped"

    with pytest.raises(Exception, match=r"exact \.tif"):
        stack.interferograms.default[["complex", "wrapped_phase"]].fis.to_cog(
            path=tmp_path / "bad.tif"
        )
    with pytest.raises(KeyError):
        stack.interferograms.default[["nope"]]


def test_report_preserves_request_order_across_skip_and_write(tmp_path: Path) -> None:
    """Mixed skipped/written items stay aligned with the requested variable order."""
    stack = _ifg_stack(tmp_path)
    view = _public_pair(stack)[["complex", "wrapped_phase"]]
    root = tmp_path / "ordered"
    group = root / PAIR
    group.mkdir(parents=True)
    existing = group / "wrapped_phase_20240101-20240113_radar.cog.tif"
    existing.write_bytes(b"existing")

    report = view.fis.to_cog(path=root)

    assert [item.target for item in report.items] == list(report.requested)
    assert [item.status for item in report.items] == ["written", "skipped"]
    assert report.paths[1] == existing


def test_cross_target_collision_is_rejected_before_any_write(tmp_path: Path) -> None:
    """Two planned destinations naming one inode fail the batch preflight."""
    stack = _ifg_stack(tmp_path)
    view = _public_pair(stack)[["complex", "wrapped_phase"]]
    root = tmp_path / "collision"
    group = root / PAIR
    group.mkdir(parents=True)
    first = group / "complex_20240101-20240113_radar.cog.tif"
    second = group / "wrapped_phase_20240101-20240113_radar.cog.tif"
    first.write_bytes(b"alias")
    second.hardlink_to(first)

    with pytest.raises(ValueError, match="one filesystem object"):
        view.fis.to_cog(path=root)


def test_invalid_custom_mask_is_not_hidden_by_an_existing_target(
    tmp_path: Path,
) -> None:
    """A malformed mask is a caller error even when the file would be skipped."""
    stack = _ifg_stack(tmp_path)
    view = _public_pair(stack)[["complex"]]
    root = tmp_path / "masked"
    group = root / PAIR
    group.mkdir(parents=True)
    (group / "complex_20240101-20240113_radar.cog.tif").write_bytes(b"existing")

    with pytest.raises(ValueError, match="mask shape"):
        view.fis.to_cog(
            path=root,
            mask=np.ones((1, 1), dtype=bool),
        )


def test_public_ifg_has_pair_dimension_and_endpoint_coords(tmp_path: Path) -> None:
    """Public interferograms expose pair as an axis and primary/secondary coords."""
    stack = _ifg_stack(tmp_path)
    view = stack.interferograms.default
    assert isinstance(view, xr.Dataset)
    assert "pairs" in view.dims
    assert list(view.coords["pairs"].values) == [PAIR]
    assert view.coords["primary"].values == np.datetime64("2024-01-01", "ns")
    assert view.coords["secondary"].values == np.datetime64("2024-01-13", "ns")
    assert view.coords["reference"].values == np.datetime64("2024-01-01", "ns")
    assert "complex" in view.data_vars
    assert "wrapped_phase" in view.data_vars
    assert "valid_region" in view.coords
    with xr.set_options(display_default_indexes=True):
        html = view._repr_html_()
    assert "Raster layers" not in html
    assert "Data variables" in html
    assert "Indexes" in html
    assert "Attributes" in html
    assert PAIR in html
