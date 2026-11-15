"""IFG view and collection COG export tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from faninsar import Pairs
from faninsar.io.storage.scene_store import write_scene
from tests.support.local_stack import LocalStack

if TYPE_CHECKING:
    from pathlib import Path

SHAPE = (16, 24)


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
                "payload": np.ones(SHAPE, np.complex64),
                "row_origin": 0,
                "col_origin": 0,
            }
        ],
        inputs={"reference": reference.write_id},
    )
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
        coherence=np.full(SHAPE, 0.5, dtype=np.float32),
        valid_mask=np.ones(SHAPE, dtype=bool),
    )
    return stack


def test_ifg_view_to_cog_reports_and_skips_before_reads(tmp_path: Path) -> None:
    """A view writes one file per layer and skips existing targets by existence."""
    import rasterio

    stack = _ifg_stack(tmp_path)
    view = stack.interferograms["20240101_20240113"]
    root = tmp_path / "export"

    report = view.to_cog(path=root, layers=("complex", "wrapped_phase"))
    assert report.requested == (
        "20240101_20240113/complex",
        "20240101_20240113/wrapped_phase",
    )
    assert report.complete
    names = {path.name for path in report.paths}
    assert names == {
        "complex_20240101-20240113_radar.cog.tif",
        "wrapped_phase_20240101-20240113_radar.cog.tif",
    }
    assert {path.parent.name for path in report.paths} == {"20240101_20240113"}
    with rasterio.open(
        next(path for path in report.paths if path.name.startswith("complex"))
    ) as dataset:
        np.testing.assert_allclose(
            dataset.read(1),
            np.full(SHAPE, np.exp(0.7j), dtype=np.complex64),
            rtol=1e-5,
        )

    second = view.to_cog(path=root, layers=("complex", "wrapped_phase"))
    assert [item.status for item in second.items] == ["skipped", "skipped"]
    assert second.complete


def test_ifg_view_custom_mask_is_additional_exclusion(tmp_path: Path) -> None:
    """A custom bool plane intersects the persisted valid_mask."""
    import rasterio

    stack = _ifg_stack(tmp_path)
    view = stack.interferograms["20240101_20240113"]
    custom = np.ones(SHAPE, dtype=bool)
    custom[0, 0] = False

    report = view.to_cog(path=tmp_path / "masked", layers="complex", mask=custom)
    assert report.items[0].status == "written"
    with rasterio.open(report.paths[0]) as dataset:
        embedded = dataset.read_masks(1).astype(bool)
    assert not embedded[0, 0]
    assert embedded[1, 1]


def test_ifg_view_missing_optional_is_per_target_failure(tmp_path: Path) -> None:
    """A known optional layer that is not committed fails only its target."""
    stack = _ifg_stack(tmp_path)
    view = stack.interferograms["20240101_20240113"]

    report = view.to_cog(
        path=tmp_path / "export",
        layers=("complex", "unwrapped_phase"),
    )
    statuses = {item.target: item.status for item in report.items}
    assert statuses["20240101_20240113/complex"] == "written"
    assert statuses["20240101_20240113/unwrapped_phase"] == "failed"
    assert report.outcome == "partial"


def test_ifg_view_unknown_and_empty_requests_are_programmer_errors(
    tmp_path: Path,
) -> None:
    """Unknown names and an empty request raise before any write."""
    stack = _ifg_stack(tmp_path)
    view = stack.interferograms["20240101_20240113"]
    with pytest.raises(ValueError, match="unknown layers"):
        view.to_cog(layers="nope", path=tmp_path / "x")
    with pytest.raises(ValueError, match="at least one"):
        view.to_cog(layers=[], path=tmp_path / "x")
    with pytest.raises(ValueError, match=r"exact \.tif"):
        view.to_cog(
            layers=("complex", "wrapped_phase"),
            path=tmp_path / "x.cog.tif",
        )


def test_ifg_view_exact_file_and_default_root(tmp_path: Path) -> None:
    """One layer may name an exact file; default sits beside the pair Zarr."""
    stack = _ifg_stack(tmp_path)
    view = stack.interferograms["20240101_20240113"]

    exact = tmp_path / "one.cog.tif"
    report = view.to_cog(path=exact, layers="complex")
    assert report.paths == (exact,)

    default = view.to_cog(layers="complex")
    assert default.paths[0].parent == view._product.path
    assert default.paths[0].name == "complex_20240101-20240113_radar.cog.tif"


def test_ifg_collection_groups_once_and_preserves_failures(tmp_path: Path) -> None:
    """The collection applies the pair directory once and reports per target."""
    import rasterio

    stack = _ifg_stack(tmp_path)
    root = tmp_path / "batch"
    report = stack.interferograms.to_cog(layers="wrapped_phase", path=root)

    assert report.requested == ("20240101_20240113/wrapped_phase",)
    assert report.complete
    written = report.paths[0]
    assert written == (
        root / "20240101_20240113" / "wrapped_phase_20240101-20240113_radar.cog.tif"
    )
    assert rasterio.open(written).count == 1

    second = stack.interferograms.to_cog(layers="wrapped_phase", path=root)
    assert second.items[0].status == "skipped"

    with pytest.raises(ValueError, match="requires an export root directory"):
        stack.interferograms.to_cog(layers="complex", path=tmp_path / "bad.tif")
    with pytest.raises(ValueError, match="unknown layers"):
        stack.interferograms.to_cog(layers="nope", path=root)


def test_report_preserves_request_order_across_skip_and_write(tmp_path: Path) -> None:
    """Mixed skipped/written items stay aligned with the requested layer order."""
    stack = _ifg_stack(tmp_path)
    view = stack.interferograms["20240101_20240113"]
    root = tmp_path / "ordered"
    group = root / "20240101_20240113"
    group.mkdir(parents=True)
    existing = group / "wrapped_phase_20240101-20240113_radar.cog.tif"
    existing.write_bytes(b"existing")

    report = view.to_cog(path=root, layers=("complex", "wrapped_phase"))

    assert report.requested == (
        "20240101_20240113/complex",
        "20240101_20240113/wrapped_phase",
    )
    assert [item.target for item in report.items] == list(report.requested)
    assert [item.status for item in report.items] == ["written", "skipped"]
    assert report.paths[1] == existing


def test_cross_target_collision_is_rejected_before_any_write(tmp_path: Path) -> None:
    """Two planned destinations naming one inode fail the batch preflight."""
    stack = _ifg_stack(tmp_path)
    view = stack.interferograms["20240101_20240113"]
    root = tmp_path / "collision"
    group = root / "20240101_20240113"
    group.mkdir(parents=True)
    first = group / "complex_20240101-20240113_radar.cog.tif"
    second = group / "wrapped_phase_20240101-20240113_radar.cog.tif"
    first.write_bytes(b"alias")
    second.hardlink_to(first)

    with pytest.raises(ValueError, match="one filesystem object"):
        view.to_cog(path=root, layers=("complex", "wrapped_phase"))


def test_invalid_custom_mask_is_not_hidden_by_an_existing_target(
    tmp_path: Path,
) -> None:
    """A malformed mask is a caller error even when the file would be skipped."""
    stack = _ifg_stack(tmp_path)
    view = stack.interferograms["20240101_20240113"]
    root = tmp_path / "masked"
    group = root / "20240101_20240113"
    group.mkdir(parents=True)
    (group / "complex_20240101-20240113_radar.cog.tif").write_bytes(b"existing")

    with pytest.raises(ValueError, match="mask shape"):
        view.to_cog(
            path=root,
            layers="complex",
            mask=np.ones((1, 1), dtype=bool),
        )
