"""COG export seam: report vocabulary, existence skip, support masks, safety."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar

import numpy as np
import pytest
import rasterio

from faninsar.io import cog
from faninsar.io.cog import (
    CogExportItem,
    CogExportReport,
    ExportRequest,
    export_label,
    export_layer,
    preflight_destinations,
    request_from_product,
    resolve_export_target,
)
from faninsar.io.raster import validate_cog, write_cog


def _request(**overrides: object) -> ExportRequest:
    """Return a baseline radar-domain export request."""
    fields: dict[str, object] = {
        "label": "unwrapped_phase",
        "asset_key": "unwrapped_phase",
        "domain": "radar",
        "looks": (4, 2),
        "date_token": "20240101-20240113",
    }
    fields.update(overrides)
    return ExportRequest(**fields)  # type: ignore[arg-type]


class _Layer:
    """Minimal lazy layer handle for the shared export helper."""

    def __init__(
        self,
        values: np.ndarray,
        *,
        support: np.ndarray | None = None,
        source: object | None = None,
    ) -> None:
        self._values = values
        self._support = support
        self.source = source
        self.reads = 0
        self.support_reads = 0
        self.explode = False

    @property
    def name(self) -> str:
        return "unwrapped_phase"

    @property
    def shape(self) -> tuple[int, int]:
        return self._values.shape

    def read(self) -> np.ndarray:
        self.reads += 1
        if self.explode:
            msg = "raster was read for a skipped target"
            raise AssertionError(msg)
        return self._values

    @property
    def valid_mask(self) -> np.ndarray | None:
        self.support_reads += 1
        if self.explode:
            msg = "support was read for a skipped target"
            raise AssertionError(msg)
        return self._support


def test_stem_omits_the_look_marker_for_unit_looks() -> None:
    """A 1x1 product names no look factor; anything else does."""
    unit = _request(looks=(1, 1), domain="geo", date_token="20240101")
    assert unit.stem == "unwrapped_phase_20240101_geo"
    assert unit.filename == "unwrapped_phase_20240101_geo.cog.tif"

    coarse = _request()
    assert coarse.stem == "unwrapped_phase_ml4x2_20240101-20240113_radar"


def test_domain_is_the_last_filename_segment() -> None:
    """The coordinate domain is the trailing token so it stays readable."""
    assert _request().stem.endswith("_radar")
    assert _request(domain="geo").stem.endswith("_geo")


def test_ion_branch_gets_a_distinct_label_without_touching_the_asset_key() -> None:
    """Ordinary and ion-corrected branches cannot share a destination."""
    assert export_label("complex", product_kind="complex_ion") == "complex_ion"
    assert export_label("complex", product_kind="ifg") == "complex"
    assert export_label("unwrapped_phase", product_kind="unwrap_ion") == (
        "unwrapped_phase_ion"
    )


def test_export_writes_a_valid_cog_report(tmp_path: Path) -> None:
    """A successful export returns one written report item and a valid COG."""
    request = _request()
    values = np.arange(64 * 64, dtype="float32").reshape(64, 64)
    layer = _Layer(values)
    target = tmp_path / request.filename

    item = export_layer(layer, request, root=tmp_path, target=target, overwrite=False)

    assert item.status == "written"
    assert item.path == target
    assert validate_cog(target) == (True, ())
    with rasterio.open(target) as dataset:
        np.testing.assert_allclose(dataset.read(1), values)
        tags = dataset.tags()
    assert tags["ASSET"] == "unwrapped_phase"
    assert tags["DOMAIN"] == "radar"
    assert tags["PAIR"] == "20240101-20240113"
    assert tags["RANGE_LOOKS"] == "4"
    assert tags["AZIMUTH_LOOKS"] == "2"
    assert "EXPORT_IDENTITY" not in tags
    assert "COG_FORMAT_VERSION" not in tags


def test_skip_is_decided_by_existence_before_any_read(tmp_path: Path) -> None:
    """An existing regular file is skipped without reading raster or support."""
    request = _request()
    target = tmp_path / request.filename
    target.write_bytes(b"existing")
    layer = _Layer(np.ones((8, 8), dtype="float32"))
    layer.explode = True

    item = export_layer(layer, request, root=tmp_path, target=target, overwrite=False)

    assert item.status == "skipped"
    assert item.path == target
    assert layer.reads == 0
    assert layer.support_reads == 0


def test_overwrite_replaces_existing_file_unconditionally(tmp_path: Path) -> None:
    """overwrite=True stages a new payload even over an unrelated file."""
    request = _request()
    target = tmp_path / request.filename
    target.write_bytes(b"not a cog")
    values = np.full((8, 8), 3.0, dtype="float32")

    item = export_layer(
        _Layer(values), request, root=tmp_path, target=target, overwrite=True
    )

    assert item.status == "written"
    with rasterio.open(target) as dataset:
        np.testing.assert_allclose(dataset.read(1), values)


def test_persisted_support_and_custom_mask_are_intersected(tmp_path: Path) -> None:
    """A custom boolean plane excludes further samples without changing values."""
    values = np.zeros((16, 16), dtype="float32")
    values[4:8, 4:8] = 5.0
    persisted = np.zeros((16, 16), dtype=bool)
    persisted[4:8, 4:8] = True
    persisted[0, 0] = True  # a supported zero stays valid
    custom = np.ones((16, 16), dtype=bool)
    custom[5, 5] = False

    request = _request()
    target = tmp_path / request.filename
    item = export_layer(
        _Layer(values, support=persisted),
        request,
        root=tmp_path,
        target=target,
        mask=custom,
    )

    assert item.status == "written"
    with rasterio.open(target) as dataset:
        embedded = dataset.read_masks(1).astype(bool)
        exported = dataset.read(1)
    np.testing.assert_array_equal(embedded, persisted & custom)
    # Masking never rewrites samples: the excluded pixel keeps its value.
    assert exported[5, 5] == 5.0
    assert exported[0, 0] == 0.0


def test_finiteness_is_only_the_fallback_support(tmp_path: Path) -> None:
    """With no persisted plane, non-finite samples are masked out."""
    values = np.ones((8, 8), dtype="float32")
    values[2, 3] = np.nan
    request = _request()
    target = tmp_path / request.filename

    export_layer(_Layer(values), request, root=tmp_path, target=target)

    with rasterio.open(target) as dataset:
        embedded = dataset.read_masks(1).astype(bool)
    assert not embedded[2, 3]
    assert embedded[0, 0]


@pytest.mark.parametrize("mask", [True, False, np.bool_(True)])
def test_scalar_boolean_mask_switches_are_rejected(
    tmp_path: Path, mask: object
) -> None:
    """A boolean scalar is not an additional exclusion plane."""
    request = _request()
    with pytest.raises(TypeError, match=r"numpy\.ndarray"):
        export_layer(
            _Layer(np.ones((8, 8), dtype="float32")),
            request,
            root=tmp_path,
            target=tmp_path / request.filename,
            mask=mask,  # type: ignore[arg-type]
        )


def test_numeric_or_misshaped_custom_masks_are_rejected(tmp_path: Path) -> None:
    """Custom masks must be boolean and match the final raster shape."""
    request = _request()
    values = np.ones((8, 8), dtype="float32")
    for mask in (np.ones((8, 8), dtype=np.uint8), np.ones((7, 8), dtype=bool)):
        with pytest.raises(ValueError, match="mask"):
            export_layer(
                _Layer(values),
                request,
                root=tmp_path,
                target=tmp_path / request.filename,
                mask=mask,
            )


def test_report_paths_exclude_failures_and_describe_partial_outcome(
    tmp_path: Path,
) -> None:
    """A batch that loses one target is partial, not silently complete."""
    report = CogExportReport(
        requested=("a", "b"),
        items=(
            CogExportItem(target="a", path=tmp_path / "a.tif", status="written"),
            CogExportItem(target="b", path=None, status="failed", reason="boom"),
        ),
    )
    assert report.outcome == "partial"
    assert report.ready == ("a",)
    assert report.paths == (tmp_path / "a.tif",)
    assert len(report.failed) == 1
    assert not report.complete


def test_source_tiff_alias_cannot_be_overwritten(tmp_path: Path) -> None:
    """An export never replaces a raster already owned by the source product."""
    source = tmp_path / "source.cog.tif"
    source.write_bytes(b"source")
    product = type(
        "Product",
        (),
        {
            "path": tmp_path,
            "assets": {"complex": {"href": "source.cog.tif"}},
        },
    )()
    request = _request(label="complex", asset_key="complex")
    with pytest.raises(ValueError, match="overwrite a source raster"):
        export_layer(
            _Layer(np.ones((8, 8), dtype="float32"), source=product),
            request,
            root=tmp_path,
            target=source,
            overwrite=True,
        )


def test_preflight_rejects_aliasing_destinations(tmp_path: Path) -> None:
    """Two names for one filesystem object are refused before any write."""
    existing = tmp_path / "taken.cog.tif"
    existing.write_bytes(b"x")
    alias = tmp_path / "TAKEN.cog.tif"
    if not alias.exists():
        pytest.skip("filesystem is case-sensitive; case aliasing does not apply")
    with pytest.raises(ValueError, match="one filesystem object"):
        preflight_destinations(tmp_path, [existing, alias])


def test_preflight_rejects_escape_symlink_and_directory(tmp_path: Path) -> None:
    """A destination outside the root, through a link, or a directory is refused."""
    root = tmp_path / "export"
    root.mkdir()
    with pytest.raises(ValueError, match="escapes the export root"):
        preflight_destinations(root, [tmp_path / "outside.cog.tif"])

    outside = tmp_path / "outside"
    outside.mkdir()
    link = root / "linked"
    link.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        preflight_destinations(root, [link / "file.cog.tif"])

    folder = root / "folder.cog.tif"
    folder.mkdir()
    with pytest.raises(ValueError, match="directory"):
        preflight_destinations(root, [folder])


def test_resolve_target_groups_explicit_directory_once(tmp_path: Path) -> None:
    """An explicit root receives one date-or-pair subdirectory."""
    request = _request()
    root, target = resolve_export_target(request, tmp_path)
    assert root == tmp_path
    assert target == tmp_path / "20240101_20240113" / request.filename

    grouped_root, grouped_target = resolve_export_target(
        request, tmp_path / "20240101_20240113", group_by_product=False
    )
    assert grouped_root == tmp_path
    assert grouped_target == tmp_path / "20240101_20240113" / request.filename

    exact_root, exact_target = resolve_export_target(request, tmp_path / "x.tif")
    assert exact_root == tmp_path
    assert exact_target == tmp_path / "x.tif"


def test_request_from_product_refuses_an_unknown_asset() -> None:
    """An export cannot claim an asset the product does not commit."""

    class Product:
        path = Path("product")
        properties: ClassVar[dict[str, object]] = {
            "faninsar:kind": "ifg",
            "faninsar:pair": ["20240101", "20240113"],
        }
        assets: ClassVar[dict[str, object]] = {"complex": {"href": "complex.zarr"}}

    with pytest.raises(ValueError, match="has no asset"):
        request_from_product(product=Product(), asset_key="coherence")

    request = request_from_product(product=Product(), asset_key="complex")
    assert request.date_token == "20240101-20240113"
    assert request.domain == "radar"


def test_export_identity_machinery_is_gone() -> None:
    """The public surface keeps reports and preflight, not identity/reuse."""
    for name in (
        "export_cog",
        "export_identity",
        "resolved_writer_profile",
        "COG_FORMAT_VERSION",
    ):
        assert not hasattr(cog, name)


def _collection(tmp_path: Path, href: object) -> object:
    """Build a one-pair frame collection whose item records ``href``."""
    from faninsar.interferograms.readers.interferogram import InterferogramCollection

    root = tmp_path / "frame" / "interferograms"
    pair = root / "20240101_20240113"
    pair.mkdir(parents=True)
    (pair / "unw_phase.cog.tif").write_bytes(b"payload")
    item = {
        "stac_version": "1.0.0",
        "type": "Feature",
        "id": "pair",
        "properties": {},
        "assets": {"unw_phase": {"href": href}},
    }
    (pair / "item.json").write_text(json.dumps(item), encoding="utf-8")
    return InterferogramCollection(root)


@pytest.mark.parametrize(
    "href",
    ["../escape.cog.tif", "/etc/passwd", "nested/unw_phase.cog.tif", ".", ".."],
)
def test_collection_path_rejects_an_unsafe_recorded_href(
    tmp_path: Path, href: str
) -> None:
    """A recorded href is data: it may not leave the collection or nest."""
    from faninsar.processing.errors import InvalidProcessingStateError

    collection = _collection(tmp_path, href)
    with pytest.raises((ValueError, TypeError, InvalidProcessingStateError)):
        collection.path("20240101_20240113", "unw_phase")


def test_collection_path_rejects_a_symlinked_pair_directory(tmp_path: Path) -> None:
    """A pair directory that is a symlink is refused before any read."""
    from faninsar.interferograms.readers.interferogram import InterferogramCollection
    from faninsar.processing.errors import InvalidProcessingStateError

    root = tmp_path / "frame" / "interferograms"
    root.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "item.json").write_text("{}", encoding="utf-8")
    (root / "20240101_20240113").symlink_to(outside, target_is_directory=True)

    collection = InterferogramCollection(root)
    with pytest.raises((ValueError, InvalidProcessingStateError), match="symlink"):
        collection.path("20240101_20240113", "unw_phase")


def test_collection_path_honours_a_recorded_href(tmp_path: Path) -> None:
    """A committed href wins over the built-in table, keeping old layouts readable."""
    collection = _collection(tmp_path, "legacy_unw_phase.cog.tif")
    resolved = collection.path("20240101_20240113", "unw_phase")
    assert resolved.name == "legacy_unw_phase.cog.tif"

    plain = _collection(tmp_path / "plain", None)
    assert plain.path("20240101_20240113", "unw_phase").name == "unw_phase.cog.tif"


def test_stable_import_surface() -> None:
    """The raster primitives are reachable from ``faninsar.io``."""
    from faninsar.io import read_geogrid, validate_cog, write_cog
    from faninsar.io.raster import RasterGridSpec

    assert all(callable(func) for func in (write_cog, validate_cog, read_geogrid))
    assert RasterGridSpec is not None


def test_write_cog_reduces_a_volume_to_one_dataset_mask(tmp_path: Path) -> None:
    """A pixel is valid only when every band is finite."""
    values = np.ones((3, 24, 24), dtype="float32")
    values[1, 0, 0] = np.nan
    values[2, 5, 5] = np.nan

    path, profile = write_cog(values, tmp_path / "volume.cog.tif", None, mask=True)
    with rasterio.open(path) as dataset:
        embedded = dataset.read_masks(1).astype(bool)
    assert not embedded[0, 0]
    assert not embedded[5, 5]
    assert embedded[10, 10]
    assert profile["count"] == 3


@pytest.mark.parametrize("nodata", [None, 0])
def test_reprojection_uses_embedded_mask_for_labels_and_phase(
    tmp_path: Path, nodata: int | None
) -> None:
    """Valid zero survives legacy nodata metadata and masked pixels do not."""
    from affine import Affine
    from rasterio.enums import Resampling

    from faninsar.data.datasets.geogrid import GeoGrid
    from faninsar.io.raster import reproject_phase_to_geogrid, reproject_to_geogrid

    grid = GeoGrid((16, 16), Affine(1, 0, 10, 0, -1, 50), "EPSG:4326")
    support = np.ones((16, 16), dtype=bool)
    support[6, 7] = False
    labels = np.zeros((16, 16), dtype=np.int16)
    labels[6, 7] = 9
    path, _ = write_cog(
        labels, tmp_path / "labels.tif", grid, nodata=nodata, mask=support
    )
    with rasterio.open(path) as source:
        np.testing.assert_array_equal(source.read_masks(1).astype(bool), support)
    projected = reproject_to_geogrid(
        path, grid, resampling=Resampling.nearest, dst_dtype="int16", dst_nodata=-1
    )
    assert projected[5, 5] == 0
    assert projected[6, 7] == -1
    if nodata is None:
        for dtype in ("int16", "float32"):
            default_fill = reproject_to_geogrid(
                path,
                grid,
                resampling=Resampling.nearest,
                dst_dtype=dtype,
                dst_nodata=None,
            )
            assert default_fill[5, 5] == 0
            assert default_fill[6, 7] == 0

    phase = np.zeros((16, 16), dtype=np.float32)
    phase[6, 7] = 1.5
    path, _ = write_cog(
        phase, tmp_path / "phase.tif", grid, nodata=nodata, mask=support
    )
    projected_phase = reproject_phase_to_geogrid(path, grid)
    assert projected_phase[5, 5] == pytest.approx(0.0, abs=1e-6)
    assert projected_phase[6, 7] == -9999.0
    phase[6, 7] = -2.0
    other, _ = write_cog(
        phase, tmp_path / "phase-other.tif", grid, nodata=nodata, mask=support
    )
    shifted = GeoGrid((16, 16), Affine(1, 0, 10.25, 0, -1, 50), "EPSG:4326")
    np.testing.assert_allclose(
        reproject_phase_to_geogrid(path, shifted),
        reproject_phase_to_geogrid(other, shifted),
        atol=1e-6,
    )


def test_write_cog_rejects_a_mask_that_is_not_two_dimensional(tmp_path: Path) -> None:
    """An explicit mask must match the raster, not the volume."""
    values = np.ones((3, 8, 8), dtype="float32")
    with pytest.raises(ValueError, match="does not match the raster shape"):
        write_cog(values, tmp_path / "bad.cog.tif", None, mask=np.ones((3, 8, 8), bool))


def test_write_cog_rejects_an_empty_volume(tmp_path: Path) -> None:
    """A zero-band or empty raster is a caller error, not a rasterio crash."""
    with pytest.raises(ValueError, match="at least one band"):
        write_cog(np.empty((0, 8, 8), dtype="float32"), tmp_path / "z.cog.tif", None)
    with pytest.raises(ValueError, match="non-empty raster"):
        write_cog(np.empty((3, 0, 8), dtype="float32"), tmp_path / "z.cog.tif", None)
