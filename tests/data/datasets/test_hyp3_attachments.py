"""Public-seam tests for HyP3 LOS attachment and GACOS inheritance."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import rasterio
from pyproj.crs import CRS
from rasterio.transform import from_bounds

from faninsar.data._adapters.hyp3 import HyP3S1
from faninsar.data.datasets.gacos import GACOS
from faninsar.data.datasets.ifg import IFGDataset
from faninsar.data.query import Points

if TYPE_CHECKING:
    import pytest


def _write_tif(
    path: Path,
    value: float,
    *,
    crs: CRS,
    bounds: tuple[float, float, float, float] = (0.0, 0.0, 4.0, 4.0),
) -> None:
    """Write a 4x4 GeoTIFF filled with ``value``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    height = width = 4
    transform = from_bounds(*bounds, width, height)
    data = np.full((height, width), value, dtype=np.float32)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=1,
        dtype=data.dtype,
        crs=crs,
        transform=transform,
        nodata=0.0,
    ) as dst:
        dst.write(data, 1)


def _hyp3_product_name(primary: str, secondary: str) -> str:
    return f"S1AA_{primary}T000000_{secondary}T000000_VVP012_INT40_G_ueF_TEST"


def _write_hyp3_product(
    root: Path,
    primary: str,
    secondary: str,
    *,
    write_los: bool = True,
    extra_los: tuple[str, ...] = (),
    crs: CRS | None = None,
) -> Path:
    """Create one HyP3-like product folder and return it."""
    crs = CRS.from_epsg(32605) if crs is None else crs
    name = _hyp3_product_name(primary, secondary)
    product = root / name
    _write_tif(product / f"{name}_unw_phase.tif", 1.0, crs=crs)
    _write_tif(product / f"{name}_corr.tif", 0.8, crs=crs)
    if write_los:
        _write_tif(product / f"{name}_lv_theta.tif", 0.7, crs=crs)
    for suffix in extra_los:
        _write_tif(product / f"{name}_{suffix}.tif", 0.1, crs=crs)
    return product


def test_parse_pairs_accepts_hyp3_datetime_stamps() -> None:
    """HyP3 names with THHMMSS still parse to YYYYMMDD pair names."""
    name = _hyp3_product_name("20210101", "20210113")
    pairs = IFGDataset.parse_pairs([Path(f"{name}_unw_phase.tif")])
    assert pairs.to_names().tolist() == ["20210101_20210113"]


def test_hyp3_attaches_canonical_lv_theta(tmp_path: Path) -> None:
    """HyP3 initialization attaches canonical lv_theta files when present."""
    _write_hyp3_product(
        tmp_path,
        "20210101",
        "20210113",
        extra_los=("lv_theta_clipped", "lv_theta_roi"),
    )
    ds = HyP3S1(root_dir=tmp_path, verbose=False, nodata=0.0)
    assert ds.los_dataset is not None
    names = [Path(p).name for p in ds.los_dataset.files.paths]
    assert any(name.endswith("_lv_theta.tif") for name in names)
    assert not any("clipped" in name or "roi" in name for name in names)


def test_hyp3_load_los_ratio_defaults_to_look_sine(tmp_path: Path) -> None:
    """HyP3 lv_theta is look-vector elevation; default ratio is sin(θ)."""
    _write_hyp3_product(tmp_path, "20210101", "20210113")
    ds = HyP3S1(root_dir=tmp_path, verbose=False, nodata=0.0)
    assert ds.los_angle_type == "look"
    ratio = ds.load_los_ratio()
    np.testing.assert_allclose(
        ratio, np.full((4, 4), np.sin(0.7)), rtol=1e-5, atol=1e-5
    )
    wrong = ds.load_los_ratio(angle_type="incidence")
    np.testing.assert_allclose(
        wrong, np.full((4, 4), np.cos(0.7)), rtol=1e-5, atol=1e-5
    )
    assert not np.allclose(ratio, wrong)


def test_hyp3_warns_when_lv_theta_missing(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Missing lv_theta leaves los_dataset unset and logs a warning."""
    _write_hyp3_product(tmp_path, "20210101", "20210113", write_los=False)
    with caplog.at_level("WARNING"):
        ds = HyP3S1(root_dir=tmp_path, verbose=False, nodata=0.0)
    assert ds.los_dataset is None
    assert "lv_theta" in caplog.text


def test_set_gacos_dataset_inherits_interferogram_crs_res(tmp_path: Path) -> None:
    """GACOS attached through the interferogram dataset inherits crs and res."""
    hyp3_dir = tmp_path / "hyp3"
    gacos_dir = tmp_path / "gacos"
    crs_utm = CRS.from_epsg(32605)
    _write_hyp3_product(hyp3_dir, "20210101", "20210113", crs=crs_utm)
    _write_tif(gacos_dir / "20210101.ztd.tif", 2.4, crs=crs_utm)
    _write_tif(gacos_dir / "20210113.ztd.tif", 2.5, crs=crs_utm)

    ds = HyP3S1(root_dir=hyp3_dir, verbose=False, nodata=0.0)
    ds.set_gacos_dataset(root_dir=gacos_dir, nodata=np.nan, verbose=False)

    assert ds.gacos is not None
    assert isinstance(ds.gacos, GACOS)
    assert ds.gacos.crs == ds.crs
    assert ds.gacos.res == ds.res
    query = Points([(2.0, 2.0)], crs=ds.crs)
    increments = ds.gacos.increments(
        ["20210101", "20210113"],
        query=query,
        ref_points=query,
    )
    assert increments.shape == (1, 1)
    np.testing.assert_allclose(increments, [[0.0]], atol=1e-6)


def test_frame_collection_produces_distinct_raster_source(tmp_path: Path) -> None:
    """Frame assets remain sampleable without presenting a typed Dataset API."""
    from faninsar import InterferogramDataset
    from faninsar.data import datasets
    from faninsar.interferograms.readers.interferogram import InterferogramCollection

    root = tmp_path / "interferograms"
    pair = root / "20210101_20210113"
    crs = CRS.from_epsg(32605)
    _write_tif(pair / "unw_phase.cog.tif", 1.5, crs=crs)
    _write_tif(pair / "coherence.cog.tif", 0.8, crs=crs)
    collection = InterferogramCollection(root)
    source = collection.as_ifg_dataset()
    assert isinstance(source, IFGDataset)
    assert not isinstance(source, InterferogramDataset)
    assert not hasattr(collection, "as_interferogram_dataset")
    assert not hasattr(datasets, "InterferogramDataset")
    sampled = source.points_query(Points([(2.0, 2.0)], crs=source.crs))
    np.testing.assert_allclose(sampled["data"], 1.5)


def test_mission_adapters_retain_ifg_dataset_base() -> None:
    """Mission-specific input adapters retain the shared sampling interface."""
    from faninsar.data._adapters.aria import ARIA
    from faninsar.data._adapters.licsar import LiCSAR
    from faninsar.missions.nisar.gunw import NISAR

    for adapter in (HyP3S1, LiCSAR, ARIA, NISAR):
        assert issubclass(adapter, IFGDataset)
        assert callable(adapter.points_query)


def test_licsar_discovers_and_samples_rasters(tmp_path: Path) -> None:
    """LiCSAR's filename patterns and pair parsing remain usable."""
    from faninsar.data._adapters.licsar import LiCSAR

    crs = CRS.from_epsg(32605)
    _write_tif(tmp_path / "20210101_20210113.geo.unw.tif", 1.5, crs=crs)
    _write_tif(tmp_path / "20210101_20210113.geo.cc.tif", 80.0, crs=crs)
    source = LiCSAR(root_dir=tmp_path, verbose=False)
    sampled = source.points_query(Points([(2.0, 2.0)], crs=source.crs))
    np.testing.assert_allclose(sampled["data"], 1.5)
    assert source.pairs.to_names().tolist() == ["20210101_20210113"]


def test_hyp3_reads_real_text_baseline(tmp_path: Path) -> None:
    """HyP3 metadata text provides perpendicular pair baselines in metres."""
    product = _write_hyp3_product(tmp_path, "20210101", "20210113")
    (product / f"{product.name}.txt").write_text("Baseline: 45.5\n", encoding="utf-8")
    dataset = HyP3S1(root_dir=tmp_path, verbose=False, nodata=0.0)
    baseline = dataset.parse_baselines()
    assert (baseline.kind, baseline.units) == ("perpendicular", "m")
    assert baseline.pairs.names.tolist() == dataset.pairs.names.tolist()
    np.testing.assert_allclose(baseline.values, [0, 45.5], atol=1e-4)


def test_hyp3_reordered_pair_metadata_stays_aligned(tmp_path: Path) -> None:
    """Requested pair order controls measured edges, not disk discovery order."""
    for start, end, value in (
        ("20210101", "20210113", 10),
        ("20210113", "20210125", 30),
    ):
        product = _write_hyp3_product(tmp_path, start, end)
        (product / f"{product.name}.txt").write_text(
            f"Baseline: {value}\n", encoding="utf-8"
        )
    dataset = HyP3S1(root_dir=tmp_path, verbose=False, nodata=0.0)
    pairs = dataset.pairs[[1, 0]]
    baseline = dataset.parse_baselines(pairs)
    assert baseline.pairs.names.tolist() == pairs.names.tolist()
    np.testing.assert_allclose(baseline.values, [0, 10, 40], atol=1e-4)
