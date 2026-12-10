"""Qualification of source-specific STAC scientific raster views."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import numpy as np
import zarr
from zarr.storage import LocalStore

from faninsar import Pairs
from faninsar.interferograms.readers._stac_derived_sources import (
    discover_sources,
    read_native_window,
)
from faninsar.io.stac.normalize import normalize_product
from faninsar.io.storage.product import open_product
from faninsar.io.storage.scene_store import write_scene
from tests.support.local_stack import LocalStack

if TYPE_CHECKING:
    from pathlib import Path


def test_raster_dem_does_not_resolve_unqualified_geographic_grid() -> None:
    """A raster DEM cannot qualify, so grid resolution is unnecessary."""
    from types import SimpleNamespace

    from faninsar.interferograms.readers._stac_derived_geometry import (
        context_for_reference,
    )
    from faninsar.processing.geometry import RasterDEM
    from faninsar.processing.geometry.grids import GridSpec

    grid = GridSpec("EPSG:4326", (1, 0, 0, 0, -1, 1), shape=(1, 1))

    def unexpected_grid() -> None:
        message = "grid must not be resolved"
        raise AssertionError(message)

    dem = RasterDEM(np.zeros((1, 1)), grid, vertical_datum="ellipsoidal")
    stack = SimpleNamespace(dem=dem, resolve_grid=unexpected_grid)
    assert context_for_reference(stack, None, (), lambda _record: "") is None


class _CountingStore(LocalStore):
    """Count actual Zarr payload chunk requests for one asset."""

    def __init__(self, path: Path, requests: list[str], name: str) -> None:
        super().__init__(path, read_only=True)
        self.requests = requests
        self.name = name

    async def get(self, key: str, *args: Any, **kwargs: Any) -> Any:
        if key.startswith("c/"):
            self.requests.append(f"{self.name}/{key}")
        return await super().get(key, *args, **kwargs)


def test_committed_geographic_scene_derived_window_matches_dataset(
    tmp_path: Path,
) -> None:
    """A geographic source reads bounded chunks and preserves Dataset support."""
    paths = []
    for date in ("20240101", "20240113"):
        safe = tmp_path / f"S1A_IW_SLC__1SDV_{date}T000000.SAFE"
        safe.mkdir()
        paths.append(safe)
    stack = LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "work",
        pairs=Pairs.from_names(["20240101_20240113"]),
        multilook=(1, 1),
    )
    rows, cols = np.indices((768, 768))
    values = (rows + 1j * cols).astype(np.complex64)
    valid = np.ones(values.shape, dtype=bool)
    valid[3, 4] = False
    tag = "f0_IW1_b0"
    scene = write_scene(
        stack.config.work_dir / "coreg" / "20240101",
        date_id="20240101",
        reference_id="20240101",
        domain="geo",
        grid_shape=values.shape,
        grid_identity="a" * 64,
        crs="EPSG:4326",
        transform=(0.001, 0, 10, 0, -0.001, 20),
        units=[
            {
                "tag": tag,
                "payload": values,
                "row_origin": 0,
                "col_origin": 0,
                "valid_mask": valid,
                "burst_id": "IW1-100",
            }
        ],
    )
    product = open_product(scene.root)
    record = normalize_product(product, work_dir=stack.config.work_dir)
    metadata = {
        key: json.loads((path / "zarr.json").read_text())
        for key, path in record.asset_paths.items()
    }
    sources = discover_sources(record, metadata)
    assert {s.variable for s in sources} == {
        "amplitude",
        "intensity",
        "phase",
        "slc_iq",
    }
    amplitude = next(s for s in sources if s.variable == "amplitude")
    iq = next(s for s in sources if s.variable == "slc_iq")
    assert amplitude.grid_domain == "geographic"
    assert amplitude.crs == "EPSG:4326"
    assert amplitude.transform == (0.001, 0.0, 10.0, 0.0, -0.001, 20.0)
    requests: list[str] = []

    def read(key: str, window: tuple[int, int, int, int]) -> np.ndarray:
        array = zarr.open_array(
            store=_CountingStore(record.asset_paths[key], requests, key), mode="r"
        )
        r0, r1, c0, c1 = window
        return np.asarray(array[r0:r1, c0:c1])

    window = (2, 5, 2, 5)
    observed, support = read_native_window(amplitude, window, read)
    assert len(requests) == 2
    assert all(key.endswith("/c/0/0") for key in requests)
    dataset = stack.scenes.default.isel(dates=0, y=slice(2, 5), x=slice(2, 5))
    np.testing.assert_allclose(observed, dataset.amplitude.values, equal_nan=True)
    np.testing.assert_array_equal(support, dataset.amplitude._faninsar_support.values)
    requests.clear()
    bands, iq_support = read_native_window(iq, window, read)
    expected = dataset.slc.values
    np.testing.assert_allclose(bands[0], expected.real, equal_nan=True)
    np.testing.assert_allclose(bands[1], expected.imag, equal_nan=True)
    np.testing.assert_array_equal(iq_support, dataset.slc._faninsar_support.values)
    assert len(requests) == 2


def test_radar_geographic_window_matches_dataset_real_geometry(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Real geo2rdr and resampling read only intersecting source chunks."""
    from dataclasses import replace

    from faninsar.interferograms.readers._stac_derived_geometry import (
        create_geographic_context,
    )
    from faninsar.interferograms.readers._stac_derived_sources import (
        read_geographic_window,
    )
    from faninsar.processing.geocoding import Geocoder
    from faninsar.processing.geometry import ConstantDEM, RadarGeometryModel
    from faninsar.processing.geometry.record import radar_geometry_record
    from tests.processing.geocoding.test_geo_lut_cache import _scene_grid
    from tests.stack.test_geocode import _toy_grid_and_orbit

    paths = []
    for date in ("20240101", "20240113"):
        safe = tmp_path / f"S1A_IW_SLC__1SDV_{date}T000000.SAFE"
        safe.mkdir()
        paths.append(safe)
    shape = (768, 768)
    radar_grid, orbit = _toy_grid_and_orbit()
    radar_grid = replace(radar_grid, shape=shape)
    geometry = RadarGeometryModel.from_radar_grid(radar_grid, orbit)
    grid = _scene_grid(geometry, dx=10.0, margin=200.0)
    dem = ConstantDEM(0.0)
    stack = LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "work",
        pairs=Pairs.from_names(["20240101_20240113"]),
        multilook=(1, 1),
        grid=grid,
        dem=dem,
        device="cpu",
    )
    rows, cols = np.indices(shape)
    values = (1 + rows * 0.01 + 1j * (cols * 0.02)).astype(np.complex64)
    valid = np.ones(shape, dtype=bool)
    valid[10, 15] = False
    tag = "f0_IW1_b0"
    scene = write_scene(
        stack.config.work_dir / "coreg" / "20240101",
        date_id="20240101",
        reference_id="20240101",
        domain="radar",
        grid_shape=shape,
        properties={
            "faninsar:radar_geometry": radar_geometry_record(radar_grid, orbit)
        },
        units=[
            {
                "tag": tag,
                "payload": values,
                "row_origin": 0,
                "col_origin": 0,
                "valid_mask": valid,
                "burst_id": "IW1-100",
            }
        ],
    )
    from faninsar.io.storage.ifg_store import write_ifg_artifact

    secondary = write_scene(
        stack.config.work_dir / "coreg" / "20240113",
        date_id="20240113",
        reference_id="20240101",
        domain="radar",
        grid_shape=shape,
        inputs={"reference": scene.write_id},
        units=[
            {
                "tag": tag,
                "payload": values,
                "row_origin": 0,
                "col_origin": 0,
                "valid_mask": valid,
                "burst_id": "IW1-100",
            }
        ],
    )
    ir, ic = np.indices((384, 384))
    ifg_values = np.exp(1j * (3.0 + 0.03 * ir + 0.04 * ic)).astype(np.complex64)
    ifg_valid = np.ones(ifg_values.shape, dtype=bool)
    ifg_valid[5, 7] = False
    ifg_store = write_ifg_artifact(
        stack.config.work_dir / "ifg" / "ml_2x2" / "20240101_20240113",
        pair=("20240101", "20240113"),
        looks=(2, 2),
        grid_identity=scene.grid_identity,
        grid_shape=shape,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={
            "primary": scene.write_id,
            "secondary": secondary.write_id,
        },
        complex_ifg=ifg_values,
        valid_mask=ifg_valid,
    )
    product = open_product(scene.root)
    record = normalize_product(product, work_dir=stack.config.work_dir)
    metadata = {
        key: json.loads((path / "zarr.json").read_text())
        for key, path in record.asset_paths.items()
    }
    next(s for s in discover_sources(record, metadata) if s.variable == "amplitude")
    context = create_geographic_context(
        product.properties["faninsar:radar_geometry"],
        grid,
        constant_height=0.0,
        reference_receipt=product.write_id,
        validate=lambda: True,
    )
    engine = Geocoder(geometry, grid, dem=dem, full_radar_shape=shape, device="cpu")
    coords = engine.coordinates()
    locations = np.argwhere(coords.valid)
    assert len(locations) > 0
    y, x = map(int, locations[len(locations) // 2])
    r0, c0 = min(y, grid.height - 3), min(x, grid.width - 3)
    window = (r0, r0 + 3, c0, c0 + 3)
    requests: list[str] = []

    def read(key: str, bounds: tuple[int, int, int, int]) -> np.ndarray:
        array = zarr.open_array(
            store=_CountingStore(record.asset_paths[key], requests, key), mode="r"
        )
        y0, y1, x0, x1 = bounds
        return np.asarray(array[y0:y1, x0:x1])

    sources = {s.variable: s for s in discover_sources(record, metadata)}
    positions = [locations[len(locations) // 2], locations[0], locations[-1]]
    for variable, dataset_name in (
        ("amplitude", "amplitude"),
        ("phase", "phase"),
        ("slc_iq", "slc"),
    ):
        dataset = stack.scenes.default.isel(dates=0)[dataset_name].geocode(grid=grid)
        for position in positions:
            y, x = map(int, position)
            r0, c0 = min(y, grid.height - 3), min(x, grid.width - 3)
            window = (r0, r0 + 3, c0, c0 + 3)
            requests.clear()
            result, support = read_geographic_window(
                sources[variable],
                window,
                read,
                context=context,
            )
            assert len(requests) <= 8
            assert len(requests) < 18  # 9 image and 9 support chunks exist.
            expected = dataset.isel(y=slice(r0, r0 + 3), x=slice(c0, c0 + 3))
            expected_values = expected.values
            if variable == "slc_iq":
                expected_values = np.stack((expected_values.real, expected_values.imag))
            np.testing.assert_array_equal(support, expected._faninsar_support.values)
            np.testing.assert_allclose(
                np.where(support, result, np.nan),
                expected_values,
                equal_nan=True,
                rtol=1e-5,
                atol=1e-6,
            )

    # Count actual kernel inputs as well as source reads for repeated,
    # overlapping and edge destination windows.
    from faninsar.processing import geocoding

    kernel_calls: list[tuple[tuple[int, ...], tuple[int, ...], str]] = []
    original_sample = geocoding.sample

    def counted_sample(layer: Any, coords: Any, **kwargs: Any) -> Any:
        kernel_calls.append((layer.shape, coords.shape, kwargs["kind"]))
        return original_sample(layer, coords, **kwargs)

    monkeypatch.setattr(geocoding, "sample", counted_sample)
    cy, cx = map(int, locations[len(locations) // 2])
    cy, cx = min(cy, grid.height - 4), min(cx, grid.width - 4)
    edge_y, edge_x = map(int, locations[0])
    edge_y, edge_x = min(edge_y, grid.height - 3), min(edge_x, grid.width - 3)
    windows = [
        (cy, cy + 3, cx, cx + 3),
        (cy, cy + 3, cx, cx + 3),
        (cy + 1, cy + 4, cx + 1, cx + 4),
        (edge_y, edge_y + 3, edge_x, edge_x + 3),
    ]
    first_result = None
    for tested_window in windows:
        requests.clear()
        kernel_calls.clear()
        actual, valid_mask = read_geographic_window(
            sources["amplitude"], tested_window, read, context=context
        )
        assert kernel_calls
        assert all(
            source_shape != shape and target_shape == (3, 3)
            for source_shape, target_shape, _kind in kernel_calls
        )
        assert len(requests) < 18
        if first_result is None:
            first_result = (actual, valid_mask)
        elif tested_window == windows[0]:
            np.testing.assert_array_equal(actual, first_result[0])
            np.testing.assert_array_equal(valid_mask, first_result[1])

    # IFG windows use multilook-adjusted coordinates and the same bounded
    # source-kernel execution across repeated, overlapping and edge requests.
    ifg_record = normalize_product(
        open_product(ifg_store.root), work_dir=stack.config.work_dir
    )
    ifg_metadata = {
        key: json.loads((path / "zarr.json").read_text())
        for key, path in ifg_record.asset_paths.items()
    }
    ifg_sources = {s.variable: s for s in discover_sources(ifg_record, ifg_metadata)}

    def read_ifg(key: str, bounds: tuple[int, int, int, int]) -> np.ndarray:
        array = zarr.open_array(
            store=_CountingStore(ifg_record.asset_paths[key], requests, key), mode="r"
        )
        y0, y1, x0, x1 = bounds
        return np.asarray(array[y0:y1, x0:x1])

    looked = stack.interferograms.default.sel(looks=(2, 2)).isel(pairs=0)
    for semantic, ds_name in (
        ("wrapped_phase", "wrapped_phase"),
        ("complex_iq", "complex"),
    ):
        expected_grid = looked[ds_name].geocode(grid=grid)
        for tested_window in windows:
            requests.clear()
            kernel_calls.clear()
            actual, actual_support = read_geographic_window(
                ifg_sources[semantic], tested_window, read_ifg, context=context
            )
            assert kernel_calls
            assert all(
                source_shape != (384, 384) and target_shape == (3, 3)
                for source_shape, target_shape, _kind in kernel_calls
            )
            assert len(requests) < 8
            y0, y1, x0, x1 = tested_window
            expected = expected_grid.isel(y=slice(y0, y1), x=slice(x0, x1))
            expected_values = expected.values
            if semantic == "complex_iq":
                expected_values = np.stack((expected_values.real, expected_values.imag))
            np.testing.assert_array_equal(
                actual_support, expected._faninsar_support.values
            )
            np.testing.assert_allclose(
                np.where(actual_support, actual, np.nan),
                expected_values,
                equal_nan=True,
                rtol=1e-5,
                atol=1e-6,
            )

    # Exercise the same committed geometry via the public Stack HTTP service.
    from urllib.parse import urlsplit

    from faninsar.stack import _stac_service
    from tests.stack.test_stac_georef import _features, _request

    observed_keys: list[str] = []
    original_read = _stac_service._read_derived_source_key

    def counted_read(
        work_dir: Any,
        entry: Any,
        key: str,
        relative: str,
        receipt: str,
        snapshot: Any = None,
    ) -> Any:
        if relative.startswith("c/"):
            observed_keys.append(f"{key}/{relative}")
        return original_read(work_dir, entry, key, relative, receipt, snapshot)

    monkeypatch.setattr(_stac_service, "_read_derived_source_key", counted_read)
    with stack.serve_stac(port=0, persist_catalog=False) as service:
        features = _features(service.base_url)
        assert observed_keys == []
        # The qualified derived geographic view remains browsable even when the
        # separate legacy GDAL preview backend is unavailable.
        from faninsar.stack import _stac_radar
        from tests.stack.test_stac_radar import _json

        with monkeypatch.context() as patch:
            patch.setattr(_stac_radar, "_backend_available", lambda: False)
            root = _json(service.base_url, "/catalog.json")
            assert "Lazy Geocode" in {
                link.get("title") for link in root["links"] if link["rel"] == "child"
            }
            canonical = next(
                feature
                for feature in _features(service.base_url)
                if feature["id"] == record.public_id
            )
            native = _json(service.base_url, f"/browse/radar/items/{record.public_id}")
            lazy = _json(service.base_url, f"/browse/lazy/items/{record.public_id}")
            assert native["id"] == lazy["id"] == canonical["id"]
            assert tag in native["assets"]
            assert tag not in lazy["assets"]
            for semantic in ("amplitude", "intensity", "phase", "slc_iq"):
                alternatives = [
                    asset
                    for asset in canonical["assets"].values()
                    if asset.get("faninsar:source_asset") == tag
                    and asset.get("faninsar:dataset_variable") == semantic
                ]
                assert {
                    asset["faninsar:coordinate_view"] for asset in alternatives
                } == {"radar", "geographic"}
                assert len(alternatives) == 2
                assert any(
                    asset in native["assets"].values()
                    and asset["faninsar:coordinate_view"] == "radar"
                    for asset in alternatives
                )
                assert any(
                    asset in lazy["assets"].values()
                    and asset["faninsar:coordinate_view"] == "geographic"
                    for asset in alternatives
                )
            assert all(
                asset.get("faninsar:coordinate_view") == "geographic"
                or asset.get("faninsar:preview") is True
                for asset in lazy["assets"].values()
            )
            assert observed_keys == []
        assets = [
            asset
            for feature in features
            if feature["id"] == record.public_id
            for asset in feature["assets"].values()
            if asset.get("faninsar:source_asset") == tag
            and asset.get("faninsar:dataset_variable") == "amplitude"
            and asset.get("faninsar:coordinate_view") == "geographic"
        ]
        assert len(assets) == 1
        path = urlsplit(assets[0]["href"]).path
        result_dataset = stack.scenes.default.isel(dates=0).amplitude.geocode(grid=grid)
        for position in (locations[len(locations) // 2], locations[0], locations[-1]):
            cy, cx = map(int, position)
            row, col = cy // 32, cx // 32
            observed_keys.clear()
            status, _, payload = _request(
                service.base_url, f"{path}values/c/{row}/{col}"
            )
            assert status == 200
            image_reads = list(observed_keys)
            assert 0 < len(image_reads) < 18
            result = np.frombuffer(payload, dtype="<f4").reshape(32, 32)
            r0, c0 = row * 32, col * 32
            rh, cw = min(32, grid.height - r0), min(32, grid.width - c0)
            expected = result_dataset.isel(y=slice(r0, r0 + rh), x=slice(c0, c0 + cw))
            np.testing.assert_allclose(
                result[:rh, :cw], expected.values, equal_nan=True, rtol=1e-5, atol=1e-6
            )
            status, _, raw_mask = _request(
                service.base_url, f"{path}validity/c/{row}/{col}"
            )
            assert status == 200
            mask = np.frombuffer(raw_mask, dtype="u1").reshape(32, 32)
            np.testing.assert_array_equal(
                mask[:rh, :cw].astype(bool), expected._faninsar_support.values
            )
        # A separate GDAL process proves that the advertised geographic I/Q
        # representation is readable through the actual loopback transport.
        import os
        import subprocess
        import sys

        iq_assets = [
            asset
            for feature in features
            if feature["id"] == record.public_id
            for asset in feature["assets"].values()
            if asset.get("faninsar:source_asset") == tag
            and asset.get("faninsar:dataset_variable") == "slc_iq"
            and asset.get("faninsar:coordinate_view") == "geographic"
        ]
        assert len(iq_assets) == 1
        geo_complex = stack.scenes.default.isel(dates=0).slc.geocode(grid=grid)
        full_support = np.asarray(geo_complex._faninsar_support.values, dtype=bool)
        boundary = np.argwhere(full_support[:, 1:] != full_support[:, :-1])
        assert len(boundary) > 0
        by, bx = map(int, boundary[len(boundary) // 2])
        wy = min(max(by - 2, 0), grid.height - 6)
        wx = min(max(bx - 2, 0), grid.width - 6)
        expected_complex = geo_complex.isel(y=slice(wy, wy + 6), x=slice(wx, wx + 6))
        child_code = """
import json, rasterio, sys
from rasterio.windows import Window
with rasterio.Env(GDAL_PAM_ENABLED='NO'):
    with rasterio.open(sys.argv[1]) as ds:
        values=ds.read(window=Window(int(sys.argv[2]),int(sys.argv[3]),6,6))
        masks=ds.read_masks(window=Window(int(sys.argv[2]),int(sys.argv[3]),6,6))
        print(json.dumps({'count':ds.count,'crs':str(ds.crs),'transform':list(ds.transform)[:6],
                          'tags':ds.tags(),'descriptions':ds.descriptions,
                          'values':values.tolist(),'masks':masks.tolist()}))
"""
        child_env = dict(os.environ)
        child_env.pop("PROJ_LIB", None)
        child_env.pop("PROJ_DATA", None)
        process = subprocess.run(
            [
                sys.executable,
                "-c",
                child_code,
                iq_assets[0]["faninsar:gdal_uri"],
                str(wx),
                str(wy),
            ],
            check=True,
            capture_output=True,
            text=True,
            env=child_env,
            timeout=60,
        )
        decoded = json.loads(process.stdout)
        assert decoded["count"] == 2
        assert decoded["crs"] == str(grid.crs)
        np.testing.assert_allclose(decoded["transform"], tuple(grid.transform)[:6])
        assert decoded["tags"]["band_names"] == "{I,Q}"
        assert decoded["descriptions"] == [None, None]
        actual = np.asarray(decoded["values"], dtype=np.float32)
        expected_values = expected_complex.values
        np.testing.assert_allclose(
            actual[0], expected_values.real, equal_nan=True, rtol=1e-5, atol=1e-6
        )
        np.testing.assert_allclose(
            actual[1], expected_values.imag, equal_nan=True, rtol=1e-5, atol=1e-6
        )
        expected_mask = np.asarray(expected_complex._faninsar_support.values)
        masks = np.asarray(decoded["masks"]) != 0
        assert expected_mask.any()
        assert not expected_mask.all()
        np.testing.assert_array_equal(masks[0], expected_mask)
        np.testing.assert_array_equal(masks[1], expected_mask)
        ifg_view = stack.interferograms.default.sel(looks=(2, 2)).isel(pairs=0)
        for semantic, ds_name in (
            ("wrapped_phase", "wrapped_phase"),
            ("complex_iq", "complex"),
        ):
            ifg_assets = [
                asset
                for feature in features
                for asset in feature["assets"].values()
                if asset.get("faninsar:source_asset") == "complex"
                and asset.get("faninsar:dataset_variable") == semantic
                and asset.get("faninsar:coordinate_view") == "geographic"
            ]
            assert len(ifg_assets) == 1
            ifg_path = urlsplit(ifg_assets[0]["href"]).path
            ds = ifg_view[ds_name].geocode(grid=grid)
            row, col = (
                int(locations[len(locations) // 2][0]) // 32,
                int(locations[len(locations) // 2][1]) // 32,
            )
            r0, c0 = row * 32, col * 32
            rh, cw = min(32, grid.height - r0), min(32, grid.width - c0)
            expected_ifg = ds.isel(y=slice(r0, r0 + rh), x=slice(c0, c0 + cw))
            bands = (0, 1) if semantic == "complex_iq" else (None,)
            for band in bands:
                observed_keys.clear()
                suffix = (
                    f"values/c/{band}/{row}/{col}"
                    if band is not None
                    else f"values/c/{row}/{col}"
                )
                status, _, payload = _request(service.base_url, f"{ifg_path}{suffix}")
                assert status == 200
                assert 0 < len(observed_keys) < 8
                actual = np.frombuffer(payload, dtype="<f4").reshape(32, 32)
                expected = expected_ifg.values
                if band is not None:
                    expected = expected.real if band == 0 else expected.imag
                np.testing.assert_allclose(
                    actual[:rh, :cw], expected, equal_nan=True, rtol=1e-5, atol=1e-6
                )
            status, _, raw_mask = _request(
                service.base_url, f"{ifg_path}validity/c/{row}/{col}"
            )
            assert status == 200
            support = np.frombuffer(raw_mask, dtype="u1").reshape(32, 32).astype(bool)
            np.testing.assert_array_equal(
                support[:rh, :cw], expected_ifg._faninsar_support.values
            )

        # A runtime failure withdraws only that geographic view for this generation.
        from faninsar.stack import _stac_derived

        assert _request(service.base_url, f"{path}values/c/999999/999999")[0] == 404
        assert _request(service.base_url, f"{path}values/zarr.json")[0] == 200
        with monkeypatch.context() as patch:

            def fail_read(*_args: Any, **_kwargs: Any) -> Any:
                raise RuntimeError("injected geographic failure")  # noqa: EM101, TRY003

            patch.setattr(_stac_radar, "_backend_available", lambda: False)
            patch.setattr(_stac_derived, "read_chunk", fail_read)
            assert _request(service.base_url, f"{path}values/c/0/0")[0] == 503
            assert _request(service.base_url, f"{path}values/zarr.json")[0] == 404
            current = next(
                feature
                for feature in _features(service.base_url)
                if feature["id"] == record.public_id
            )
            lazy = _json(service.base_url, f"/browse/lazy/items/{record.public_id}")
            native = _json(service.base_url, f"/browse/radar/items/{record.public_id}")
            assert not any(
                asset.get("href", "").endswith(path)
                for item in (current, lazy)
                for asset in item["assets"].values()
            )
            assert tag in native["assets"]
            assert any(
                asset.get("faninsar:dataset_variable") == "phase"
                and asset.get("faninsar:coordinate_view") == "geographic"
                for asset in lazy["assets"].values()
            )
            assert any(
                error.get("reason") == "view-unavailable"
                and error.get("variable") == "amplitude"
                for error in current["properties"]["faninsar:derived_errors"]
            )
        service.refresh()
        assert _request(service.base_url, f"{path}values/zarr.json")[0] == 404
        refreshed = next(
            feature
            for feature in _features(service.base_url)
            if feature["id"] == record.public_id
        )
        new_asset = next(
            asset
            for asset in refreshed["assets"].values()
            if asset.get("faninsar:source_asset") == tag
            and asset.get("faninsar:dataset_variable") == "amplitude"
            and asset.get("faninsar:coordinate_view") == "geographic"
        )
        path = urlsplit(new_asset["href"]).path
        assert _request(service.base_url, f"{path}values/zarr.json")[0] == 200

        secondary_receipt_path = secondary.root / "item.json"
        secondary_receipt = json.loads(secondary_receipt_path.read_text())
        secondary_receipt["properties"]["faninsar:reference"] = "20200101"
        secondary_receipt_path.write_text(json.dumps(secondary_receipt))
        status, _, _ = _request(service.base_url, f"{ifg_path}values/zarr.json")
        assert status == 404
        after_secondary_change = _features(service.base_url)
        assert not any(
            asset.get("faninsar:source_asset") == "complex"
            and asset.get("faninsar:coordinate_view") == "geographic"
            for feature in after_secondary_change
            for asset in feature["assets"].values()
        )
        receipt_path = scene.root / "item.json"
        receipt = json.loads(receipt_path.read_text())
        receipt["properties"]["faninsar:radar_geometry"]["range_spacing_m"] += 0.1
        receipt_path.write_text(json.dumps(receipt))
        status, _, _ = _request(service.base_url, f"{path}values/zarr.json")
        assert status == 404
        refreshed_features = _features(service.base_url)
        assert not any(
            asset.get("faninsar:source_asset") == tag
            and asset.get("faninsar:coordinate_view") == "geographic"
            for feature in refreshed_features
            for asset in feature["assets"].values()
        )


def test_inventory_is_source_qualified_and_metadata_only(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Separate units remain distinct; missing or malformed support fails closed."""
    scene = write_scene(
        tmp_path / "scene",
        date_id="20240101",
        reference_id="20240101",
        domain="radar",
        grid_shape=(8, 16),
        units=[
            {
                "tag": tag,
                "payload": np.full((8, 8), value, np.complex64),
                "row_origin": 0,
                "col_origin": col,
                "valid_mask": np.ones((8, 8), dtype=bool),
            }
            for tag, value, col in (("IW1_b0", 1 + 2j, 0), ("IW1_b1", 3 + 4j, 8))
        ],
    )
    record = normalize_product(open_product(scene.root), work_dir=tmp_path)
    metadata = {
        key: json.loads((path / "zarr.json").read_text())
        for key, path in record.asset_paths.items()
    }

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        msg = "discovery opened raster payload"
        raise AssertionError(msg)

    monkeypatch.setattr(zarr, "open_array", forbidden)
    sources = discover_sources(record, metadata)
    assert len(sources) == 8
    assert {source.source_key for source in sources} == {"IW1_b0", "IW1_b1"}
    for tag in ("IW1_b0", "IW1_b1"):
        assert {source.variable for source in sources if source.source_key == tag} == {
            "amplitude",
            "intensity",
            "phase",
            "slc_iq",
        }
    del metadata["IW1_b1.valid"]
    assert {source.source_key for source in discover_sources(record, metadata)} == {
        "IW1_b0"
    }


def test_ifg_inventory_preserves_look_placement_and_iq(tmp_path: Path) -> None:
    """An IFG retains its physical look origin and separate I/Q values."""
    from faninsar.io.storage.ifg_store import write_ifg_artifact

    values = np.full((8, 8), 3 + 4j, dtype=np.complex64)
    mask = np.ones((8, 8), dtype=bool)
    mask[2, 3] = False
    store = write_ifg_artifact(
        tmp_path / "ifg",
        pair=("20240101", "20240113"),
        looks=(2, 3),
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={"primary": "a" * 64, "secondary": "b" * 64},
        complex_ifg=values,
        valid_mask=mask,
        row_origin=10,
        col_origin=20,
        look_origin=(2, 4),
    )
    record = normalize_product(open_product(store.root), work_dir=tmp_path)
    metadata = {
        key: json.loads((path / "zarr.json").read_text())
        for key, path in record.asset_paths.items()
    }
    sources = discover_sources(record, metadata)
    assert {s.variable for s in sources} == {"amplitude", "wrapped_phase", "complex_iq"}
    source = next(s for s in sources if s.variable == "complex_iq")
    assert source.origin == (16, 28)
    assert source.looks == (2, 3)

    def read(key: str, bounds: tuple[int, int, int, int]) -> np.ndarray:
        r0, r1, c0, c1 = bounds
        return np.asarray(
            zarr.open_array(str(record.asset_paths[key]), mode="r")[r0:r1, c0:c1]
        )

    result, support = read_native_window(source, (2, 4, 2, 4), read)
    np.testing.assert_array_equal(support, mask[2:4, 2:4])
    np.testing.assert_allclose(result[:, 1, 0], [3, 4])
    assert np.isnan(result[:, 0, 1]).all()


def test_context_identity_and_stale_validator_fail_closed() -> None:
    """Reference, grid and DEM participate in the immutable view identity."""
    import pytest

    from faninsar.interferograms.readers._stac_derived_geometry import (
        create_geographic_context,
    )
    from faninsar.interferograms.readers._stac_derived_sources import (
        DerivedSource,
        read_geographic_window,
    )
    from faninsar.processing.geometry.grids import GridSpec
    from faninsar.processing.geometry.record import radar_geometry_record
    from tests.stack.test_geocode import _toy_grid_and_orbit

    geometry = radar_geometry_record(*_toy_grid_and_orbit())
    grid = GridSpec("EPSG:4326", (0.01, 0, 1, 0, -0.01, 2), shape=(4, 4))
    state = {"valid": True}
    context = create_geographic_context(
        geometry,
        grid,
        constant_height=0,
        reference_receipt="a",
        validate=lambda: state["valid"],
    )
    other = create_geographic_context(
        geometry, grid, constant_height=1, reference_receipt="a", validate=lambda: True
    )
    assert context.revision != other.revision
    geometry["starting_slant_range_m"] = 2.0
    assert context.geometry.starting_slant_range_m != 2.0
    state["valid"] = False
    with pytest.raises(ValueError, match="stale"):
        read_geographic_window(
            DerivedSource(
                "id",
                "write",
                "slc",
                "mask",
                "amplitude",
                (64, 128),
                "radar",
                None,
                None,
                (0, 0),
            ),
            (0, 1, 0, 1),
            lambda *_: None,
            context=context,
        )
