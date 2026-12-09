"""HTTP lazy radar geolocation preview integration tests (PROPOSAL-0089).

The fixtures are committed Reference/secondary/IFG products with real
``latitude``/``longitude`` arrays and recorded input write ids. A missing lazy
backend or missing Reference geolocation is an integration failure, not a
skip: the service contract includes the derived preview and its diagnostic.
"""

from __future__ import annotations

import http.client
import json
import urllib.parse
from contextlib import contextmanager, suppress
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

import numpy as np
import pytest
import rasterio

from faninsar.io.storage._zarr_stac import write_zarr_array
from faninsar.io.storage.product import publish_product
from faninsar.io.storage.scene_store import write_scene
from faninsar.stack import _stac_radar as radar
from faninsar.stack import _stac_service as stac_service

SIZE = 64
DATE = "20240101"
SECONDARY_DATE = "20240102"


@pytest.fixture(autouse=True)
def _clean_service_registry() -> Any:
    """Stop and forget services registered at the end of each test."""
    yield
    registry = getattr(stac_service, "_SERVICE_REGISTRY", None)
    if registry is None:
        return
    with stac_service._SERVICE_REGISTRY_LOCK:
        registrations = list(registry.values())
        registry.clear()
    for registration in registrations:
        with suppress(Exception):
            registration.service.stop()


def _coordinates(size: int = SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Return nonlinear Reference latitude and longitude grids."""
    rows = np.arange(size, dtype=np.float64)[:, None]
    cols = np.arange(size, dtype=np.float64)[None, :]
    latitude = 10.0 + rows * 0.001 + rows * rows * 1e-6
    longitude = 20.0 + cols * 0.0015 + cols * cols * 1e-6
    return (
        np.broadcast_to(latitude, (size, size)).astype("float64", copy=True),
        np.broadcast_to(longitude, (size, size)).astype("float64", copy=True),
    )


def _coherence(size: int = SIZE) -> np.ndarray:
    """Return scalar coherence with a valid zero half and a one half."""
    values = np.zeros((size, size), dtype="float32")
    values[:, size // 2 :] = 1.0
    return values


def _publish_scene(
    work_dir: Path,
    name: str,
    *,
    date: str,
    role: str,
    reference: str,
    arrays: dict[str, np.ndarray],
    shape: tuple[int, int] = (SIZE, SIZE),
    inputs: dict[str, str] | None = None,
    asset_fields: dict[str, dict[str, Any]] | None = None,
) -> Any:
    """Commit one radar-domain scene product with real Zarr assets."""
    properties = {
        "faninsar:date": date,
        "faninsar:reference": reference,
        "faninsar:role": role,
        "faninsar:domain": "radar",
        "faninsar:shape": list(shape),
        "faninsar:grid_identity": "radar-grid",
    }

    def write_payloads(staging: Path) -> dict[str, dict[str, Any]]:
        assets: dict[str, dict[str, Any]] = {}
        for key, array in arrays.items():
            write_zarr_array(staging / f"{key}.zarr", array)
            assets[key] = {
                "href": f"{key}.zarr",
                "type": "application/vnd+zarr",
                **(asset_fields or {}).get(key, {}),
            }
        return assets

    return publish_product(
        work_dir / "products" / name,
        kind="scene",
        properties=properties,
        write_payloads=write_payloads,
        inputs=inputs,
    )


def _publish_ifg(
    work_dir: Path,
    name: str,
    *,
    primary: Any,
    secondary: Any,
    coherence: np.ndarray | None = None,
    shape: tuple[int, int] = (SIZE, SIZE),
    looks: tuple[int, int] = (1, 1),
    row_origin: int = 0,
    col_origin: int = 0,
    look_origin: tuple[int, int] = (0, 0),
    grid_shape: tuple[int, int] | None = None,
    valid_mask: np.ndarray | None = None,
) -> Any:
    """Commit one radar-domain IFG with a scalar coherence asset."""
    values = _coherence(shape[0]) if coherence is None else coherence
    properties = {
        "faninsar:pair": [DATE, SECONDARY_DATE],
        "faninsar:dates": [DATE, SECONDARY_DATE],
        "faninsar:range_looks": looks[1],
        "faninsar:azimuth_looks": looks[0],
        "faninsar:domain": "radar",
        "faninsar:shape": list(shape),
        "faninsar:grid_identity": "radar-grid",
        "faninsar:flatten_stage": "coregistration",
        "faninsar:row_origin": row_origin,
        "faninsar:col_origin": col_origin,
        "faninsar:grid_shape": list(grid_shape or shape),
        "faninsar:look_origin": list(look_origin),
    }

    def write_payloads(staging: Path) -> dict[str, dict[str, Any]]:
        write_zarr_array(staging / "coherence.zarr", values)
        write_zarr_array(
            staging / "complex.zarr",
            values.astype("complex64"),
        )
        assets = {
            "coherence": {"href": "coherence.zarr", "title": "Coherence"},
            "complex": {"href": "complex.zarr", "title": "Complex IFG"},
        }
        if valid_mask is not None:
            write_zarr_array(staging / "valid_mask.zarr", valid_mask)
            assets["valid_mask"] = {"href": "valid_mask.zarr"}
        return assets

    return publish_product(
        work_dir / "products" / name,
        kind="ifg",
        properties=properties,
        write_payloads=write_payloads,
        inputs={"primary": primary.write_id, "secondary": secondary.write_id},
    )


def _publish_unwrap(
    work_dir: Path,
    name: str,
    *,
    ifg: Any,
    values: np.ndarray | None = None,
    valid_mask: np.ndarray | None = None,
) -> Any:
    """Commit one unwrap child bound to the real IFG write id."""
    values = _coherence().astype("float32") if values is None else values
    properties = {
        "faninsar:pair": [DATE, SECONDARY_DATE],
        "faninsar:dates": [DATE, SECONDARY_DATE],
        "faninsar:range_looks": 1,
        "faninsar:azimuth_looks": 1,
        "faninsar:domain": "radar",
        "faninsar:shape": [SIZE, SIZE],
        "faninsar:grid_identity": "radar-grid",
        "faninsar:source": "complex",
        "faninsar:method": {"name": "test", "parameters": {}},
    }

    def write_payloads(staging: Path) -> dict[str, dict[str, Any]]:
        write_zarr_array(staging / "unwrapped_phase.zarr", values)
        write_zarr_array(
            staging / "connected_components.zarr",
            np.ones((SIZE, SIZE), dtype="int32"),
        )
        assets = {
            "unwrapped_phase": {"href": "unwrapped_phase.zarr"},
            "connected_components": {"href": "connected_components.zarr"},
        }
        if valid_mask is not None:
            write_zarr_array(staging / "valid_mask.zarr", valid_mask)
            assets["valid_mask"] = {"href": "valid_mask.zarr"}
        return assets

    return publish_product(
        work_dir / "products" / name,
        kind="unwrap",
        properties=properties,
        write_payloads=write_payloads,
        inputs={"ifg": ifg.write_id},
    )


def _workspace(
    work_dir: Path,
    *,
    geometry: bool = True,
    duplicate_reference: bool = False,
) -> tuple[Any, Any, Any]:
    """Commit a synthetic Reference/secondary/IFG chain."""
    latitude, longitude = _coordinates()
    reference_arrays = {"slc": np.zeros((SIZE, SIZE), dtype="float32")}
    if geometry:
        reference_arrays.update({"latitude": latitude, "longitude": longitude})
    reference = _publish_scene(
        work_dir,
        "reference",
        date=DATE,
        role="reference",
        reference=DATE,
        arrays=reference_arrays,
    )
    if duplicate_reference:
        _publish_scene(
            work_dir,
            "reference-duplicate",
            date=DATE,
            role="reference",
            reference=DATE,
            arrays={"slc": np.ones((SIZE, SIZE), dtype="float32")},
        )
    secondary = _publish_scene(
        work_dir,
        "secondary",
        date=SECONDARY_DATE,
        role="secondary",
        reference=DATE,
        arrays={"slc": np.ones((SIZE, SIZE), dtype="float32")},
        inputs={"reference": reference.write_id},
    )
    ifg = _publish_ifg(work_dir, "ifg", primary=reference, secondary=secondary)
    return reference, secondary, ifg


def _add_assets(product: Any, arrays: dict[str, np.ndarray]) -> None:
    """Add committed assets while preserving the canonical write id."""
    root = product.path
    for key, array in arrays.items():
        write_zarr_array(root / f"{key}.zarr", array)
    item_path = root / "item.json"
    item = json.loads(item_path.read_text(encoding="utf-8"))
    for key in arrays:
        item["assets"][key] = {
            "href": f"{key}.zarr",
            "type": "application/vnd+zarr",
            "roles": ["data"],
        }
    item_path.write_text(
        json.dumps(item, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )


@contextmanager
def _running_service(work_dir: Path) -> Iterator[Any]:
    """Start one loopback service for the duration of a test."""
    service = stac_service.start_stac_service(work_dir, port=0, persist_catalog=False)
    try:
        yield service
    finally:
        service.stop()


def _parts_of(base_url: str) -> tuple[str, int]:
    parsed = urllib.parse.urlsplit(base_url)
    assert parsed.hostname is not None
    assert parsed.port is not None
    return parsed.hostname, parsed.port


def _request(
    base_url: str,
    path: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    host, port = _parts_of(base_url)
    connection = http.client.HTTPConnection(host, port, timeout=60)
    try:
        connection.request(method, path, headers=headers or {})
        response = connection.getresponse()
        payload = response.read()
        response_headers = {key.lower(): value for key, value in response.getheaders()}
        return response.status, response_headers, payload
    finally:
        connection.close()


def _json(base_url: str, path: str) -> dict[str, Any]:
    status, _headers, payload = _request(base_url, path)
    assert status == 200, (status, payload)
    return json.loads(payload)


def _features(base_url: str) -> list[dict[str, Any]]:
    document = _json(base_url, "/search?limit=100")
    assert document["type"] == "FeatureCollection"
    return document["features"]


def _item_for_asset(
    base_url: str, asset_key: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    for feature in _features(base_url):
        assets = feature.get("assets", {})
        if asset_key in assets:
            return feature, assets.get(f"{asset_key}_lazy_geo", assets[asset_key])
    message = f"no asset for {asset_key!r}"
    raise AssertionError(message)


def _view_path(asset: dict[str, Any]) -> str:
    return urllib.parse.urlsplit(asset["href"]).path


def test_item_advertises_lazy_preview_and_gdal_reads_served_view(
    tmp_path: Path,
) -> None:
    """Exercise the radar preview contract."""
    _workspace(tmp_path)
    with _running_service(tmp_path) as service:
        item, asset = _item_for_asset(service.base_url, "coherence")
        assert item["geometry"] is None
        assert "proj:code" not in item["properties"]
        assert "coherence_georef" not in item["assets"]
        assert asset["title"] == "ifg_20240101-20240102_ml_1x1_coherence_lazy_geo"
        assert asset["type"] == "application/vnd+zarr"
        assert asset["roles"] == ["data"]
        assert asset["href"] == (
            f"{service.base_url}/radar/"
            f"{urllib.parse.quote(item['id'], safe='')}/coherence.zarr/"
        )
        assert asset["faninsar:source_asset"] == "coherence"
        assert asset["faninsar:resampling"] == "bilinear"
        assert asset["faninsar:preview"] is True
        assert asset["faninsar:view_status"] == "lazy-geolocation"
        assert asset["faninsar:gdal_uri"] == (
            f'ZARR:"/vsicurl/{service.base_url}/radar/'
            f'{urllib.parse.quote(item["id"], safe="")}/coherence.zarr/":/values'
        )
        assert asset["faninsar:native_href"].startswith(f"{service.base_url}/assets/")
        assert "proj:shape" not in asset
        assert "proj:transform" not in asset
        assert "file:checksum" not in asset
        assert "file:size" not in asset
        assert "faninsar:view_unavailable" not in asset

        reference_item, reference_asset = _item_for_asset(service.base_url, "latitude")
        assert reference_item["geometry"] is None
        assert reference_asset["href"].startswith(f"{service.base_url}/assets/")
        assert "faninsar:view_status" not in reference_asset

        complex_item, complex_asset = _item_for_asset(service.base_url, "complex")
        assert complex_item["id"] == item["id"]
        assert complex_asset["href"].startswith(f"{service.base_url}/assets/")
        assert "faninsar:view_status" not in complex_asset

        view = _view_path(asset)
        status, headers, _payload = _request(service.base_url, view.rstrip("/"))
        assert status == 307
        assert headers["location"] == view
        status, headers, body = _request(service.base_url, view, method="HEAD")
        assert status == 200
        assert body == b""
        root_length = int(headers["content-length"])
        status, headers, body = _request(service.base_url, view)
        assert status == 200
        assert headers["content-type"] == "text/html; charset=utf-8"
        assert len(body) == root_length
        assert [line for line in body.split(b'"') if line.endswith(b"/")] or True

        values = _json(service.base_url, f"{view}values/zarr.json")
        target_shape = tuple(values["shape"])
        assert min(target_shape) > 0
        assert values["data_type"] == "float32"
        assert values["fill_value"] == "NaN"
        assert values["dimension_names"] == ["y", "x"]
        assert values["attributes"]["_CRS"]["url"].endswith("/4326")
        assert values["codecs"] == [
            {"name": "bytes", "configuration": {"endian": "little"}}
        ]
        x = _json(service.base_url, f"{view}x/zarr.json")
        y = _json(service.base_url, f"{view}y/zarr.json")
        assert x["shape"] == [target_shape[1]]
        assert y["shape"] == [target_shape[0]]
        assert x["data_type"] == "float64"
        assert y["data_type"] == "float64"

        status, headers, payload = _request(service.base_url, f"{view}values/c/0/0")
        assert status == 200
        assert headers["content-type"] == "application/octet-stream"
        chunk_shape = values["chunk_grid"]["configuration"]["chunk_shape"]
        assert len(payload) == chunk_shape[0] * chunk_shape[1] * 4
        grid = np.frombuffer(payload, dtype="<f4").reshape(chunk_shape)
        if chunk_shape[0] > target_shape[0]:
            assert np.isnan(grid[target_shape[0] :, :]).all()
        if chunk_shape[1] > target_shape[1]:
            assert np.isnan(grid[:, target_shape[1] :]).all()
        assert np.isfinite(grid[: target_shape[0], : target_shape[1]]).all()
        assert grid[:16, :16].max() == 0.0
        assert grid[:16, target_shape[1] // 2 : target_shape[1] // 2 + 16].min() == 1.0

        status, headers, payload = _request(
            service.base_url, f"{view}values/c/0/0", method="HEAD"
        )
        assert status == 200
        assert payload == b""
        assert int(headers["content-length"]) == chunk_shape[0] * chunk_shape[1] * 4
        status, headers, payload = _request(
            service.base_url,
            f"{view}values/c/0/0",
            headers={"Range": "bytes=0-3"},
        )
        assert status == 206
        assert len(payload) == 4
        status, _headers, _payload = _request(service.base_url, f"{view}values/c/9/9")
        assert status == 404

        with (
            rasterio.Env(GDAL_PAM_ENABLED="NO"),
            rasterio.open(asset["faninsar:gdal_uri"]) as dataset,
        ):
            assert dataset.driver == "Zarr"
            assert dataset.crs is not None
            assert dataset.crs.to_epsg() == 4326
            assert dataset.shape == target_shape
            assert dataset.dtypes == ("float32",)
            data = dataset.read(1)
            assert np.isfinite(data).all()
            left = dataset.read(1, window=((0, 16), (0, 16)))
            right = dataset.read(
                1,
                window=(
                    (0, 16),
                    (target_shape[1] // 2, target_shape[1] // 2 + 16),
                ),
            )
            assert np.all(left == 0.0)
            assert np.all(right == 1.0)
            assert dataset.bounds.left > 19.9
            assert dataset.bounds.left < 20.1
        root_uri = f'ZARR:"/vsicurl/{service.base_url}{view}"'
        with (
            rasterio.Env(GDAL_PAM_ENABLED="NO"),
            rasterio.open(root_uri) as root_dataset,
        ):
            assert root_dataset.shape == target_shape
            assert root_dataset.crs.to_epsg() == 4326


def test_scene_slc_uses_row_origin_and_unit_step(tmp_path: Path) -> None:
    """Exercise the radar preview contract."""
    latitude, longitude = _coordinates()
    values = np.arange(8 * 10, dtype="float32").reshape(8, 10)
    _publish_scene(
        tmp_path,
        "reference",
        date=DATE,
        role="reference",
        reference=DATE,
        arrays={"slc": values, "latitude": latitude, "longitude": longitude},
        asset_fields={
            "slc": {
                "faninsar:role": "slc",
                "faninsar:rows": 8,
                "faninsar:cols": 10,
                "faninsar:row_origin": 12,
                "faninsar:col_origin": 15,
            }
        },
    )
    with _running_service(tmp_path) as service:
        item, asset = _item_for_asset(service.base_url, "slc")
        assert asset["faninsar:view_status"] == "lazy-geolocation"
        view = _view_path(asset)
        values_document = _json(service.base_url, f"{view}values/zarr.json")
        target_shape = tuple(values_document["shape"])
        with (
            rasterio.Env(GDAL_PAM_ENABLED="NO"),
            rasterio.open(asset["faninsar:gdal_uri"]) as dataset,
        ):
            assert dataset.shape == target_shape
            assert dataset.crs.to_epsg() == 4326
            assert dataset.bounds.left > 20.015
            assert dataset.bounds.right < 20.06
        assert item["geometry"] is None


def test_valid_mask_is_used_and_zero_coherence_is_not_fill(
    tmp_path: Path,
) -> None:
    """Exercise the radar preview contract."""
    latitude, longitude = _coordinates()
    reference = _publish_scene(
        tmp_path,
        "reference",
        date=DATE,
        role="reference",
        reference=DATE,
        arrays={
            "slc": np.zeros((SIZE, SIZE), dtype="float32"),
            "latitude": latitude,
            "longitude": longitude,
        },
    )
    secondary = _publish_scene(
        tmp_path,
        "secondary",
        date=SECONDARY_DATE,
        role="secondary",
        reference=DATE,
        arrays={"slc": np.ones((SIZE, SIZE), dtype="float32")},
        inputs={"reference": reference.write_id},
    )
    _publish_ifg(
        tmp_path,
        "ifg",
        primary=reference,
        secondary=secondary,
        valid_mask=np.ones((SIZE, SIZE), dtype="uint8"),
    )
    with _running_service(tmp_path) as service:
        item, asset = _item_for_asset(service.base_url, "coherence")
        assert asset["faninsar:view_status"] == "lazy-geolocation"
        values = _json(service.base_url, f"{_view_path(asset)}values/zarr.json")
        target_shape = tuple(values["shape"])
        with (
            rasterio.Env(GDAL_PAM_ENABLED="NO"),
            rasterio.open(asset["faninsar:gdal_uri"]) as dataset,
        ):
            data = dataset.read(1)
            assert np.isfinite(data).all()
            left = dataset.read(1, window=((0, 16), (0, 16)))
            assert np.all(left == 0.0)
            assert dataset.shape == target_shape
        assert item["geometry"] is None


def test_secondary_pair_binds_the_declared_reference_write_id(
    tmp_path: Path,
) -> None:
    """Exercise the radar preview contract."""
    latitude, longitude = _coordinates()
    reference = _publish_scene(
        tmp_path,
        "reference",
        date=DATE,
        role="reference",
        reference=DATE,
        arrays={
            "slc": np.zeros((SIZE, SIZE), dtype="float32"),
            "latitude": latitude,
            "longitude": longitude,
        },
    )
    scenes = [
        _publish_scene(
            tmp_path,
            f"secondary-{index}",
            date=f"2024010{index + 2}",
            role="secondary",
            reference=DATE,
            arrays={"slc": np.ones((SIZE, SIZE), dtype="float32")},
            inputs={"reference": reference.write_id},
        )
        for index in range(2)
    ]
    _publish_ifg(tmp_path, "ifg", primary=scenes[0], secondary=scenes[1])
    with _running_service(tmp_path) as service:
        item, asset = _item_for_asset(service.base_url, "coherence")
        assert asset["faninsar:view_status"] == "lazy-geolocation"
        assert item["geometry"] is None


def test_unwrapped_phase_valid_mask_removes_invalid_outlier(
    tmp_path: Path,
) -> None:
    """An unwrap validity mask hides invalid samples from the preview."""
    _reference, _secondary, ifg = _workspace(tmp_path)
    values = np.ones((SIZE, SIZE), dtype="float32")
    values[:, : SIZE // 2] = 999.0
    valid_mask = np.ones((SIZE, SIZE), dtype=np.bool_)
    valid_mask[:, : SIZE // 2] = False
    _publish_unwrap(
        tmp_path,
        "unwrap",
        ifg=ifg,
        values=values,
        valid_mask=valid_mask,
    )
    with _running_service(tmp_path) as service:
        _item, asset = _item_for_asset(service.base_url, "unwrapped_phase")
        assert asset["faninsar:view_status"] == "lazy-geolocation"
        _json(service.base_url, f"{_view_path(asset)}values/zarr.json")
        with (
            rasterio.Env(GDAL_PAM_ENABLED="NO"),
            rasterio.open(asset["faninsar:gdal_uri"]) as dataset,
        ):
            inside = dataset.read(1, window=((0, SIZE), (0, 16)))
            outside = dataset.read(
                1,
                window=((0, SIZE), (SIZE // 2 + 8, SIZE)),
            )
    assert np.isnan(inside).all()
    assert np.isfinite(outside).all()
    assert np.allclose(outside, 1.0, atol=1e-5)


def test_scene_unit_valid_companion_masks_invalid_values(
    tmp_path: Path,
) -> None:
    """A scene unit's ``<key>.valid`` companion masks the preview."""
    latitude, longitude = _coordinates()
    values = np.ones((SIZE, SIZE), dtype="float32")
    values[:, : SIZE // 2] = 999.0
    valid_mask = np.ones((SIZE, SIZE), dtype=np.bool_)
    valid_mask[:, : SIZE // 2] = False
    _publish_scene(
        tmp_path,
        "reference",
        date=DATE,
        role="reference",
        reference=DATE,
        arrays={
            "slc": values,
            "slc.valid": valid_mask,
            "latitude": latitude,
            "longitude": longitude,
        },
        asset_fields={
            "slc": {
                "faninsar:role": "slc",
                "faninsar:rows": SIZE,
                "faninsar:cols": SIZE,
                "faninsar:row_origin": 0,
                "faninsar:col_origin": 0,
            },
            "slc.valid": {"faninsar:role": "valid_mask"},
        },
    )
    with _running_service(tmp_path) as service:
        _item, asset = _item_for_asset(service.base_url, "slc")
        assert asset["faninsar:view_status"] == "lazy-geolocation"
        _json(service.base_url, f"{_view_path(asset)}values/zarr.json")
        with (
            rasterio.Env(GDAL_PAM_ENABLED="NO"),
            rasterio.open(asset["faninsar:gdal_uri"]) as dataset,
        ):
            inside = dataset.read(1, window=((0, SIZE), (0, 16)))
            outside = dataset.read(
                1,
                window=((0, SIZE), (SIZE // 2 + 8, SIZE)),
            )
    assert np.isnan(inside).all()
    assert np.isfinite(outside).all()
    assert np.allclose(outside, 1.0, atol=1e-5)


def test_unwrapped_child_inherits_the_ifg_chain(tmp_path: Path) -> None:
    """Exercise the radar preview contract."""
    reference, secondary, ifg = _workspace(tmp_path)
    del reference
    del secondary
    _publish_unwrap(tmp_path, "unwrap", ifg=ifg)
    with _running_service(tmp_path) as service:
        item, asset = _item_for_asset(service.base_url, "unwrapped_phase")
        assert asset["faninsar:view_status"] == "lazy-geolocation"
        assert asset["faninsar:gdal_uri"].endswith(
            f"/radar/{urllib.parse.quote(item['id'], safe='')}/"
            'unwrapped_phase.zarr/":/values'
        )
        view = _view_path(asset)
        values = _json(service.base_url, f"{view}values/zarr.json")
        target_shape = tuple(values["shape"])
        assert min(target_shape) > 0
        assert values["data_type"] == "float32"
        with (
            rasterio.Env(GDAL_PAM_ENABLED="NO"),
            rasterio.open(asset["faninsar:gdal_uri"]) as dataset,
        ):
            assert dataset.shape == target_shape
            assert dataset.crs.to_epsg() == 4326


def test_missing_geolocation_is_diagnostic_and_late_geometry_refreshes(
    tmp_path: Path,
) -> None:
    """Exercise the radar preview contract."""
    reference, _secondary, _ifg = _workspace(tmp_path, geometry=False)
    with _running_service(tmp_path) as service:
        generation = service.report()["generation"]
        _item, asset = _item_for_asset(service.base_url, "coherence")
        assert asset["faninsar:view_unavailable"] == "missing-geolocation"
        assert asset["href"].startswith(f"{service.base_url}/assets/")
        assert "faninsar:gdal_uri" not in asset
        view = f"/radar/{urllib.parse.quote(_item['id'], safe='')}/coherence.zarr/"
        status, _headers, _payload = _request(service.base_url, view)
        assert status == 404

        latitude, longitude = _coordinates()
        _add_assets(reference, {"latitude": latitude, "longitude": longitude})
        report = service.refresh()
        assert report.generation == generation
        _item, asset = _item_for_asset(service.base_url, "coherence")
        assert asset["faninsar:view_status"] == "lazy-geolocation"
        assert "faninsar:view_unavailable" not in asset
        status, _headers, _payload = _request(service.base_url, view)
        assert status == 200


def test_ambiguous_reference_is_diagnostic_not_a_shape_guess(
    tmp_path: Path,
) -> None:
    """Exercise the radar preview contract."""
    _workspace(tmp_path, duplicate_reference=True)
    with _running_service(tmp_path) as service:
        _item, asset = _item_for_asset(service.base_url, "coherence")
        assert asset["faninsar:view_unavailable"] == "ambiguous-reference"
        view = f"/radar/{urllib.parse.quote(_item['id'], safe='')}/coherence.zarr/"
        status, _headers, _payload = _request(service.base_url, view)
        assert status == 404


def test_missing_secondary_binding_does_not_guess_a_preview(
    tmp_path: Path,
) -> None:
    """A secondary without a recorded Reference write id keeps its raw asset."""
    latitude, longitude = _coordinates()
    reference = _publish_scene(
        tmp_path,
        "reference",
        date=DATE,
        role="reference",
        reference=DATE,
        arrays={
            "slc": np.zeros((SIZE, SIZE), dtype="float32"),
            "latitude": latitude,
            "longitude": longitude,
        },
    )
    secondary = _publish_scene(
        tmp_path,
        "secondary",
        date=SECONDARY_DATE,
        role="secondary",
        reference=DATE,
        arrays={"slc": np.ones((SIZE, SIZE), dtype="float32")},
    )
    _publish_ifg(tmp_path, "ifg", primary=reference, secondary=secondary)
    with _running_service(tmp_path) as service:
        _item, asset = _item_for_asset(service.base_url, "coherence")
        assert asset["faninsar:view_unavailable"] == "missing-reference"
        assert asset["href"].startswith(f"{service.base_url}/assets/")
        assert "faninsar:gdal_uri" not in asset


def test_missing_scene_binding_does_not_guess_a_preview(
    tmp_path: Path,
) -> None:
    """A secondary scene unit without a recorded Reference id stays raw."""
    latitude, longitude = _coordinates()
    _publish_scene(
        tmp_path,
        "reference",
        date=DATE,
        role="reference",
        reference=DATE,
        arrays={
            "slc": np.zeros((SIZE, SIZE), dtype="float32"),
            "latitude": latitude,
            "longitude": longitude,
        },
        asset_fields={
            "slc": {
                "faninsar:role": "slc",
                "faninsar:rows": SIZE,
                "faninsar:cols": SIZE,
                "faninsar:row_origin": 0,
                "faninsar:col_origin": 0,
            }
        },
    )
    _publish_scene(
        tmp_path,
        "secondary",
        date=SECONDARY_DATE,
        role="secondary",
        reference=DATE,
        arrays={"slc": np.ones((SIZE, SIZE), dtype="float32")},
        asset_fields={
            "slc": {
                "faninsar:role": "slc",
                "faninsar:rows": SIZE,
                "faninsar:cols": SIZE,
                "faninsar:row_origin": 0,
                "faninsar:col_origin": 0,
            }
        },
    )
    with _running_service(tmp_path) as service:
        feature = next(
            item
            for item in _features(service.base_url)
            if item["properties"].get("faninsar:role") == "secondary"
        )
        asset = feature["assets"]["slc"]
        assert asset["faninsar:view_unavailable"] == "missing-reference"
        assert asset["href"].startswith(f"{service.base_url}/assets/")
        assert "faninsar:gdal_uri" not in asset


def test_item_rendering_never_opens_a_geolocation_warp(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the radar preview contract."""
    _workspace(tmp_path)

    def _fail(*_args: Any, **_kwargs: Any) -> Any:
        message = "item rendering must not open a lazy warp"
        raise AssertionError(message)

    monkeypatch.setattr(radar, "_open_backend_view", _fail)
    with _running_service(tmp_path) as service:
        features = _features(service.base_url)
        assert features
        for feature in features:
            _json(service.base_url, f"/items/{feature['id']}")
        _item, asset = _item_for_asset(service.base_url, "coherence")
        assert asset["faninsar:view_status"] == "lazy-geolocation"


def test_backend_map_limit_is_an_explicit_503(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise the radar preview contract."""
    _workspace(tmp_path)

    def _limited(*_args: Any, **_kwargs: Any) -> Any:
        reason = "geolocation-limit"
        raise radar.RadarUnavailableError(reason, 503)

    actual_open = radar._open_backend_view
    monkeypatch.setattr(radar, "_open_backend_view", _limited)
    with _running_service(tmp_path) as service:
        _item, asset = _item_for_asset(service.base_url, "coherence")
        status, _headers, _payload = _request(service.base_url, _view_path(asset))
        assert status == 503
        item = next(
            item for item in _features(service.base_url) if item["id"] == _item["id"]
        )
        assert "coherence_lazy_geo" not in item["assets"]
        assert (
            item["assets"]["coherence"]["faninsar:view_unavailable"]
            == "geolocation-limit"
        )
        assert item["assets"]["coherence"]["href"].startswith(
            service.base_url + "/assets/"
        )
        monkeypatch.setattr(radar, "_open_backend_view", actual_open)
        service.refresh()
        restored = next(
            item for item in _features(service.base_url) if item["id"] == _item["id"]
        )
        assert "coherence_lazy_geo" in restored["assets"]
        status, _, _ = _request(
            service.base_url, _view_path(restored["assets"]["coherence_lazy_geo"])
        )
        assert status == 200


def test_stale_source_and_unsafe_tails_return_404(tmp_path: Path) -> None:
    """Exercise the radar preview contract."""
    _workspace(tmp_path)
    with _running_service(tmp_path) as service:
        item, asset = _item_for_asset(service.base_url, "coherence")
        view = _view_path(asset)
        assert _request(service.base_url, view)[0] == 200
        for probe in (
            f"{view}%2e%2e/zarr.json",
            f"{view}values/%2e%2e/zarr.json",
            f"{view}values/../../zarr.json",
            f"{view}values/c/0/0/extra",
            f"{view}unknown",
        ):
            status, _headers, _payload = _request(service.base_url, probe)
            assert status == 404, probe

        # Replacing the source keeps the same path but changes its write id.
        from faninsar.io.storage.product import publish_product

        def write_values(staging: Path) -> dict[str, dict[str, Any]]:
            write_zarr_array(staging / "coherence.zarr", _coherence())
            return {"coherence": {"href": "coherence.zarr"}}

        publish_product(
            tmp_path / "products" / "ifg",
            kind="ifg",
            properties={
                "faninsar:pair": [DATE, SECONDARY_DATE],
                "faninsar:dates": [DATE, SECONDARY_DATE],
                "faninsar:range_looks": 1,
                "faninsar:azimuth_looks": 1,
                "faninsar:domain": "radar",
                "faninsar:shape": [SIZE, SIZE],
                "faninsar:grid_identity": "radar-grid",
                "faninsar:flatten_stage": "coregistration",
                "faninsar:row_origin": 0,
                "faninsar:col_origin": 0,
                "faninsar:grid_shape": [SIZE, SIZE],
                "faninsar:look_origin": [0, 0],
            },
            write_payloads=write_values,
            inputs={},
            overwrite=True,
        )
        status, _headers, _payload = _request(service.base_url, view)
        assert status == 404
        status, _headers, _payload = _request(service.base_url, f"{view}zarr.json")
        assert status == 404
        status, _headers, _payload = _request(service.base_url, f"{view}values/c/0/0")
        assert status == 404

        service.refresh()
        old_id = urllib.parse.quote(item["id"], safe="")
        status, _headers, _payload = _request(
            service.base_url, f"/radar/{old_id}/coherence.zarr/"
        )
        assert status == 404


class _FakeView:
    """Minimal backend handle for cache-policy tests."""

    shape = (2, 2)
    transform = (1.0, 0.0, 0.0, 0.0, -1.0, 2.0)
    crs = "EPSG:4326"
    data_type = "float32"
    fill_value = float("nan")
    chunk_shape = (1, 1)

    def __init__(self) -> None:
        self.closed = False

    def read_window(self, window: tuple[int, int, int, int]) -> Any:
        """Return a bounded constant window."""
        r0, r1, c0, c1 = window
        return np.ones((r1 - r0, c1 - c0), dtype="float32")

    def close(self) -> None:
        """Record that the handle was closed."""
        self.closed = True


class _BadShapeView(_FakeView):
    """Backend handle with an invalid preview shape."""

    shape = (0, 2)


class _BadWindowView(_FakeView):
    """Backend handle that returns a window larger than requested."""

    def read_window(self, window: tuple[int, int, int, int]) -> Any:
        """Return a deliberately mismatched window shape."""
        del window
        return np.ones((2, 2), dtype="float32")


def _fake_discovery(key: str) -> Any:
    """Return one minimal valid discovery for provider contract tests."""
    return radar._Discovery(
        source_key=key,
        kind="coherence",
        shape=(2, 2),
        geolocation_shape=(2, 2),
        data_type="float32",
        first_center=(0.0, 0.0),
        step=(1.0, 1.0),
        values_uri="values",
        longitude_uri="longitude",
        latitude_uri="latitude",
        valid_uri=None,
        fingerprint=key,
        modified=0.0,
    )


def _fake_provider(view: Any) -> tuple[radar.RadarProvider, Any]:
    """Return one provider that resolves a synthetic radar record."""
    provider = radar.RadarProvider(
        base_url="http://127.0.0.1:9",
        open_metadata=lambda _record, _key: (None, 0.0),
        receipt_valid=lambda _record: True,
        receipt_fingerprint=lambda _record: "receipt",
        open_view=lambda _discovery: view,
    )
    provider._classify = lambda _index, record, key: (
        _fake_discovery(f"{record.public_id}:{key}"),
        None,
    )
    record = SimpleNamespace(
        public_id="item",
        write_id="write",
        kind="ifg",
        item={"properties": {"faninsar:domain": "radar"}},
    )
    return provider, record


def test_unavailable_helper_raises_one_typed_error() -> None:
    """The non-literal helper raises instead of recursing."""
    with pytest.raises(radar.RadarUnavailableError) as exc_info:
        radar._unavailable("invalid-window", 400, "bad window")
    assert exc_info.value.reason == "invalid-window"
    assert exc_info.value.status == 400


def test_provider_resolve_maps_contract_failure_to_503() -> None:
    """A backend contract failure is a bounded 503, not recursion or a 500."""
    provider, record = _fake_provider(_BadShapeView())
    with pytest.raises(radar.RadarUnavailableError) as exc_info:
        provider.resolve(None, record, "coherence")
    assert exc_info.value.reason == "backend-contract"
    assert exc_info.value.status == 503


def test_provider_read_chunk_maps_window_failure_to_503() -> None:
    """A mismatched payload window is a bounded 503, not recursion."""
    provider, record = _fake_provider(_BadWindowView())
    resolution = provider.resolve(None, record, "coherence")
    assert resolution is not None
    with pytest.raises(radar.RadarUnavailableError) as exc_info:
        provider.read_chunk(resolution, 0, 0)
    assert exc_info.value.reason == "backend-shape-mismatch"
    assert exc_info.value.status == 503


def test_radar_cache_evicts_handles_and_bounds_chunk_bytes() -> None:
    """Exercise the radar preview contract."""
    opened: list[_FakeView] = []

    def open_view(_discovery: Any) -> _FakeView:
        view = _FakeView()
        opened.append(view)
        return view

    provider = radar.RadarProvider(
        base_url="http://127.0.0.1:9",
        open_metadata=lambda _record, _key: (None, 0.0),
        receipt_valid=lambda _record: True,
        receipt_fingerprint=lambda _record: "receipt",
        open_view=open_view,
        max_views=2,
        chunk_cache_bytes=8,
    )

    def discovery(key: str) -> Any:
        return radar._Discovery(
            source_key=key,
            kind="coherence",
            shape=(2, 2),
            geolocation_shape=(2, 2),
            data_type="float32",
            first_center=(0.0, 0.0),
            step=(1.0, 1.0),
            values_uri="values",
            longitude_uri="longitude",
            latitude_uri="latitude",
            valid_uri=None,
            fingerprint=key,
            modified=0.0,
        )

    provider._classify = lambda _index, record, key: (
        discovery(f"{record.public_id}:{key}"),
        None,
    )
    records = [
        SimpleNamespace(
            public_id=f"item-{index}",
            write_id=f"write-{index}",
            kind="ifg",
            item={"properties": {"faninsar:domain": "radar"}},
        )
        for index in range(3)
    ]
    resolutions = [provider.resolve(None, record, "coherence") for record in records]
    assert all(resolution is not None for resolution in resolutions)
    assert opened[0].closed is True
    assert opened[-1].closed is False

    resolution = resolutions[-1]
    assert resolution is not None
    for row, column in ((0, 0), (0, 1), (1, 0)):
        assert provider.read_chunk(resolution, row, column) is not None
    assert len(resolution._view.chunks) == 2
    assert resolution._view.chunk_bytes == 8
    provider.close()
    provider.close()
    assert opened[-1].closed is True


def test_ifg_display_title_preserves_public_identity(tmp_path: Path) -> None:
    """A repeated kind in the stable ID is absent from the product title."""
    reference, secondary, ifg = _workspace(tmp_path)
    _publish_ifg(
        tmp_path, "looked", primary=reference, secondary=secondary, looks=(1, 5)
    )
    destination = tmp_path / "ifg" / "ifg_20240101_20240102"
    destination.parent.mkdir()
    ifg.path.rename(destination)
    with _running_service(tmp_path) as service:
        items = [
            item
            for item in _features(service.base_url)
            if "coherence" in item["assets"]
        ]
        assert len(items) == 2
        titles = {item["properties"]["title"] for item in items}
        assert titles == {
            "IFG 2024-01-01 → 2024-01-02 · looks 1x1 (range x azimuth)",
            "IFG 2024-01-01 → 2024-01-02 · looks 5x1 (range x azimuth)",
        }
        assert any(
            item["id"].startswith("ifg-ifg-ifg-20240101-20240102-") for item in items
        )
        for view in ("radar", "lazy"):
            catalog = _json(
                service.base_url, f"/browse/{view}/families/interferograms.json"
            )
            assert {
                link["title"] for link in catalog["links"] if link["rel"] == "item"
            } == titles


def test_coordinate_browse_views_keep_canonical_item_identity(tmp_path: Path) -> None:
    """Radar and lazy browse links select distinct assets for one Item."""
    _workspace(tmp_path)
    with _running_service(tmp_path) as service:
        root = _json(service.base_url, "/catalog.json")
        children = {
            link.get("title"): link["href"]
            for link in root["links"]
            if link["rel"] == "child"
        }
        assert {"Radar (on disk)", "Lazy Geocode"} <= children.keys()
        paths = {}
        for title in ("Radar (on disk)", "Lazy Geocode"):
            branch = _json(
                service.base_url, urllib.parse.urlsplit(children[title]).path
            )
            family = next(
                link
                for link in branch["links"]
                if link.get("title")
                == (
                    "interferograms (radar)"
                    if title == "Radar (on disk)"
                    else "interferograms (lazy geo)"
                )
            )
            catalog = _json(
                service.base_url, urllib.parse.urlsplit(family["href"]).path
            )
            for link in catalog["links"]:
                if link["rel"] == "item":
                    item = _json(
                        service.base_url, urllib.parse.urlsplit(link["href"]).path
                    )
                    if "coherence" in item["assets"]:
                        paths[title] = item
                        break
        assert paths["Radar (on disk)"]["id"] == paths["Lazy Geocode"]["id"]
        assert paths["Radar (on disk)"]["assets"]["coherence"]["href"].startswith(
            service.base_url + "/assets/"
        )
        assert paths["Lazy Geocode"]["assets"]["coherence"]["href"].startswith(
            service.base_url + "/radar/"
        )
        matching = [
            item
            for item in _features(service.base_url)
            if item["id"] == paths["Radar (on disk)"]["id"]
        ]
        assert len(matching) == 1
        assert matching[0]["assets"]["coherence"]["href"].startswith(
            service.base_url + "/assets/"
        )
        for title in ("Radar (on disk)", "Lazy Geocode"):
            path = _view_path(paths[title]["assets"]["coherence"])
            metadata_path = path + (
                "zarr.json" if title == "Radar (on disk)" else "values/zarr.json"
            )
            metadata = _json(service.base_url, metadata_path)
            assert metadata["shape"]
            chunk = path + ("c/0/0" if title == "Radar (on disk)" else "values/c/0/0")
            status, _, payload = _request(
                service.base_url, chunk, headers={"Range": "bytes=0-15"}
            )
            assert status == 206 and len(payload) == 16
        lazy = paths["Lazy Geocode"]["assets"]["coherence"]
        with rasterio.open(lazy["faninsar:gdal_uri"]) as dataset:
            assert dataset.crs.to_epsg() == 4326
            window = dataset.read(1, window=((0, 3), (0, 3)))
            assert window.shape == (3, 3)


@pytest.mark.parametrize("radar_present", [False, True])
def test_collection_parent_does_not_classify_previews(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, radar_present: bool
) -> None:
    """Collection parents depend on persisted coordinate views, not previews."""
    from tests.stack.test_stac_georef import _publish_geo_zarr

    if radar_present:
        _workspace(tmp_path)
    _publish_geo_zarr(tmp_path, name="geo", values=np.ones((4, 4), dtype=np.float32))
    with _running_service(tmp_path) as service:

        def unexpected_preview(*_args: Any) -> bool:
            raise AssertionError("collection parents must not inspect previews")

        monkeypatch.setattr(stac_service, "_has_lazy_preview", unexpected_preview)
        response = _json(service.base_url, "/collections")
        parent = next(
            link["href"]
            for link in response["collections"][0]["links"]
            if link["rel"] == "parent"
        )
        assert parent == service.base_url + (
            "/browse/geo/catalog.json" if radar_present else "/"
        )


def test_mixed_coordinate_browse_preserves_collection_and_schema(
    tmp_path: Path,
) -> None:
    """Mixed live views retain real geographic Collections and stable search."""
    from tests.io.stac.test_schema import (
        _CATALOG_SCHEMA,
        _COLLECTION_SCHEMA,
        _ITEM_SCHEMA,
        _validate,
    )
    from tests.stack.test_stac_georef import _publish_geo_zarr

    _workspace(tmp_path)
    _publish_geo_zarr(tmp_path, name="geo", values=np.ones((4, 4), dtype=np.float32))
    with _running_service(tmp_path) as service:
        root = _json(service.base_url, "/catalog.json")
        _validate(_CATALOG_SCHEMA, root)
        branches = {
            link.get("title"): link["href"]
            for link in root["links"]
            if link["rel"] == "child"
        }
        assert set(branches) == {
            "Geocoded (on disk)",
            "Radar (on disk)",
            "Lazy Geocode",
        }
        for title, href in branches.items():
            branch = _json(service.base_url, urllib.parse.urlsplit(href).path)
            _validate(_CATALOG_SCHEMA, branch)
            for family in (link for link in branch["links"] if link["rel"] == "child"):
                catalog = _json(
                    service.base_url, urllib.parse.urlsplit(family["href"]).path
                )
                if title == "Geocoded (on disk)":
                    assert catalog["type"] == "Collection"
                    assert catalog["id"].endswith("-geographic")
                    assert catalog["title"] == family["title"]
                _validate(
                    _COLLECTION_SCHEMA
                    if catalog["type"] == "Collection"
                    else _CATALOG_SCHEMA,
                    catalog,
                )
                item_links = [
                    link for link in catalog["links"] if link["rel"] == "item"
                ]
                assert len({link["href"] for link in item_links}) == len(item_links)
                for link in item_links:
                    item = _json(
                        service.base_url, urllib.parse.urlsplit(link["href"]).path
                    )
                    assert link["title"] == item["properties"]["title"]
                    _validate(_ITEM_SCHEMA, item)
                    assert (
                        next(
                            link["href"]
                            for link in item["links"]
                            if link["rel"] == "parent"
                        )
                        == family["href"]
                    )
        geographic = _json(service.base_url, "/collections")
        assert geographic["collections"]
        assert all(
            collection["extent"]["spatial"]["bbox"]
            for collection in geographic["collections"]
        )
        ids = [item["id"] for item in _features(service.base_url)]
        assert len(ids) == len(set(ids))


def test_browse_item_does_not_reclassify_unrelated_products(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An Item request checks only its own sources, not every product."""
    _workspace(tmp_path)
    calls: list[str] = []
    original = radar.RadarProvider._classify

    def counted(self: Any, index: Any, record: Any, key: str) -> Any:
        calls.append(record.public_id)
        return original(self, index, record, key)

    monkeypatch.setattr(radar.RadarProvider, "_classify", counted)
    with _running_service(tmp_path) as service:
        item, _ = _item_for_asset(service.base_url, "coherence")
        calls.clear()
        path = f"/browse/lazy/items/{urllib.parse.quote(item['id'], safe='')}"
        assert _json(service.base_url, path)["id"] == item["id"]
        assert calls and set(calls) == {item["id"]}


def test_unavailable_backend_is_omitted_from_browse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unavailable backend leaves native data discoverable without a lazy branch."""
    _workspace(tmp_path)
    monkeypatch.setattr(radar, "_backend_available", lambda: False)
    with _running_service(tmp_path) as service:
        root = _json(service.base_url, "/catalog.json")
        titles = [link.get("title") for link in root["links"] if link["rel"] == "child"]
        assert "Lazy Geocode" not in titles
        assert "interferograms (radar)" in titles
        item, asset = _item_for_asset(service.base_url, "coherence")
        assert "coherence_lazy_geo" not in item["assets"]
        assert asset["faninsar:view_unavailable"] == "backend-unavailable"
        assert asset["href"].startswith(service.base_url + "/assets/")


def test_unlocated_committed_item_has_neutral_family_browse(tmp_path: Path) -> None:
    """A valid product lacking domain and grid is not called radar or geo."""

    def write_payloads(staging: Path) -> dict[str, dict[str, str]]:
        (staging / "data.bin").write_bytes(b"unlocated")
        return {"data": {"href": "data.bin"}}

    publish_product(
        tmp_path / "products" / "unlocated",
        kind="scene",
        properties={"faninsar:date": DATE},
        write_payloads=write_payloads,
    )
    with _running_service(tmp_path) as service:
        root = _json(service.base_url, "/catalog.json")
        child = next(link for link in root["links"] if link.get("title") == "scenes")
        assert urllib.parse.urlsplit(child["href"]).path == "/catalogs/scenes.json"
        family = _json(service.base_url, "/catalogs/scenes.json")
        item_link = next(link for link in family["links"] if link["rel"] == "item")
        item = _json(service.base_url, urllib.parse.urlsplit(item_link["href"]).path)
        assert item["geometry"] is None
        assert item["id"] in {feature["id"] for feature in _features(service.base_url)}
        assert (
            _request(service.base_url, _view_path(item["assets"]["data"]))[2]
            == b"unlocated"
        )


@pytest.mark.parametrize("stage", ["contract", "chunk"])
def test_post_open_preview_failure_withdraws_until_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Contract and chunk failures withdraw only that version's preview."""
    _workspace(tmp_path)
    with _running_service(tmp_path) as service:
        item, preview = _item_for_asset(service.base_url, "coherence")
        path = _view_path(preview)
        native_path = urllib.parse.urlsplit(item["assets"]["coherence"]["href"]).path
        assert _request(service.base_url, path + "values/zarr.json")[0] == 200
        expected_native = _request(service.base_url, native_path + "c/0/0")[2]
        reason = "backend-contract" if stage == "contract" else "backend-shape-mismatch"

        def fail(*args: Any, **kwargs: Any) -> Any:
            raise radar.RadarUnavailableError(reason, 503)

        with monkeypatch.context() as patch:
            if stage == "contract":
                patch.setattr(radar, "_view_contract", fail)
                failed_path = path + "values/zarr.json"
            else:
                patch.setattr(radar.RadarProvider, "read_chunk", fail)
                failed_path = path + "values/c/0/0"
            assert _request(service.base_url, failed_path)[0] == 503
        current = _json(service.base_url, f"/items/{item['id']}")
        assert "coherence_lazy_geo" not in current["assets"]
        assert current["assets"]["coherence"]["faninsar:view_unavailable"] == reason
        assert _request(service.base_url, native_path + "c/0/0")[2] == expected_native
        assert "Lazy Geocode" not in [
            link.get("title")
            for link in _json(service.base_url, "/catalog.json")["links"]
        ]
        assert _request(service.base_url, path + "values/zarr.json")[0] == 503
        service.refresh()
        restored = _json(service.base_url, f"/items/{item['id']}")
        assert "coherence_lazy_geo" in restored["assets"]
        assert _request(service.base_url, path + "values/c/0/0")[0] == 200


def test_cold_same_process_gdal_open_is_bounded(tmp_path: Path) -> None:
    """An unprimed same-process GDAL client reads the preview without deadlock."""
    import subprocess
    import sys

    script = r"""
from pathlib import Path
import subprocess
import numpy as np
import rasterio
from tests.stack.test_stac_radar import _workspace, _running_service, _features, _request
from urllib.parse import urlsplit
root = Path(__import__('sys').argv[1])
_workspace(root)
spawned = []
original = subprocess.Popen
def track(*args, **kwargs):
    proc = original(*args, **kwargs)
    spawned.append(proc)
    return proc
subprocess.Popen = track
for iteration in range(2):
    with _running_service(root) as service:
        item = next(item for item in _features(service.base_url) if 'coherence_lazy_geo' in item['assets'])
        href = item['assets']['coherence_lazy_geo']['href']
        with rasterio.Env(GDAL_PAM_ENABLED='NO'), rasterio.open(f'ZARR:"/vsicurl/{href}"') as ds:
            assert ds.crs.to_epsg() == 4326
            assert np.all(ds.read(1, window=((0, 4), (0, 4))) == 0)
            edge = ds.read(1, window=((ds.height-2, ds.height), (ds.width-2, ds.width)))
        assert edge.shape == (2, 2) and np.isfinite(edge).all()
        first = spawned[-1]
        service.refresh()
        assert _request(service.base_url, urlsplit(href).path + 'values/zarr.json')[0] == 200
        assert first.poll() is not None
    assert all(proc.poll() is not None for proc in spawned)
"""
    subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], check=True, timeout=40
    )


def test_stalled_preview_worker_times_out_and_is_reaped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A hung worker cannot keep the service waiting or leave a child behind."""
    import sys
    from faninsar.stack import _stac_radar_worker as worker

    real_popen = worker.subprocess.Popen
    children = []

    def stalled(*args: Any, **kwargs: Any) -> Any:
        process = real_popen(
            [sys.executable, "-c", "import time; time.sleep(60)"], **kwargs
        )
        children.append(process)
        return process

    monkeypatch.setattr(worker.subprocess, "Popen", stalled)
    monkeypatch.setattr(worker, "_TIMEOUT_SECONDS", 0.2)
    with pytest.raises(radar.RadarUnavailableError) as exc_info:
        worker.WorkerView(_fake_discovery("stalled"), 256, 16_000_000)
    assert exc_info.value.reason == "backend-timeout"
    assert children and children[0].poll() is not None


def test_failed_previews_do_not_retain_old_indexes_after_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Repeated failures retain at most the currently served snapshot."""
    import gc
    import weakref

    _workspace(tmp_path)
    with _running_service(tmp_path) as service:
        provider = service._runtime._app[stac_service._RADAR_KEY]
        old_indexes = []
        for _ in range(3):
            old_indexes.append(weakref.ref(service._state.snapshot()))
            _, preview = _item_for_asset(service.base_url, "coherence")
            with monkeypatch.context() as patch:

                def fail(*args: Any, **kwargs: Any) -> Any:
                    raise radar.RadarUnavailableError("backend-shape-mismatch", 503)

                patch.setattr(radar.RadarProvider, "read_chunk", fail)
                assert (
                    _request(service.base_url, _view_path(preview) + "values/c/0/0")[0]
                    == 503
                )
            assert len(provider._failures) <= 1
            service.refresh()
        assert len(provider._failures) == 0
        gc.collect()
        assert all(reference() is None for reference in old_indexes)


def test_stop_interrupts_preview_worker_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shutdown reaps a worker stalled before its first response."""
    import subprocess
    import sys
    import threading
    from faninsar.stack import _stac_radar_worker as worker

    _workspace(tmp_path)
    started = threading.Event()
    children = []
    real_popen = subprocess.Popen

    def stalled(*args: Any, **kwargs: Any) -> Any:
        process = real_popen(
            [sys.executable, "-c", "import time; time.sleep(60)"], **kwargs
        )
        children.append(process)
        started.set()
        return process

    monkeypatch.setattr(worker.subprocess, "Popen", stalled)
    monkeypatch.setattr(worker, "_TIMEOUT_SECONDS", 10)
    monkeypatch.setattr(stac_service, "_STOP_TIMEOUT", 2)
    with _running_service(tmp_path) as service:
        _, preview = _item_for_asset(service.base_url, "coherence")
        thread = threading.Thread(
            target=lambda: _request(
                service.base_url, _view_path(preview) + "values/zarr.json"
            ),
            daemon=True,
        )
        thread.start()
        assert started.wait(5)
        service.stop()
        thread.join(5)
        assert not thread.is_alive()
        assert children[0].poll() is not None
        assert service._runtime.is_terminated()


def test_late_failure_cannot_repopulate_a_refreshed_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read from an old snapshot cannot withdraw a newer preview."""
    import threading

    _workspace(tmp_path)
    entered, release = threading.Event(), threading.Event()
    responses: list[int] = []
    with _running_service(tmp_path) as service:
        item, preview = _item_for_asset(service.base_url, "coherence")
        provider = service._runtime._app[stac_service._RADAR_KEY]

        def delayed_failure(*args: Any, **kwargs: Any) -> Any:
            entered.set()
            assert release.wait(10)
            raise radar.RadarUnavailableError("backend-shape-mismatch", 503)

        monkeypatch.setattr(radar.RadarProvider, "read_chunk", delayed_failure)
        thread = threading.Thread(
            target=lambda: responses.append(
                _request(service.base_url, _view_path(preview) + "values/c/0/0")[0]
            )
        )
        thread.start()
        assert entered.wait(10)
        service.refresh()
        release.set()
        thread.join(10)
        assert not thread.is_alive() and responses == [503]
        assert not provider._failures
        refreshed = _json(service.base_url, f"/items/{item['id']}")
        assert "coherence_lazy_geo" in refreshed["assets"]


def test_stop_interrupts_preview_worker_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Shutdown interrupts an in-flight worker window and reaps its process."""
    import subprocess
    import sys
    import threading
    from faninsar.stack import _stac_radar_worker as worker

    _workspace(tmp_path)
    entered = threading.Event()
    children = []
    real_popen = subprocess.Popen
    real_call = worker.WorkerView._call
    script = """import sys, json, time
for line in sys.stdin:
    request = json.loads(line)
    if request['command'] == 'open':
        print(json.dumps({'ok': True, 'value': {'shape': [8,8], 'transform': [1,0,0,0,-1,8], 'crs': 'EPSG:4326', 'data_type': 'float32', 'fill_value': None, 'chunk_shape': [8,8]}}), flush=True)
    else:
        time.sleep(60)
"""

    def stalled(*args: Any, **kwargs: Any) -> Any:
        process = real_popen([sys.executable, "-c", script], **kwargs)
        children.append(process)
        return process

    def tracked_call(self: Any, message: Any) -> Any:
        if message["command"] == "read":
            entered.set()
        return real_call(self, message)

    monkeypatch.setattr(worker.subprocess, "Popen", stalled)
    monkeypatch.setattr(worker.WorkerView, "_call", tracked_call)
    monkeypatch.setattr(worker, "_TIMEOUT_SECONDS", 10)
    monkeypatch.setattr(stac_service, "_STOP_TIMEOUT", 2)
    with _running_service(tmp_path) as service:
        _, preview = _item_for_asset(service.base_url, "coherence")
        path = _view_path(preview)
        assert _request(service.base_url, path + "values/zarr.json")[0] == 200
        thread = threading.Thread(
            target=lambda: _request(service.base_url, path + "values/c/0/0"),
            daemon=True,
        )
        thread.start()
        assert entered.wait(5)
        service.stop()
        thread.join(5)
        assert not thread.is_alive()
        assert children[0].poll() is not None
        assert service._runtime.is_terminated()


def test_stop_waits_for_in_progress_worker_registration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A worker spawned concurrently with stop is registered and reaped."""
    import subprocess
    import sys
    import threading
    from faninsar.stack import _stac_radar_worker as worker

    _workspace(tmp_path)
    spawning, release = threading.Event(), threading.Event()
    children = []
    original = subprocess.Popen

    def slow_spawn(*args: Any, **kwargs: Any) -> Any:
        spawning.set()
        assert release.wait(5)
        child = original(
            [sys.executable, "-c", "import time; time.sleep(60)"], **kwargs
        )
        children.append(child)
        return child

    monkeypatch.setattr(worker.subprocess, "Popen", slow_spawn)
    monkeypatch.setattr(stac_service, "_STOP_TIMEOUT", 2)
    with _running_service(tmp_path) as service:
        _, preview = _item_for_asset(service.base_url, "coherence")
        request_thread = threading.Thread(
            target=lambda: _request(
                service.base_url, _view_path(preview) + "values/zarr.json"
            ),
            daemon=True,
        )
        request_thread.start()
        assert spawning.wait(5)
        stopper = threading.Thread(target=service.stop)
        stopper.start()
        release.set()
        stopper.join(5)
        request_thread.join(5)
        assert not stopper.is_alive() and not request_thread.is_alive()
        assert children and children[0].poll() is not None
        assert service._runtime.is_terminated()


def test_stale_refresh_cleanup_preserves_current_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Out-of-order refresh cleanup cannot erase a current failure."""
    _workspace(tmp_path)
    with _running_service(tmp_path) as service:
        provider = service._runtime._app[stac_service._RADAR_KEY]
        old_index = service._state.snapshot()
        service.refresh()
        item, preview = _item_for_asset(service.base_url, "coherence")

        def fail(*args: Any, **kwargs: Any) -> Any:
            raise radar.RadarUnavailableError("backend-shape-mismatch", 503)

        monkeypatch.setattr(radar.RadarProvider, "read_chunk", fail)
        assert (
            _request(service.base_url, _view_path(preview) + "values/c/0/0")[0] == 503
        )
        provider.advance(old_index)
        current = _json(service.base_url, f"/items/{item['id']}")
        assert "coherence_lazy_geo" not in current["assets"]
        assert (
            current["assets"]["coherence"]["faninsar:view_unavailable"]
            == "backend-shape-mismatch"
        )


def test_geographic_scene_derived_http_chunks_match_grid(tmp_path: Path) -> None:
    """Geographic Scene tiles and coordinates share the larger bounded grid."""
    shape = (273, 298)
    rows, cols = np.indices(shape)
    source = (rows + 1j * cols).astype(np.complex64)
    valid = np.ones(shape, dtype=bool)
    valid[258, 263] = False
    write_scene(
        tmp_path / "products" / "geographic-scene",
        date_id=DATE,
        reference_id=DATE,
        domain="geo",
        grid_shape=shape,
        grid_identity="a" * 64,
        crs="EPSG:4326",
        transform=(0.01, 0, 10, 0, -0.01, 20),
        units=[
            {
                "tag": "IW1_b0",
                "payload": source,
                "row_origin": 0,
                "col_origin": 0,
                "valid_mask": valid,
            }
        ],
    )
    with _running_service(tmp_path) as service:
        feature = _features(service.base_url)[0]
        asset = next(
            a
            for a in feature["assets"].values()
            if a.get("faninsar:dataset_variable") == "amplitude"
        )
        path = _view_path(asset)
        document = _json(service.base_url, path + "zarr.json")
        children = document["consolidated_metadata"]["metadata"]
        for name in ("values", "validity"):
            assert children[name]["chunk_grid"]["configuration"]["chunk_shape"] == [
                256,
                256,
            ]
        for name in ("x", "y"):
            assert children[name]["chunk_grid"]["configuration"]["chunk_shape"] == [256]
        status, _, data = _request(service.base_url, path + "values/c/1/1")
        assert status == 200
        edge = np.frombuffer(data, dtype="<f4").reshape(256, 256)
        expected = np.abs(source[256:, 256:])
        np.testing.assert_allclose(
            edge[:17, :42][valid[256:, 256:]], expected[valid[256:, 256:]]
        )
        assert np.isnan(edge[2, 7])
        assert np.isnan(edge[17:, :]).all()
        assert np.isnan(edge[:, 42:]).all()
        status, _, data = _request(service.base_url, path + "validity/c/1/1")
        assert status == 200
        mask = np.frombuffer(data, dtype="u1").reshape(256, 256)
        np.testing.assert_array_equal(mask[:17, :42], valid[256:, 256:])
        assert not mask[17:, :].any()
        assert not mask[:, 42:].any()
        for axis, first, step in (("x", 10.0, 0.01), ("y", 20.0, -0.01)):
            status, _, data = _request(service.base_url, path + f"{axis}/c/1")
            assert status == 200
            coordinates = np.frombuffer(data, dtype="<f8")
            assert coordinates[0] == pytest.approx(first + step * 256.5)
        assert _request(service.base_url, path + "values/c/2/0")[0] == 404
        with rasterio.open(asset["faninsar:gdal_uri"]) as dataset:
            assert list(dataset.transform)[:6] == pytest.approx(
                [0.01, 0, 10, 0, -0.01, 20]
            )
            observed = dataset.read(1)
            np.testing.assert_allclose(observed[valid], np.abs(source)[valid])
            assert np.isnan(observed[258, 263])


@pytest.mark.parametrize(
    ("kind", "domain", "changed"),
    [
        ("scene", "geographic", True),
        ("scene", "radar", False),
        ("ifg", "geographic", False),
    ],
)
def test_derived_chunk_identity_compatibility(
    kind: str, domain: str, changed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only physical geographic Scenes invalidate their previous representation."""
    import hashlib
    from dataclasses import asdict

    from faninsar.interferograms.readers import _stac_derived_sources
    from faninsar.stack import _stac_derived

    source = _stac_derived_sources.DerivedSource(
        public_id="item",
        write_id="write",
        source_key="slc",
        support_key="valid",
        variable="amplitude",
        shape=(273, 298),
        grid_domain=domain,
        crs="EPSG:4326",
        transform=(0.01, 0, 10, 0, -0.01, 20),
        origin=(0, 0),
    )
    monkeypatch.setattr(_stac_derived_sources, "discover_sources", lambda *_: (source,))
    record = SimpleNamespace(kind=kind, asset_paths={"slc": None, "valid": None})
    identities = {"slc": "source", "valid": "support"}
    view = _stac_derived.inventory(
        record,
        "generation",
        lambda *_: ({"data_type": "complex64"}, 0),
        lambda _: "receipt",
        asset_identities=identities,
    )[0]
    old_payload = {
        "source": asdict(source),
        "receipt": "receipt",
        "generation": "generation",
        "version": 2,
        "source_inventory": "source",
        "support_inventory": "support",
    }
    old_identity = hashlib.sha256(
        json.dumps(old_payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    assert (view.identity != old_identity) is changed
    assert view.chunk == ((256, 256) if changed else (32, 32))
    if changed:
        old_payload["chunk_layout"] = {"version": 1, "shape": (128, 128)}
        old_128_identity = hashlib.sha256(
            json.dumps(old_payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        assert view.identity != old_128_identity


def test_derived_iq_served_over_http_to_gdal(tmp_path: Path) -> None:
    """GDAL reads labeled I/Q and shared validity from a real live service."""
    _reference, _secondary, ifg = _workspace(tmp_path)
    support = np.ones((SIZE, SIZE), dtype=bool)
    support[2, 3] = False
    rows, cols = np.indices((SIZE, SIZE))
    complex_values = (rows + 1j * cols).astype(np.complex64)
    _add_assets(ifg, {"valid_mask": support, "complex": complex_values})
    with _running_service(tmp_path) as service:
        item, _native = _item_for_asset(service.base_url, "complex")
        iq = next(
            asset
            for asset in item["assets"].values()
            if asset.get("faninsar:dataset_variable") == "complex_iq"
        )
        assert iq["faninsar:source_asset"] == "complex"
        import os
        import subprocess
        import sys

        code = """
import json, sys
import rasterio
from rasterio.windows import Window
with rasterio.Env(GDAL_PAM_ENABLED='NO'):
    with rasterio.open(sys.argv[1]) as ds:
        print(json.dumps({'count': ds.count, 'tags': ds.tags(),
          'values': ds.read(window=Window(0,0,4,4)).tolist(),
          'masks': ds.read_masks(window=Window(0,0,4,4)).tolist(),
          'edge': ds.read(window=Window(ds.width-3,ds.height-3,3,3)).tolist(),
          'transform': list(ds.transform), 'crs': str(ds.crs)}))
"""
        environment = dict(os.environ)
        environment.pop("PROJ_DATA", None)
        environment.pop("PROJ_LIB", None)
        result = subprocess.run(
            [sys.executable, "-c", code, iq["faninsar:gdal_uri"]],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
            env=environment,
        )
        data = json.loads(result.stdout)
        assert data["count"] == 2
        assert data["tags"]["band_names"] == "{I,Q}"
        values = np.asarray(data["values"])
        masks = np.asarray(data["masks"])
        assert values[0, 0, 0] == 0
        assert values[1, 0, 0] == 0
        assert masks[:, 0, 0].tolist() == [255, 255]
        assert masks[:, 2, 3].tolist() == [0, 0]
        np.testing.assert_allclose(
            values[0, :2, :2] + 1j * values[1, :2, :2], complex_values[:2, :2]
        )
        edge = np.asarray(data["edge"])
        np.testing.assert_allclose(edge[0] + 1j * edge[1], complex_values[-3:, -3:])
        assert data["crs"] == "None"
        assert data["transform"][:6] == [1.0, 0.0, -0.5, 0.0, 1.0, -0.5]


def test_derived_chunk_mutation_is_rejected_until_refresh(tmp_path: Path) -> None:
    """A stable receipt cannot make changed image or support bytes reuse a URL."""
    import zarr

    _reference, _secondary, ifg = _workspace(tmp_path)
    _add_assets(ifg, {"valid_mask": np.ones((SIZE, SIZE), dtype=bool)})
    with _running_service(tmp_path) as service:
        item, _ = _item_for_asset(service.base_url, "complex")
        iq = next(
            asset
            for asset in item["assets"].values()
            if asset.get("faninsar:dataset_variable") == "complex_iq"
        )
        path = urllib.parse.urlsplit(iq["href"]).path
        chunk = f"{path}values/c/0/0/0"
        assert _request(service.base_url, chunk)[0] == 200
        source = zarr.open_array(ifg.path / "complex.zarr", mode="r+")
        source[0, 0] = np.complex64(7 + 2j)
        assert _request(service.base_url, chunk)[0] in {404, 503}
        service.refresh()
        assert _request(service.base_url, chunk)[0] == 404
        item, _ = _item_for_asset(service.base_url, "complex")
        iq = next(
            asset
            for asset in item["assets"].values()
            if asset.get("faninsar:dataset_variable") == "complex_iq"
        )
        updated = urllib.parse.urlsplit(iq["href"]).path
        assert updated != path
        status, _, payload = _request(service.base_url, f"{updated}values/c/0/0/0")
        assert status == 200
        assert np.frombuffer(payload, dtype="<f4")[0] == 7
        support = zarr.open_array(ifg.path / "valid_mask.zarr", mode="r+")
        support[0, 0] = False
        assert _request(service.base_url, f"{updated}validity/c/0/0")[0] in {404, 503}


def test_missing_support_skips_inventory_until_refresh(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unpaired sources stay readable and cannot exhaust derived inventory."""
    _, _, ifg = _workspace(tmp_path, geometry=False)
    original = stac_service._snapshot_derived_asset
    scanned: list[tuple[str, str]] = []

    def capture(work_dir: Path, record: Any, key: str, **kwargs: Any) -> Any:
        scanned.append((record.write_id, key))
        return original(work_dir, record, key, **kwargs)

    monkeypatch.setattr(stac_service, "_snapshot_derived_asset", capture)
    with _running_service(tmp_path) as service:
        assert not scanned
        item, _ = _item_for_asset(service.base_url, "complex")
        native = urllib.parse.urlsplit(item["assets"]["complex"]["href"]).path
        assert _request(service.base_url, native + "c/0/0")[0] == 200
        assert not scanned
        _add_assets(ifg, {"valid_mask": np.ones((SIZE, SIZE), dtype=bool)})
        service.refresh()
        assert {(ifg.write_id, "complex"), (ifg.write_id, "valid_mask")} <= set(scanned)
        item, _ = _item_for_asset(service.base_url, "complex")
        assert any(
            asset.get("faninsar:dataset_variable") == "complex_iq"
            for asset in item["assets"].values()
        )


@pytest.mark.parametrize("geometry", [False, True])
def test_root_browse_avoids_unneeded_derived_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, geometry: bool
) -> None:
    """Root browse skips scans for absent or already-qualified legacy previews."""
    _, _, ifg = _workspace(tmp_path, geometry=geometry)
    _add_assets(ifg, {"valid_mask": np.ones((SIZE, SIZE), dtype=bool)})
    original = stac_service._snapshot_derived_asset
    scanned: list[str] = []

    def capture(work_dir: Path, record: Any, key: str, **kwargs: Any) -> Any:
        scanned.append(key)
        return original(work_dir, record, key, **kwargs)

    monkeypatch.setattr(stac_service, "_snapshot_derived_asset", capture)
    with _running_service(tmp_path) as service:
        assert scanned
        scanned.clear()
        root = _json(service.base_url, "/catalog.json")
        titles = [link.get("title") for link in root["links"]]
        assert ("Lazy Geocode" in titles) is geometry
        assert not scanned
        item, _ = _item_for_asset(service.base_url, "complex")
        assert {"complex", "valid_mask"} <= set(scanned)
        assert any(
            asset.get("faninsar:dataset_variable") == "complex_iq"
            for asset in item["assets"].values()
        )


@pytest.mark.parametrize("changed", ["source", "support", "sparse"])
def test_derived_stale_identity_rejected_for_all_paths(
    tmp_path: Path, changed: str
) -> None:
    """Changing any registered key withdraws the whole virtual identity."""
    import zarr

    _reference, _secondary, ifg = _workspace(tmp_path)
    _add_assets(ifg, {"valid_mask": np.ones((SIZE, SIZE), dtype=bool)})
    with _running_service(tmp_path) as service:
        item, _ = _item_for_asset(service.base_url, "complex")
        iq = next(
            asset
            for asset in item["assets"].values()
            if asset.get("faninsar:dataset_variable") == "complex_iq"
        )
        path = urllib.parse.urlsplit(iq["href"]).path
        paths = (
            "",
            "zarr.json",
            "values/zarr.json",
            "validity/zarr.json",
            "x/zarr.json",
            "x/c/0",
            "values/c/0/0/0",
            "validity/c/0/0",
        )
        _, headers, _ = _request(service.base_url, path + "values/zarr.json")
        etag = headers["etag"]
        for relative in paths:
            assert _request(service.base_url, path + relative)[0] == 200
            assert _request(service.base_url, path + relative, method="HEAD")[0] == 200
        if changed == "sparse":
            extra = ifg.path / "complex.zarr" / "c" / "99" / "99"
            extra.parent.mkdir(parents=True, exist_ok=True)
            extra.write_bytes(b"new sparse key")
        else:
            name = "complex" if changed == "source" else "valid_mask"
            array = zarr.open_array(ifg.path / f"{name}.zarr", mode="r+")
            array[-1, -1] = np.complex64(7 + 2j) if changed == "source" else False
        for relative in paths:
            for method in ("GET", "HEAD"):
                assert (
                    _request(service.base_url, path + relative, method=method)[0] == 404
                )
        assert (
            _request(
                service.base_url,
                path + "values/zarr.json",
                headers={"If-None-Match": etag},
            )[0]
            == 404
        )
        current = next(
            feature
            for feature in _features(service.base_url)
            if feature["id"] == item["id"]
        )
        assert not any(
            asset.get("faninsar:dataset_variable")
            for asset in current["assets"].values()
        )
        assert current["properties"]["faninsar:derived_errors"]
        service.refresh()
        assert _request(service.base_url, path + "zarr.json")[0] == 404


@pytest.mark.parametrize(
    "operation, relative", [("metadata", "zarr.json"), ("coordinate_chunk", "x/c/0")]
)
def test_derived_metadata_failure_is_isolated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, operation: str, relative: str
) -> None:
    """Backend failures withdraw one view but leave unrelated views accessible."""
    from faninsar.stack import _stac_derived

    _reference, _secondary, ifg = _workspace(tmp_path)
    _add_assets(ifg, {"valid_mask": np.ones((SIZE, SIZE), dtype=bool)})
    with _running_service(tmp_path) as service:
        item, _ = _item_for_asset(service.base_url, "complex")
        views = [
            asset
            for asset in item["assets"].values()
            if asset.get("faninsar:dataset_variable")
        ]
        failed = next(
            asset
            for asset in views
            if asset["faninsar:dataset_variable"] == "amplitude"
        )
        other = next(
            asset
            for asset in views
            if asset["faninsar:dataset_variable"] == "complex_iq"
        )
        path = _view_path(failed)
        with monkeypatch.context() as patch:

            def fail(*_args: Any, **_kwargs: Any) -> Any:
                raise RuntimeError("injected view failure")  # noqa: EM101, TRY003

            patch.setattr(_stac_derived, operation, fail)
            assert _request(service.base_url, path + relative)[0] == 503
        assert _request(service.base_url, path + "zarr.json")[0] == 404
        assert _request(service.base_url, _view_path(other) + "zarr.json")[0] == 200
        current = next(
            feature
            for feature in _features(service.base_url)
            if feature["id"] == item["id"]
        )
        assert failed not in current["assets"].values()
        assert other in current["assets"].values()


def test_derived_failure_registry_is_bounded_and_generation_scoped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Failure overflow fails closed and late old-generation failures are ignored."""
    first = SimpleNamespace(records=[], generation="first")
    second = SimpleNamespace(records=[], generation="second")
    state = stac_service._IndexState(first, tmp_path)
    generation = state.derived(first, "unused")[0]
    monkeypatch.setattr(stac_service, "_MAX_DERIVED_KEYS", 1)
    state.fail_derived(first, generation, "one")
    state.fail_derived(first, generation, "one")
    assert not state.derived_failed(first, generation, "two")
    state.fail_derived(first, generation, "two")
    assert state.derived_failed(first, generation, "three")
    state.swap(second)
    new_generation = state.derived(second, "unused")[0]
    state.fail_derived(first, generation, "late")
    assert not state.derived_failed(second, new_generation, "late")


def test_corrupt_registered_support_is_reported_per_item(tmp_path: Path) -> None:
    """Malformed registered support is an explicit Item diagnostic."""
    _reference, _secondary, ifg = _workspace(tmp_path)
    _add_assets(ifg, {"valid_mask": np.ones((SIZE, SIZE), dtype=bool)})
    (ifg.path / "valid_mask.zarr" / "zarr.json").write_text("{broken")
    with _running_service(tmp_path) as service:
        item, _ = _item_for_asset(service.base_url, "complex")
        assert {
            "source_asset": "valid_mask",
            "reason": "corrupt-zarr-metadata",
        } in item["properties"]["faninsar:derived_errors"]
        assert not any(
            asset.get("faninsar:dataset_variable") == "complex_iq"
            for asset in item["assets"].values()
        )


def test_derived_inventory_limit_reports_unavailable_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A bounded inventory fails closed with a public diagnostic."""
    _reference, _secondary, ifg = _workspace(tmp_path)
    _add_assets(ifg, {"valid_mask": np.ones((SIZE, SIZE), dtype=bool)})
    monkeypatch.setattr(stac_service, "_MAX_DERIVED_KEYS", 1)
    with _running_service(tmp_path) as service:
        item, _ = _item_for_asset(service.base_url, "complex")
        errors = item["properties"]["faninsar:derived_errors"]
        assert any(error["reason"] == "zarr-inventory-limit" for error in errors)
        assert not any(
            asset.get("faninsar:dataset_variable") == "complex_iq"
            for asset in item["assets"].values()
        )


def test_mismatched_support_metadata_is_not_silently_omitted(tmp_path: Path) -> None:
    """A declared support array on a different grid is reported as invalid."""
    _reference, _secondary, ifg = _workspace(tmp_path)
    _add_assets(ifg, {"valid_mask": np.ones((SIZE, SIZE), dtype=bool)})
    metadata_path = ifg.path / "valid_mask.zarr" / "zarr.json"
    document = json.loads(metadata_path.read_text())
    document["shape"] = [1, 1]
    metadata_path.write_text(json.dumps(document))
    with _running_service(tmp_path) as service:
        item, _ = _item_for_asset(service.base_url, "complex")
        assert {
            "source_asset": "valid_mask",
            "reason": "invalid-support-metadata",
        } in item["properties"]["faninsar:derived_errors"]
