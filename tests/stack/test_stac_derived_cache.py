"""HTTP cache qualification for geographic Scene derived rasters."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pytest

from faninsar.io.storage.scene_store import write_scene
from faninsar.stack import _stac_derived, _stac_service
from tests.stack.test_stac_georef import _request


def _scene(work_dir: Path):
    values = (np.arange(128 * 128).reshape(128, 128) + 2j).astype(np.complex64)
    return write_scene(
        work_dir / "coreg" / "20240101",
        date_id="20240101",
        reference_id="20240101",
        domain="geo",
        grid_shape=values.shape,
        grid_identity="a" * 64,
        crs="EPSG:4326",
        transform=(0.001, 0, 10, 0, -0.001, 20),
        units=[
            {
                "tag": "f0_IW1_b0",
                "payload": values,
                "row_origin": 0,
                "col_origin": 0,
                "valid_mask": np.ones(values.shape, dtype=bool),
                "burst_id": "IW1-100",
            }
        ],
    )


def _variable_path(base_url: str, variable: str = "amplitude") -> str:
    status, _, body = _request(base_url, "/search")
    assert status == 200
    item = json.loads(body)["features"][0]
    return urlsplit(item["assets"][f"f0_IW1_b0.{variable}"]["href"]).path


def test_geographic_scene_cache_coalesces_and_refreshes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Same chunks are computed once until the service generation changes."""
    _scene(tmp_path)
    calls = []
    guard = threading.Lock()
    original = _stac_derived.read_chunk

    def counted(*args):
        with guard:
            calls.append(args[2])
        time.sleep(0.05)
        return original(*args)

    monkeypatch.setattr(_stac_derived, "read_chunk", counted)
    with _stac_service.start_stac_service(
        tmp_path, port=0, persist_catalog=False
    ) as service:
        path = _variable_path(service.base_url) + "values/c/0/0"
        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(
                pool.map(lambda _: _request(service.base_url, path), range(8))
            )
        assert all(result[0] == 200 for result in results)
        assert len({result[2] for result in results}) == 1
        assert len(calls) == 1
        status, headers, payload = _request(
            service.base_url, path, headers={"Range": "bytes=0-7"}
        )
        assert status == 206 and payload == results[0][2][:8]
        assert headers["content-range"].startswith("bytes 0-7/")
        assert _request(service.base_url, path, method="HEAD")[0] == 200
        assert len(calls) == 1
        service.refresh()
        assert not service._state._derived_chunks
        assert _request(service.base_url, path)[0] == 404
        refreshed = _variable_path(service.base_url) + "values/c/0/0"
        assert _request(service.base_url, refreshed)[0] == 200
        assert len(calls) == 2
        index = service._state.snapshot()
        record = index.records[0]
        generation = service._state.derived(index, record.public_id)[0]
    assert not service._state._derived_chunks
    service._state.cache_derived(index, generation, ("late", "values/c/0/0"), b"x")
    assert not service._state._derived_chunks


@pytest.mark.parametrize("asset", ["f0_IW1_b0", "f0_IW1_b0.valid"])
def test_cached_chunk_does_not_survive_source_mutation(
    tmp_path: Path, asset: str
) -> None:
    """Cached bytes cannot bypass validation of either source or support."""
    scene = _scene(tmp_path)
    with _stac_service.start_stac_service(
        tmp_path, port=0, persist_catalog=False
    ) as service:
        path = _variable_path(service.base_url) + "values/c/0/0"
        assert _request(service.base_url, path)[0] == 200
        assert service._state._derived_chunks
        item = json.loads((scene.root / "item.json").read_text())
        root = scene.root / item["assets"][asset]["href"]
        chunk = next(path for path in (root / "c").rglob("*") if path.is_file())
        chunk.write_bytes(chunk.read_bytes() + b"changed")
        assert _request(service.base_url, path)[0] == 404


def test_cache_is_bounded_and_keeps_variables_distinct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Eviction cannot make one scientific variable serve another's bytes."""
    _scene(tmp_path)
    monkeypatch.setattr(_stac_service, "_DERIVED_CACHE_ENTRIES", 1)
    calls = []
    original = _stac_derived.read_chunk

    def counted(*args):
        calls.append(args[1].source.variable)
        return original(*args)

    monkeypatch.setattr(_stac_derived, "read_chunk", counted)
    with _stac_service.start_stac_service(
        tmp_path, port=0, persist_catalog=False
    ) as service:
        amplitude = _variable_path(service.base_url) + "values/c/0/0"
        intensity = _variable_path(service.base_url, "intensity") + "values/c/0/0"
        first = _request(service.base_url, amplitude)
        second = _request(service.base_url, intensity)
        third = _request(service.base_url, amplitude)
        assert first[0] == second[0] == third[0] == 200
        assert first[2] != second[2]
        assert first[2] == third[2]
        assert calls == ["amplitude", "intensity", "amplitude"]
        assert len(service._state._derived_chunks) == 1
        assert service._state._derived_chunk_bytes <= _stac_service._DERIVED_CACHE_BYTES
