"""Collection browser page-size behavior over the HTTP service."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pytest

from faninsar.stack import _stac_service
from tests.stack.test_stac_georef import _json, _publish_geo_zarr, _request
from tests.stack.test_stac_service import _request as _request_with_body


def _path(href: str) -> str:
    parsed = urlsplit(href)
    return parsed.path + (f"?{parsed.query}" if parsed.query else "")


@pytest.mark.parametrize("size", [0, -1, True, 1.5, "ALL", "100", None])
def test_invalid_page_size_fails_before_binding(
    tmp_path: Path, size: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invalid configuration does not reserve or bind an endpoint."""

    def unexpected(*args):
        raise AssertionError("socket should not be bound")

    monkeypatch.setattr(_stac_service, "_bind_socket", unexpected)
    with pytest.raises(ValueError, match="page_size"):
        _stac_service.start_stac_service(tmp_path, port=0, page_size=size)


@pytest.mark.parametrize("size", [1001, "all"])
def test_large_collection_browse_uses_scoped_cursor_and_preserves_search(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, size: int | str
) -> None:
    """A large page and cursor do not alter the public search limit."""
    _publish_geo_zarr(tmp_path, name="one", values=np.ones((2, 2), dtype=np.float32))
    with _stac_service.start_stac_service(
        tmp_path, port=0, page_size=size, persist_catalog=False
    ) as service:
        original = service._state.snapshot()
        record = original.records[0]
        records = tuple(replace(record, public_id=f"scene-{n:04}") for n in range(1002))
        collection = replace(
            original.collections[0], item_ids=tuple(r.public_id for r in records)
        )
        expanded = replace(
            original,
            records=records,
            collections=(collection,),
            generation="browser-test-generation",
        )
        service._state._index = expanded
        seen_indexes = []

        def render(_request, entry, _path, **kwargs):
            seen_indexes.append(kwargs.get("index"))
            return {"id": entry.public_id, "collection": entry.collection_id}

        monkeypatch.setattr(_stac_service, "_render_http_item", render)
        collections = _json(service.base_url, "/collections")["collections"]
        href = next(
            link["href"] for link in collections[0]["links"] if link["rel"] == "items"
        )
        first = _json(service.base_url, _path(href))
        if size == 1001:
            assert first["numberMatched"] == 1002
        else:
            assert "numberMatched" not in first
        assert len(first["features"]) == (1001 if size == 1001 else 1002)
        assert all(index is expanded for index in seen_indexes)
        assert {feature["collection"] for feature in first["features"]} == {
            collection.collection_id
        }
        next_links = [link for link in first["links"] if link["rel"] == "next"]
        if size == 1001:
            assert len(next_links) == 1
            second = _json(service.base_url, _path(next_links[0]["href"]))
            assert len(second["features"]) == 1
            assert "numberMatched" not in second
            assert not any(link["rel"] == "next" for link in second["links"])
            assert (
                len(
                    {
                        feature["id"]
                        for feature in first["features"] + second["features"]
                    }
                )
                == 1002
            )
            service._state._index = replace(expanded, generation="new-generation")
            assert _request(service.base_url, _path(next_links[0]["href"]))[0] == 400
        else:
            assert next_links == []
        assert len(_json(service.base_url, "/search?limit=1001")["features"]) == 1000
        assert len(_json(service.base_url, "/search")["features"]) == 10
        status, _, payload = _request_with_body(
            service.base_url,
            "/search",
            method="POST",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"limit": 1001}).encode(),
        )
        assert status == 200 and len(json.loads(payload)["features"]) == 1000
        if size == 1001:
            starting_index = service._state.snapshot()
            changed = replace(starting_index, generation="changed-during-render")

            def change_during_render(_request, entry, _path, **kwargs):
                service._state._index = changed
                return {"id": entry.public_id, "collection": entry.collection_id}

            monkeypatch.setattr(
                _stac_service, "_render_http_item", change_during_render
            )
            assert _request(service.base_url, _path(href))[0] == 409


@pytest.mark.parametrize("page_size", [25, "all"])
def test_all_browse_renders_real_items(tmp_path: Path, page_size: int | str) -> None:
    """Unbounded browsing uses the same enriched Items as the normal API."""
    for name in ("one", "two"):
        _publish_geo_zarr(tmp_path, name=name, values=np.ones((2, 2), dtype=np.float32))
    with _stac_service.start_stac_service(
        tmp_path, port=0, page_size=page_size, persist_catalog=False
    ) as service:
        collection = _json(service.base_url, "/collections")["collections"][0]
        href = next(
            link["href"] for link in collection["links"] if link["rel"] == "items"
        )
        page = _json(service.base_url, _path(href))
        assert len(page["features"]) == 2
        assert page["numberReturned"] == 2
        assert "numberMatched" not in page
        assert not any(link["rel"] == "next" for link in page["links"])
        for feature in page["features"]:
            detail = _json(service.base_url, f"/items/{feature['id']}")
            assert detail == feature


def test_reuse_preserves_original_page_size(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A second start cannot silently alter a live service's browser size."""
    _publish_geo_zarr(tmp_path, name="one", values=np.ones((2, 2), dtype=np.float32))
    with _stac_service.start_stac_service(
        tmp_path, port=0, page_size=7, persist_catalog=False
    ) as service:
        same = _stac_service.start_stac_service(
            tmp_path, port=service.port, page_size="all", persist_catalog=False
        )
        assert same is service
        assert "original page_size=7" in caplog.text
        collection = _json(service.base_url, "/collections")["collections"][0]
        href = next(
            link["href"] for link in collection["links"] if link["rel"] == "items"
        )
        assert "limit=7" in href
