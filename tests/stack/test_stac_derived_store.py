"""Tests for bounded, capability-backed Zarr source reads."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import zarr

from faninsar.stack._stac_derived_store import CapabilityStore


def test_window_reads_only_needed_registered_keys(tmp_path):
    """Zarr decoding receives only keys authorized by the callback."""
    source = zarr.open_array(
        tmp_path / "array",
        mode="w",
        shape=(8, 8),
        chunks=(2, 2),
        dtype="float32",
        zarr_format=3,
    )
    source[:] = np.arange(64, dtype="float32").reshape(8, 8)
    keys = []

    def read(key):
        keys.append(key)
        path = tmp_path / "array" / key
        return path.read_bytes() if path.is_file() else None

    array = zarr.open_array(CapabilityStore(read), mode="r")
    np.testing.assert_array_equal(
        array[2:4, 4:6], np.arange(64).reshape(8, 8)[2:4, 4:6]
    )
    assert "c/1/2" in keys
    assert [key for key in keys if key.startswith("c/")] == ["c/1/2"]


def test_callback_failure_is_not_silent():
    """A stale or unauthorized source cannot become an empty Zarr chunk."""

    def read(key):
        raise PermissionError("stale")

    with pytest.raises(PermissionError, match="stale"):
        zarr.open_array(CapabilityStore(read), mode="r")


def test_receipt_bound_reads_reject_replacement_and_symlinks(tmp_path):
    """Source keys cannot outlive their registered receipt or escape its root."""
    import json
    from types import SimpleNamespace

    from faninsar.stack import _stac_service as service

    product = tmp_path / "product"
    product.mkdir()
    (product / "data").mkdir()
    (product / "data" / "zarr.json").write_text("{}")
    item = product / "item.json"
    snapshot = {
        "properties": {"faninsar:write_id": "one"},
        "assets": {"slc": {"href": "data"}},
    }
    item.write_text(json.dumps(snapshot))
    record = SimpleNamespace(
        source_item_path=item,
        asset_paths={"slc": "data"},
        write_id="one",
        item=snapshot,
    )
    receipt = service._derived_receipt_fingerprint(tmp_path, record)
    assert receipt
    assert (
        service._read_derived_source_key(tmp_path, record, "slc", "zarr.json", receipt)
        == b"{}"
    )
    assert (
        service._read_derived_source_key(tmp_path, record, "slc", "c/0/0", receipt)
        is None
    )
    (product / "data" / "link").symlink_to(item)
    with pytest.raises((OSError, service._UnsafeAssetPathError)):
        service._read_derived_source_key(tmp_path, record, "slc", "link", receipt)
    item.write_text(
        json.dumps({"properties": {"faninsar:write_id": "one"}, "changed": True})
    )
    with pytest.raises(service._UnsafeAssetPathError, match="stale"):
        service._read_derived_source_key(tmp_path, record, "slc", "zarr.json", receipt)


def test_snapshot_rejects_added_sparse_chunk_and_in_place_change(tmp_path):
    """Missing keys and existing files are pinned before the first read."""
    import json
    from types import SimpleNamespace

    from faninsar.stack import _stac_service as service

    product = tmp_path / "product"
    product.mkdir()
    root = product / "array"
    root.mkdir()
    (root / "zarr.json").write_text("{}")
    receipt_path = product / "item.json"
    item = {
        "properties": {"faninsar:write_id": "one"},
        "assets": {"slc": {"href": "array"}},
    }
    receipt_path.write_text(json.dumps(item))
    record = SimpleNamespace(
        source_item_path=receipt_path,
        asset_paths={"slc": "array"},
        write_id="one",
        item=item,
    )
    receipt = service._derived_receipt_fingerprint(tmp_path, record)
    snapshot = service._snapshot_derived_asset(tmp_path, record, "slc")
    assert (
        service._read_derived_source_key(
            tmp_path, record, "slc", "c/0/0", receipt, snapshot
        )
        is None
    )
    (root / "c" / "0").mkdir(parents=True)
    (root / "c" / "0" / "0").write_bytes(b"new")
    with pytest.raises(service._UnsafeAssetPathError, match="stale"):
        service._read_derived_source_key(
            tmp_path, record, "slc", "c/0/0", receipt, snapshot
        )
    (root / "zarr.json").write_text("changed")
    with pytest.raises(service._UnsafeAssetPathError, match="stale"):
        service._read_derived_source_key(
            tmp_path, record, "slc", "zarr.json", receipt, snapshot
        )


def test_snapshot_walk_pins_each_directory_once_and_rejects_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nested inventories reuse pinned parents and reject unsafe entries."""
    import json
    from types import SimpleNamespace

    from faninsar.stack import _stac_service as service

    product = tmp_path / "product"
    leaf = product / "array" / "c" / "0" / "1"
    leaf.mkdir(parents=True)
    (leaf / "0").write_bytes(b"chunk")
    item = {"properties": {"faninsar:write_id": "one"}, "assets": {}}
    receipt = product / "item.json"
    receipt.write_text(json.dumps(item))
    record = SimpleNamespace(
        source_item_path=receipt,
        asset_paths={"slc": "array"},
        write_id="one",
        item=item,
    )
    original = service._open_at
    opened = []

    def counting_open(
        parent_fd: int, name: str, *, directory: bool | None
    ) -> tuple[int, os.stat_result]:
        if directory is True:
            opened.append(name)
        return original(parent_fd, name, directory=directory)

    monkeypatch.setattr(service, "_open_at", counting_open)
    snapshot = service._snapshot_derived_asset(tmp_path, record, "slc")
    assert "c/0/1/0" in snapshot.keys
    assert opened.count("c") == 1
    assert opened.count("1") == 1
    (leaf / "unsafe").symlink_to(receipt)
    with pytest.raises(service._UnsafeAssetPathError):
        service._snapshot_derived_asset(tmp_path, record, "slc")


def test_capture_rejects_receipt_change_during_metadata_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A changed receipt invalidates every captured asset for that product."""
    import json

    from faninsar.io.stac.index import build_index
    from faninsar.stack import _stac_service as service
    from tests.stack.test_stac_radar import SIZE, _add_assets, _workspace

    _, _, ifg = _workspace(tmp_path)
    _add_assets(ifg, {"valid_mask": np.ones((SIZE, SIZE), dtype=bool)})
    index = build_index(tmp_path)
    target = next(record for record in index.records if record.write_id == ifg.write_id)
    original = service._read_capture_metadata
    mutated = False

    def alter_receipt(work_dir, product_fd, record, asset_key, snapshot):
        nonlocal mutated
        result = original(work_dir, product_fd, record, asset_key, snapshot)
        if record.write_id == ifg.write_id and not mutated:
            item_path = ifg.path / "item.json"
            receipt = json.loads(item_path.read_text())
            receipt["properties"]["faninsar:test_change"] = True
            item_path.write_text(json.dumps(receipt))
            mutated = True
        return result

    monkeypatch.setattr(service, "_read_capture_metadata", alter_receipt)
    state = service._IndexState(index, tmp_path)
    _, assets, errors = state.derived(index, target.public_id)
    assert mutated
    assert assets == {}
    assert {entry["source_asset"] for entry in errors} == {"complex", "valid_mask"}


@pytest.mark.parametrize("replacement", ["rewrite", "symlink"])
def test_capture_rejects_metadata_replaced_after_inventory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, replacement: str
) -> None:
    """A pinned Zarr metadata identity cannot be substituted during capture."""
    from faninsar.io.stac.index import build_index
    from faninsar.stack import _stac_service as service
    from tests.stack.test_stac_radar import SIZE, _add_assets, _workspace

    _, _, ifg = _workspace(tmp_path)
    _add_assets(ifg, {"valid_mask": np.ones((SIZE, SIZE), dtype=bool)})
    index = build_index(tmp_path)
    target = next(record for record in index.records if record.write_id == ifg.write_id)
    original = service._read_capture_metadata
    mutated = False

    def replace_metadata(work_dir, product_fd, record, asset_key, snapshot):
        nonlocal mutated
        if record.write_id == ifg.write_id and asset_key == "complex" and not mutated:
            path = ifg.path / "complex.zarr" / "zarr.json"
            if replacement == "symlink":
                path.unlink()
                path.symlink_to(ifg.path / "item.json")
            else:
                path.write_text("{}")
            mutated = True
        return original(work_dir, product_fd, record, asset_key, snapshot)

    monkeypatch.setattr(service, "_read_capture_metadata", replace_metadata)
    state = service._IndexState(index, tmp_path)
    _, assets, errors = state.derived(index, target.public_id)
    assert mutated
    assert "complex" not in assets
    assert any(entry["source_asset"] == "complex" for entry in errors)


def test_capture_skips_receipts_when_inventory_is_exhausted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An exhausted generation reports limits without opening product receipts."""
    from faninsar.io.stac.index import build_index
    from faninsar.stack import _stac_service as service
    from tests.stack.test_stac_radar import SIZE, _add_assets, _workspace

    _, _, ifg = _workspace(tmp_path)
    _add_assets(ifg, {"valid_mask": np.ones((SIZE, SIZE), dtype=bool)})
    index = build_index(tmp_path)
    target = next(record for record in index.records if record.write_id == ifg.write_id)
    monkeypatch.setattr(service, "_MAX_DERIVED_KEYS", 0)

    def unexpected(*args, **kwargs):
        raise AssertionError("receipt should not be read")

    monkeypatch.setattr(service, "_derived_receipt_fingerprint", unexpected)
    state = service._IndexState(index, tmp_path)
    _, assets, errors = state.derived(index, target.public_id)
    assert assets == {}
    assert {entry["source_asset"] for entry in errors} == {"complex", "valid_mask"}
    assert {entry["reason"] for entry in errors} == {"zarr-inventory-limit"}


def test_capture_closes_product_descriptor_on_unexpected_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unexpected failures do not leak a pinned product descriptor."""
    from faninsar.io.stac.index import build_index
    from faninsar.stack import _stac_service as service
    from tests.stack.test_stac_radar import SIZE, _add_assets, _workspace

    _, _, ifg = _workspace(tmp_path)
    _add_assets(ifg, {"valid_mask": np.ones((SIZE, SIZE), dtype=bool)})
    index = build_index(tmp_path)
    descriptors = []

    def unexpected(work_dir, product_fd, record, asset_key, snapshot):
        descriptors.append(product_fd)
        raise RuntimeError("unexpected")

    monkeypatch.setattr(service, "_read_capture_metadata", unexpected)
    with pytest.raises(RuntimeError, match="unexpected"):
        service._IndexState(index, tmp_path)
    assert len(descriptors) == 1
    with pytest.raises(OSError):
        os.fstat(descriptors[0])


def test_incremental_capture_preserves_ordered_inventory_limits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reused identities preserve full-capture cap charges and ordering."""
    from dataclasses import replace

    from faninsar.io.stac.index import build_index
    from faninsar.stack import _stac_service as service
    from tests.stack.test_stac_radar import SIZE, _add_assets, _workspace

    _, _, ifg = _workspace(tmp_path)
    _add_assets(ifg, {"valid_mask": np.ones((SIZE, SIZE), dtype=bool)})
    source = build_index(tmp_path)
    record = next(
        record for record in source.records if record.write_id == ifg.write_id
    )
    first = replace(source, records=(record,))
    state = service._IndexState(first, tmp_path)
    count = state._capture_cache[record.public_id][3]
    assert count > 0
    monkeypatch.setattr(service, "_MAX_DERIVED_KEYS", count)
    other = replace(record, public_id="additional")
    appended = replace(source, generation="appended", records=(record, other))
    original = service._snapshot_derived_asset
    captured = []

    def track(*args, **kwargs):
        captured.append(args[1].public_id)
        return original(*args, **kwargs)

    monkeypatch.setattr(service, "_snapshot_derived_asset", track)
    state.swap(appended)
    assert not captured
    expected = service._IndexState(appended, tmp_path)
    assert state._errors == expected._errors
    assert {key: set(value) for key, value in state._assets.items()} == {
        key: set(value) for key, value in expected._assets.items()
    }
    reordered = replace(source, generation="reordered", records=(other, record))
    state.swap(reordered)
    expected = service._IndexState(reordered, tmp_path)
    assert state._errors == expected._errors
    assert {key: set(value) for key, value in state._assets.items()} == {
        key: set(value) for key, value in expected._assets.items()
    }
