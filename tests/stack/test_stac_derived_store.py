"""Tests for bounded, capability-backed Zarr source reads."""

from __future__ import annotations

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
