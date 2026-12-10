"""Transaction and snapshot qualification for named products."""

# ruff: noqa: PT012, SIM117

from __future__ import annotations

import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import TYPE_CHECKING

import dask.array as da
import numpy as np
import pytest
import xarray as xr
import zarr

from faninsar.io.storage.named_products import NamedProductStore


def test_v3_publish_preserves_existing_v2_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep old v2 bytes and exact labels while publishing explicit v3."""
    store = NamedProductStore(tmp_path)
    values = np.array([0, 2**63 + 7, 0], dtype="uint64")
    supported = np.array([True, True, False], dtype="bool")
    data = xr.Dataset(
        {
            "labels": (("x",), values),
            "valid_mask": (("x",), supported),
        },
        coords={"x": np.array([2**53 + 1, 2**53 + 2, 2**53 + 3], dtype="uint64")},
    )
    data.labels.attrs["_FillValue"] = np.uint64(0)
    data.labels.attrs["faninsar:role"] = "labels"
    original_open_array = zarr.open_array

    def old_writer(*args: object, **kwargs: object) -> zarr.Array:
        if kwargs.get("mode") == "w":
            kwargs["zarr_format"] = 2
        return original_open_array(*args, **kwargs)

    with monkeypatch.context() as legacy:
        legacy.setattr(zarr, "open_array", old_writer)
        old = store.add("item", data)
    old_path = tmp_path / "versions" / old.version
    before = {
        path.relative_to(old_path): path.read_bytes()
        for path in old_path.rglob("*")
        if path.is_file()
    }
    assert (old_path / "labels" / ".zarray").is_file()

    with zarr.config.set({"default_zarr_format": 2}):
        new = store.add("new", data)
        revision = store.add_variable(
            "item", old.version, "extra", xr.DataArray(values, dims=("x",))
        )
    new_path = tmp_path / "versions" / new.version
    metadata = json.loads((new_path / "labels" / "zarr.json").read_text())
    assert metadata["zarr_format"] == 3
    assert new.version != old.version
    assert store.open("new").version == new.version
    assert store.open("item").version == revision.version
    assert revision.version != old.version
    old_assets = store._manifest(old.version)["variables"]
    revised_assets = store._manifest(revision.version)["variables"]
    for name in ("labels", "valid_mask", "x"):
        assert revised_assets[name]["asset"] == old_assets[name]["asset"]
    extra_path = tmp_path / revised_assets["extra"]["asset"] / "zarr.json"
    assert json.loads(extra_path.read_text())["zarr_format"] == 3

    reopened_old = store.open("item", version=old.version)
    for snapshot in (
        reopened_old,
        store.open("new", version=new.version),
        store.open("item"),
    ):
        assert snapshot.dataset.labels.dtype == np.dtype("uint64")
        assert snapshot.dataset.valid_mask.dtype == np.dtype("bool")
        np.testing.assert_array_equal(snapshot.dataset.labels.compute(), values)
        np.testing.assert_array_equal(snapshot.dataset.valid_mask.compute(), supported)
        np.testing.assert_array_equal(snapshot.dataset.x.values, data.x.values)
        assert snapshot.dataset.labels.attrs["_FillValue"] == 0
    np.testing.assert_array_equal(revision.dataset.extra.compute(), values)
    assert "extra" not in reopened_old.dataset
    assert reopened_old.version == old.version
    after = {
        path.relative_to(old_path): path.read_bytes()
        for path in old_path.rglob("*")
        if path.is_file()
    }
    assert after == before


def test_direct_fork_and_variable_snapshot(tmp_path: Path) -> None:
    """Verify direct fork and variable snapshot."""
    store = NamedProductStore(tmp_path)
    data = xr.Dataset(
        {
            "phase": (
                ("y", "x"),
                da.from_array(
                    np.arange(12, dtype="float32").reshape(3, 4), chunks=(2, 2)
                ),
            )
        }
    )
    first = store.add("source", data)
    fork = store.add("copy", first)
    old = store._manifest(first.version)["variables"]["phase"]["asset"]
    assert store._manifest(fork.version)["variables"]["phase"]["asset"] == old
    updated = store.add_variable("copy", fork.version, "other", data.phase + 1)
    assert set(store.names()) == {"source", "copy"}
    assert "other" not in fork.dataset
    np.testing.assert_array_equal(
        updated.dataset.other.compute(), np.arange(12).reshape(3, 4) + 1
    )
    np.testing.assert_array_equal(first.dataset.phase.compute(), data.phase.compute())


def test_region_coverage_and_conflicts(tmp_path: Path) -> None:
    """Verify region coverage and conflicts."""
    store = NamedProductStore(tmp_path)
    data = xr.Dataset({"value": (("y", "x"), np.zeros((4, 4), dtype="float32"))})
    with pytest.raises(ValueError, match="Incomplete"):
        with store.create("bad", like=data) as dst:
            dst["value"][(slice(0, 2), slice(0, 4))] = np.zeros((2, 4), dtype="float32")
    assert store.names() == []
    with pytest.raises(ValueError, match="Overlapping"):
        with store.create("bad", like=data) as dst:
            dst["value"][(slice(0, 3), slice(0, 4))] = np.zeros((3, 4), dtype="float32")
            dst["value"][(slice(2, 4), slice(0, 4))] = np.zeros((2, 4), dtype="float32")
    with store.create("good", like=data) as dst:
        for region in dst["value"].regions():
            dst["value"][region] = data.value.data[region]
    assert store.open("good").dataset.value.sum().compute() == 0
    assert list((tmp_path / "staging").iterdir()) == []


def test_failed_update_and_stale_base(tmp_path: Path) -> None:
    """Verify failed update and stale base."""
    store = NamedProductStore(tmp_path)
    data = xr.Dataset({"value": (("x",), np.ones(4, dtype="float32"))})
    base = store.add("item", data)
    changed = store.add_variable("item", base.version, "next", data.value)
    with pytest.raises(RuntimeError, match="conflict"):
        store.add_variable("item", base.version, "stale", data.value)
    assert store.open("item").version == changed.version
    assert "stale" not in store.open("item").dataset


def test_coordinates_and_manual_template(tmp_path: Path) -> None:
    """Verify coordinates and manual template."""
    store = NamedProductStore(tmp_path)
    data = xr.Dataset(
        {"v": (("x",), np.arange(5, dtype="float32"))}, coords={"x": np.arange(5)}
    )
    with store.create("item", like=data) as writer:
        for region in writer["v"].regions():
            writer["v"][region] = data.v.data[region]
    loaded = store.open("item")
    np.testing.assert_array_equal(loaded.dataset.x, data.x)
    writer = store.add_variable("item", loaded.version, "other", like=data.v)
    with writer as dst:
        for region in dst.regions():
            dst[region] = data.v.data[region]
    np.testing.assert_array_equal(store.open("item").dataset.other, data.v)


def test_atomic_failure_and_two_writers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify publication failure and conflicting writers."""
    store = NamedProductStore(tmp_path)
    data = xr.Dataset({"v": (("x",), np.arange(4, dtype="float32"))})
    base = store.add("item", data)
    writer1 = store.add_variable("item", base.version, "a", like=data.v)
    writer2 = store.add_variable("item", base.version, "b", like=data.v)
    writer1.__enter__()
    writer2.__enter__()
    for writer in (writer1, writer2):
        for region in writer.regions():
            writer[region] = data.v.data[region]
    writer1.__exit__(None, None, None)
    with pytest.raises(RuntimeError, match="conflict"):
        writer2.__exit__(None, None, None)
    assert store.open("item").version == writer1.version
    before = set((tmp_path / "versions").iterdir())

    def fail_replace(_self: Path, _target: Path) -> None:
        message = "injected publication failure"
        raise OSError(message)

    monkeypatch.setattr(type(tmp_path), "replace", fail_replace)
    with pytest.raises(OSError, match="injected"):
        store.add("another", data)
    assert set((tmp_path / "versions").iterdir()) == before
    assert store.open("item").version == writer1.version
    assert not (tmp_path / "heads" / "another").exists()


def test_concurrent_writers_publish_only_one(tmp_path: Path) -> None:
    """Fence simultaneous transactions at the pointer swap."""
    store = NamedProductStore(tmp_path)
    data = xr.Dataset({"v": (("x",), np.arange(4, dtype="float32"))})
    base = store.add("item", data)
    barrier = Barrier(2)

    def write(name: str) -> bool:
        writer = store.add_variable("item", base.version, name, like=data.v)
        try:
            with writer as dst:
                for region in dst.regions():
                    dst[region] = data.v.data[region]
                barrier.wait()
        except RuntimeError:
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as executor:
        results = list(executor.map(write, ("a", "b")))
    assert sorted(results) == [False, True]
    assert len(store.open("item").dataset.data_vars) == 2
    assert list((tmp_path / "staging").iterdir()) == []


def test_codec_and_snapshot_metadata(tmp_path: Path) -> None:
    """Round-trip explicit codecs and snapshot-owned metadata."""

    def encode(value: xr.Dataset) -> xr.Dataset:
        result = value.copy()
        result.attrs["encoded"] = True
        return result

    def decode(value: xr.Dataset) -> xr.Dataset:
        result = value.copy()
        result.attrs["decoded"] = True
        return result

    store = NamedProductStore(tmp_path, encode=encode, decode=decode)
    data = xr.Dataset({"v": (("x",), np.arange(3, dtype="float32"))})
    first = store.add("a", data, metadata={"lineage": {"source": "original"}})
    second = store.add("b", first, metadata={"lineage": {"source": "fork"}})
    assert first.dataset.attrs["decoded"]
    assert second.metadata["lineage"]["source"] == "fork"
    assert first.metadata["lineage"]["source"] == "original"
    first.metadata["lineage"]["source"] = "local mutation"
    assert store.open("a").metadata["lineage"]["source"] == "original"


def test_recovery_preserves_active_transaction(tmp_path: Path) -> None:
    """Remove abandoned staging but never a leased active transaction."""
    store = NamedProductStore(tmp_path)
    data = xr.Dataset({"v": (("x",), np.arange(3, dtype="float32"))})
    abandoned = tmp_path / "staging" / ("a" * 32)
    abandoned.mkdir()
    with store.create("active", like=data) as dst:
        other = NamedProductStore(tmp_path)
        assert not abandoned.exists()
        assert dst.stage.exists()
        for region in dst["v"].regions():
            dst["v"][region] = data.v.data[region]
    assert other.open("active").dataset.v.size == 3


def test_recovery_after_writer_process_dies(tmp_path: Path) -> None:
    """Recover a stage after its process dies without a clean exit."""
    script = """
import sys, time
from pathlib import Path
import numpy as np
import xarray as xr
from faninsar.io.storage.named_products import NamedProductStore
store = NamedProductStore(Path(sys.argv[1]))
data = xr.Dataset({'v': (('x',), np.zeros(4, dtype='float32'))})
writer = store.create('item', like=data)
writer.__enter__()
print(writer.stage, flush=True)
time.sleep(30)
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert process.stdout is not None
        stage = Path(process.stdout.readline().strip())
        assert stage.exists()
        store = NamedProductStore(tmp_path)
        assert stage.exists()
    finally:
        process.kill()
        process.wait(timeout=5)
        if process.stdout is not None:
            process.stdout.close()
    store.recover_staging()
    assert not stage.exists()
    assert store.names() == []


def test_processes_compete_for_same_base(tmp_path: Path) -> None:
    """Exactly one independently running process publishes its update."""
    store = NamedProductStore(tmp_path)
    data = xr.Dataset({"v": (("x",), np.arange(4, dtype="float32"))})
    base = store.add("item", data)
    script = """
import sys
from pathlib import Path
import numpy as np
import xarray as xr
from faninsar.io.storage.named_products import NamedProductStore
store = NamedProductStore(Path(sys.argv[1]))
array = xr.DataArray(np.arange(4, dtype='float32'), dims=('x',))
writer = store.add_variable('item', sys.argv[2], sys.argv[3], like=array)
writer.__enter__()
for region in writer.regions():
    writer[region] = array.data[region]
print('ready', flush=True)
sys.stdin.readline()
try:
    writer.__exit__(None, None, None)
except RuntimeError:
    sys.exit(2)
"""
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", script, str(tmp_path), base.version, name],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for name in ("a", "b")
    ]
    try:
        for process in processes:
            assert process.stdout is not None
            assert process.stdout.readline().strip() == "ready"
        for process in processes:
            assert process.stdin is not None
            process.stdin.write("publish\n")
            process.stdin.flush()
        results = [process.wait(timeout=15) for process in processes]
        assert sorted(results) == [0, 2]
        assert len(store.open("item").dataset.data_vars) == 2
    finally:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    stream.close()


def test_direct_write_streams_lazy_chunks(tmp_path: Path) -> None:
    """Consume each lazy source chunk once without computing the full array."""
    from dask import delayed

    calls: list[int] = []

    @delayed
    def block(value: int) -> np.ndarray:
        calls.append(value)
        return np.full((4, 4), value, dtype="float32")

    arrays = [
        da.from_delayed(block(i), shape=(4, 4), dtype="float32") for i in range(4)
    ]
    data = xr.Dataset(
        {"v": (("y", "x"), da.block([[arrays[0], arrays[1]], [arrays[2], arrays[3]]]))}
    )
    result = NamedProductStore(tmp_path).add("item", data)
    assert sorted(calls) == [0, 1, 2, 3]
    np.testing.assert_array_equal(
        result.dataset.v.compute(),
        np.block(
            [
                [np.zeros((4, 4)), np.ones((4, 4))],
                [np.full((4, 4), 2), np.full((4, 4), 3)],
            ]
        ),
    )


def test_rejects_unsafe_names_and_symlinked_assets(tmp_path: Path) -> None:
    """Reject traversal and symlinks before following an asset."""
    store = NamedProductStore(tmp_path)
    data = xr.Dataset({"v": (("x",), np.arange(3, dtype="float32"))})
    for name in ("../escape", "/absolute", ".hidden", "manifest.json"):
        with pytest.raises(ValueError, match="Unsafe"):
            store.add(name, data)
    snapshot = store.add("good", data)
    asset = tmp_path / store._manifest(snapshot.version)["variables"]["v"]["asset"]
    outside = tmp_path / "outside"
    asset.rename(outside)
    asset.symlink_to(outside, target_is_directory=True)
    with pytest.raises(ValueError, match="Symlink"):
        store.open("good")


def test_schema_fills_masks_and_declared_chunks(tmp_path: Path) -> None:
    """Require explicit coverage, including all-fill samples and support."""
    template = xr.Dataset(
        {
            "phase": (("y", "x"), np.zeros((3, 4), dtype="float32")),
            "valid_mask": (("y", "x"), np.zeros((3, 4), dtype="bool")),
        },
        coords={"y": np.arange(3), "x": np.arange(4)},
        attrs={"domain": "radar", "lineage": "source-1"},
    )
    template.phase.attrs.update(
        {"_FillValue": np.float32(np.nan), "units": "rad", "role": "phase"}
    )
    template.phase.encoding["chunks"] = (2, 2)
    template.valid_mask.attrs["role"] = "mask"
    store = NamedProductStore(tmp_path)
    with store.create("schema", schema=template) as dst:
        for region in dst["phase"].regions():
            shape = tuple(part.stop - part.start for part in region)
            dst["phase"][region] = np.full(shape, np.nan, dtype="float32")
        for region in dst["valid_mask"].regions():
            shape = tuple(part.stop - part.start for part in region)
            dst["valid_mask"][region] = np.zeros(shape, dtype="bool")
    reopened = store.open("schema").dataset
    assert np.isnan(reopened.phase.attrs["_FillValue"])
    assert reopened.phase.attrs["role"] == "phase"
    assert reopened.attrs["lineage"] == "source-1"
    assert reopened.phase.data.chunksize == (2, 2)
    assert np.isnan(reopened.phase.compute()).all()
    assert not reopened.valid_mask.compute().any()


def test_empty_and_scalar_coordinates_roundtrip(tmp_path: Path) -> None:
    """Preserve zero-length inventories and scalar coordinate shape."""
    template = xr.Dataset(
        {"v": (("pairs",), np.array([], dtype="float32"))},
        coords={"pairs": np.array([], dtype="int64"), "looks": np.int64(5)},
    )
    result = NamedProductStore(tmp_path).add("empty", template).dataset
    assert result.sizes["pairs"] == 0
    assert result.looks.ndim == 0
    assert result.looks.compute().item() == 5


def test_corrupt_asset_manifest_fails_closed(tmp_path: Path) -> None:
    """Reject an asset reference that escapes the immutable version layout."""
    store = NamedProductStore(tmp_path)
    data = xr.Dataset({"v": (("x",), np.arange(3, dtype="float32"))})
    result = store.add("item", data)
    path = tmp_path / "versions" / result.version / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["variables"]["v"]["asset"] = "../outside"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid asset specification"):
        store.open("item")


def test_incomplete_support_prevents_publication(tmp_path: Path) -> None:
    """A covered science array cannot hide missing mask regions."""
    template = xr.Dataset(
        {
            "phase": (("x",), np.ones(4, dtype="float32")),
            "valid_mask": (("x",), np.ones(4, dtype="bool")),
        }
    )
    store = NamedProductStore(tmp_path)
    with pytest.raises(ValueError, match="valid_mask"):
        with store.create("item", schema=template) as dst:
            for region in dst["phase"].regions():
                dst["phase"][region] = template.phase.data[region]
    assert store.names() == []


def test_nested_zarr_symlinks_are_rejected_at_open_and_lazy_read(
    tmp_path: Path,
) -> None:
    """Reject linked metadata and chunks, including links added after open."""
    store = NamedProductStore(tmp_path / "store")
    source = xr.Dataset({"v": (("x",), np.arange(4, dtype="float32"))})
    original = store.add("item", source)
    asset = store.root / store._manifest(original.version)["variables"]["v"]["asset"]
    chunk = asset / "c" / "0"
    outside_chunk = tmp_path / "outside-chunk"
    lazy = store.open("item")
    np.testing.assert_array_equal(lazy.dataset.v.compute(), source.v)
    chunk.rename(outside_chunk)
    chunk.symlink_to(outside_chunk)
    with pytest.raises(ValueError, match="Unsafe or inaccessible Zarr path"):
        lazy.dataset.v.compute()
    # Opening remains metadata-only even if a chunk has been replaced.
    reopened = store.open("item")
    with pytest.raises(ValueError, match="Unsafe or inaccessible Zarr path"):
        reopened.dataset.v.compute()
    chunk.unlink()
    os.link(outside_chunk, chunk)
    with pytest.raises(ValueError, match="not a regular file"):
        store.open("item").dataset.v.compute()
    chunk.unlink()
    with chunk.open("wb") as oversized:
        oversized.truncate(16 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="read buffer limit"):
        store.open("item").dataset.v.compute()
    chunk.unlink()
    outside_chunk.rename(chunk)
    metadata = asset / "zarr.json"
    outside_metadata = tmp_path / "outside-metadata"
    metadata.rename(outside_metadata)
    metadata.symlink_to(outside_metadata)
    with pytest.raises(ValueError, match="Unsafe or inaccessible Zarr path"):
        store.open("item")


def test_large_metadata_is_readable_and_oversized_chunk_cannot_publish(
    tmp_path: Path,
) -> None:
    """Preserve valid large metadata and fence unreadable staged chunks."""
    store = NamedProductStore(tmp_path / "store")
    source = xr.Dataset({"v": (("x",), np.arange(4, dtype="float32"))})
    source.attrs["description"] = "x" * (17 * 1024 * 1024)
    snapshot = store.add("valid", source)
    assert len(snapshot.dataset.attrs["description"]) == 17 * 1024 * 1024
    asset = store.root / store._manifest(snapshot.version)["variables"]["v"]["asset"]
    metadata = asset / "zarr.json"
    with metadata.open("ab") as output:
        for _ in range(17):
            output.write(b" " * (1024 * 1024))
    np.testing.assert_array_equal(store.open("valid").dataset.v.compute(), source.v)
    with pytest.raises(ValueError, match="Staged chunk exceeds"):
        with store.create("invalid", like=source) as writer:
            for region in writer["v"].regions():
                writer["v"][region] = source.v.data[region]
            with (writer.stage / "v" / "c" / "0").open("wb") as chunk:
                chunk.truncate(16 * 1024 * 1024 + 1)
    assert "invalid" not in store.names()
