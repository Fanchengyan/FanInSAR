"""Verify lazy access to committed time-series products."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

import dask.array as da
import numpy as np
import pytest

from faninsar.timeseries.io import (
    invert_unwrapped_pairs,
    read_timeseries,
    read_timeseries_lazy,
    write_timeseries_product,
)
from faninsar.timeseries.results import SpatialMetadata, TimeSeries


def _result() -> TimeSeries:
    """Create known gridded data with authoritative support."""
    result = invert_unwrapped_pairs(
        {
            "20200101_20200102": np.ones((2, 3)),
            "20200102_20200103": np.full((2, 3), 2.0),
        },
        wavelength_m=0.056,
    )
    return replace(
        result,
        spatial=SpatialMetadata(domain="radar", shape=(2, 3), grid_identity="g"),
        valid_pixel_mask=np.array([[True, True, False], [True, False, True]]),
    )


def test_lazy_values_equal_eager_and_keep_millimetres(tmp_path: Path) -> None:
    """The scientific view materializes only selected data on demand."""
    path = write_timeseries_product(_result(), tmp_path / "timeseries")
    lazy = read_timeseries_lazy(path).to_dataset()
    eager = read_timeseries(path).to_dataset()
    assert isinstance(lazy.cumulative_phase.data, da.Array)
    assert isinstance(lazy.los_displacement.data, da.Array)
    assert isinstance(lazy.residual_phase.data, da.Array)
    assert lazy.los_displacement.attrs["units"] == "mm"
    np.testing.assert_allclose(
        lazy.isel(dates=1).los_displacement.compute(),
        eager.isel(dates=1).los_displacement,
    )
    assert "valid_mask" not in lazy.variables
    np.testing.assert_array_equal(
        np.isnan(lazy.cumulative_phase.compute()), np.isnan(eager.cumulative_phase)
    )
    np.testing.assert_array_equal(
        np.isfinite(lazy.cumulative_phase.isel(dates=0).compute()),
        _result().valid_pixel_mask,
    )


@pytest.mark.parametrize("has_solution_mask", [True, False])
@pytest.mark.parametrize("has_residual_mask", [True, False])
@pytest.mark.parametrize("lazy", [True, False])
def test_product_optional_masks(
    tmp_path: Path, has_solution_mask: bool, has_residual_mask: bool, lazy: bool
) -> None:
    """Support masks are independent and optional on both read paths."""
    import zarr

    path = write_timeseries_product(_result(), tmp_path / "timeseries")
    group = zarr.open_group(str(path / "timeseries.zarr"), mode="r+")
    group["residual_valid_mask"][0, 0, 0] = False
    if not has_solution_mask:
        del group["valid_pixel_mask"]
    if not has_residual_mask:
        del group["residual_valid_mask"]
    expected_cumulative = np.asarray(group["cumulative"][:])
    expected_residual = np.asarray(group["residual_pairs"][:])
    if has_solution_mask:
        expected_cumulative = np.where(
            group["valid_pixel_mask"][:], expected_cumulative, np.nan
        )
    if has_residual_mask:
        expected_residual = np.where(
            group["residual_valid_mask"][:], expected_residual, np.nan
        )

    result = (read_timeseries_lazy if lazy else read_timeseries)(path)
    np.testing.assert_allclose(result.phase_cumulative_rad, expected_cumulative)
    np.testing.assert_allclose(result.residual_phase_pairs_rad, expected_residual)
    assert (result.valid_pixel_mask is not None) == has_solution_mask
    assert (result.residual_valid_mask is not None) == has_residual_mask


@pytest.mark.parametrize("name", ["valid_pixel_mask", "residual_valid_mask"])
@pytest.mark.parametrize("lazy", [True, False])
def test_reader_rejects_malformed_optional_mask(
    tmp_path: Path, name: str, lazy: bool
) -> None:
    """Present masks are validated for eager and lazy products."""
    import zarr

    path = write_timeseries_product(_result(), tmp_path / "timeseries")
    group = zarr.open_group(str(path / "timeseries.zarr"), mode="r+")
    shape = group[name].shape
    del group[name]
    group.create_array(name, data=np.ones(shape, dtype=np.uint8))
    with pytest.raises(Exception, match="support shape or dtype"):
        (read_timeseries_lazy if lazy else read_timeseries)(path)


def test_old_lazy_handle_rejects_replaced_product(tmp_path: Path) -> None:
    """A deferred observation cannot silently read a replacement write ID."""
    path = write_timeseries_product(_result(), tmp_path / "timeseries")
    old = read_timeseries_lazy(path).to_dataset().cumulative_phase.isel(dates=1)
    write_timeseries_product(_result(), path, overwrite=True)
    with pytest.raises(Exception, match=r"write.id|replaced|changed"):
        old.compute()


def test_eager_read_rejects_replacement_during_array_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An eager read cannot combine an old payload and a replacement mask."""
    from zarr.core.array import Array

    path = write_timeseries_product(_result(), tmp_path / "timeseries")
    original_getitem = Array.__getitem__
    replaced = False

    def replace_after_first_read(array: Array, key: object) -> object:
        nonlocal replaced
        values = original_getitem(array, key)
        if not replaced:
            replaced = True
            replacement = replace(
                _result(),
                phase_cumulative_rad=np.full((3, 2, 3), 7.0, dtype=np.float32),
            )
            write_timeseries_product(replacement, path, overwrite=True)
        return values

    monkeypatch.setattr(Array, "__getitem__", replace_after_first_read)
    with pytest.raises(Exception, match=r"write.id|replaced|changed"):
        read_timeseries(path)


def test_writer_chunks_and_lazy_one_frame_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A new product reads only the requested observation's value chunk."""
    import zarr

    import faninsar.io.storage._contained_zarr as contained

    path = write_timeseries_product(_result(), tmp_path / "timeseries")
    group = zarr.open_group(str(path / "timeseries.zarr"), mode="r")
    assert group["cumulative"].chunks == (1, 2, 3)
    assert group["displacement_cumulative_m"].chunks == (1, 2, 3)
    keys: list[str] = []
    original = contained._open_contained

    def record(root: Any, key: str) -> int:
        keys.append(key)
        return original(root, key)

    monkeypatch.setattr(contained, "_open_contained", record)
    selected = read_timeseries_lazy(path).to_dataset().cumulative_phase.isel(dates=1)
    # Opening inventories file identities but does not load chunk payloads.
    keys.clear()
    selected.compute(scheduler="single-threaded")
    chunks = [key for key in keys if key.startswith("cumulative/c/")]
    assert chunks == ["cumulative/c/1/0/0", "cumulative/c/1/0/0"]


def test_legacy_whole_cube_chunk_and_eager_reader(tmp_path: Path) -> None:
    """Existing single-chunk products remain readable without migration."""
    import zarr

    path = write_timeseries_product(_result(), tmp_path / "timeseries")
    group = zarr.open_group(str(path / "timeseries.zarr"), mode="a")
    data = group["cumulative"][:]
    del group["cumulative"]
    group.create_array("cumulative", data=data, chunks=data.shape)
    lazy = read_timeseries_lazy(path).to_dataset().cumulative_phase.isel(dates=1)
    np.testing.assert_array_equal(
        lazy.compute(), read_timeseries(path).phase_cumulative_rad[1]
    )


def test_deferred_chunk_symlink_is_rejected(tmp_path: Path) -> None:
    """A chunk swapped for a symlink after open cannot escape containment."""
    path = write_timeseries_product(_result(), tmp_path / "timeseries")
    selected = read_timeseries_lazy(path).to_dataset().cumulative_phase.isel(dates=1)
    chunk = path / "timeseries.zarr/cumulative/c/1/0/0"
    foreign = tmp_path / "foreign"
    foreign.write_bytes(chunk.read_bytes())
    chunk.unlink()
    chunk.symlink_to(foreign)
    with pytest.raises(ValueError, match="Unsafe or inaccessible Zarr path"):
        selected.compute(scheduler="single-threaded")


def test_large_legacy_chunk_is_contained_and_decoded_as_whole(tmp_path: Path) -> None:
    """A real encoded chunk above 16 MiB remains readable through containment."""
    import zarr

    from faninsar.io.storage._contained_zarr import MAX_CHUNK_BYTES

    result = _result()
    rng = np.random.default_rng(23)
    shape = (3, 1200, 1200)
    bits = rng.integers(0, 2**32, size=shape, dtype=np.uint32)
    values = bits.view(np.float32)
    large = replace(
        result,
        phase_cumulative_rad=values,
        phase_increments_rad=np.zeros((2, *shape[1:]), dtype=np.float32),
        residual_phase_pairs_rad=np.zeros((2, *shape[1:]), dtype=np.float32),
        displacement_cumulative_m=None,
        displacement_increments_m=None,
        valid_pixel_mask=None,
        spatial=SpatialMetadata(domain="radar", shape=shape[1:], grid_identity="large"),
    )
    path = write_timeseries_product(large, tmp_path / "timeseries")
    group = zarr.open_group(str(path / "timeseries.zarr"), mode="a")
    del group["cumulative"]
    group.create_array("cumulative", data=values, chunks=shape)
    chunk = path / "timeseries.zarr/cumulative/c/0/0/0"
    assert chunk.stat().st_size > MAX_CHUNK_BYTES
    lazy = read_timeseries_lazy(path).to_dataset().cumulative_phase
    assert lazy.data.chunks == ((3,), (1200,), (1200,))
    solution_support = np.all(np.isfinite(values), axis=0)
    expected = np.where(solution_support, values, np.nan)
    np.testing.assert_allclose(
        lazy.isel(dates=1).compute(), expected[1], rtol=0.0, atol=0.0, equal_nan=True
    )
    np.testing.assert_allclose(
        read_timeseries(path).phase_cumulative_rad,
        expected,
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )
    foreign = tmp_path / "outside-chunk"
    chunk.rename(foreign)
    chunk.symlink_to(foreign)
    with pytest.raises(ValueError, match="Unsafe or inaccessible Zarr path"):
        lazy.isel(dates=1).compute(scheduler="single-threaded")
    chunk.unlink()
    foreign.rename(chunk)
    with chunk.open("r+b") as stream:
        stream.truncate(values.nbytes * 2 + 1024 * 1024 + 1)
    oversized = read_timeseries_lazy(path).phase_cumulative_rad
    with pytest.raises(Exception, match="encoded chunk exceeds safe size limit"):
        oversized[1].compute(scheduler="single-threaded")


def test_deleted_and_modified_chunks_fail_closed(tmp_path: Path) -> None:
    """Existing chunks cannot become fills or different values after opening."""
    import zarr

    path = write_timeseries_product(_result(), tmp_path / "timeseries")
    lazy = read_timeseries_lazy(path).phase_cumulative_rad
    chunk = path / "timeseries.zarr/cumulative/c/1/0/0"
    chunk.unlink()
    with pytest.raises(Exception, match=r"chunk|changed|missing"):
        lazy[1].compute(scheduler="single-threaded")
    path = write_timeseries_product(_result(), path, overwrite=True)
    lazy = read_timeseries_lazy(path).phase_cumulative_rad
    group = zarr.open_group(str(path / "timeseries.zarr"), mode="a")
    group["cumulative"][1, :, :] = 99
    with pytest.raises(Exception, match=r"chunk|changed|modified"):
        lazy[1].compute(scheduler="single-threaded")


def test_preexisting_sparse_chunk_remains_fill(tmp_path: Path) -> None:
    """A chunk absent at open retains its legitimate stored fill behavior."""
    path = write_timeseries_product(_result(), tmp_path / "timeseries")
    chunk = path / "timeseries.zarr/cumulative/c/1/0/0"
    chunk.unlink()
    lazy = read_timeseries_lazy(path).phase_cumulative_rad
    expected = np.where(_result().valid_pixel_mask, 0.0, np.nan)
    np.testing.assert_allclose(
        lazy[1].compute(scheduler="single-threaded"),
        expected,
        rtol=0.0,
        atol=0.0,
        equal_nan=True,
    )


@pytest.mark.parametrize("metadata_key", ["zarr.json", "cumulative/zarr.json"])
def test_metadata_change_invalidates_lazy_result(
    tmp_path: Path, metadata_key: str
) -> None:
    """Changing group or array interpretation after open fails closed."""
    path = write_timeseries_product(_result(), tmp_path / "timeseries")
    chunk = path / "timeseries.zarr/cumulative/c/1/0/0"
    chunk.unlink()
    lazy = read_timeseries_lazy(path).phase_cumulative_rad
    metadata = path / "timeseries.zarr" / metadata_key
    document = json.loads(metadata.read_text())
    if metadata_key.startswith("cumulative/"):
        document["fill_value"] = 99
    else:
        document["attributes"]["metadata"]["reference"] = {"policy": "changed"}
    metadata.write_text(json.dumps(document))
    with pytest.raises(Exception, match=r"metadata|changed"):
        lazy[1].compute(scheduler="single-threaded")


def test_product_item_metadata_change_invalidates_lazy_result(tmp_path: Path) -> None:
    """Changing product metadata without changing the write ID is rejected."""
    path = write_timeseries_product(_result(), tmp_path / "timeseries")
    lazy = read_timeseries_lazy(path).phase_cumulative_rad
    item_path = path / "item.json"
    item = json.loads(item_path.read_text())
    item["properties"]["faninsar:test"] = "changed"
    item_path.write_text(json.dumps(item))
    with pytest.raises(Exception, match=r"metadata|changed"):
        lazy[1].compute(scheduler="single-threaded")


def test_v2_array_metadata_change_is_rejected(tmp_path: Path) -> None:
    """Historical Zarr v2 decoder metadata is pinned too."""
    import zarr

    path = write_timeseries_product(_result(), tmp_path / "timeseries")
    asset = path / "timeseries.zarr"
    group = zarr.open_group(str(asset), mode="r")
    attrs = dict(group.attrs)
    arrays = {name: group[name][:] for name in group.array_keys()}
    shutil.rmtree(asset)
    group = zarr.open_group(str(asset), mode="w", zarr_format=2)
    group.attrs.update(attrs)
    for name, data in arrays.items():
        group.create_array(name, data=data, chunks=data.shape)
    lazy = read_timeseries_lazy(path).phase_cumulative_rad
    metadata = asset / "cumulative/.zarray"
    document = json.loads(metadata.read_text())
    document["fill_value"] = 99
    metadata.write_text(json.dumps(document))
    with pytest.raises(Exception, match=r"metadata|changed"):
        lazy[1].compute(scheduler="single-threaded")
