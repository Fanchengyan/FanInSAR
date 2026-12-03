"""Persisted scene masks and IFG intersection for P0078."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np

from faninsar.io.storage.scene_store import (
    CoregisteredSceneStore,
    form_burst_scene_interferogram,
    write_scene,
)

if TYPE_CHECKING:
    from pathlib import Path

REFERENCE_ID = "20200101"
DATE_B = "20200113"
DATE_C = "20200125"
TAG = "f0_IW1_b0"
SHAPE = (8, 8)
COMPLEX_NAN = np.complex64(np.nan + 1j * np.nan)
_REF_HOLE = (3, 2)
_B_HOLE = (3, 5)
_C_HOLE = (6, 3)


def _payload(hole: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return a complex payload and mask with one echo hole and a valid zero."""
    samples = np.ones(SHAPE, dtype=np.complex64)
    valid = np.ones(SHAPE, dtype=bool)
    samples[4, 4] = np.complex64(0.0)
    valid[hole] = False
    samples[hole] = COMPLEX_NAN
    return samples, valid


def _write_date(
    root: Path,
    date_id: str,
    hole: tuple[int, int],
    *,
    reference_write_id: str | None = None,
) -> CoregisteredSceneStore:
    """Persist one scene product with an explicit valid_mask."""
    payload, valid = _payload(hole)
    inputs = None if reference_write_id is None else {"reference": reference_write_id}
    return write_scene(
        root / date_id,
        date_id=date_id,
        reference_id=REFERENCE_ID,
        domain="radar",
        units=[
            {
                "tag": TAG,
                "payload": payload,
                "row_origin": 0,
                "col_origin": 0,
                "valid_mask": valid,
                "burst_id": "IW1_b0",
            }
        ],
        inputs=inputs,
    )


def test_reopened_scene_mask_matches_nan_payload(tmp_path: Path) -> None:
    """Stored valid_mask and NaN payload stay aligned after reopen."""
    store = _write_date(tmp_path, REFERENCE_ID, _REF_HOLE)
    write_id = store.write_id
    reopened = store.__class__.open(store.root)
    assert reopened.write_id == write_id
    mask = np.asarray(reopened.read_valid_mask(TAG), dtype=bool)
    payload, _ = reopened.read(TAG)
    assert not mask[_REF_HOLE]
    assert bool(mask[4, 4])
    assert np.isnan(payload.real[~mask]).all()
    assert payload[4, 4] == np.complex64(0.0)


def test_scene_writer_adapts_p0078_nan_support_to_an_explicit_mask(
    tmp_path: Path,
) -> None:
    """A known P0078 NaN work buffer publishes an explicit support plane."""
    samples = np.ones(SHAPE, dtype=np.complex64)
    samples[1, 2] = COMPLEX_NAN
    store = write_scene(
        tmp_path / "maskless",
        date_id=REFERENCE_ID,
        reference_id=REFERENCE_ID,
        domain="radar",
        units=[
            {
                "tag": TAG,
                "payload": samples,
                "row_origin": 0,
                "col_origin": 0,
            }
        ],
    )
    mask = store.read_valid_mask(TAG)
    assert mask is not None
    assert not mask[1, 2]


def test_scene_writer_preserves_p0078_nan_for_declared_unsupported_sample(
    tmp_path: Path,
) -> None:
    """A supplied false mask replaces an unsupported numeric SLC sample with NaN."""
    samples = np.ones(SHAPE, dtype=np.complex64)
    support = np.ones(SHAPE, dtype=bool)
    support[1, 2] = False
    store = write_scene(
        tmp_path / "declared",
        date_id=REFERENCE_ID,
        reference_id=REFERENCE_ID,
        domain="radar",
        units=[
            {
                "tag": TAG,
                "payload": samples,
                "row_origin": 0,
                "col_origin": 0,
                "valid_mask": support,
            }
        ],
    )
    payload, _ = store.read(TAG)
    assert np.isnan(payload.real[1, 2])


def test_scene_open_accepts_pre_profile_masks_and_missing_masks(tmp_path: Path) -> None:
    """Older scenes use stored masks when present and otherwise return None."""
    store = _write_date(tmp_path, REFERENCE_ID, _REF_HOLE)
    item_path = store.root / "item.json"
    item = json.loads(item_path.read_text(encoding="utf-8"))
    del item["properties"]["faninsar:storage_profile"]
    item_path.write_text(json.dumps(item), encoding="utf-8")
    reopened = CoregisteredSceneStore.open(store.root)
    mask = reopened.read_valid_mask(TAG)
    assert mask is not None
    assert not mask[_REF_HOLE]
    assert mask[4, 4]
    del item["assets"][f"{TAG}.valid"]
    item_path.write_text(json.dumps(item), encoding="utf-8")
    reopened = CoregisteredSceneStore.open(store.root)
    assert reopened.read_valid_mask(TAG) is None
    assert reopened.mosaic_slc()[4, 4] == 0


def test_ifg_intersects_actual_endpoint_masks_not_reference_only(
    tmp_path: Path,
) -> None:
    """A B-C interferogram is invalid only where either endpoint is invalid."""
    reference = _write_date(tmp_path, REFERENCE_ID, _REF_HOLE)
    date_b = _write_date(
        tmp_path, DATE_B, _B_HOLE, reference_write_id=reference.write_id
    )
    date_c = _write_date(
        tmp_path, DATE_C, _C_HOLE, reference_write_id=reference.write_id
    )
    product = form_burst_scene_interferogram(date_b, date_c, TAG)
    mask = np.asarray(product.valid_mask, dtype=bool)
    assert mask[_REF_HOLE]
    assert not mask[_B_HOLE]
    assert not mask[_C_HOLE]
    assert bool(mask[0, 0])
    assert np.isnan(product.complex.real[~mask]).all()
