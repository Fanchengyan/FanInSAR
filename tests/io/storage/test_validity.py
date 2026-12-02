"""Tests for the native explicit-validity storage profile."""

from __future__ import annotations

import numpy as np
import pytest

from faninsar.io.storage._validity import (
    STORAGE_PROFILE,
    STORAGE_PROFILE_KEY,
    compact_labels,
    prepare_raster,
    validate_raster,
)
from faninsar.processing.errors import InvalidProcessingStateError


def test_prepare_raster_preserves_supported_values_and_zero_fills_unsupported() -> None:
    """Explicit support preserves valid zeros and controls the stored fill."""
    values = np.array([[0.0, np.nan], [-2.5, 7.0]], dtype=np.float32)
    mask = np.array([[True, False], [True, False]], dtype=bool)

    payload, support = prepare_raster(values, mask, name="phase")

    assert payload.dtype == np.dtype(np.float32)
    np.testing.assert_array_equal(payload, [[0.0, 0.0], [-2.5, 0.0]])
    np.testing.assert_array_equal(support, mask)
    assert STORAGE_PROFILE_KEY == "faninsar:storage_profile"
    assert STORAGE_PROFILE == "explicit-mask-v1"


def test_prepare_raster_derives_support_from_finite_values_only_when_omitted() -> None:
    """The writer adapter may derive support from finite floating samples."""
    values = np.array([1 + 2j, np.nan + 0j, 0 + 0j], dtype=np.complex64)

    payload, support = prepare_raster(values, None, name="complex")

    np.testing.assert_array_equal(support, [True, False, True])
    np.testing.assert_array_equal(payload, [1 + 2j, 0 + 0j, 0 + 0j])


def test_validate_raster_returns_support_without_creating_a_payload() -> None:
    """NaN-preserving writers can validate their support without zero filling."""
    values = np.array([1.0, np.nan], dtype=np.float32)

    support = validate_raster(values, None, name="scene SLC")

    np.testing.assert_array_equal(support, [True, False])


def test_prepare_raster_rejects_nonfinite_supported_floats() -> None:
    """An explicit mask cannot bless a non-finite science sample."""
    with pytest.raises(InvalidProcessingStateError, match="finite"):
        prepare_raster(
            np.array([np.nan], dtype=np.float32),
            np.array([True], dtype=bool),
            name="phase",
        )


@pytest.mark.parametrize(
    ("labels", "expected_dtype"),
    [
        (np.array([0, 255], dtype=np.uint64), np.dtype(np.uint8)),
        (np.array([0, 256], dtype=np.uint64), np.dtype(np.uint16)),
        (np.array([0, 65_536], dtype=np.uint64), np.dtype(np.uint32)),
        (np.array([0, np.iinfo(np.uint64).max], dtype=np.uint64), np.dtype(np.uint64)),
    ],
)
def test_compact_labels_uses_the_smallest_exact_unsigned_dtype(
    labels: np.ndarray,
    expected_dtype: np.dtype,
) -> None:
    """Supported zero and the uint64 maximum remain exact after compaction."""
    payload, support = compact_labels(labels, np.array([True, True]))

    assert payload.dtype == expected_dtype
    np.testing.assert_array_equal(payload, labels)
    np.testing.assert_array_equal(support, [True, True])


def test_compact_labels_zeros_unsupported_negative_sentinels() -> None:
    """A temporary signed sentinel is permitted only outside explicit support."""
    payload, support = compact_labels(
        np.array([0, -1, 7], dtype=np.int64),
        np.array([True, False, True]),
    )

    assert payload.dtype == np.dtype(np.uint8)
    np.testing.assert_array_equal(payload, [0, 0, 7])
    np.testing.assert_array_equal(support, [True, False, True])


def test_compact_labels_rejects_negative_supported_labels() -> None:
    """Persisted labels cannot reserve a signed missing-data sentinel."""
    with pytest.raises(InvalidProcessingStateError, match="non-negative"):
        compact_labels(np.array([-1], dtype=np.int64), np.array([True], dtype=bool))
