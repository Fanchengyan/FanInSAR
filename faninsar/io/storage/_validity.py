"""Explicit validity helpers for native scientific raster storage.

The ``explicit-mask-v1`` profile stores zero-filled payloads beside one
authoritative boolean support array. Native readers must consume both arrays;
zero, NaN, and an integer sentinel never encode validity on disk.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from faninsar.processing.errors import reject_invalid_state

if TYPE_CHECKING:
    from numpy.typing import NDArray

STORAGE_PROFILE_KEY = "faninsar:storage_profile"
"""STAC property naming the native raster storage profile."""

STORAGE_PROFILE = "explicit-mask-v1"
"""Versioned native raster storage profile implemented by this module."""

__all__ = [
    "STORAGE_PROFILE",
    "STORAGE_PROFILE_KEY",
    "compact_labels",
    "prepare_raster",
    "validate_raster",
]


def _as_boolean_mask(
    valid_mask: object, shape: tuple[int, ...], *, name: str
) -> NDArray[np.bool_]:
    """Validate and return one authoritative boolean support array."""
    mask = np.asarray(valid_mask)
    if mask.dtype != np.bool_ or mask.shape != shape:
        reject_invalid_state(
            f"{name} valid_mask must be boolean and match the raster shape"
        )
    return mask


def _finite_mask(values: np.ndarray, *, name: str) -> NDArray[np.bool_]:
    """Return finite support for a numeric writer-adapter input."""
    if values.dtype.hasobject or values.dtype.kind not in "biufc":
        reject_invalid_state(f"{name} values must use a numeric non-object dtype")
    try:
        return np.asarray(np.isfinite(values), dtype=bool)
    except TypeError as error:
        reject_invalid_state(f"{name} values cannot determine finite support: {error}")


def validate_raster(
    values: np.ndarray,
    valid_mask: np.ndarray | None,
    *,
    name: str,
) -> NDArray[np.bool_]:
    """Validate one native numeric raster and return its support.

    Parameters
    ----------
    values : numpy.ndarray
        Numeric non-scalar science samples.
    valid_mask : numpy.ndarray of bool, optional
        Authoritative support. When omitted, this writer adapter derives
        support from finite samples only.
    name : str
        Human-readable raster role used in validation errors.

    Returns
    -------
    numpy.ndarray of bool
        The authoritative boolean support mask.

    Raises
    ------
    InvalidProcessingStateError
        If shapes or mask dtype differ, samples are not numeric, or a
        supported floating/complex sample is non-finite.

    """
    array = np.asarray(values)
    if array.ndim == 0:
        reject_invalid_state(f"{name} values must be a non-scalar array")
    finite = _finite_mask(array, name=name)
    support = (
        finite
        if valid_mask is None
        else _as_boolean_mask(valid_mask, array.shape, name=name)
    )
    if array.dtype.kind in "fc" and bool(np.any(support & ~finite)):
        reject_invalid_state(f"{name} supported floating samples must be finite")
    return support


def prepare_raster(
    values: np.ndarray,
    valid_mask: np.ndarray | None,
    *,
    name: str,
) -> tuple[np.ndarray, NDArray[np.bool_]]:
    """Prepare one native numeric raster for explicit-mask publication.

    This is :func:`validate_raster` plus a dtype-preserving, zero-filled
    native payload. Writers that intentionally retain a distinct payload
    encoding can call :func:`validate_raster` directly.

    Parameters
    ----------
    values : numpy.ndarray
        Numeric non-scalar science samples.
    valid_mask : numpy.ndarray of bool, optional
        Authoritative support. When omitted, this writer adapter derives
        support from finite samples only.
    name : str
        Human-readable raster role used in validation errors.

    Returns
    -------
    tuple of numpy.ndarray and numpy.ndarray
        A dtype-preserving zero-filled payload and its boolean support mask.

    """
    array = np.asarray(values)
    support = validate_raster(array, valid_mask, name=name)
    payload = np.zeros_like(array)
    np.copyto(payload, array, where=support)
    return payload, support


def compact_labels(
    labels: np.ndarray,
    valid_mask: np.ndarray,
    *,
    name: str = "connected_components",
) -> tuple[np.ndarray, NDArray[np.bool_]]:
    """Zero-fill unsupported labels and select their smallest exact uint dtype.

    Parameters
    ----------
    labels : numpy.ndarray
        Signed or unsigned integer label samples. Negative values are allowed
        only outside support, where they are discarded before publication.
    valid_mask : numpy.ndarray of bool
        Authoritative support shared with the associated unwrapped phase.
    name : str, optional
        Human-readable label role used in validation errors.

    Returns
    -------
    tuple of numpy.ndarray and numpy.ndarray
        Zero-filled exact unsigned labels and the validated support mask.

    Raises
    ------
    InvalidProcessingStateError
        If labels are not a non-scalar integer array, the mask is invalid, or
        a supported label is negative.

    """
    array = np.asarray(labels)
    if array.ndim == 0 or array.dtype.kind not in "iu" or array.dtype.kind == "b":
        reject_invalid_state(f"{name} labels must be a non-scalar integer array")
    support = _as_boolean_mask(valid_mask, array.shape, name=name)
    minimum = int(np.min(array, where=support, initial=0))
    if array.dtype.kind == "i" and minimum < 0:
        reject_invalid_state(f"{name} supported labels must be non-negative")
    maximum = int(np.max(array, where=support, initial=0))
    if maximum <= np.iinfo(np.uint8).max:
        dtype = np.dtype(np.uint8)
    elif maximum <= np.iinfo(np.uint16).max:
        dtype = np.dtype(np.uint16)
    elif maximum <= np.iinfo(np.uint32).max:
        dtype = np.dtype(np.uint32)
    else:
        dtype = np.dtype(np.uint64)
    payload = np.zeros(array.shape, dtype=dtype)
    np.copyto(payload, array, where=support, casting="unsafe")
    return payload, support
