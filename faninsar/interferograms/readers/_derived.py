"""Shared complex variable definitions for product-backed views."""

from __future__ import annotations

from typing import Any

import numpy as np

from faninsar.logging import setup_logger

logger = setup_logger(__name__)

SCENE_DERIVED = ("amplitude", "intensity", "phase")
IFG_DERIVED = ("wrapped_phase", "amplitude")


def derive_complex(
    values: np.ndarray, variable: str, dtype: np.dtype[Any]
) -> np.ndarray:
    """Derive one Dataset variable from its complex samples."""
    if variable in {"amplitude", "amplitude_ion"}:
        return np.abs(values).astype(dtype)
    if variable == "intensity":
        return (np.abs(values) ** 2).astype(dtype)
    if variable in {"phase", "wrapped_phase", "wrapped_ion"}:
        return np.angle(values).astype(dtype)
    message = f"unsupported complex derivation {variable!r}"
    logger.error(message)
    raise ValueError(message)
