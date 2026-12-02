"""Tests for clean-room IRLS unwrapping."""

from __future__ import annotations

import numpy as np
import torch

from faninsar.processing.unwrapping import SpatialIRLS, wrap_phase
from faninsar.processing.unwrapping.irls import irls_unwrap


def test_irls_unwraps_linear_ramp_modulo_offset() -> None:
    """IRLS recovers a linear ramp up to one global 2π offset."""
    y, x = np.mgrid[0:24, 0:24]
    true = 0.35 * x + 0.15 * y
    wrapped = wrap_phase(true)
    result = SpatialIRLS(max_iter=30, tol=1e-4, cg_max_iter=100).unwrap(
        torch.from_numpy(wrapped)
    )
    residual = wrap_phase(result.phase - torch.from_numpy(true))
    assert float(torch.sqrt(torch.mean(residual**2))) < 0.1
    assert result.iterations >= 1


def test_irls_rewrap_residual_is_small_for_smooth_field() -> None:
    """Rewrap residual stays small for a smooth synthetic field."""
    _, x = np.mgrid[0:16, 0:16]
    true = 0.2 * x
    wrapped = wrap_phase(true)
    result = SpatialIRLS().unwrap(torch.from_numpy(wrapped))
    residual = wrap_phase(result.phase - torch.from_numpy(wrapped))
    assert float(torch.max(torch.abs(residual))) < 0.5


def test_irls_preserves_nan_mask_and_labels_disconnected_components() -> None:
    """IRLS must solve valid islands without bridging NaN gaps."""
    y, x = np.mgrid[0:18, 0:24]
    truth = 0.45 * x + 0.2 * y
    wrapped = wrap_phase(truth)
    wrapped[:, 11:13] = np.nan
    coherence = np.ones_like(wrapped, dtype=np.float32)
    coherence[:, 11:13] = np.nan

    result = SpatialIRLS(max_iter=8, cg_max_iter=30).unwrap(
        torch.from_numpy(wrapped), coherence=torch.from_numpy(coherence)
    )

    assert torch.isnan(result.phase[:, 11:13]).all()
    assert set(torch.unique(result.component_labels).tolist()) == {-1, 0, 1}
    valid = np.isfinite(wrapped)
    residual = wrap_phase(
        result.phase[torch.from_numpy(valid)] - torch.from_numpy(truth[valid])
    )
    assert float(torch.sqrt(torch.mean(residual**2))) < 0.1


def test_legacy_irls_retains_zero_component_with_explicit_support() -> None:
    """The retained NumPy wrapper never uses a component value as validity."""
    _, x = np.mgrid[0:12, 0:16]
    wrapped = wrap_phase(0.2 * x).astype(np.float32)
    wrapped[:, 7:9] = np.nan

    result = irls_unwrap(
        wrapped,
        device="cpu",
        max_iter=3,
        cg_max_iter=8,
        conncomp_size=12,
    )

    assert result.valid_mask.dtype == bool
    assert result.valid_mask[:, :7].all()
    assert result.valid_mask[:, 7:9].sum() == 0
    assert result.valid_mask[:, 9:].all()
    assert set(np.unique(result.connected_components[result.valid_mask])) == {0, 1}
    assert np.all(result.connected_components[~result.valid_mask] == -1)
    assert np.isnan(result.unwrapped_phase[~result.valid_mask]).all()
