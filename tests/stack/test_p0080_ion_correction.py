"""Stack ion correction, unwrap source, and inversion phase (PROPOSAL-0080)."""

from __future__ import annotations

from tests.support.local_stack import LocalStack

import json
from importlib import import_module
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest
import torch

from faninsar import Pairs
from faninsar.io.storage.ifg_store import (
    InterferogramArtifactStore,
    write_ifg_artifact,
    write_unwrapped_artifact,
)
from faninsar.io.storage.ion_store import ion_dir, write_ionosphere_artifact
from faninsar.io.storage.product import new_write_id, open_product
from faninsar.network._legacy_network import _Network as Network
from faninsar.network.layers import InterferogramLayers
from faninsar.processing.errors import InvalidProcessingStateError
from faninsar.processing.unwrapping.common import SpatialUnwrapper, SpatialUnwrapResult
from faninsar.stack import Stack
from faninsar.timeseries.models import LinearModel

if TYPE_CHECKING:
    from pathlib import Path

_DIGEST_A = "a" * 64
_DIGEST_B = "b" * 64
_PAIR = ("20240101", "20240113")
_PAIR_ID = "20240101_20240113"
_PAIR_B = ("20240113", "20240125")
_PAIR_B_ID = "20240113_20240125"


class _IdentityUnwrapper(SpatialUnwrapper):
    """Return supported wrapped phase as a successful spatial result."""

    def unwrap(
        self,
        wrapped_phase: torch.Tensor,
        *,
        coherence: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
    ) -> SpatialUnwrapResult:
        del coherence
        support = torch.isfinite(wrapped_phase)
        if valid_mask is not None:
            support &= valid_mask
        labels = torch.where(
            support,
            torch.zeros_like(wrapped_phase, dtype=torch.int64),
            torch.full_like(wrapped_phase, -1, dtype=torch.int64),
        )
        return SpatialUnwrapResult(
            phase=torch.where(support, wrapped_phase, torch.nan),
            valid_mask=support,
            component_labels=labels,
            reference_values=torch.zeros(1, device=wrapped_phase.device),
            converged=True,
            iterations=0,
            pcg_iterations=0,
            residual_norm=0.0,
            failure_reason=None,
        )


def _stack_with_ifg(
    tmp_path: Path,
    *,
    looks: tuple[int, int] = (1, 1),
    shape: tuple[int, int] = (2, 2),
    phase: float = 0.3,
    amplitude: float = 2.0,
) -> Stack:
    dates = _PAIR
    safe_paths = []
    for date in dates:
        path = tmp_path / f"S1A_IW_SLC__1SDV_{date}T000000.SAFE"
        path.mkdir()
        safe_paths.append(path)
    stack = LocalStack.from_paths(
        safe_paths,
        work_dir=tmp_path / "out",
        pairs=Pairs.from_names([_PAIR_ID]),
        multilook=looks,
    )
    stack.prepare_data()
    complex_ifg = np.full(shape, amplitude * np.exp(1j * phase), dtype=np.complex64)
    write_ifg_artifact(
        stack.config.work_dir / "ifg" / f"ml_{looks[0]}x{looks[1]}" / _PAIR_ID,
        pair=dates,
        looks=looks,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={"primary": _DIGEST_A, "secondary": _DIGEST_B},
        complex_ifg=complex_ifg,
        coherence=np.ones(shape, dtype=np.float32),
        valid_mask=np.ones(shape, dtype=bool),
        grid_identity=_DIGEST_A,
    )
    return stack


def _stack_with_named_pairs(
    tmp_path: Path,
    pair_ids: list[str],
    *,
    looks: tuple[int, int] = (1, 1),
    shape: tuple[int, int] = (2, 2),
) -> Stack:
    """Create a prepared Stack with one synthetic IFG per named pair."""
    dates = sorted({part for pair_id in pair_ids for part in pair_id.split("_")})
    safe_paths = []
    for date in dates:
        path = tmp_path / f"S1A_IW_SLC__1SDV_{date}T000000.SAFE"
        path.mkdir()
        safe_paths.append(path)
    stack = LocalStack.from_paths(
        safe_paths,
        work_dir=tmp_path / "out",
        pairs=Pairs.from_names(pair_ids),
        multilook=looks,
    )
    stack.prepare_data()
    for pair_id in pair_ids:
        write_ifg_artifact(
            stack.config.work_dir / "ifg" / f"ml_{looks[0]}x{looks[1]}" / pair_id,
            pair=tuple(pair_id.split("_")),  # type: ignore[arg-type]
            looks=looks,
            filter_name="none",
            filter_parameters={},
            source_manifest_digests={"primary": _DIGEST_A, "secondary": _DIGEST_B},
            complex_ifg=np.ones(shape, dtype=np.complex64),
            coherence=np.ones(shape, dtype=np.float32),
            valid_mask=np.ones(shape, dtype=bool),
            grid_identity=_DIGEST_A,
        )
    return stack


def _write_ion(
    stack: Stack,
    *,
    looks: tuple[int, int],
    shape: tuple[int, int],
    screen: float = 0.1,
    native_origin: tuple[int, int] = (0, 0),
    pair: tuple[str, str] = _PAIR,
) -> None:
    pair_id = f"{pair[0]}_{pair[1]}"
    write_ionosphere_artifact(
        ion_dir(stack.config.work_dir, pair_id, looks),
        pair=pair,
        looks=looks,
        domain="radar",
        wavelength_m=0.236,
        grid_identity=_DIGEST_A,
        method_name="ionosphere_split_spectrum",
        method_parameters={"looks": list(looks)},
        degraded=False,
        degradation_reason=None,
        runtime_fingerprint=_DIGEST_A,
        devices=("cpu",),
        source_manifest_digests={"primary": _DIGEST_A, "secondary": _DIGEST_B},
        ionosphere_phase=np.full(shape, screen, dtype=np.float32),
        nondispersive_phase=np.zeros(shape, dtype=np.float32),
        weight=np.ones(shape, dtype=np.float32),
        native_origin=native_origin,
    )


def test_apply_ionosphere_correction_writes_complex_ion_without_unwrap(
    tmp_path: Path,
) -> None:
    """Correction maps ion onto the IFG grid and commits complex_ion only."""
    stack = _stack_with_ifg(tmp_path, phase=0.3, amplitude=2.0)
    _write_ion(stack, looks=(1, 1), shape=(2, 2), screen=0.1)
    published = stack.apply_ionosphere_correction(ion_multilook=(1, 1))
    pair_root = stack.config.work_dir / "ifg" / "ml_1x1" / _PAIR_ID
    assert published[_PAIR_ID] == pair_root / "complex_ion"
    assert open_product(pair_root / "complex_ion").asset_path("complex").exists()
    assert not (pair_root / "unwrap").exists()
    corrected = stack._interferogram_provider().open(_PAIR_ID, "complex_ion").values
    np.testing.assert_allclose(np.abs(corrected), 2.0, atol=1e-5)
    np.testing.assert_allclose(np.angle(corrected), 0.2, atol=1e-5)


def test_one_ion_estimate_corrects_two_target_looks(tmp_path: Path) -> None:
    """A native ion product is reused across compatible consumer multilooks."""
    stack = _stack_with_ifg(tmp_path, looks=(1, 1), shape=(4, 4), phase=0.0, amplitude=1.0)
    write_ifg_artifact(
        stack.config.work_dir / "ifg" / "ml_2x2" / _PAIR_ID,
        pair=_PAIR,
        looks=(2, 2),
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={"primary": _DIGEST_A, "secondary": _DIGEST_B},
        complex_ifg=np.ones((2, 2), dtype=np.complex64),
        coherence=np.ones((2, 2), dtype=np.float32),
        valid_mask=np.ones((2, 2), dtype=bool),
        grid_identity=_DIGEST_A,
    )
    _write_ion(stack, looks=(2, 2), shape=(2, 2), screen=0.5, native_origin=(0, 0))
    first = stack.apply_ionosphere_correction(ion_multilook=(2, 2), multilook=(1, 1))
    second = stack.apply_ionosphere_correction(ion_multilook=(2, 2), multilook=(2, 2))
    assert first[_PAIR_ID].parent.name == _PAIR_ID
    assert second[_PAIR_ID].parent.name == _PAIR_ID
    assert first[_PAIR_ID] != second[_PAIR_ID]
    ion_root = ion_dir(stack.config.work_dir, _PAIR_ID, (2, 2))
    assert open_product(first[_PAIR_ID]).inputs["ion"] == open_product(ion_root).write_id
    assert open_product(second[_PAIR_ID]).inputs["ion"] == open_product(ion_root).write_id


def test_unwrap_source_complex_ion_does_not_require_ordinary_unwrap(
    tmp_path: Path,
) -> None:
    """Corrected unwrapping consumes complex_ion and writes unwrap_ion."""
    stack = _stack_with_ifg(tmp_path, phase=0.3)
    _write_ion(stack, looks=(1, 1), shape=(2, 2), screen=0.3)
    stack.apply_ionosphere_correction(ion_multilook=(1, 1))
    stack.unwrap(_IdentityUnwrapper(), source="complex_ion")
    pair_root = stack.config.work_dir / "ifg" / "ml_1x1" / _PAIR_ID
    assert (pair_root / "unwrap_ion" / "item.json").is_file()
    assert not (pair_root / "unwrap" / "item.json").is_file()
    phase = stack._interferogram_provider().open_stack("unwrapped_ion").values[0]
    np.testing.assert_allclose(phase, 0.0, atol=1e-5)


def test_invert_phase_selector_records_consumed_branch(tmp_path: Path) -> None:
    """Inversion phase= selects unwrap_ion and records its write ids."""
    stack = _stack_with_ifg(tmp_path, phase=0.4)
    _write_ion(stack, looks=(1, 1), shape=(2, 2), screen=0.1)
    stack.apply_ionosphere_correction(ion_multilook=(1, 1))
    stack.unwrap(_IdentityUnwrapper(), source="complex")
    stack.unwrap(_IdentityUnwrapper(), source="complex_ion")
    ordinary = stack.invert_timeseries(phase="unwrapped")
    corrected = stack.invert_timeseries(phase="unwrapped_ion", overwrite=True)
    item = open_product(stack.config.work_dir / "timeseries")
    assert item.properties["faninsar:phase_source"] == "unwrapped_ion"
    unwrap_ion = open_product(
        stack.config.work_dir / "ifg" / "ml_1x1" / _PAIR_ID / "unwrap_ion"
    )
    assert item.inputs[_PAIR_ID] == unwrap_ion.write_id
    network_result = stack._legacy_network.invert(phase="unwrapped_ion")
    assert open_product(stack.config.work_dir / "timeseries").inputs[
        _PAIR_ID
    ] == unwrap_ion.write_id
    assert not np.allclose(
        np.nan_to_num(ordinary.phase_cumulative_rad),
        np.nan_to_num(corrected.phase_cumulative_rad),
    )
    np.testing.assert_allclose(
        np.nan_to_num(network_result.phase_cumulative_rad),
        np.nan_to_num(corrected.phase_cumulative_rad),
    )


def test_named_branch_does_not_fall_back_to_ordinary(tmp_path: Path) -> None:
    """Missing or stale corrected products raise instead of switching branches."""
    stack = _stack_with_ifg(tmp_path)
    with pytest.raises(InvalidProcessingStateError, match="complex_ion"):
        stack.unwrap(_IdentityUnwrapper(), source="complex_ion")
    stack.unwrap(_IdentityUnwrapper())
    with pytest.raises(InvalidProcessingStateError, match="unwrapped_ion"):
        stack.invert_timeseries(phase="unwrapped_ion")
    with pytest.raises(TypeError, match="ionosphere_corrected"):
        stack.invert_timeseries(ionosphere_corrected=True)
    with pytest.raises(TypeError, match="ionosphere_corrected"):
        stack._legacy_network.invert(ionosphere_corrected=True)


def test_status_reports_pair_owned_ion_branches(tmp_path: Path) -> None:
    """status() discovers nested unwrap/ion siblings, not top-level trees."""
    stack = _stack_with_ifg(tmp_path)
    _write_ion(stack, looks=(1, 1), shape=(2, 2))
    stack.apply_ionosphere_correction(ion_multilook=(1, 1))
    stack.unwrap(_IdentityUnwrapper(), source="complex_ion")
    report = stack.status()
    assert _PAIR_ID in report["complex_ion"]["committed"]
    assert _PAIR_ID in report["unwrap_ion"]["committed"]
    assert _PAIR_ID in report["ionosphere"]["committed"]
    assert _PAIR_ID in report["unwrap"]["missing"]


def test_collection_item_omits_absent_ion_assets_on_ordinary_only(
    tmp_path: Path,
) -> None:
    """Ordinary item() metadata omits missing ion siblings without raising."""
    stack = _stack_with_ifg(tmp_path)
    stack.unwrap(_IdentityUnwrapper())
    item = stack._interferogram_provider().item(_PAIR_ID)
    assert "complex" in item["assets"]
    assert "complex_ion" not in item["assets"]
    assert "unwrapped_ion" not in item["assets"]
    assert "wrapped_ion" not in item["assets"]
    with pytest.raises(InvalidProcessingStateError, match="complex_ion"):
        stack._interferogram_provider().path(_PAIR_ID, "complex_ion")
    with pytest.raises(InvalidProcessingStateError, match="complex_ion"):
        stack._interferogram_provider().open(_PAIR_ID, "complex_ion")


def test_collection_item_still_rejects_corrupt_original_ifg(tmp_path: Path) -> None:
    """item() must not swallow original IFG corruption while omitting ion assets."""
    stack = _stack_with_ifg(tmp_path)
    broken = stack.config.work_dir / "ifg" / "ml_1x1" / _PAIR_ID / "item.json"
    broken.write_text("{ not valid json", encoding="utf-8")
    with pytest.raises(InvalidProcessingStateError):
        stack._interferogram_provider().item(_PAIR_ID)


def test_corrected_only_network_admits_explicit_unwrapped_ion(tmp_path: Path) -> None:
    """Corrected-only workspaces expose Network.invert(phase='unwrapped_ion')."""
    stack = _stack_with_ifg(tmp_path)
    _write_ion(stack, looks=(1, 1), shape=(2, 2))
    stack.apply_ionosphere_correction(ion_multilook=(1, 1))
    stack.unwrap(_IdentityUnwrapper(), source="complex_ion")
    assert stack.analysis_ready
    assert stack._legacy_network is not None
    network = Network(stack.config.work_dir)
    result = network.invert(phase="unwrapped_ion")
    item = open_product(stack.config.work_dir / "timeseries")
    unwrap_ion = open_product(
        stack.config.work_dir / "ifg" / "ml_1x1" / _PAIR_ID / "unwrap_ion"
    )
    assert item.properties["faninsar:phase_source"] == "unwrapped_ion"
    assert item.inputs[_PAIR_ID] == unwrap_ion.write_id
    assert result is not None
    with pytest.raises(RuntimeError, match="cannot be opened for inversion"):
        network.invert()


def test_mixed_pair_unwrap_branches_do_not_admit_or_mix(tmp_path: Path) -> None:
    """A network that mixes ordinary and ion unwraps is not analysis-ready."""
    stack = _stack_with_named_pairs(tmp_path, [_PAIR_ID, _PAIR_B_ID])
    _write_ion(stack, looks=(1, 1), shape=(2, 2), pair=_PAIR)
    _write_ion(stack, looks=(1, 1), shape=(2, 2), pair=_PAIR_B)
    stack.apply_ionosphere_correction(ion_multilook=(1, 1))
    write_unwrapped_artifact(
        stack.config.work_dir / "ifg" / "ml_1x1" / _PAIR_ID,
        unwrapped_phase=np.full((2, 2), 1.0, dtype=np.float32),
        connected_components=np.ones((2, 2), dtype=np.int64),
        method="identity",
        method_parameters={},
        ifg_manifest_digest=open_product(
            stack.config.work_dir / "ifg" / "ml_1x1" / _PAIR_ID
        ).write_id,
        source="complex",
    )
    write_unwrapped_artifact(
        stack.config.work_dir / "ifg" / "ml_1x1" / _PAIR_B_ID,
        unwrapped_phase=np.full((2, 2), 2.0, dtype=np.float32),
        connected_components=np.ones((2, 2), dtype=np.int64),
        method="identity",
        method_parameters={},
        ifg_manifest_digest=open_product(
            stack.config.work_dir / "ifg" / "ml_1x1" / _PAIR_B_ID
        ).write_id,
        source="complex_ion",
    )
    stack._refresh_network()
    assert not stack.analysis_ready
    assert stack._legacy_network is None
    np.testing.assert_allclose(
        stack._interferogram_provider().open(_PAIR_ID, "unwrapped").values, 1.0
    )
    np.testing.assert_allclose(
        stack._interferogram_provider().open(_PAIR_B_ID, "unwrapped_ion").values, 2.0
    )
    with pytest.raises(InvalidProcessingStateError):
        stack._interferogram_provider().open(_PAIR_ID, "unwrapped_ion")
    with pytest.raises(FileNotFoundError):
        stack._interferogram_provider().open(_PAIR_B_ID, "unwrapped")


def test_network_nsbas_routes_selected_unwrapped_ion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NSBAS invert consumes the selected unwrap_ion matrix and provenance."""
    stack = _stack_with_ifg(tmp_path)
    _write_ion(stack, looks=(1, 1), shape=(2, 2))
    stack.apply_ionosphere_correction(ion_multilook=(1, 1))
    pair_root = stack.config.work_dir / "ifg" / "ml_1x1" / _PAIR_ID
    ifg_id = open_product(pair_root).write_id
    write_unwrapped_artifact(
        pair_root,
        unwrapped_phase=np.full((2, 2), 11.0, dtype=np.float32),
        connected_components=np.zeros((2, 2), dtype=np.int64),
        method="identity",
        method_parameters={},
        ifg_manifest_digest=ifg_id,
        source="complex",
    )
    write_unwrapped_artifact(
        pair_root,
        unwrapped_phase=np.full((2, 2), 22.0, dtype=np.float32),
        connected_components=np.zeros((2, 2), dtype=np.int64),
        method="identity",
        method_parameters={},
        ifg_manifest_digest=ifg_id,
        source="complex_ion",
    )
    stack._refresh_network()
    captured: dict[str, object] = {}

    def fake_nsbas(received: object, *, model: object, **_kwargs: object) -> tuple:
        captured["matrix"] = np.asarray(received.unwrapped_matrix())  # type: ignore[attr-defined]
        captured["model"] = model
        n_pixels = int(captured["matrix"].shape[1])  # type: ignore[union-attr]
        n_pairs = len(received.pairs)  # type: ignore[attr-defined]
        n_dates = len(received.pairs.dates)  # type: ignore[attr-defined]
        return (
            np.zeros((n_dates - 1, n_pixels), dtype=np.float64),
            None,
            np.zeros((n_pairs, n_pixels), dtype=np.float64),
            None,
        )

    monkeypatch.setattr(import_module("faninsar.timeseries.invert"), "invert", fake_nsbas)
    model = LinearModel(pd.DatetimeIndex(stack.pairs.dates.astype("datetime64[ns]")))
    result = stack._legacy_network.invert(phase="unwrapped_ion", model=model)
    np.testing.assert_allclose(captured["matrix"], 22.0)
    assert isinstance(captured["model"], LinearModel)
    item = open_product(stack.config.work_dir / "timeseries")
    unwrap_ion = open_product(pair_root / "unwrap_ion")
    assert item.properties["faninsar:phase_source"] == "unwrapped_ion"
    assert item.inputs[_PAIR_ID] == unwrap_ion.write_id
    assert result.metadata["method"] == "nsbas"

    captured.clear()
    ordinary = stack._legacy_network.invert(phase="unwrapped", model=model)
    np.testing.assert_allclose(captured["matrix"], 11.0)
    ordinary_item = open_product(stack.config.work_dir / "timeseries")
    unwrap = open_product(pair_root / "unwrap")
    assert ordinary_item.properties["faninsar:phase_source"] == "unwrapped"
    assert ordinary_item.inputs[_PAIR_ID] == unwrap.write_id
    assert ordinary.metadata["method"] == "nsbas"


def test_network_nsbas_unwrapped_ion_uses_existing_linear_model(
    tmp_path: Path,
) -> None:
    """Corrected NSBAS input selection reaches the existing LinearModel solver."""
    stack = _stack_with_ifg(tmp_path)
    _write_ion(stack, looks=(1, 1), shape=(2, 2))
    stack.apply_ionosphere_correction(ion_multilook=(1, 1))
    stack.unwrap(_IdentityUnwrapper(), source="complex_ion")
    model = LinearModel(pd.DatetimeIndex(stack.pairs.dates.astype("datetime64[ns]")))
    result = stack._legacy_network.invert(phase="unwrapped_ion", model=model)
    item = open_product(stack.config.work_dir / "timeseries")
    unwrap_ion = open_product(
        stack.config.work_dir / "ifg" / "ml_1x1" / _PAIR_ID / "unwrap_ion"
    )
    assert item.properties["faninsar:phase_source"] == "unwrapped_ion"
    assert item.inputs[_PAIR_ID] == unwrap_ion.write_id
    assert result.metadata["method"] == "nsbas"
    assert result.phase_cumulative_rad.shape[0] == 2


def _rewrite_ifg_write_id(root: Path) -> None:
    """Stamp a fresh IFG write id without replacing nested siblings."""
    payload = json.loads((root / "item.json").read_text(encoding="utf-8"))
    payload["properties"]["faninsar:write_id"] = new_write_id()
    (root / "item.json").write_text(json.dumps(payload), encoding="utf-8")


def _pair_layers(stack: Stack, pair_id: str = _PAIR_ID) -> InterferogramLayers:
    """Return the explicit per-pair layer handle without requiring a Reference."""
    root = stack.config.work_dir / "ifg" / "ml_1x1" / pair_id
    store = InterferogramArtifactStore.open(root)
    return InterferogramLayers(
        open_product(store.root, kind="ifg"), store.shape, store.looks
    )


def test_missing_optional_unwrap_layer_handles_raise_file_not_found(
    tmp_path: Path,
) -> None:
    """Absent unwrap siblings raise FileNotFoundError on explicit layer handles."""
    ifg = _pair_layers(_stack_with_ifg(tmp_path))
    with pytest.raises(FileNotFoundError, match="unwrapped result"):
        ifg.unwrapped_phase
    with pytest.raises(FileNotFoundError, match="unwrapped result"):
        ifg.connected_components
    with pytest.raises(FileNotFoundError, match="unwrapped result"):
        ifg.unwrapped_ion
    with pytest.raises(FileNotFoundError, match="unwrapped result"):
        ifg.connected_components_ion
    with pytest.raises(FileNotFoundError, match="complex_ion"):
        ifg.complex_ion
    with pytest.raises(FileNotFoundError, match="complex_ion"):
        ifg.wrapped_ion


def test_stale_unwrap_layer_handles_raise_invalid_state(tmp_path: Path) -> None:
    """Present unwrap siblings bound to a replaced IFG still fail closed."""
    stack = _stack_with_ifg(tmp_path)
    stack.unwrap(_IdentityUnwrapper())
    root = stack.config.work_dir / "ifg" / "ml_1x1" / _PAIR_ID
    _rewrite_ifg_write_id(root)
    ifg = _pair_layers(stack)
    with pytest.raises(InvalidProcessingStateError):
        ifg.unwrapped_phase
    with pytest.raises(InvalidProcessingStateError):
        ifg.connected_components


def test_stale_unwrap_ion_layer_handle_raises_invalid_state(tmp_path: Path) -> None:
    """Present unwrap_ion siblings bound to a replaced IFG still fail closed."""
    stack = _stack_with_ifg(tmp_path)
    _write_ion(stack, looks=(1, 1), shape=(2, 2))
    stack.apply_ionosphere_correction(ion_multilook=(1, 1))
    stack.unwrap(_IdentityUnwrapper(), source="complex_ion")
    _rewrite_ifg_write_id(stack.config.work_dir / "ifg" / "ml_1x1" / _PAIR_ID)
    ifg = _pair_layers(stack)
    with pytest.raises(InvalidProcessingStateError):
        ifg.unwrapped_ion
    with pytest.raises(InvalidProcessingStateError):
        ifg.connected_components_ion
