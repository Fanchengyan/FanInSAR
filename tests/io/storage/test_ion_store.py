"""Tests for the ionosphere products (PROPOSAL-0036, PROPOSAL-0059)."""

from __future__ import annotations

import json
import shutil

import numpy as np
import pytest

from faninsar.core.sar_tools import Look
from faninsar.io.storage._validity import STORAGE_PROFILE, STORAGE_PROFILE_KEY
from faninsar.io.storage._zarr_stac import read_zarr_array
from faninsar.io.storage.ifg_store import (
    InterferogramArtifactStore,
    write_ifg_artifact,
    write_unwrapped_artifact,
)
from faninsar.io.storage.ifg_store import write_complex_ion_artifact
from faninsar.io.storage.ion_store import (
    IonosphereArtifactStore,
    ion_dir,
    write_ionosphere_artifact,
)
from faninsar.io.storage.product import open_product
from faninsar.processing.errors import InvalidProcessingStateError

_DIGEST = "a" * 64
_PAIR = "20240101_20240113"


def _expected_screen() -> np.ndarray:
    return np.linspace(-0.1, 0.1, 16, dtype=np.float32).reshape(4, 4)


def _write(
    root,
    *,
    degraded: bool = False,
    degradation_reason: str | None = None,
    replace_existing: bool = False,
) -> IonosphereArtifactStore:
    return write_ionosphere_artifact(
        root,
        pair=("20240101", "20240113"),
        looks=(1, 1),
        domain="radar",
        wavelength_m=0.236,
        grid_identity=_DIGEST,
        method_name="ionosphere_split_spectrum",
        method_parameters={"f0_hz": 1257.5e6, "looks": [1, 1]},
        degraded=degraded,
        degradation_reason=degradation_reason,
        runtime_fingerprint=_DIGEST,
        devices=("cpu",),
        source_manifest_digests={"primary": _DIGEST, "secondary": _DIGEST},
        ionosphere_phase=_expected_screen(),
        nondispersive_phase=np.zeros((4, 4), dtype=np.float32),
        weight=np.ones((4, 4), dtype=np.float32),
        replace_existing=replace_existing,
    )


def _unwrapped_ifg(work) -> InterferogramArtifactStore:
    """Commit one IFG and its unwrap product; return the IFG store."""
    phase = np.full((4, 4), 0.3, dtype=np.float32)
    store = write_ifg_artifact(
        work / "ifg" / "ml_1x1" / _PAIR,
        pair=("20240101", "20240113"),
        looks=(1, 1),
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={"primary": _DIGEST, "secondary": _DIGEST},
        complex_ifg=np.exp(1j * phase.astype(np.float64)),
        coherence=np.ones((4, 4), dtype=np.float32),
    )
    write_unwrapped_artifact(
        store.root,
        unwrapped_phase=phase,
        connected_components=np.zeros((4, 4), dtype=np.int32),
        method="SpatialIRLS",
        method_parameters={},
        ifg_manifest_digest=store.write_id,
    )
    return store


def test_ion_artifact_roundtrip(tmp_path) -> None:
    root = ion_dir(tmp_path, _PAIR, (1, 1))
    store = _write(root)
    assert store.pair == ("20240101", "20240113")
    assert store.looks == Look(1, 1)
    assert store.degraded is False
    assert store.degradation_reason is None
    assert store.runtime_fingerprint == _DIGEST
    assert store.devices == ("cpu",)
    assert store.method_name == "ionosphere_split_spectrum"
    assert store.method_parameters["f0_hz"] == 1257.5e6
    assert store.source_manifest_digests == {"primary": _DIGEST, "secondary": _DIGEST}
    assert store.sample_center_anchor == (0.0, 0.0)
    assert store.sample_spacing == (1.0, 1.0)
    artifact = store.read()
    np.testing.assert_allclose(artifact.ionosphere_phase, _expected_screen(), atol=1e-7)
    np.testing.assert_allclose(artifact.weight, 1.0)
    item = json.loads((root / "item.json").read_text())
    assert item["properties"]["faninsar:kind"] == "ion"
    assert item["properties"][STORAGE_PROFILE_KEY] == STORAGE_PROFILE
    assert item["properties"]["faninsar:sample_center_anchor"] == [0.0, 0.0]
    assert item["properties"]["faninsar:sample_spacing"] == [1.0, 1.0]
    with pytest.raises(InvalidProcessingStateError, match="already exists"):
        _write(root)


def test_ion_artifact_masks_zero_filled_payload_without_losing_valid_zero(
    tmp_path,
) -> None:
    """Native ion payloads retain an explicit mask instead of a zero sentinel."""
    root = ion_dir(tmp_path, _PAIR, (1, 1))
    valid = np.array(
        [[True, False], [True, True]],
        dtype=bool,
    )
    store = write_ionosphere_artifact(
        root,
        pair=("20240101", "20240113"),
        looks=(1, 1),
        domain="radar",
        wavelength_m=0.236,
        grid_identity=_DIGEST,
        method_name="ionosphere_split_spectrum",
        method_parameters={"f0_hz": 1257.5e6, "looks": [1, 1]},
        degraded=False,
        degradation_reason=None,
        runtime_fingerprint=_DIGEST,
        devices=("cpu",),
        source_manifest_digests={"primary": _DIGEST, "secondary": _DIGEST},
        ionosphere_phase=np.array([[0.0, np.nan], [1.0, -1.0]], dtype=np.float32),
        nondispersive_phase=np.array([[0.0, np.nan], [2.0, -2.0]], dtype=np.float32),
        weight=np.array([[0.0, np.nan], [0.25, 1.0]], dtype=np.float32),
        valid_mask=valid,
    )

    artifact = store.read()
    np.testing.assert_array_equal(artifact.valid_mask, valid)
    assert artifact.ionosphere_phase[0, 0] == 0.0
    assert artifact.weight[0, 0] == 0.0
    assert np.isnan(artifact.ionosphere_phase[0, 1])
    assert np.isnan(artifact.weight[0, 1])
    product = open_product(root, kind="ion")
    np.testing.assert_array_equal(
        read_zarr_array(product.asset_path("valid_mask")), valid
    )
    assert read_zarr_array(product.asset_path("ionosphere_phase"))[0, 1] == 0.0
    assert read_zarr_array(product.asset_path("weight"))[0, 1] == 0.0


def test_open_ion_store_rejects_replacement_before_read(tmp_path) -> None:
    """An open store cannot combine assets from a replacement write."""
    root = ion_dir(tmp_path, _PAIR, (1, 1))
    stale = _write(root)
    _write(root, replace_existing=True)

    with pytest.raises(InvalidProcessingStateError, match="replaced after opening"):
        stale.read()


@pytest.mark.parametrize("has_mask", [True, False])
def test_pre_profile_ion_reads_optional_mask(tmp_path, has_mask: bool) -> None:
    """A legacy product retains its values and applies any persisted support."""
    import zarr

    root = tmp_path / "ion"
    _write(root)
    item_path = root / "item.json"
    item = json.loads(item_path.read_text())
    del item["properties"][STORAGE_PROFILE_KEY]
    if has_mask:
        mask = zarr.open_array(str(root / "valid_mask.zarr"), mode="r+")
        mask[0, 1] = False
    else:
        del item["assets"]["valid_mask"]
        shutil.rmtree(root / "valid_mask.zarr")
    item_path.write_text(json.dumps(item))

    artifact = IonosphereArtifactStore.open(root).read()
    if has_mask:
        assert not artifact.valid_mask[0, 1]
        assert np.isnan(artifact.ionosphere_phase[0, 1])
    else:
        assert artifact.valid_mask is None
        np.testing.assert_array_equal(artifact.ionosphere_phase, _expected_screen())


def test_ion_rejects_malformed_optional_mask(tmp_path) -> None:
    """An existing mask must still have the required boolean dtype."""
    from faninsar.io.storage._zarr_stac import write_zarr_array

    root = tmp_path / "ion"
    _write(root)
    shutil.rmtree(root / "valid_mask.zarr")
    write_zarr_array(root / "valid_mask.zarr", np.ones((4, 4), dtype=np.uint8))
    with pytest.raises(InvalidProcessingStateError, match="validity mask"):
        IonosphereArtifactStore.open(root).read()


def test_degraded_metadata_contract(tmp_path) -> None:
    with pytest.raises(InvalidProcessingStateError, match="degradation reason"):
        _write(tmp_path / "a", degraded=True)
    with pytest.raises(InvalidProcessingStateError, match="degradation reason"):
        _write(tmp_path / "b", degradation_reason="narrow-band mode")
    store = _write(tmp_path / "c", degraded=True, degradation_reason="narrow-band mode")
    assert store.degraded is True
    assert store.degradation_reason == "narrow-band mode"


def test_complex_ion_is_a_pair_sibling_bound_to_ifg_and_ion(tmp_path) -> None:
    store = _unwrapped_ifg(tmp_path)
    ion = _write(ion_dir(tmp_path, _PAIR, (1, 1)))
    original = store.read().complex
    product = write_complex_ion_artifact(
        store.root,
        complex_ifg=original * np.exp(-1j * 0.1),
        valid_mask=np.ones(store.shape, dtype=bool),
        ion_write_id=ion.write_id,
        ion_looks=(1, 1),
        interpolation="masked_bilinear_unwrapped",
        source_anchor=ion.sample_center_anchor,
        source_spacing=ion.sample_spacing,
        target_anchor=(0.0, 0.0),
        target_spacing=(1.0, 1.0),
    )
    assert product.path == store.root / "complex_ion"
    assert product.inputs == {"ifg": store.write_id, "ion": ion.write_id}
    stored = open_product(product.path, kind="complex_ion").read("complex")
    np.testing.assert_allclose(np.abs(stored), np.abs(original), atol=1e-6)
    with pytest.raises(InvalidProcessingStateError, match="already exists"):
        write_complex_ion_artifact(
            store.root,
            complex_ifg=original,
            valid_mask=np.ones(store.shape, dtype=bool),
            ion_write_id=ion.write_id,
            ion_looks=(1, 1),
            interpolation="masked_bilinear_unwrapped",
            source_anchor=ion.sample_center_anchor,
            source_spacing=ion.sample_spacing,
            target_anchor=(0.0, 0.0),
            target_spacing=(1.0, 1.0),
        )


def test_replacing_ordinary_unwrap_leaves_complex_ion(tmp_path) -> None:
    store = _unwrapped_ifg(tmp_path)
    ion = _write(ion_dir(tmp_path, _PAIR, (1, 1)))
    product = write_complex_ion_artifact(
        store.root,
        complex_ifg=store.read().complex * np.exp(-1j * 0.1),
        valid_mask=np.ones(store.shape, dtype=bool),
        ion_write_id=ion.write_id,
        ion_looks=(1, 1),
        interpolation="masked_bilinear_unwrapped",
        source_anchor=ion.sample_center_anchor,
        source_spacing=ion.sample_spacing,
        target_anchor=(0.0, 0.0),
        target_spacing=(1.0, 1.0),
    )
    write_unwrapped_artifact(
        store.root,
        unwrapped_phase=np.ones((4, 4), dtype=np.float32),
        connected_components=np.zeros((4, 4), dtype=np.int32),
        method="SpatialIRLS",
        method_parameters={},
        ifg_manifest_digest=store.write_id,
        replace_existing=True,
    )
    assert open_product(product.path, kind="complex_ion").write_id == product.write_id
    assert store.has_unwrapped()
