"""Self-describing IFG, unwrap/ion, and scene-geometry Zarr payload names."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from faninsar.io.storage.ifg_store import (
    InterferogramArtifactStore,
    ifg_artifact_dir,
    write_complex_ion_artifact,
    write_ifg_artifact,
    write_unwrapped_artifact,
)
from faninsar.io.storage.ion_store import ion_dir, write_ionosphere_artifact
from faninsar.io.storage.product import ITEM_NAME, open_product
from faninsar.io.storage.scene_geometry import (
    SCENE_GEOMETRY_ASSETS,
    commit_scene_geometry,
    read_scene_geometry,
)
from faninsar.io.storage.scene_store import CoregisteredSceneStore, write_scene
from faninsar.processing.errors import InvalidProcessingStateError

if TYPE_CHECKING:
    from pathlib import Path

_PAIR = ("20170110", "20170122")
_SOURCES = {"primary": "a" * 64, "secondary": "b" * 64}


def _ifg_arrays(shape: tuple[int, int] = (2, 3)) -> dict[str, np.ndarray]:
    """Return canonical IFG layers including a mixed support mask."""
    complex_ifg = np.full(shape, 1.0 + 2.0j, dtype=np.complex64)
    complex_ifg[0, 0] = 0.0 + 0.0j
    mask = np.ones(shape, dtype=bool)
    mask[-1, -1] = False
    return {
        "complex": complex_ifg,
        "coherence": np.full(shape, 0.75, dtype=np.float32),
        "valid_mask": mask,
    }


def _write_ifg(
    tmp_path: Path,
    *,
    looks: tuple[int, int] = (4, 2),
    domain: str = "radar",
    representation: str = "merged",
    burst_id: str | None = None,
    **overrides: object,
) -> InterferogramArtifactStore:
    """Commit one IFG product through the public writer."""
    arrays = _ifg_arrays()
    kwargs: dict[str, object] = {
        "pair": _PAIR,
        "looks": looks,
        "domain": domain,
        "filter_name": "none",
        "filter_parameters": {},
        "source_manifest_digests": dict(_SOURCES),
        "complex_ifg": arrays["complex"],
        "coherence": arrays["coherence"],
        "valid_mask": arrays["valid_mask"],
        "representation": representation,
        "burst_id": burst_id,
    }
    if domain == "geo":
        kwargs.setdefault("grid_identity", "c" * 64)
        kwargs.setdefault("crs", "EPSG:4326")
        kwargs.setdefault("transform", (1.0, 0.0, 0.0, 0.0, -1.0, 0.0))
    kwargs.update(overrides)
    root = ifg_artifact_dir(
        tmp_path / "work",
        looks,
        _PAIR,
        representation=representation,
        burst_id=burst_id,
    )
    return write_ifg_artifact(root, **kwargs)  # type: ignore[arg-type]


def _rewrite_short_hrefs(root: Path) -> None:
    """Move payloads to the legacy ``<asset>.zarr`` names and record those hrefs."""
    item_path = root / ITEM_NAME
    item = json.loads(item_path.read_text(encoding="utf-8"))
    for name, asset in item["assets"].items():
        href = str(asset["href"])
        short = f"{name}.zarr"
        if href != short:
            (root / href).rename(root / short)
        asset["href"] = short
    item_path.write_text(json.dumps(item), encoding="utf-8")


def _set_href(root: Path, name: str, href: str) -> None:
    """Overwrite one recorded asset href without moving the payload."""
    item_path = root / ITEM_NAME
    item = json.loads(item_path.read_text(encoding="utf-8"))
    item["assets"][name]["href"] = href
    item_path.write_text(json.dumps(item), encoding="utf-8")


def _write_ion(work: Path, looks: tuple[int, int] = (4, 2)) -> object:
    """Commit the ion estimate consumed by complex_ion tests."""
    shape = (2, 3)
    return write_ionosphere_artifact(
        ion_dir(work, f"{_PAIR[0]}_{_PAIR[1]}", looks),
        pair=_PAIR,
        looks=looks,
        domain="radar",
        wavelength_m=0.236,
        grid_identity="c" * 64,
        method_name="ionosphere_split_spectrum",
        method_parameters={"looks": list(looks)},
        degraded=False,
        degradation_reason=None,
        runtime_fingerprint="d" * 64,
        devices=("cpu",),
        source_manifest_digests=dict(_SOURCES),
        ionosphere_phase=np.full(shape, 0.1, dtype=np.float32),
        nondispersive_phase=np.zeros(shape, dtype=np.float32),
        weight=np.ones(shape, dtype=np.float32),
    )


def _reference_scene(tmp_path: Path) -> CoregisteredSceneStore:
    """Commit one radar Reference scene used by geometry tests."""
    payload = np.ones((2, 3), dtype=np.complex64)
    return write_scene(
        tmp_path / "coreg" / "20170110",
        date_id="20170110",
        reference_id="20170110",
        domain="radar",
        units=[
            {
                "tag": "IW1_b0",
                "payload": payload,
                "row_origin": 0,
                "col_origin": 0,
            }
        ],
        properties={"faninsar:radar_geometry": {"placeholder": True}},
    )


def _geometry_fields() -> dict[str, np.ndarray]:
    """Return six distinct geometry rasters on the Reference grid."""
    fields = {
        name: np.full((2, 3), float(index), dtype=np.float64)
        for index, name in enumerate(SCENE_GEOMETRY_ASSETS)
    }
    fields["geom_flags"] = np.arange(6, dtype=np.uint8).reshape(2, 3)
    return fields


def test_ifg_write_records_self_describing_hrefs_and_reopens(
    tmp_path: Path,
) -> None:
    """Native coherence stores zero while its computed view honours support."""
    arrays = _ifg_arrays()
    arrays["valid_mask"] = np.ones((2, 3), dtype=bool)
    arrays["coherence"][-1, -1] = np.nan
    store = _write_ifg(
        tmp_path,
        coherence=arrays["coherence"],
        valid_mask=arrays["valid_mask"],
    )
    product = open_product(store.root, kind="ifg")
    assert set(product.assets) == {
        "complex",
        "coherence",
        "valid_mask",
        "coherence_valid_mask",
    }
    assert product.assets["complex"]["href"] == (
        "complex_ml4x2_20170110-20170122_radar.zarr"
    )
    assert product.assets["coherence"]["href"] == (
        "coherence_ml4x2_20170110-20170122_radar.zarr"
    )
    assert product.assets["valid_mask"]["href"] == (
        "valid_mask_ml4x2_20170110-20170122_radar.zarr"
    )
    assert product.assets["coherence_valid_mask"]["href"] == (
        "coherence_valid_mask_ml4x2_20170110-20170122_radar.zarr"
    )
    assert product.assets["coherence"]["faninsar:valid_mask"] == (
        "coherence_valid_mask"
    )
    assert (store.root / "complex.zarr").exists() is False
    reopened = InterferogramArtifactStore.open(store.root).read()
    expected_complex = arrays["complex"].copy()
    expected_complex[~arrays["valid_mask"]] = 0
    np.testing.assert_array_equal(reopened.complex, expected_complex)
    raw_coherence = product.read("coherence")
    assert raw_coherence[-1, -1] == 0.0
    np.testing.assert_array_equal(reopened.valid_mask, arrays["valid_mask"])
    assert reopened.coherence is not None
    assert np.isnan(reopened.coherence[-1, -1])
    assert reopened.coherence_valid_mask is not None
    assert not reopened.coherence_valid_mask[-1, -1]
    wrapped = InterferogramArtifactStore.open(store.root).read_layer("wrapped_phase")
    expected = np.angle(arrays["complex"])
    expected[~arrays["valid_mask"]] = np.nan
    np.testing.assert_array_equal(wrapped, expected)


def test_unit_looks_and_geo_domain_are_literal(tmp_path: Path) -> None:
    """``1x1`` omits the look marker; geo products keep domain last."""
    radar = _write_ifg(tmp_path / "radar", looks=(1, 1))
    assert open_product(radar.root, kind="ifg").assets["complex"]["href"] == (
        "complex_20170110-20170122_radar.zarr"
    )
    geo = _write_ifg(tmp_path / "geo", looks=(2, 1), domain="geo")
    assert open_product(geo.root, kind="ifg").assets["complex"]["href"] == (
        "complex_ml2x1_20170110-20170122_geo.zarr"
    )


def test_burst_ifg_uses_the_recorded_burst_id(tmp_path: Path) -> None:
    """Burst payloads keep the opaque ``burst_id``; they do not invent a numeric id."""
    store = _write_ifg(
        tmp_path,
        looks=(4, 2),
        representation="burst",
        burst_id="f0_IW1_b0",
    )
    href = open_product(store.root, kind="ifg").assets["complex"]["href"]
    assert href == "complex_ml4x2_20170110-20170122_f0_IW1_b0_radar.zarr"


def test_legacy_short_hrefs_still_reopen(tmp_path: Path) -> None:
    """A recorded ``complex.zarr`` href is honoured without renaming the product."""
    arrays = _ifg_arrays()
    store = _write_ifg(tmp_path)
    write_id = store.write_id
    _rewrite_short_hrefs(store.root)
    product = open_product(store.root, kind="ifg")
    assert product.write_id == write_id
    assert product.assets["complex"]["href"] == "complex.zarr"
    reopened = InterferogramArtifactStore.open(store.root).read()
    expected_complex = arrays["complex"].copy()
    expected_complex[~arrays["valid_mask"]] = 0
    np.testing.assert_array_equal(reopened.complex, expected_complex)
    np.testing.assert_array_equal(reopened.valid_mask, arrays["valid_mask"])
    wrapped = reopened.wrapped_phase
    expected = np.angle(arrays["complex"])
    expected[~arrays["valid_mask"]] = np.nan
    np.testing.assert_array_equal(wrapped, expected)


def test_malformed_recorded_href_does_not_fall_back(tmp_path: Path) -> None:
    """A wrong basename cannot be guessed from the asset key or sibling files."""
    store = _write_ifg(tmp_path)
    payload = store.root / "complex_ml4x2_20170110-20170122_radar.zarr"
    assert payload.is_dir()
    _set_href(store.root, "complex", "complex.zarr")
    with pytest.raises(InvalidProcessingStateError):
        InterferogramArtifactStore.open(store.root).read_layer("complex")
    _set_href(store.root, "complex", "../escape.zarr")
    with pytest.raises(InvalidProcessingStateError):
        InterferogramArtifactStore.open(store.root).read_layer("complex")
    assert payload.is_dir()


def test_unwrap_and_ion_branches_use_branch_labels(tmp_path: Path) -> None:
    """Ordinary and ion rasters keep stable keys and branch-aware filenames."""
    store = _write_ifg(tmp_path)
    ion = _write_ion(tmp_path / "work")
    extra = store.read().valid_mask.copy()
    extra[0, 0] = False
    write_unwrapped_artifact(
        store.root,
        unwrapped_phase=np.full(store.shape, 0.3, dtype=np.float32),
        connected_components=np.ones(store.shape, dtype=np.int32),
        method="snaphu",
        method_parameters={},
        ifg_manifest_digest=store.write_id,
        extra_layers={"valid_mask": extra},
    )
    unwrap = open_product(store.root / "unwrap", kind="unwrap")
    assert set(unwrap.assets) == {
        "unwrapped_phase",
        "connected_components",
        "valid_mask",
    }
    assert unwrap.assets["unwrapped_phase"]["href"] == (
        "unwrapped_phase_ml4x2_20170110-20170122_radar.zarr"
    )
    assert unwrap.assets["connected_components"]["href"] == (
        "connected_components_ml4x2_20170110-20170122_radar.zarr"
    )
    assert unwrap.assets["valid_mask"]["href"] == (
        "valid_mask_ml4x2_20170110-20170122_radar.zarr"
    )
    np.testing.assert_array_equal(unwrap.read("valid_mask"), extra)

    corrected = store.read().complex * np.exp(-1j * 0.1)
    ion_mask = np.array([[True, False, True], [True, True, True]], dtype=bool)
    ion_product = write_complex_ion_artifact(
        store.root,
        complex_ifg=corrected,
        valid_mask=ion_mask,
        ion_write_id=ion.write_id,
        ion_looks=ion.looks,
        interpolation="masked_bilinear_unwrapped",
        source_anchor=ion.sample_center_anchor,
        source_spacing=ion.sample_spacing,
        target_anchor=(0.0, 0.0),
        target_spacing=(1.0, 1.0),
    )
    assert set(ion_product.assets) == {"complex", "valid_mask"}
    assert ion_product.assets["complex"]["href"] == (
        "complex_ion_ml4x2_20170110-20170122_radar.zarr"
    )
    assert ion_product.assets["valid_mask"]["href"] == (
        "valid_mask_ion_ml4x2_20170110-20170122_radar.zarr"
    )
    expected_corrected = corrected.copy()
    expected_corrected[~ion_mask] = 0
    np.testing.assert_array_equal(ion_product.read("complex"), expected_corrected)
    np.testing.assert_array_equal(ion_product.read("valid_mask"), ion_mask)
    wrapped_ion = InterferogramArtifactStore.open(store.root).read_layer("wrapped_ion")
    expected_wrapped_ion = np.angle(corrected)
    expected_wrapped_ion[~ion_mask] = np.nan
    np.testing.assert_allclose(
        wrapped_ion, expected_wrapped_ion, atol=1e-6, equal_nan=True
    )

    write_unwrapped_artifact(
        store.root,
        unwrapped_phase=np.full(store.shape, 0.4, dtype=np.float32),
        connected_components=np.full(store.shape, 7, dtype=np.int32),
        method="snaphu",
        method_parameters={},
        ifg_manifest_digest=store.write_id,
        source="complex_ion",
        extra_layers={"valid_mask": ion_mask},
    )
    unwrap_ion = open_product(store.root / "unwrap_ion", kind="unwrap_ion")
    assert unwrap_ion.assets["unwrapped_phase"]["href"] == (
        "unwrapped_phase_ion_ml4x2_20170110-20170122_radar.zarr"
    )
    assert unwrap_ion.assets["connected_components"]["href"] == (
        "connected_components_ion_ml4x2_20170110-20170122_radar.zarr"
    )
    assert unwrap_ion.assets["valid_mask"]["href"] == (
        "valid_mask_ion_ml4x2_20170110-20170122_radar.zarr"
    )
    artifact = InterferogramArtifactStore.open(store.root).read_unwrapped(
        source="complex_ion"
    )
    np.testing.assert_array_equal(artifact.valid_mask, ion_mask)
    assert not np.array_equal(extra, ion_mask)
    np.testing.assert_array_equal(
        unwrap.read("connected_components"),
        np.where(extra, 1, 0).astype(np.int32),
    )
    np.testing.assert_array_equal(
        artifact.connected_components,
        np.where(ion_mask, 7, 0).astype(np.int32),
    )


def test_unwrap_reference_values_keep_the_legacy_short_name(
    tmp_path: Path,
) -> None:
    """1-D extras are not rasters and stay ``reference_values.zarr``."""
    store = _write_ifg(tmp_path)
    values = np.array([1.5, -0.25], dtype=np.float32)
    write_unwrapped_artifact(
        store.root,
        unwrapped_phase=np.full(store.shape, 0.3, dtype=np.float32),
        connected_components=np.ones(store.shape, dtype=np.int32),
        method="snaphu",
        method_parameters={},
        ifg_manifest_digest=store.write_id,
        extra_layers={"reference_values": values},
    )
    product = open_product(store.root / "unwrap", kind="unwrap")
    assert product.assets["reference_values"]["href"] == "reference_values.zarr"
    np.testing.assert_array_equal(product.read("reference_values"), values)


def test_scene_geometry_uses_date_domain_names_and_asset_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """New geometry rasters use date/domain names; reads follow the recorded href."""
    import faninsar.io.storage.scene_geometry as geometry

    fields = _geometry_fields()
    monkeypatch.setattr(geometry, "_geometry_field_map", lambda *_args: fields)
    store = _reference_scene(tmp_path)
    committed = commit_scene_geometry(store)
    product = open_product(committed.root, kind="scene")
    assert product.assets["latitude"]["href"] == "latitude_20170110_radar.zarr"
    assert product.assets["geom_flags"]["href"] == "geom_flags_20170110_radar.zarr"
    assert (committed.root / "latitude.zarr").exists() is False
    np.testing.assert_array_equal(
        read_scene_geometry(committed, "latitude"), fields["latitude"]
    )
    np.testing.assert_array_equal(
        read_scene_geometry(committed, "geom_flags"), fields["geom_flags"]
    )


def test_legacy_geometry_hrefs_read_and_are_not_rematerialized(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing short geometry hrefs keep reading and are not rewritten."""
    import faninsar.io.storage.scene_geometry as geometry
    from faninsar.io.storage._zarr_stac import write_zarr_array

    store = _reference_scene(tmp_path)
    fields = _geometry_fields()
    item_path = store.root / ITEM_NAME
    item = json.loads(item_path.read_text(encoding="utf-8"))
    write_id = store.write_id
    for name, array in fields.items():
        write_zarr_array(store.root / f"{name}.zarr", array)
        item["assets"][name] = {"href": f"{name}.zarr", "roles": ["data"]}
    item_path.write_text(json.dumps(item), encoding="utf-8")
    store = type(store).open(store.root)

    def _forbid_solve(*_args: object) -> dict[str, np.ndarray]:
        pytest.fail("legacy geometry must not rematerialize")

    monkeypatch.setattr(geometry, "_geometry_field_map", _forbid_solve)
    again = commit_scene_geometry(store)
    product = open_product(again.root, kind="scene")
    assert again.write_id == write_id
    assert product.assets["latitude"]["href"] == "latitude.zarr"
    np.testing.assert_array_equal(
        read_scene_geometry(again, "latitude"), fields["latitude"]
    )


def test_malformed_geometry_href_does_not_fall_back_to_short_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recorded geometry href is required; ``name.zarr`` is not a fallback."""
    import faninsar.io.storage.scene_geometry as geometry

    fields = _geometry_fields()
    monkeypatch.setattr(geometry, "_geometry_field_map", lambda *_args: fields)
    store = commit_scene_geometry(_reference_scene(tmp_path))
    payload = store.root / "latitude_20170110_radar.zarr"
    assert payload.is_dir()
    _set_href(store.root, "latitude", "latitude.zarr")
    with pytest.raises(InvalidProcessingStateError):
        read_scene_geometry(store, "latitude")
    _set_href(store.root, "latitude", "../latitude.zarr")
    with pytest.raises(InvalidProcessingStateError):
        read_scene_geometry(store, "latitude")
    assert payload.is_dir()
