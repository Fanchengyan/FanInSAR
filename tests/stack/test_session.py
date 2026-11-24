"""Tests for Stack session scaffolding (PROPOSAL-0017)."""

from __future__ import annotations

import json
import weakref
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest
from tests.support.local_stack import LocalStack

from faninsar.core.sar_tools import Look
from faninsar.io.storage.ifg_store import (
    InterferogramArtifactStore,
    write_ifg_artifact,
    write_unwrapped_artifact,
)
from faninsar.io.storage.merge_layout import publish_merge_layout
from faninsar.io.storage.product import open_product
from faninsar.io.storage.scene_store import (
    CoregisteredSceneStore,
    build_scene_merge_layout,
    write_scene,
)
from faninsar.processing.mosaicking import MergeSeam
from faninsar.missions.s1 import S1Stack
from faninsar.interferograms.products import AssetKind
from faninsar.processing.interferometry.pair import (
    form_interferogram,
    goldstein_filter,
)
from faninsar.processing.mosaicking.grid import GeoGridSpec
from faninsar.processing.unwrapping.irls import SpatialIRLS
from faninsar.stack import Stack, StackConfig, StackSceneProvider
from faninsar.stack.catalog import SceneCatalog

from tests.support.scene_stores import write_test_scene

if TYPE_CHECKING:
    from faninsar.stack.provider import SourceHandle


def _stack_with_three_date_network(tmp_path: Path) -> Stack:
    """Create a prepared three-date Stack with an explicit triangle network.

    NESD resume/identity tests pass ``coreg_mode="nesd"`` after the stack
    default became geometry.
    """
    from faninsar import Pairs

    dates = ("20240101", "20240113", "20240125")
    paths = []
    for date_id in dates:
        path = tmp_path / f"S1A_IW_SLC__1SDV_{date_id}T000000.SAFE"
        path.mkdir()
        paths.append(path)
    stack = LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "out",
        coreg_mode="nesd",
        pairs=Pairs.from_names(
            ["20240101_20240113", "20240113_20240125", "20240101_20240125"]
        ),
        multilook=(1, 1),
    )
    stack.prepare_data()
    stack._date_track_key = lambda _date: "1A"  # type: ignore[method-assign]
    stack._ensure_precise_orbits = lambda: None  # type: ignore[method-assign]
    return stack


def _publish_explicit_overlap_layout(
    work_dir: Path,
    reference_id: str,
    *,
    earlier_id: str = "IW1_b0",
    later_id: str = "IW1_b1",
    boundary: int = 1,
) -> None:
    """Publish a synthetic physical azimuth seam for overlapping test units.

    The cut is an explicit fixture seam, not an inference from ROI-cropped
    origins. The product path is canonical ``layout/{reference_id}``.
    """
    reference = CoregisteredSceneStore.open(work_dir / "coreg" / reference_id)
    layout = build_scene_merge_layout(
        reference,
        seams=(
            MergeSeam(
                axis="azimuth",
                boundary=boundary,
                earlier_id=earlier_id,
                later_id=later_id,
            ),
        ),
    )
    publish_merge_layout(work_dir / "layout" / reference_id, layout)


def _write_pair_artifact(
    stack: Stack,
    pair_id: str,
    phase: np.ndarray,
) -> None:
    """Publish one synthetic common-grid pair artifact for Stack tests."""
    root = stack.config.work_dir / "ifg" / "ml_1x1" / pair_id
    complex_ifg = np.exp(1j * phase).astype(np.complex64)
    write_ifg_artifact(
        root,
        pair=tuple(pair_id.split("_")),  # type: ignore[arg-type]
        looks=(1, 1),
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={"primary": "a" * 64, "secondary": "b" * 64},
        complex_ifg=complex_ifg,
        coherence=np.ones(phase.shape, dtype=np.float32),
    )
    if root not in stack.ifg_dirs:
        stack.ifg_dirs.append(root)


def test_scene_catalog_from_paths(tmp_path: Path) -> None:
    """Catalog keys dates from SAFE-like names."""
    a = tmp_path / "S1A_IW_SLC__1SDV_20160101T000000_20160101T000001.SAFE"
    b = tmp_path / "S1A_IW_SLC__1SDV_20160113T000000_20160113T000001.SAFE"
    a.mkdir()
    b.mkdir()
    cat = SceneCatalog.from_paths([a, b])
    assert cat.dates == ("20160101", "20160113")
    assert cat.path_for("20160101") == a


def test_stack_from_safes_defaults(tmp_path: Path) -> None:
    """Stack builds default short-baseline pairs and earliest Reference."""
    paths = []
    for day in ("20160101", "20160113", "20160125"):
        p = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000_{day}T000001.SAFE"
        p.mkdir()
        paths.append(p)
    stack = LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "out",
        coreg_mode="geometry",
        pair_max_interval=2,
        pair_max_days=60,
    )
    assert stack.reference == "20160101"
    assert len(stack.catalog) == 3
    stack.prepare_data()
    assert stack.reference == "20160101"
    # geometry mode skips measure/invert
    stack.measure_misreg()
    stack.invert_misreg()
    assert stack.date_misreg is None


def test_stack_auto_grid_uses_selected_footprint_union_when_roi_omitted(
    tmp_path: Path,
) -> None:
    """Automatic Stack grid derives one deterministic extent after selection."""
    stack = _stack_with_three_date_network(tmp_path)
    stack.config.extra["selected_footprints"] = (
        (10.0, 40.0, 10.2, 40.2),
        (10.4, 40.1, 10.6, 40.3),
    )
    grid = stack.resolve_grid()
    assert grid.crs == "EPSG:32632"
    assert grid.width > 1000
    assert grid.height > 1000


def test_coreg_resume_identity_accepts_all_burst_token(tmp_path: Path) -> None:
    """Burst selection token ``all`` is part of the request identity."""
    paths = []
    for day in ("20160101", "20160113"):
        path = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000_{day}T000001.SAFE"
        path.mkdir()
        paths.append(path)
    stack = LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "out",
        # Identity includes coreg_mode; this is not testing NESD physics.
        coreg_mode="nesd",
        swaths=("IW1", "IW2"),
        bursts={"IW1": "all", "IW2": "all"},
    )
    digest = stack._coreg_resume_identity(
        "20160113",
        misreg_az_px=0.0,
        misreg_rg_px=0.0,
    )
    assert len(digest) == 64


def test_coreg_resume_identity_binds_science_window_and_source_inputs(
    tmp_path: Path,
) -> None:
    """Science window and source content changes invalidate scene reuse."""
    stack = _stack_with_three_date_network(tmp_path)
    stack.config.extra.update(
        {
            "mission": "NISAR",
            "product": "RSLC",
            "nisar_window": (0, 16, 0, 16),
        }
    )
    initial = stack._coreg_resume_identity(
        "20240113",
        misreg_az_px=0.0,
        misreg_rg_px=0.0,
    )

    stack.config.extra["nisar_window"] = (0, 32, 0, 16)
    changed_window = stack._coreg_resume_identity(
        "20240113",
        misreg_az_px=0.0,
        misreg_rg_px=0.0,
    )
    changed_misreg = stack._coreg_resume_identity(
        "20240113",
        misreg_az_px=0.5,
        misreg_rg_px=0.0,
    )

    assert initial != changed_window
    assert initial != changed_misreg


def test_s1_default_coreg_resume_identity_is_stable(tmp_path: Path) -> None:
    """The legacy S1 path remains provider-free and deterministic."""
    stack = _stack_with_three_date_network(tmp_path)
    first = stack._coreg_resume_identity(
        "20240113",
        misreg_az_px=0.0,
        misreg_rg_px=0.0,
    )
    second = stack._coreg_resume_identity(
        "20240113",
        misreg_az_px=0.0,
        misreg_rg_px=0.0,
    )

    assert isinstance(stack.scene_provider, StackSceneProvider)
    assert first == second


def test_s1_slc_validity_revision_differentiates_dates_and_rejects_legacy(
    tmp_path: Path,
) -> None:
    """B/C request identities include the S1 validity token; legacy scenes recompute."""
    from types import MethodType

    from faninsar.missions.s1.coregister import S1_SLC_VALIDITY_REVISION
    from faninsar.stack.session import Stack

    stack = _stack_with_three_date_network(tmp_path)
    assert (
        stack._source_processing_identity("20240113")["slc_validity_revision"]
        == S1_SLC_VALIDITY_REVISION
    )
    current_b = stack._coreg_resume_identity(
        "20240113", misreg_az_px=0.0, misreg_rg_px=0.0
    )
    current_c = stack._coreg_resume_identity(
        "20240125", misreg_az_px=0.0, misreg_rg_px=0.0
    )
    assert current_b != current_c

    stack._source_processing_identity = MethodType(  # type: ignore[method-assign]
        Stack._source_processing_identity, stack
    )
    legacy_b = stack._coreg_resume_identity(
        "20240113", misreg_az_px=0.0, misreg_rg_px=0.0
    )
    legacy_c = stack._coreg_resume_identity(
        "20240125", misreg_az_px=0.0, misreg_rg_px=0.0
    )
    assert legacy_b != legacy_c
    assert legacy_b != current_b
    assert legacy_c != current_c
    del stack._source_processing_identity

    payload = np.ones((2, 2), dtype=np.complex64)
    write_test_scene(
        stack.config.work_dir,
        date_id=stack.reference,
        reference_id=stack.reference,
        payload=payload,
    )
    write_test_scene(
        stack.config.work_dir,
        date_id="20240113",
        reference_id=stack.reference,
        payload=payload,
        properties={"faninsar:coreg_identity": legacy_b},
    )
    write_test_scene(
        stack.config.work_dir,
        date_id="20240125",
        reference_id=stack.reference,
        payload=payload,
        properties={"faninsar:coreg_identity": current_c},
    )
    assert not stack._reuse_scene("20240113", current_b)
    assert stack._reuse_scene("20240125", current_c)


def test_coreg_reuse_redoes_scene_after_science_config_change(
    tmp_path: Path,
) -> None:
    """A scene coregistered under another science config is not reused."""
    stack = _stack_with_three_date_network(tmp_path)
    stack.config.extra.update({"nisar_window": (0, 16, 0, 16)})
    date_id = "20240113"
    payload = np.ones((2, 2), dtype=np.complex64)
    write_test_scene(
        stack.config.work_dir,
        date_id=stack.reference,
        reference_id=stack.reference,
        payload=payload,
    )
    write_test_scene(
        stack.config.work_dir,
        date_id=date_id,
        reference_id=stack.reference,
        payload=payload,
        properties={
            "faninsar:coreg_identity": stack._coreg_resume_identity(
                date_id, misreg_az_px=0.0, misreg_rg_px=0.0
            )
        },
    )
    current = stack._coreg_resume_identity(date_id, misreg_az_px=0.0, misreg_rg_px=0.0)
    assert stack._reuse_scene(date_id, current)
    stack.config.extra["nisar_window"] = (0, 32, 0, 16)
    changed = stack._coreg_resume_identity(date_id, misreg_az_px=0.0, misreg_rg_px=0.0)
    assert changed != current
    assert not stack._reuse_scene(date_id, changed)


def test_coregister_scenes_prepares_reference_once_for_all_dates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """S1 apply prepares the Reference once and never calls the pair engine."""
    from faninsar.processing.coregistration.misreg_network import DateMisreg

    stack = _stack_with_three_date_network(tmp_path)
    stack.date_misreg = DateMisreg(
        reference=stack.reference,
        azimuth_px=dict.fromkeys(stack.catalog.dates, 0.0),
        range_px=dict.fromkeys(stack.catalog.dates, 0.0),
        metadata={},
    )
    produce_calls: list[str] = []
    prepare_calls: list[Path] = []
    apply_dates: list[str] = []

    def fake_produce_pair(*_args: object, **_kwargs: object) -> None:
        produce_calls.append("produce_pair")
        message = "S1 coregister_scenes must not call _produce_pair"
        raise AssertionError(message)

    context = SimpleNamespace(dem=None, marker="context")

    def fake_prepare(
        _reference_path: object, *, output_scene: Path, **_k: object
    ) -> SimpleNamespace:
        prepare_calls.append(Path(output_scene))
        write_test_scene(
            stack.config.work_dir,
            date_id=stack.reference,
            reference_id=stack.reference,
            payload=np.ones((2, 2), dtype=np.complex64),
        )
        return context

    def fake_secondary(
        context: object,
        secondary_path: object,
        *,
        output_scene: Path,
        **_kwargs: object,
    ) -> None:
        assert isinstance(context, SimpleNamespace)
        assert context.marker == "context"
        date_id = Path(str(secondary_path)).name.split("_")[5][:8]
        apply_dates.append(date_id)
        assert Path(output_scene) == stack.config.work_dir / "coreg" / date_id
        write_test_scene(
            stack.config.work_dir,
            date_id=date_id,
            reference_id=stack.reference,
            payload=np.ones((2, 2), dtype=np.complex64),
        )

    stack.scene_provider = StackSceneProvider(
        produce_pair=fake_produce_pair,
        name="TEST",
    )
    monkeypatch.setattr(
        "faninsar.missions.s1.coregister.prepare_s1_reference", fake_prepare
    )
    monkeypatch.setattr(
        "faninsar.missions.s1.coregister.coregister_s1_secondary", fake_secondary
    )

    stack.coregister_scenes()

    assert produce_calls == []
    assert prepare_calls == [stack.config.work_dir / "coreg" / stack.reference]
    assert apply_dates == ["20240113", "20240125"]
    assert sorted(stack._scene_provider()) == sorted(stack.catalog.dates)
    assert stack.reference_scene is not None
    assert stack.reference_scene.is_reference
    assert stack.coreg_paths[stack.reference] == (
        stack.config.work_dir / "coreg" / stack.reference
    )
    public = stack.scenes.default
    assert "dates" in public.dims
    assert public.sizes["dates"] == len(stack.catalog.dates)
    assert {"slc", "amplitude", "intensity", "phase", "valid_mask"} <= set(
        public.data_vars
    )
    assert stack.reference not in public.data_vars


def test_s1_default_scene_dispatch_uses_provider(
    tmp_path: Path,
) -> None:
    """SAFE stacks dispatch scene production through their provider."""
    stack = _stack_with_three_date_network(tmp_path)
    calls: list[tuple[Path, Path, Path]] = []
    expected = SimpleNamespace(esd_azimuth_shift_px=0.0)

    def fake_produce_pair(
        reference_path: SourceHandle,
        secondary_path: SourceHandle,
        *,
        output_dir: Path,
        options: dict[str, object],
    ) -> SimpleNamespace:
        del options
        calls.append(
            (
                reference_path._resolve()[0],
                secondary_path._resolve()[0],
                output_dir,
            )
        )
        return expected

    stack.scene_provider = StackSceneProvider(
        produce_pair=fake_produce_pair,
        name="TEST",
    )

    result = stack._produce_pair(
        stack.catalog.path_for(stack.reference),
        stack.catalog.path_for("20240113"),
        output_dir=tmp_path / "pair",
        multilook=(1, 1),
    )

    assert result is expected
    assert calls == [
        (
            stack.catalog.path_for(stack.reference),
            stack.catalog.path_for("20240113"),
            tmp_path / "pair",
        )
    ]


def test_stack_scene_provider_receives_normalized_callback_arguments(
    tmp_path: Path,
) -> None:
    """A mission provider receives paths, output, and one options mapping."""
    stack = _stack_with_three_date_network(tmp_path)
    calls: list[tuple[Path, Path, Path, dict[str, object]]] = []

    def produce_pair(
        reference_path: SourceHandle,
        secondary_path: SourceHandle,
        *,
        output_dir: Path,
        options: dict[str, object],
    ) -> SimpleNamespace:
        calls.append(
            (
                reference_path._resolve()[0],
                secondary_path._resolve()[0],
                output_dir,
                options,
            )
        )
        return SimpleNamespace()

    stack.scene_provider = StackSceneProvider(produce_pair=produce_pair, name="TEST")
    result = stack._produce_pair(
        stack.catalog.path_for(stack.reference),
        stack.catalog.path_for("20240113"),
        output_dir=tmp_path / "pair",
        multilook=(1, 1),
    )

    assert isinstance(result, SimpleNamespace)
    assert calls[0][:3] == (
        stack.catalog.path_for(stack.reference),
        stack.catalog.path_for("20240113"),
        tmp_path / "pair",
    )
    assert calls[0][3] == {"multilook": (1, 1)}


def test_stack_config_multilook_normalize(tmp_path: Path) -> None:
    """StackConfig coerces a range-first pair to Look."""
    cfg = StackConfig(
        work_dir=tmp_path,
        multilook=(2, 10),
    )
    assert cfg.multilook == Look(range=2, azimuth=10)


def test_stack_config_default_multilook_is_range_first(tmp_path: Path) -> None:
    """Stack defaults to range ten by azimuth two looks."""
    cfg = StackConfig(work_dir=tmp_path)
    assert cfg.multilook == Look(range=10, azimuth=2)


def test_stack_formation_validates_coherence_before_scene_io(tmp_path: Path) -> None:
    """Invalid coherence support fails before formation reads any scene store."""
    paths = []
    for day in ("20160101", "20160113"):
        path = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000_{day}T000001.SAFE"
        path.mkdir()
        paths.append(path)
    stack = LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "out",
    )

    with pytest.raises(ValueError, match="odd integers >= 3"):
        stack.form_interferograms(coherence_window=(2, 5))

    # PROPOSAL-0088 publishes the configured intent at construction, so the
    # work directory exists; invalid support still creates no formation output.
    assert not (tmp_path / "out" / "ifg").exists()


def test_stack_geo_grid_is_forwarded_to_pair_pipeline(tmp_path: Path) -> None:
    """Geo Stack configuration carries its resolved grid into Pair calls."""
    paths = []
    for day in ("20160101", "20160113"):
        path = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000_{day}T000001.SAFE"
        path.mkdir()
        paths.append(path)
    grid = GeoGridSpec(
        crs="EPSG:32647",
        transform=(0.0, 40.0, 0.0, 1000.0, 0.0, -40.0),
        width=20,
        height=20,
        resolution_m=(40.0, 40.0),
    )
    stack = LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "out",
        coregistration_grid="geo",
        geo_grid=grid,
    )
    assert stack._burst_kwargs()["geo_grid"] is grid


def test_stack_measure_misreg_keeps_ampcor_range_residual(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NESD arcs retain optional azimuth and range components from the measurer."""
    from faninsar.processing.coregistration.misreg_network import MisregArc

    paths = []
    for day in ("20160101", "20160113"):
        path = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000_{day}T000001.SAFE"
        path.mkdir()
        paths.append(path)
    stack = LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "out",
        coreg_mode="nesd",
        pair_max_interval=2,
        pair_max_days=60,
    )
    stack.prepare_data()
    stack._ensure_precise_orbits = lambda: None  # type: ignore[method-assign]

    def fake_measure(*_args: object, **_kwargs: object) -> MisregArc:
        return MisregArc(
            primary="20160101",
            secondary="20160113",
            azimuth_shift_px=-0.3,
            range_shift_px=0.7,
            method="overlap",
            n_valid=4,
        )

    monkeypatch.setattr(
        "faninsar.missions.s1.measure.measure_s1_pair_misreg",
        fake_measure,
    )
    stack.measure_misreg(overwrite=True)

    assert len(stack.arcs) == 1
    assert stack.arcs[0].azimuth_shift_px == pytest.approx(-0.3)
    assert stack.arcs[0].range_shift_px == pytest.approx(0.7)


def test_stack_forms_all_persisted_burst_units(tmp_path: Path) -> None:
    """Stack formation consumes every unit in matching scene generations."""
    dates = ("20160101", "20160113")
    safe_paths = []
    for date_id in dates:
        path = tmp_path / f"S1A_IW_SLC__1SDV_{date_id}T000000_{date_id}T000001.SAFE"
        path.mkdir()
        safe_paths.append(path)
    stack = LocalStack.from_paths(
        safe_paths,
        work_dir=tmp_path / "out",
    )
    stack.prepare_data()

    reference = np.ones((2, 2), dtype=np.complex64)
    secondary = np.full((2, 2), 1.0 + 2.0j, dtype=np.complex64)
    for date_id in dates:
        write_test_scene(
            stack.config.work_dir,
            date_id=date_id,
            reference_id=dates[0],
            payload=reference if date_id == dates[0] else secondary,
            reference_payload=reference,
            tag=("IW1_b0", "IW1_b1"),
            row_origin=0,
            col_origin=0,
        )
    _publish_explicit_overlap_layout(stack.config.work_dir, dates[0], boundary=1)

    default_looks = stack.config.multilook
    identity_path = stack.config.work_dir / "stack.json"
    identity_before = json.loads(identity_path.read_text(encoding="utf-8"))
    stack.form_interferograms(multilook=(1, 1))
    assert stack.config.multilook == default_looks
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    assert identity["science"]["multilook"] == identity_before["science"]["multilook"]
    output_root = stack.ifg_dirs[0]
    from faninsar.io.storage.ifg_store import InterferogramArtifactStore

    store = InterferogramArtifactStore.open(output_root)
    assert store.pair == dates
    assert store.shape == (2, 2)
    np.testing.assert_array_equal(store.read().complex, np.conj(secondary))


def test_stack_applies_multilook_before_publishing_ifg(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stack payload shape and bytes must match the declared multilook."""
    dates = ("20160101", "20160113")
    safe_paths = []
    for date_id in dates:
        path = tmp_path / f"S1A_IW_SLC__1SDV_{date_id}T000000_{date_id}T000001.SAFE"
        path.mkdir()
        safe_paths.append(path)
    client = object()
    observed: dict[str, object] = {}
    from faninsar.stack import session as session_module

    original_form = session_module.form_merged_scene_interferogram

    def wrapped_form(*args: object, **kwargs: object) -> object:
        observed.update(kwargs)
        kwargs["dask_client"] = None
        return original_form(*args, **kwargs)

    monkeypatch.setattr(session_module, "form_merged_scene_interferogram", wrapped_form)
    stack = LocalStack.from_paths(
        safe_paths,
        work_dir=tmp_path / "out",
        dask_client=client,
    )
    stack.prepare_data()

    reference = (
        np.arange(64 * 64, dtype=np.float32).reshape(64, 64) + 1.0 + 1.0j
    ).astype(np.complex64)
    secondary = (np.flip(reference, axis=1) + np.complex64(0.5 + 0.25j)).astype(
        np.complex64
    )
    for date_id in dates:
        write_test_scene(
            stack.config.work_dir,
            date_id=date_id,
            reference_id=dates[0],
            payload=reference if date_id == dates[0] else secondary,
            reference_payload=reference,
            tag="IW1_b0",
            row_origin=0,
            col_origin=0,
        )

    stack.form_interferograms(multilook=(2, 2), goldstein_alpha=0.5)
    assert observed["dask_client"] is client

    from faninsar.io.storage.ifg_store import InterferogramArtifactStore

    payload = InterferogramArtifactStore.open(stack.ifg_dirs[0]).read().complex
    expected = goldstein_filter(
        form_interferogram(
            reference,
            secondary,
            multilook=(2, 2),
        ).complex,
        alpha=0.5,
    )
    np.testing.assert_array_equal(payload, expected)


def test_stack_unwrap_loads_persisted_pair_artifacts(
    tmp_path: Path,
) -> None:
    """Persisted common-grid IFGs flow through spatial Stack unwrapping."""
    stack = _stack_with_three_date_network(tmp_path)
    phases = {
        "20240101_20240113": np.full((3, 4), 0.2, dtype=np.float32),
        "20240113_20240125": np.full((3, 4), 0.35, dtype=np.float32),
        "20240101_20240125": np.full((3, 4), 0.55, dtype=np.float32),
    }
    for pair_id, phase in phases.items():
        _write_pair_artifact(stack, pair_id, phase)

    stack.unwrap(SpatialIRLS())
    assert stack.analysis_ready
    index = stack.product_index
    assert index is not None
    product_kinds = tuple(product.key.product_kind for product in index.products)
    assert product_kinds.count(AssetKind.COMPLEX_INTERFEROGRAM) == len(phases)
    assert product_kinds.count(AssetKind.UNWRAPPED_PHASE) == len(phases)
    assert len(product_kinds) == 2 * len(phases)
    for product in index.products:
        assert product.content_digest
        assert product.lineage
    unwrapped = [
        product
        for product in index.products
        if product.key.product_kind is AssetKind.UNWRAPPED_PHASE
    ]
    assert len(unwrapped) == len(phases)
    assert all(product.content_digest for product in unwrapped)


def test_stack_unwrap_publishes_durable_network_generation(tmp_path: Path) -> None:
    """A spatial unwrap generation is durable and available to the Network."""
    stack = _stack_with_three_date_network(tmp_path)
    phases = {
        "20240101_20240113": np.full((3, 4), 0.2, dtype=np.float32),
        "20240113_20240125": np.full((3, 4), 0.35, dtype=np.float32),
        "20240101_20240125": np.full((3, 4), 0.55, dtype=np.float32),
    }
    for pair_id, phase in phases.items():
        _write_pair_artifact(stack, pair_id, phase)
    stack.unwrap(SpatialIRLS())
    assert stack.analysis_ready
    assert stack.product_index is not None


def test_live_stack_network_view_exposes_committed_ifg_pairs(
    tmp_path: Path,
) -> None:
    """A refreshed Stack Network view exposes its committed Pair products."""
    stack = _stack_with_three_date_network(tmp_path)
    phase = np.full((3, 4), 0.2, dtype=np.float32)
    for pair_id in (
        "20240101_20240113",
        "20240113_20240125",
        "20240101_20240125",
    ):
        _write_pair_artifact(stack, pair_id, phase)

    stack.unwrap(SpatialIRLS())

    assert stack.product_index is not None
    ifg_products = [
        product
        for product in stack.product_index.products
        if product.key.product_kind is AssetKind.COMPLEX_INTERFEROGRAM
    ]
    assert ifg_products
    assert all(
        Path(product.asset_location)
        == open_product(Path(product.asset_location).parent).asset_path("complex")
        for product in ifg_products
    )
    assert all(Path(product.asset_location).is_dir() for product in ifg_products)
    stores = stack._pair_artifact_stores(looks=(1, 1))
    try:
        opened = np.stack([store.read().complex for store in stores])
        np.testing.assert_allclose(opened, np.stack([np.exp(1j * phase)] * 3))
    finally:
        for store in stores:
            store.close()


def test_sbas_inversion_binds_timeseries_product_to_unwrap_write_ids(
    tmp_path: Path,
) -> None:
    """SBAS inversion binds its time-series product to unwrap products."""
    from faninsar import Pairs

    stack = _stack_with_three_date_network(tmp_path)
    phases = {
        "20240101_20240113": np.full((3, 4), 0.2, dtype=np.float32),
        "20240113_20240125": np.full((3, 4), 0.35, dtype=np.float32),
        "20240101_20240125": np.full((3, 4), 0.55, dtype=np.float32),
    }
    for pair_id, phase in phases.items():
        _write_pair_artifact(stack, pair_id, phase)
    stack.unwrap(SpatialIRLS())

    result = stack.invert_timeseries()

    from faninsar.io.storage.product import open_product

    item = open_product(stack.config.work_dir / "timeseries")
    assert item.properties["faninsar:phase_source"] == "unwrapped"
    assert set(item.inputs) == set(phases)
    assert item.inputs == {
        pair_id: open_product(
            stack.config.work_dir / "ifg" / "ml_1x1" / pair_id / "unwrap"
        ).write_id
        for pair_id in phases
    }
    subset = Pairs.from_names(["20240101_20240113", "20240113_20240125"])
    subset_result = stack.invert_timeseries(pairs=subset)
    assert subset_result.pair_ids == tuple(subset.to_names().tolist())
    overwrite_result = stack.invert_timeseries(overwrite=True)
    from faninsar.timeseries import TimeSeries

    assert isinstance(overwrite_result, TimeSeries)
    assert set(overwrite_result.pair_ids) == set(phases)
    assert isinstance(result, TimeSeries)


def test_inversion_rejects_stale_unwrap_snapshot(tmp_path: Path) -> None:
    """A replacement unwrap cannot be silently inverted from a stale snapshot."""
    from faninsar.processing.errors import InvalidProcessingStateError

    stack = _stack_with_three_date_network(tmp_path)
    phase = np.full((3, 4), 0.2, dtype=np.float32)
    for pair_id in (
        "20240101_20240113",
        "20240113_20240125",
        "20240101_20240125",
    ):
        _write_pair_artifact(stack, pair_id, phase)
    stack.unwrap(SpatialIRLS())
    store = InterferogramArtifactStore.open(
        stack.config.work_dir / "ifg/ml_1x1/20240101_20240113"
    )
    write_unwrapped_artifact(
        store.root,
        unwrapped_phase=phase,
        connected_components=np.ones((3, 4), dtype=np.int32),
        method="SpatialIRLS",
        method_parameters={},
        ifg_manifest_digest=store.write_id,
        replace_existing=True,
    )
    with pytest.raises(InvalidProcessingStateError, match="changed"):
        stack.invert_timeseries()
    assert not (stack.config.work_dir / "timeseries/item.json").exists()


def test_replacing_an_ifg_blocks_analysis_until_unwrap_reruns(tmp_path: Path) -> None:
    """A recomputed IFG clears the Network index; analysis is unavailable."""
    stack = _stack_with_three_date_network(tmp_path)
    phase = np.full((3, 4), 0.2, dtype=np.float32)
    for pair_id in (
        "20240101_20240113",
        "20240113_20240125",
        "20240101_20240125",
    ):
        _write_pair_artifact(stack, pair_id, phase)
    stack.unwrap(SpatialIRLS())
    assert stack.analysis_ready

    store = InterferogramArtifactStore.open(
        stack.config.work_dir / "ifg/ml_1x1/20240101_20240113"
    )
    artifact = store.read()
    write_ifg_artifact(
        store.root,
        pair=store.pair,
        looks=store.looks,
        filter_name=store.filter_name,
        filter_parameters=store.filter_parameters,
        source_manifest_digests=store.source_manifest_digests,
        grid_identity=store.grid_identity,
        complex_ifg=artifact.complex * 1.0,
        coherence=artifact.coherence,
        replace_existing=True,
    )

    stack._refresh_products()
    assert not stack.analysis_ready
    from faninsar.processing.errors import InvalidProcessingStateError

    with pytest.raises(InvalidProcessingStateError, match="no unwrap product"):
        stack.invert_timeseries()


def test_live_stack_network_declares_only_present_optional_assets(
    tmp_path: Path,
) -> None:
    """The live Stack view does not advertise absent coherence or unwrap data."""
    from faninsar.interferograms.readers.stack import StackInterferogramCollection

    stack = _stack_with_three_date_network(tmp_path)
    phase = np.full((3, 4), 0.2, dtype=np.float32)
    for pair_id in (
        "20240101_20240113",
        "20240113_20240125",
        "20240101_20240125",
    ):
        root = stack.config.work_dir / "ifg" / "ml_1x1" / pair_id
        complex_ifg = np.exp(1j * phase).astype(np.complex64)
        write_ifg_artifact(
            root,
            pair=tuple(pair_id.split("_")),  # type: ignore[arg-type]
            looks=(1, 1),
            filter_name="none",
            filter_parameters={},
            source_manifest_digests={"primary": "a" * 64, "secondary": "b" * 64},
            complex_ifg=complex_ifg,
            coherence=None,
        )
        if root not in stack.ifg_dirs:
            stack.ifg_dirs.append(root)

    index = StackInterferogramCollection(stack).index_metadata
    assert all("coherence" not in assets for assets in index["assets_by_pair"].values())
    assert all("unw_phase" not in assets for assets in index["assets_by_pair"].values())


def test_live_stack_network_per_ifg_unwrap_surface_is_consistent(
    tmp_path: Path,
) -> None:
    """Per-pair unwrap products agree across read, path, exists, and item."""
    from faninsar.interferograms.readers.stack import StackInterferogramCollection

    stack = _stack_with_three_date_network(tmp_path)
    phase = np.full((3, 4), 0.2, dtype=np.float32)
    pair_ids = (
        "20240101_20240113",
        "20240113_20240125",
        "20240101_20240125",
    )
    for pair_id in pair_ids:
        _write_pair_artifact(stack, pair_id, phase)
        root = stack.config.work_dir / "ifg" / "ml_1x1" / pair_id
        store = InterferogramArtifactStore.open(root)
        write_unwrapped_artifact(
            root,
            unwrapped_phase=phase,
            connected_components=np.ones(phase.shape, dtype=np.int32),
            method="test",
            method_parameters={},
            ifg_manifest_digest=store.write_id,
        )

    collection = StackInterferogramCollection(stack)
    for pair_id in pair_ids:
        assert collection.exists(pair_id, "unw_phase")
        path = collection.path(pair_id, "unw_phase")
        assert path.is_dir()
        assert path.name.endswith(".zarr")
        np.testing.assert_allclose(
            collection.open(pair_id, "unw_phase").values,
            phase,
        )
        item = collection.item(pair_id)
        assert {"complex", "unw_phase"}.issubset(item["assets"])


def test_live_stack_network_per_pair_reads_ignore_other_pairs(tmp_path: Path) -> None:
    """A per-Pair query is not contaminated by other Pairs' missing assets."""
    from faninsar.interferograms.readers.stack import StackInterferogramCollection

    stack = _stack_with_three_date_network(tmp_path)
    phase = np.full((3, 4), 0.2, dtype=np.float32)
    coherence = np.full((3, 4), 0.75, dtype=np.float32)
    with_coherence = "20240101_20240113"
    for pair_id in (
        with_coherence,
        "20240113_20240125",
        "20240101_20240125",
    ):
        root = stack.config.work_dir / "ifg" / "ml_1x1" / pair_id
        write_ifg_artifact(
            root,
            pair=tuple(pair_id.split("_")),  # type: ignore[arg-type]
            looks=(1, 1),
            filter_name="none",
            filter_parameters={},
            source_manifest_digests={"primary": "a" * 64, "secondary": "b" * 64},
            complex_ifg=np.exp(1j * phase).astype(np.complex64),
            coherence=coherence if pair_id == with_coherence else None,
        )
        if root not in stack.ifg_dirs:
            stack.ifg_dirs.append(root)

    collection = StackInterferogramCollection(stack)
    assert collection.exists(with_coherence, "coherence")
    assert not collection.exists("20240113_20240125", "coherence")
    np.testing.assert_allclose(
        collection.open(with_coherence, "coherence").values,
        coherence,
    )


def test_refresh_rejects_mixed_unwrap_methods(tmp_path: Path) -> None:
    """A Network index never mixes Pairs unwrapped by different methods."""
    stack = _stack_with_three_date_network(tmp_path)
    phase = np.full((3, 4), 0.2, dtype=np.float32)
    pair_ids = (
        "20240101_20240113",
        "20240113_20240125",
        "20240101_20240125",
    )
    for pair_id in pair_ids:
        _write_pair_artifact(stack, pair_id, phase)
    stack.unwrap(SpatialIRLS())
    assert stack.analysis_ready

    store = InterferogramArtifactStore.open(
        stack.config.work_dir / "ifg/ml_1x1/20240101_20240113"
    )
    write_unwrapped_artifact(
        store.root,
        unwrapped_phase=phase,
        connected_components=np.ones((3, 4), dtype=np.int32),
        method="other_method",
        method_parameters={},
        ifg_manifest_digest=store.write_id,
        replace_existing=True,
    )

    stack._refresh_products()
    assert not stack.analysis_ready


def test_partial_unwrap_set_never_becomes_analysis_ready(tmp_path: Path) -> None:
    """A crash-visible subset of unwrap products never admits analysis."""
    stack = _stack_with_three_date_network(tmp_path)
    phases = {
        "20240101_20240113": np.full((3, 4), 0.2, dtype=np.float32),
        "20240113_20240125": np.full((3, 4), 0.35, dtype=np.float32),
        "20240101_20240125": np.full((3, 4), 0.55, dtype=np.float32),
    }
    for pair_id, phase in phases.items():
        _write_pair_artifact(stack, pair_id, phase)
    first_store = InterferogramArtifactStore.open(
        stack.config.work_dir / "ifg/ml_1x1/20240101_20240113"
    )
    write_unwrapped_artifact(
        first_store.root,
        unwrapped_phase=phases["20240101_20240113"],
        connected_components=np.ones((3, 4), dtype=np.int32),
        method="stack_irls",
        method_parameters={},
        ifg_manifest_digest=first_store.write_id,
    )

    stack._refresh_products()
    assert not stack.analysis_ready
    from faninsar.processing.errors import InvalidProcessingStateError

    with pytest.raises(InvalidProcessingStateError, match="no unwrap product"):
        stack.invert_timeseries()


def test_invert_timeseries_rejects_pair_without_current_unwrap(
    tmp_path: Path,
) -> None:
    """SBAS refuses to run when one planned Pair has no current unwrap."""
    from faninsar.processing.errors import InvalidProcessingStateError

    stack = _stack_with_three_date_network(tmp_path)
    phase = np.zeros((2, 2), dtype=np.float32)
    pair_ids = ("20240101_20240113", "20240113_20240125", "20240101_20240125")
    for pair_id in pair_ids[:2]:
        _write_pair_artifact(stack, pair_id, phase)
        store = InterferogramArtifactStore.open(
            stack.config.work_dir / "ifg" / "ml_1x1" / pair_id
        )
        write_unwrapped_artifact(
            store.root,
            unwrapped_phase=phase,
            connected_components=np.ones((2, 2), dtype=np.int32),
            method="test",
            method_parameters={},
            ifg_manifest_digest=store.write_id,
        )
    _write_pair_artifact(stack, pair_ids[2], phase)

    with pytest.raises(InvalidProcessingStateError, match="no unwrap product"):
        stack.invert_timeseries()


def test_scene_artifacts_flow_through_merge_and_spatial_unwrap(
    tmp_path: Path,
) -> None:
    """Three dates and overlapping bursts complete spatial Stack processing."""
    stack = _stack_with_three_date_network(tmp_path)
    scene_phase = {
        "20240101": 0.0,
        "20240113": -0.2,
        "20240125": -0.55,
    }
    for date_id, phase in scene_phase.items():
        aligned = np.full(
            (2, 4),
            np.exp(1j * phase),
            dtype=np.complex64,
        )
        reference = np.ones((2, 4), dtype=np.complex64)
        payload = reference if date_id == "20240101" else aligned
        units = [
            {"tag": tag, "payload": payload, "row_origin": row, "col_origin": 0}
            for tag, row in (("f0_IW1_b0", 0), ("f0_IW1_b1", 2))
        ]
        bound = (
            {}
            if date_id == "20240101"
            else {"reference": stack._scene_provider()["20240101"].store.write_id}
        )
        write_scene(
            stack.config.work_dir / "coreg" / date_id,
            date_id=date_id,
            reference_id="20240101",
            domain="radar",
            units=units,
            grid_shape=(4, 4),
            wavelength_m=0.056,
            inputs=bound,
            mission="sentinel1",
        )

    stack.form_interferograms(multilook=(1, 1))
    stack.unwrap(SpatialIRLS())
    assert all((directory / "item.json").is_file() for directory in stack.ifg_dirs)
    assert stack.analysis_ready


def test_form_interferograms_rejects_stale_scene_lineage(tmp_path: Path) -> None:
    """An existing IFG cannot be reused after a source scene generation changes."""
    from faninsar.processing.errors import InvalidProcessingStateError

    dates = ("20240101", "20240113")
    paths = []
    for date_id in dates:
        path = tmp_path / f"S1A_IW_SLC__1SDV_{date_id}T000000.SAFE"
        path.mkdir()
        paths.append(path)
    stack = LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "out",
        multilook=(1, 1),
    )
    stack.prepare_data()
    data = np.ones((2, 2), dtype=np.complex64)
    for date_id in dates:
        write_test_scene(
            stack.config.work_dir,
            date_id=date_id,
            reference_id=dates[0],
            payload=data,
            reference_payload=data,
            tag="f0_IW1_b0",
            row_origin=0,
            col_origin=0,
            grid_shape=(2, 2),
        )
    stack.form_interferograms()
    changed = np.full((2, 2), 2.0 + 0.0j, dtype=np.complex64)
    write_test_scene(
        stack.config.work_dir,
        date_id=dates[1],
        reference_id=dates[0],
        payload=changed,
        reference_payload=data,
        grid_shape=(2, 2),
    )

    with pytest.raises(InvalidProcessingStateError, match="lineage"):
        stack.form_interferograms()


def test_stack_unwrap_fails_closed_for_incomplete_pair_network(
    tmp_path: Path,
) -> None:
    """A missing common pair view cannot silently shrink the SBAS network."""
    from faninsar.processing.errors import InvalidProcessingStateError

    stack = _stack_with_three_date_network(tmp_path)
    phase = np.zeros((2, 2), dtype=np.float32)
    _write_pair_artifact(stack, "20240101_20240113", phase)
    _write_pair_artifact(stack, "20240113_20240125", phase)

    with pytest.raises(InvalidProcessingStateError, match="Pair set"):
        stack.unwrap(SpatialIRLS())


def test_stack_unwrap_fails_closed_for_mixed_common_grids(tmp_path: Path) -> None:
    """Pair artifacts on different shapes cannot enter temporal processing."""
    from faninsar.processing.errors import InvalidProcessingStateError

    stack = _stack_with_three_date_network(tmp_path)
    _write_pair_artifact(
        stack,
        "20240101_20240113",
        np.zeros((2, 2), dtype=np.float32),
    )
    _write_pair_artifact(
        stack,
        "20240113_20240125",
        np.zeros((2, 2), dtype=np.float32),
    )
    _write_pair_artifact(
        stack,
        "20240101_20240125",
        np.zeros((3, 2), dtype=np.float32),
    )

    with pytest.raises(InvalidProcessingStateError, match="common grid"):
        stack.unwrap(SpatialIRLS())


def test_stack_invert_reads_whatever_unwrap_method_is_current(
    tmp_path: Path,
) -> None:
    """``invert_timeseries`` consumes the current unwrap of every Pair as-is.

    PROPOSAL-0059 removed the distinct "qualified" temporal-reconciliation
    marker; there is one unwrap product per Pair, and any committed method
    is a valid SBAS input.
    """
    stack = _stack_with_three_date_network(tmp_path)
    phase = np.zeros((2, 2), dtype=np.float32)
    for pair_id in (
        "20240101_20240113",
        "20240113_20240125",
        "20240101_20240125",
    ):
        _write_pair_artifact(stack, pair_id, phase)
        store = InterferogramArtifactStore.open(
            stack.config.work_dir / "ifg" / "ml_1x1" / pair_id
        )
        write_unwrapped_artifact(
            store.root,
            unwrapped_phase=phase,
            connected_components=np.ones((2, 2), dtype=np.int32),
            method="legacy",
            method_parameters={},
            ifg_manifest_digest=store.write_id,
        )

    result = stack.invert_timeseries()
    np.testing.assert_allclose(result.phase_cumulative_rad, 0.0)


def test_coregister_redoes_scene_aligned_to_another_reference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A scene bound to another Reference is never reused; it is redone."""
    stack = _stack_with_three_date_network(tmp_path)
    date_id = "20240113"
    data = np.ones((2, 2), dtype=np.complex64)
    write_test_scene(
        stack.config.work_dir,
        date_id=stack.reference,
        reference_id=stack.reference,
        payload=data,
    )
    write_scene(
        stack.config.work_dir / "coreg" / date_id,
        date_id=date_id,
        reference_id="20231220",
        domain="radar",
        units=[{"tag": "f0_IW1_b0", "payload": data, "row_origin": 0, "col_origin": 0}],
        inputs={"reference": "0" * 26},
    )
    identity = stack._coreg_resume_identity(date_id, misreg_az_px=0.0, misreg_rg_px=0.0)
    assert not stack._reuse_scene(date_id, identity)
    redone: list[str] = []

    def fake_one(date: str, **kwargs: object) -> None:
        redone.append(date)
        write_test_scene(
            stack.config.work_dir,
            date_id=date,
            reference_id=stack.reference,
            payload=data,
            properties=dict(kwargs["properties"]),  # type: ignore[arg-type]
        )

    monkeypatch.setattr(stack, "_prepare_reference_scene", lambda **_k: None)
    monkeypatch.setattr(stack, "_coregister_one_scene", fake_one)
    monkeypatch.setattr(stack, "_reject_nesd_apply_without_constants", lambda: None)
    stack.coregister_scenes(dates=[date_id])
    assert redone == [date_id]
    assert stack._scene_provider()[date_id].store.reference_id == stack.reference
    assert stack._reuse_scene(date_id, identity)


def test_coreg_reuse_rejects_changed_burst_request(tmp_path: Path) -> None:
    """A scene coregistered for burst zero is not reused for burst one."""
    stack = _stack_with_three_date_network(tmp_path)
    date_id = "20240113"
    initial_identity = stack._coreg_resume_identity(
        date_id,
        misreg_az_px=0.0,
        misreg_rg_px=0.0,
    )
    write_test_scene(
        stack.config.work_dir,
        date_id=date_id,
        reference_id=stack.reference,
        payload=np.ones((2, 2), dtype=np.complex64),
        properties={"faninsar:coreg_identity": initial_identity},
    )
    assert stack._reuse_scene(date_id, initial_identity)
    stack.config.bursts = {"IW1": [1]}
    changed = stack._coreg_resume_identity(date_id, misreg_az_px=0.0, misreg_rg_px=0.0)
    assert changed != initial_identity
    assert not stack._reuse_scene(date_id, changed)


def test_coreg_resume_identity_captures_nested_dem_sampling_semantics(
    tmp_path: Path,
) -> None:
    """DEM sampling metadata invalidates reuse; pixel content does not.

    P0079/P0082 keep the DEM identity a cheap grid/datum descriptor and
    forbid content hashing.  A changed grid descriptor or a changed nested
    sampler recipe therefore changes the resume identity, while a same-grid
    array-only change is governed by an explicit rerun instead.
    """
    from affine import Affine

    from faninsar.processing.geometry import DEM, GridSpec, RasterDEM
    from faninsar.processing.geometry.dem import GeoidAdjustedDEM

    stack = _stack_with_three_date_network(tmp_path)
    date_id = "20240113"
    grid = GridSpec(
        "EPSG:4326",
        Affine(0.1, 0.0, 10.0, 0.0, -0.1, 42.0),
        shape=(8, 8),
    )
    stack.config.dem = RasterDEM(
        array=np.full(grid.shape, 10.0, dtype=np.float32), grid=grid
    )
    first_identity = stack._coreg_resume_identity(
        date_id, misreg_az_px=0.0, misreg_rg_px=0.0
    )
    stack.config.dem = RasterDEM(
        array=np.full(grid.shape, 11.0, dtype=np.float32), grid=grid
    )
    second_identity = stack._coreg_resume_identity(
        date_id, misreg_az_px=0.0, misreg_rg_px=0.0
    )
    shifted_grid = GridSpec(
        "EPSG:4326",
        Affine(0.1, 0.0, 13.0, 0.0, -0.1, 42.0),
        shape=(8, 8),
    )
    stack.config.dem = RasterDEM(
        array=np.full(grid.shape, 10.0, dtype=np.float32), grid=shifted_grid
    )
    shifted_identity = stack._coreg_resume_identity(
        date_id, misreg_az_px=0.0, misreg_rg_px=0.0
    )
    stack.config.dem = GeoidAdjustedDEM(
        DEM.from_constant(10.0),
        DEM.from_constant(2.0),
    )
    first_nested_identity = stack._coreg_resume_identity(
        date_id,
        misreg_az_px=0.0,
        misreg_rg_px=0.0,
    )
    stack.config.dem = GeoidAdjustedDEM(
        DEM.from_constant(10.0),
        DEM.from_constant(3.0),
    )
    second_nested_identity = stack._coreg_resume_identity(
        date_id,
        misreg_az_px=0.0,
        misreg_rg_px=0.0,
    )

    assert first_identity == second_identity
    assert first_identity != shifted_identity
    assert first_nested_identity != second_nested_identity


def test_stack_config_gpu_memory_reclaim_defaults_to_adaptive(tmp_path: Path) -> None:
    """PROPOSAL-0034: StackConfig.gpu_memory_reclaim default is adaptive."""
    paths = []
    for day in ("20160101", "20160113"):
        path = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000_{day}T000001.SAFE"
        path.mkdir()
        paths.append(path)
    stack = LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "out",
    )
    assert stack.config.gpu_memory_reclaim == "adaptive"
    config = StackConfig(work_dir=tmp_path / "cfg")
    assert config.gpu_memory_reclaim == "adaptive"


def test_reclaim_checkpoint_policy_table(monkeypatch: pytest.MonkeyPatch) -> None:
    """lazy/eager/adaptive follow the capacity and pressure table."""
    torch = pytest.importorskip("torch")
    from faninsar.processing.runtime.device import reclaim_checkpoint

    calls: list[int] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append(1))
    device = torch.device("cuda")
    gib = 1024**3
    assert (
        reclaim_checkpoint(
            device, "lazy", kind="persist", total_bytes=8 * gib, reserved_bytes=8 * gib
        )
        is False
    )
    assert calls == []
    assert reclaim_checkpoint(device, "lazy", kind="explicit") is True
    assert calls == [1]
    calls.clear()
    assert reclaim_checkpoint(device, "lazy", kind="oom") is True
    assert reclaim_checkpoint(device, "eager", kind="persist") is True
    assert reclaim_checkpoint(device, "eager", kind="stage") is True
    calls.clear()
    assert (
        reclaim_checkpoint(
            device,
            "adaptive",
            kind="persist",
            total_bytes=40 * gib,
            reserved_bytes=39 * gib,
        )
        is False
    )
    assert (
        reclaim_checkpoint(
            device,
            "adaptive",
            kind="stage",
            total_bytes=12 * gib,
            reserved_bytes=1,
        )
        is True
    )
    assert (
        reclaim_checkpoint(
            device,
            "adaptive",
            kind="persist",
            total_bytes=20 * gib,
            reserved_bytes=int(0.9 * 20 * gib),
        )
        is True
    )
    calls.clear()
    assert (
        reclaim_checkpoint(
            device,
            "adaptive",
            kind="stage",
            total_bytes=20 * gib,
            reserved_bytes=int(0.5 * 20 * gib),
        )
        is False
    )
    assert calls == []


def test_stack_dask_persist_stage_reclaim_uses_client_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dask GPU workers receive reclaim_checkpoint; tiles do not empty_cache."""
    import inspect

    from faninsar.processing.runtime import dask_gpu
    from faninsar.processing.runtime.dask_gpu import _reclaim_checkpoint_on_worker

    remote_calls: list[tuple[object, tuple[object, ...]]] = []

    class FakeClient:
        def run(
            self,
            func: object,
            *args: object,
            **_kwargs: object,
        ) -> dict[str, bool]:
            remote_calls.append((func, args))
            return {"gpu-worker": func(*args)}

    paths = []
    for day in ("20160101", "20160113"):
        path = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000_{day}T000001.SAFE"
        path.mkdir()
        paths.append(path)
    stack = LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "out",
        gpu_memory_reclaim="eager",
        dask_client=FakeClient(),
    )
    monkeypatch.setattr(
        "faninsar.processing.runtime.device.reclaim_checkpoint",
        lambda *_args, **kwargs: kwargs.get("kind"),
    )
    stack._reclaim_accelerator("persist")
    stack._reclaim_accelerator("stage")
    assert len(remote_calls) == 2
    assert remote_calls[0][0] is _reclaim_checkpoint_on_worker
    assert remote_calls[0][1][2] == "persist"
    assert remote_calls[1][1][2] == "stage"
    module_text = Path(dask_gpu.__file__).read_text(encoding="utf-8")
    assert "empty_cache" not in module_text
    schedule = inspect.getsource(dask_gpu._schedule_carrier_multiply)
    assert "empty_cache" not in schedule
    assert "reclaim_checkpoint" not in schedule
