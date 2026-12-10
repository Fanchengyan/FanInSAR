"""Tests for the production S1 full-burst pair workflow."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import zarr
from pyproj import Transformer

from faninsar.missions.s1.processing import (
    PreparedGeometryField,
    ProductionPairState,
    _apply_geo_topographic_phase_chunked,
    _own_geo_valid_mask,
    load_production_scene,
    read_prepared_geometry_field,
    stage_coregister,
    stage_deramp,
    stage_flatten,
    stage_interferogram,
    stage_unwrap,
    stage_write,
)
from tests.missions.s1.processing.pair_runner import (
    _inherit_coregistration_residuals,
    _produce_interferogram_pair,
)
from faninsar.processing.coregistration.tops.deramp import TOPSCarrierModel
from faninsar.processing.errors import InvalidProcessingStateError
from faninsar.processing.geometry import ConstantDEM, PreparedGeometryArrayPayload
from faninsar.processing.mosaicking.grid import GeoGridSpec
from faninsar.processing.runtime.device import cuda_available
from faninsar.processing.unwrapping import SnaphuConfig

SLC_ROOT = Path("/Volumes/DATA2/TEST_sentinel-1/sentinel-slc")
SLC_ROOT_RAW = Path("/Volumes/DATA2/TEST_sentinel-1/Raw Data/sentinel-slc")
SCENES = sorted(SLC_ROOT.glob("S1A_IW_SLC*.zip")) if SLC_ROOT.exists() else []
if not SCENES and SLC_ROOT_RAW.exists():
    SCENES = sorted(SLC_ROOT_RAW.glob("S1A_IW_SLC*.zip"))


def _first_common_pair() -> tuple[Path, Path] | None:
    from faninsar.missions.s1.processing import _common_burst_indices
    from faninsar.missions.s1.safe import open_safe_product

    for index, reference in enumerate(SCENES):
        for secondary in SCENES[index + 1 :]:
            try:
                ref_swath = open_safe_product(reference).swath("IW1")
                sec_swath = open_safe_product(secondary).swath("IW1")
            except Exception:
                continue
            if _common_burst_indices(ref_swath, sec_swath):
                return reference, secondary
    return None


def _make_carrier() -> TOPSCarrierModel:
    """Return a minimal valid TOPS carrier model for testing."""
    return TOPSCarrierModel(
        radar_frequency_hz=5.405e9,
        slant_range_time0_s=0.002,
        range_sampling_rate_hz=64.348e6,
        azimuth_time_interval_s=0.002,
        doppler_centroid_hz=(0.0, 0.0),
        doppler_t0_s=0.0,
        fm_rate_hz_s=(-2300.0, 0.0),
        fm_t0_s=0.0,
        burst_sensing_time_s=0.0,
        burst_start_slant_range_time_s=0.002,
        azimuth_steering_rate_hz_s=6500.0,
    )


def _make_mock_scene(shape: tuple[int, int]) -> MagicMock:
    """Build a mock ProductionScene with the attributes stages need."""
    scene = MagicMock()
    scene.array.samples = np.ones(shape, dtype=np.complex64)
    scene.array.valid_mask = np.ones(shape, dtype=bool)
    scene.array.row0 = 0
    scene.array.col0 = 0
    scene.carrier = _make_carrier()
    scene.scene_id = "test_scene"
    scene.swath.swath = "IW1"
    scene.burst.index = 0
    return scene


def _passthrough_mask_aware_resample(
    samples: np.ndarray,
    source_valid: np.ndarray,
    **kwargs: object,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep samples and propagate source validity for production monkeypatches."""
    del kwargs
    return np.asarray(samples).copy(), np.asarray(source_valid, dtype=bool)


def _patch_mask_aware_resample(
    monkeypatch: pytest.MonkeyPatch,
    fake: object | None = None,
) -> None:
    """Patch the private deramp/resample/reramp worker used by stage_coregister."""
    monkeypatch.setattr(
        "faninsar.processing.coregistration.offsets._resample_complex_deramped_reramp_with_validity",
        fake if fake is not None else _passthrough_mask_aware_resample,
    )


def test_production_pair_state_note() -> None:
    """note() appends messages and logs them."""
    ref = _make_mock_scene((8, 8))
    sec = _make_mock_scene((8, 8))
    state = ProductionPairState(
        pair_id="TEST",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    state.note("hello")
    assert state.log == ["hello"]
    state.note("world")
    assert state.log == ["hello", "world"]


def test_produce_pair_rejects_unadmitted_or_parallel_cuda(
    tmp_path: Path,
) -> None:
    """CUDA is either admitted then gated, or rejected before opening inputs."""
    expected_error = InvalidProcessingStateError if cuda_available() else RuntimeError
    expected_match = (
        "ProcessPoolExecutor"
        if cuda_available()
        else "CUDA requested but is not available"
    )
    with pytest.raises(expected_error, match=expected_match):
        _produce_interferogram_pair(
            "missing-reference.SAFE",
            "missing-secondary.SAFE",
            output_dir=tmp_path / "out",
            n_jobs=2,
            executor="torch",
            device="cuda:0",
        )


def test_merged_pair_result_preserves_coregistration_residuals() -> None:
    """Merged sweep states retain Ampcor and ESD values for Stack arcs."""
    source = MagicMock(
        range_shift_px=15.77,
        azimuth_shift_px=0.458,
        esd_azimuth_shift_px=-0.0044,
        amplitude_residual_rg_px=0.1378,
    )
    target = MagicMock()

    _inherit_coregistration_residuals(target, source)

    assert target.range_shift_px == pytest.approx(15.77)
    assert target.azimuth_shift_px == pytest.approx(0.458)
    assert target.esd_azimuth_shift_px == pytest.approx(-0.0044)
    assert target.amplitude_residual_rg_px == pytest.approx(0.1378)


def test_geo_valid_mask_owns_data_before_memmap_cleanup(tmp_path: Path) -> None:
    """Geo archive keeps validity bytes after IFG cleanup closes the memmap."""
    path = tmp_path / "valid.bool"
    mapped = np.memmap(path, mode="w+", dtype=np.bool_, shape=(3, 4))
    mapped[:] = np.array(
        [[True, False, True, False], [False, True, False, True], [True] * 4],
        dtype=bool,
    )
    expected = np.asarray(mapped).copy()
    copied = _own_geo_valid_mask(mapped)
    mapped._mmap.close()

    assert copied is not None
    np.testing.assert_array_equal(copied, expected)
    assert not isinstance(copied, np.memmap)


def test_stage_deramp_with_synthetic() -> None:
    """stage_deramp deramps both scenes and masks invalid samples."""
    ref = _make_mock_scene((16, 16))
    sec = _make_mock_scene((16, 16))
    state = ProductionPairState(
        pair_id="TEST",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    result = stage_deramp(state)
    assert result.primary_deramped is not None
    assert result.secondary_deramped is not None
    assert result.primary_deramped.shape == (16, 16)
    assert "DERAMP" in " ".join(result.log)


def test_stage_coregister_can_use_geometry_offsets_without_empirical_shift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Geometry-only radar coregistration must skip global shift refinement."""
    import faninsar.missions.s1.processing as production_mod

    shape = (16, 32)
    ref = _make_mock_scene(shape)
    sec = _make_mock_scene(shape)
    ref.geometry.range_spacing_m = 2.3
    ref.geometry.wavelength_m = 0.056
    sec.geometry.range_spacing_m = 2.3
    sec.geometry.wavelength_m = 0.056
    state = ProductionPairState(
        pair_id="geometry_only_coregistration",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
        multilook=(2, 4),
    )
    state.primary_deramped = np.ones(shape, dtype=np.complex64)
    state.secondary_deramped = np.ones(shape, dtype=np.complex64)
    offsets = MagicMock()
    offsets.range_offset_px = np.zeros(shape, dtype=np.float32)
    offsets.azimuth_offset_px = np.full(shape, 0.25, dtype=np.float32)
    offsets.coverage = np.ones(shape, dtype=bool)
    geometry_call: dict[str, object] = {}

    def fake_dense_geometry_offsets(**kwargs: object) -> MagicMock:
        geometry_call.update(kwargs)
        return offsets

    monkeypatch.setattr(
        production_mod,
        "dense_geometry_offsets",
        fake_dense_geometry_offsets,
    )
    monkeypatch.setattr(
        production_mod,
        "refine_shift_with_correlation",
        lambda *_args, **_kwargs: pytest.fail("empirical shift refinement was called"),
    )
    monkeypatch.setattr(
        production_mod,
        "combine_offset_fields",
        lambda geometry_field, **_kwargs: geometry_field,
    )
    hole = (4, 8)
    sec.array.valid_mask[hole] = False
    _patch_mask_aware_resample(monkeypatch)

    result = stage_coregister(
        state,
        esd_enabled=False,
        amplitude_refinement_enabled=False,
        executor="torch",
        device="cpu",
    )

    assert result.range_shift_px == 0.0
    assert result.azimuth_shift_px == 0.25
    assert geometry_call["stride"] == 8
    assert result.secondary_aligned_valid is not None
    assert not bool(result.secondary_aligned_valid[hole])
    assert np.isnan(result.secondary_aligned.real[hole])
    assert np.isnan(result.secondary_aligned.imag[hole])


@pytest.mark.parametrize("requested_device", ["gpu", "auto"])
def test_stage_coregister_forwards_ampcor_executor_and_device(
    monkeypatch: pytest.MonkeyPatch,
    requested_device: str,
) -> None:
    """Production separates Ampcor policy from Torch remapping policy."""
    import faninsar.missions.s1.processing as production_mod
    from faninsar.processing.coregistration.offsets import OffsetFieldResult

    shape = (64, 96)
    ref = _make_mock_scene(shape)
    sec = _make_mock_scene(shape)
    ref.geometry.range_spacing_m = 2.3
    ref.geometry.wavelength_m = 0.056
    sec.geometry.range_spacing_m = 2.3
    sec.geometry.wavelength_m = 0.056
    state = ProductionPairState(
        pair_id="ampcor-dispatch",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    state.primary_deramped = np.ones(shape, dtype=np.complex64)
    state.secondary_deramped = np.ones(shape, dtype=np.complex64)
    offsets = OffsetFieldResult(
        range_offset_px=np.full(shape, 0.25, dtype=np.float32),
        azimuth_offset_px=np.full(shape, -0.125, dtype=np.float32),
        coverage=np.ones(shape, dtype=bool),
        uncertainty_px=np.zeros(shape, dtype=np.float32),
    )
    captured: dict[str, object] = {}
    resample_kwargs: dict[str, object] = {}

    monkeypatch.setattr(production_mod, "dense_geometry_offsets", lambda **_: offsets)
    monkeypatch.setattr(
        production_mod,
        "refine_shift_with_correlation",
        lambda *_args, **kwargs: captured.update(kwargs) or (0.25, -0.125),
    )
    def fake_resample(
        samples: np.ndarray, source_valid: np.ndarray, **kwargs: object
    ) -> tuple[np.ndarray, np.ndarray]:
        resample_kwargs.update(kwargs)
        resample_kwargs["source_valid"] = np.asarray(source_valid, dtype=bool)
        return samples.copy(), np.asarray(source_valid, dtype=bool)

    _patch_mask_aware_resample(monkeypatch, fake_resample)
    monkeypatch.setattr(
        "faninsar.processing.runtime.dask_gpu.should_accelerate",
        lambda *_args, **_kwargs: False,
    )
    result = stage_coregister(
        state,
        amplitude_refinement_enabled=True,
        executor="torch",
        device=requested_device,
    )

    assert result.amplitude_residual_rg_px == pytest.approx(0.0)
    expected_ampcor_executor = "torch"
    expected_ampcor_device = (
        "cuda" if requested_device == "gpu" and cuda_available() else "cpu"
    )
    expected_resample_device = (
        "auto" if requested_device == "auto" else expected_ampcor_device
    )
    assert captured["executor"] == expected_ampcor_executor
    assert captured["device"] == expected_ampcor_device
    assert resample_kwargs["executor"] == "torch"
    assert resample_kwargs["device"] == expected_resample_device
    np.testing.assert_array_equal(
        resample_kwargs["source_valid"], np.ones(shape, dtype=bool)
    )
    assert result.secondary_aligned_valid is not None
    assert np.asarray(result.secondary_aligned_valid).all()


def test_stage_coregister_reuses_prepared_geometry_without_a_second_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A captured Stage-A field preserves the product pass without re-solving."""
    import faninsar.missions.s1.processing as production_mod
    from faninsar.processing.coregistration.offsets import OffsetFieldResult

    shape = (16, 32)
    ref = _make_mock_scene(shape)
    sec = _make_mock_scene(shape)
    ref.geometry.range_spacing_m = 2.3
    ref.geometry.wavelength_m = 0.056
    sec.geometry.range_spacing_m = 2.3
    sec.geometry.wavelength_m = 0.056
    offsets = OffsetFieldResult(
        range_offset_px=np.full(shape, 0.25, dtype=np.float32),
        azimuth_offset_px=np.full(shape, -0.125, dtype=np.float32),
        coverage=np.ones(shape, dtype=bool),
        uncertainty_px=np.zeros(shape, dtype=np.float32),
    )
    calls = 0

    def fake_dense_geometry_offsets(**_: object) -> OffsetFieldResult:
        nonlocal calls
        calls += 1
        return offsets

    monkeypatch.setattr(
        production_mod,
        "dense_geometry_offsets",
        fake_dense_geometry_offsets,
    )
    _patch_mask_aware_resample(monkeypatch)

    measure = ProductionPairState(
        pair_id="prepared-measure",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    measure.primary_deramped = np.ones(shape, dtype=np.complex64)
    measure.secondary_deramped = np.ones(shape, dtype=np.complex64)
    measure = stage_coregister(measure, residuals_only=True, device="cpu")
    prepared = measure.prepared_geometry_field
    assert isinstance(prepared, PreparedGeometryField)
    assert calls == 1

    def unexpected_geometry_call(**_: object) -> OffsetFieldResult:
        pytest.fail("prepared product pass called dense geometry again")

    monkeypatch.setattr(
        production_mod,
        "dense_geometry_offsets",
        unexpected_geometry_call,
    )
    product = ProductionPairState(
        pair_id="prepared-product",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    product.primary_deramped = np.ones(shape, dtype=np.complex64)
    product.secondary_deramped = np.ones(shape, dtype=np.complex64)
    product = stage_coregister(
        product,
        prepared_geometry_field=prepared,
        device="cpu",
    )
    assert product.secondary_aligned is not None
    assert product.range_shift_px == pytest.approx(0.25)
    assert product.azimuth_shift_px == pytest.approx(-0.125)
    assert product.coregistration_timings_s["dense_geometry_offsets_reused"] == 0.0
    assert product.secondary_aligned_valid is not None
    assert np.asarray(product.secondary_aligned_valid).all()


def test_read_prepared_geometry_field_adapts_provider_payload() -> None:
    """Production accepts only the provider's validated read-only payload."""
    shape = (4, 4)
    payload = PreparedGeometryArrayPayload(
        range_offset_px=np.full(shape, 0.25, dtype=np.float32),
        azimuth_offset_px=np.full(shape, -0.125, dtype=np.float32),
        coverage=np.ones(shape, dtype=bool),
        uncertainty_px=np.zeros(shape, dtype=np.float32),
        source_shape=shape,
        crop_bounds=(0, 4, 0, 4),
        control_spacing=8,
    )

    class Provider:
        def read_prepared_geometry(
            self, _geometry_handle: object
        ) -> PreparedGeometryArrayPayload:
            return payload

    field = read_prepared_geometry_field(Provider(), object())
    assert isinstance(field, PreparedGeometryField)
    assert field.field.range_offset_px is payload.range_offset_px
    assert not field.field.range_offset_px.flags.writeable


def test_stage_coregister_reuses_prepared_geo_lut_and_crop_origin(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Geo stage consumes a provider LUT without rebuilding or shifting it."""
    import faninsar.missions.s1.processing as production_mod
    from faninsar.processing.coregistration.offsets import OffsetFieldResult
    from faninsar.processing.geocoding.geo_lut import Geo2RdrLUT

    radar_shape = (4, 4)
    lut_shape = (2, 2)
    ref = _make_mock_scene(radar_shape)
    sec = _make_mock_scene(radar_shape)
    state = ProductionPairState(
        pair_id="prepared-geo-lut",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    state.primary_deramped = np.ones(radar_shape, dtype=np.complex64)
    state.secondary_deramped = np.ones(radar_shape, dtype=np.complex64)
    offsets = OffsetFieldResult(
        range_offset_px=np.zeros(radar_shape, dtype=np.float32),
        azimuth_offset_px=np.zeros(radar_shape, dtype=np.float32),
        coverage=np.ones(radar_shape, dtype=bool),
        uncertainty_px=np.zeros(radar_shape, dtype=np.float32),
    )
    prepared_lut = Geo2RdrLUT(
        az_full=np.ones(lut_shape, dtype=np.float64),
        rg_full=np.ones(lut_shape, dtype=np.float64),
        valid=np.ones(lut_shape, dtype=bool),
        full_radar_shape=radar_shape,
        height_m=0.0,
        height_full=np.zeros(lut_shape, dtype=np.float64),
        row0=1,
        col0=1,
    )
    grid = GeoGridSpec(
        crs="EPSG:32633",
        transform=(0.0, 10.0, 0.0, 40.0, 0.0, -10.0),
        width=4,
        height=4,
        resolution_m=(10.0, 10.0),
    )

    monkeypatch.setattr(
        production_mod,
        "dense_geometry_offsets",
        lambda **_: offsets,
    )
    monkeypatch.setattr(
        production_mod,
        "combine_offset_fields",
        lambda geometry_field, **_: geometry_field,
    )
    # Geometry-mode geo coregistration solves the secondary by geo2rdr at the
    # LUT ground points instead of composing the dense offsets; the mock scene
    # has no orbit, so record the ground points and return the zero-offset
    # solution on the cropped tile.
    ground_calls: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    coregister_kwargs: dict[str, object] = {}

    def solve_secondary(
        _model: object,
        latitude: np.ndarray,
        longitude: np.ndarray,
        height: np.ndarray,
        **_kwargs: object,
    ) -> SimpleNamespace:
        ground_calls.append((np.array(latitude), np.array(longitude), np.array(height)))
        shape = np.shape(latitude)
        return SimpleNamespace(
            azimuth_index=np.ones(shape, dtype=np.float64),
            range_index=np.ones(shape, dtype=np.float64),
            converged=np.ones(shape, dtype=bool),
        )

    def coregister_chunked(*_args: object, **kwargs: object) -> tuple[np.ndarray, ...]:
        coregister_kwargs.update(kwargs)
        return (
            np.ones(lut_shape, dtype=np.complex64),
            np.ones(lut_shape, dtype=np.complex64),
            np.ones(lut_shape, dtype=bool),
        )

    monkeypatch.setattr(production_mod, "run_geo2rdr", solve_secondary)
    monkeypatch.setattr(
        production_mod,
        "build_geo2rdr_lut",
        lambda **_: pytest.fail("prepared Geo LUT was rebuilt"),
        raising=False,
    )
    monkeypatch.setattr(
        "faninsar.processing.geocoding.geo_modes.coregister_geocoded_slcs_chunked",
        coregister_chunked,
    )
    monkeypatch.setattr(
        production_mod,
        "_apply_geo_topographic_phase_chunked",
        lambda *_args, **_kwargs: (
            np.zeros(lut_shape, dtype=np.float64),
            np.zeros(lut_shape, dtype=np.float64),
        ),
    )

    result = stage_coregister(
        state,
        coregistration_grid="geo",
        geo_grid=grid,
        geo_work_dir=tmp_path / "geo",
        prepared_geo_lut=prepared_lut,
        device="cpu",
    )

    assert result.geo2rdr_lut is prepared_lut
    assert result.geo_bbox == (1, 3, 1, 3)
    assert result.coregistration_timings_s["geo2rdr_lut_reused"] == 0.0

    # The secondary is solved once, at the world pixel centres of the cropped
    # LUT tile (grid rows/cols 1..2), not at the grid-origin tile.
    assert "secondary_geo2rdr" in result.coregistration_timings_s
    assert len(ground_calls) == 1
    latitude, longitude, height = ground_calls[0]
    assert latitude.shape == lut_shape
    assert np.isfinite(latitude).all()
    assert np.isfinite(longitude).all()
    easting, northing = Transformer.from_crs(
        "EPSG:4326", grid.crs, always_xy=True
    ).transform(longitude, latitude)
    np.testing.assert_allclose(easting, [[15.0, 25.0], [15.0, 25.0]], atol=1e-3)
    np.testing.assert_allclose(northing, [[25.0, 25.0], [15.0, 15.0]], atol=1e-3)
    np.testing.assert_array_equal(height, prepared_lut.height_full)
    # That solved field, finite and inside the operand, is what gets sampled.
    solved = coregister_kwargs["secondary_coordinates"]
    assert solved.shape == lut_shape
    np.testing.assert_array_equal(np.asarray(solved.az), np.ones(lut_shape))
    np.testing.assert_array_equal(np.asarray(solved.rg), np.ones(lut_shape))
    assert np.asarray(solved.valid).all()


def test_prepared_geometry_field_rejects_shape_or_dtype_mismatch() -> None:
    """A prepared field cannot silently change the materialized domain."""
    from faninsar.processing.coregistration.offsets import OffsetFieldResult
    from faninsar.processing.errors import InvalidProcessingStateError

    shape = (4, 4)
    field = OffsetFieldResult(
        range_offset_px=np.zeros(shape, dtype=np.float64),
        azimuth_offset_px=np.zeros(shape, dtype=np.float32),
        coverage=np.ones(shape, dtype=bool),
        uncertainty_px=np.zeros(shape, dtype=np.float32),
    )
    with pytest.raises(InvalidProcessingStateError):
        PreparedGeometryField(
            field=field,
            source_shape=shape,
            crop_bounds=(0, 4, 0, 4),
            control_spacing=8,
        )


def test_prepared_geometry_field_rejects_unbound_geo_reuse() -> None:
    """Radar-only prepared fields cannot silently enter the Geo2Rdr path."""
    from faninsar.processing.coregistration.offsets import OffsetFieldResult
    from faninsar.processing.errors import InvalidProcessingStateError

    shape = (4, 4)
    field = PreparedGeometryField(
        field=OffsetFieldResult(
            range_offset_px=np.zeros(shape, dtype=np.float32),
            azimuth_offset_px=np.zeros(shape, dtype=np.float32),
            coverage=np.ones(shape, dtype=bool),
            uncertainty_px=np.zeros(shape, dtype=np.float32),
        ),
        source_shape=shape,
        crop_bounds=(0, 4, 0, 4),
        control_spacing=8,
    )
    ref = _make_mock_scene(shape)
    sec = _make_mock_scene(shape)
    state = ProductionPairState(
        pair_id="prepared-geo",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    state.primary_deramped = np.ones(shape, dtype=np.complex64)
    state.secondary_deramped = np.ones(shape, dtype=np.complex64)
    with pytest.raises(InvalidProcessingStateError):
        stage_coregister(
            state,
            coregistration_grid="geo",
            prepared_geometry_field=field,
        )


def test_prepared_geometry_field_freezes_final_roi_crop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Stage B reuses the Stage-A ROI crop without probing or solving again."""
    import faninsar.missions.s1.processing as production_mod
    from faninsar.processing.coregistration.offsets import OffsetFieldResult

    shape = (128, 256)
    window = (24, 72, 64, 160)
    ref = _make_mock_scene(shape)
    sec = _make_mock_scene(shape)
    ref.geometry.range_spacing_m = 2.3
    ref.geometry.wavelength_m = 0.056
    sec.geometry.range_spacing_m = 2.3
    sec.geometry.wavelength_m = 0.056
    calls = 0

    def fake_extent(*_args: object, **_kwargs: object) -> float:
        return 0.0

    def fake_dense_geometry_offsets(
        *, shape: tuple[int, int], **_kwargs: object
    ) -> OffsetFieldResult:
        nonlocal calls
        calls += 1
        return OffsetFieldResult(
            range_offset_px=np.full(shape, 0.25, dtype=np.float32),
            azimuth_offset_px=np.full(shape, -0.125, dtype=np.float32),
            coverage=np.ones(shape, dtype=bool),
            uncertainty_px=np.zeros(shape, dtype=np.float32),
        )

    monkeypatch.setattr(production_mod, "geometry_offset_window_extent", fake_extent)
    monkeypatch.setattr(
        production_mod, "dense_geometry_offsets", fake_dense_geometry_offsets
    )
    _patch_mask_aware_resample(monkeypatch)

    measure = ProductionPairState(
        pair_id="prepared-roi-measure",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    measure.primary_deramped = np.ones(shape, dtype=np.complex64)
    measure.secondary_deramped = np.ones(shape, dtype=np.complex64)
    measure = stage_coregister(measure, roi_window=window, residuals_only=True)
    prepared = measure.prepared_geometry_field
    assert isinstance(prepared, PreparedGeometryField)
    assert prepared.crop_bounds[0] <= window[0]
    assert prepared.crop_bounds[1] >= window[1]
    assert prepared.crop_bounds[2] <= window[2]
    assert prepared.crop_bounds[3] >= window[3]
    stage_a_calls = calls

    def unexpected_geometry_call(**_: object) -> OffsetFieldResult:
        pytest.fail("ROI product pass called dense geometry again")

    monkeypatch.setattr(
        production_mod, "dense_geometry_offsets", unexpected_geometry_call
    )
    product = ProductionPairState(
        pair_id="prepared-roi-product",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    product.primary_deramped = np.ones(shape, dtype=np.complex64)
    product.secondary_deramped = np.ones(shape, dtype=np.complex64)
    product = stage_coregister(product, prepared_geometry_field=prepared)
    assert calls == stage_a_calls
    assert product.radar_roi_origin == prepared.crop_bounds[::2]
    assert product.secondary_aligned is not None
    assert product.secondary_aligned.shape == (
        prepared.crop_bounds[1] - prepared.crop_bounds[0],
        prepared.crop_bounds[3] - prepared.crop_bounds[2],
    )
    assert product.secondary_aligned_valid is not None
    assert product.secondary_aligned_valid.shape == product.secondary_aligned.shape
    assert np.asarray(product.secondary_aligned_valid).all()


def test_stage_coregister_grows_roi_halo_for_large_offsets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A large geometric offset grows the ROI crop until the margin covers it."""
    import faninsar.missions.s1.processing as production_mod
    from faninsar.processing.coregistration.offsets import OffsetFieldResult

    shape = (512, 1024)
    window = (100, 200, 200, 400)
    ref = _make_mock_scene(shape)
    sec = _make_mock_scene(shape)
    ref.geometry.range_spacing_m = 2.3
    ref.geometry.wavelength_m = 0.056
    sec.geometry.range_spacing_m = 2.3
    sec.geometry.wavelength_m = 0.056
    state = ProductionPairState(
        pair_id="window_halo_growth",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    state.primary_deramped = np.ones(shape, dtype=np.complex64)
    state.secondary_deramped = np.ones(shape, dtype=np.complex64)

    geometry_calls: list[tuple[tuple[int, int], int, int, int]] = []
    resample_kwargs: dict[str, object] = {}

    def fake_extent(*_args: object, **_kwargs: object) -> float:
        return 0.0

    def fake_dense_geometry_offsets(
        *,
        shape: tuple[int, int],
        stride: int,
        row0: int,
        col0: int,
        **_kwargs: object,
    ) -> OffsetFieldResult:
        geometry_calls.append((shape, stride, row0, col0))
        return OffsetFieldResult(
            range_offset_px=np.full(shape, 250.0, dtype=np.float32),
            azimuth_offset_px=np.zeros(shape, dtype=np.float32),
            coverage=np.ones(shape, dtype=bool),
            uncertainty_px=np.zeros(shape, dtype=np.float32),
        )

    def fake_resample(
        samples: np.ndarray, source_valid: np.ndarray, **kwargs: object
    ) -> tuple[np.ndarray, np.ndarray]:
        resample_kwargs.update(kwargs)
        resample_kwargs["source_valid"] = np.asarray(source_valid, dtype=bool)
        return samples.copy(), np.asarray(source_valid, dtype=bool)

    monkeypatch.setattr(production_mod, "geometry_offset_window_extent", fake_extent)
    monkeypatch.setattr(
        production_mod, "dense_geometry_offsets", fake_dense_geometry_offsets
    )
    _patch_mask_aware_resample(monkeypatch, fake_resample)

    result = stage_coregister(
        state,
        esd_enabled=False,
        amplitude_refinement_enabled=False,
        executor="torch",
        device="cpu",
        roi_window=window,
    )

    assert len(geometry_calls) == 2
    first_shape, first_stride, _first_row0, _first_col0 = geometry_calls[0]
    second_shape, _second_stride, second_row0, second_col0 = geometry_calls[1]
    assert first_stride == 8
    assert (first_shape[0] < second_shape[0] and first_shape[1] < second_shape[1]) or (
        first_shape[0] == second_shape[0] and first_shape[1] == second_shape[1]
    )
    assert resample_kwargs["row0"] == second_row0
    assert resample_kwargs["col0"] == second_col0
    assert result.radar_roi_origin == (second_row0, second_col0)
    assert result.secondary_aligned is not None
    assert result.secondary_aligned.shape == second_shape
    assert result.secondary_aligned_valid is not None
    assert result.secondary_aligned_valid.shape == second_shape
    np.testing.assert_array_equal(
        resample_kwargs["source_valid"].shape, second_shape
    )
    assert np.asarray(result.secondary_aligned_valid).all()


def test_stage_interferogram_with_synthetic() -> None:
    """stage_interferogram forms a multilooked interferogram from aligned arrays."""
    ref = _make_mock_scene((16, 16))
    sec = _make_mock_scene((16, 16))
    state = ProductionPairState(
        pair_id="TEST",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    state.primary_deramped = np.ones((16, 16), dtype=np.complex64)
    state.secondary_aligned = np.ones((16, 16), dtype=np.complex64)
    result = stage_interferogram(state, multilook=(4, 2), goldstein_alpha=0.0)
    assert result.complex is not None
    assert result.coherence is not None
    assert result.wrapped_phase is not None
    assert "IFG" in " ".join(result.log)


def test_geo_topographic_phase_preserves_row_order_when_chunked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disk-backed topographic phase tiles preserve geographic row order."""
    from faninsar.missions.s1 import processing as production
    from faninsar.processing.coregistration.offsets import OffsetFieldResult
    from faninsar.processing.geocoding.geo_lut import Geo2RdrLUT
    from faninsar.processing.mosaicking.grid import GeoGridSpec

    state = MagicMock()
    shape = (12, 5)
    radar_shape = (64, 10)
    azimuth = np.arange(60, dtype=np.float64).reshape(shape)
    lut = Geo2RdrLUT(
        az_full=azimuth,
        rg_full=np.full(shape, 2.0),
        valid=np.ones(shape, dtype=bool),
        full_radar_shape=radar_shape,
        height_m=0.0,
    )
    offsets = OffsetFieldResult(
        range_offset_px=np.zeros(radar_shape, dtype=np.float32),
        azimuth_offset_px=np.full(radar_shape, 0.25, dtype=np.float32),
        coverage=np.ones(radar_shape, dtype=bool),
        uncertainty_px=np.zeros(radar_shape, dtype=np.float32),
    )
    grid = GeoGridSpec(
        crs="EPSG:4326",
        transform=(0.0, 1.0, 0.0, 12.0, 0.0, -1.0),
        width=shape[1],
        height=shape[0],
        resolution_m=(1.0, 1.0),
    )
    state.dem.sample.side_effect = lambda latitude, _longitude: np.full(
        latitude.shape,
        2.0,
    )
    reference = np.memmap(
        tmp_path / "reference.complex64",
        mode="w+",
        dtype=np.complex64,
        shape=shape,
    )
    secondary = np.memmap(
        tmp_path / "secondary.complex64",
        mode="w+",
        dtype=np.complex64,
        shape=shape,
    )
    valid = np.memmap(
        tmp_path / "valid.bool",
        mode="w+",
        dtype=np.bool_,
        shape=shape,
    )
    reference[:] = 1.0
    secondary[:] = 1.0
    valid[:] = True

    def fake_geometric_phase(
        _reference: object,
        _secondary: object,
        latitude: np.ndarray,
        longitude: np.ndarray,
        height: np.ndarray,
        reference_azimuth: np.ndarray,
        secondary_azimuth_values: np.ndarray,
        *,
        reference_range_index: np.ndarray | None = None,
    ) -> np.ndarray:
        assert reference_range_index is not None
        return (
            latitude + longitude + height + reference_azimuth + secondary_azimuth_values
        )

    monkeypatch.setattr(
        production,
        "compute_geometric_phase_from_geo",
        fake_geometric_phase,
    )
    monkeypatch.setattr(
        "faninsar.processing.geocoding.geo_lut.grid_lonlat_rows",
        lambda _grid, row_start, row_stop: (
            np.arange(60, dtype=np.float64).reshape(shape)[row_start:row_stop],
            np.full(shape, 3.0)[row_start:row_stop],
        ),
    )
    phase, height = _apply_geo_topographic_phase_chunked(
        state,
        lut,
        offsets,
        reference,
        secondary,
        valid,
        grid=grid,
        output_dir=tmp_path,
        chunk_size=3,
        watchdog=None,
    )

    expected = 2.0 * azimuth + np.arange(60).reshape(shape) + 4.75
    np.testing.assert_allclose(phase, expected)
    np.testing.assert_allclose(height, 2.0)


def test_geo_topographic_phase_keeps_samples_when_dem_height_is_nan(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NaN DEM rows must not clear geographic secondary support."""
    from faninsar.missions.s1 import processing as production
    from faninsar.processing.coregistration.offsets import OffsetFieldResult
    from faninsar.processing.geocoding.geo_lut import Geo2RdrLUT

    state = MagicMock()
    shape = (8, 4)
    radar_shape = (32, 8)
    azimuth = np.arange(32, dtype=np.float64).reshape(shape)
    height_full = np.full(shape, 12.0, dtype=np.float64)
    height_full[2:4, :] = np.nan
    lut = Geo2RdrLUT(
        az_full=azimuth,
        rg_full=np.full(shape, 2.0),
        valid=np.ones(shape, dtype=bool),
        full_radar_shape=radar_shape,
        height_m=7.5,
        height_full=height_full,
    )
    offsets = OffsetFieldResult(
        range_offset_px=np.zeros(radar_shape, dtype=np.float32),
        azimuth_offset_px=np.zeros(radar_shape, dtype=np.float32),
        coverage=np.ones(radar_shape, dtype=bool),
        uncertainty_px=np.zeros(radar_shape, dtype=np.float32),
    )
    grid = GeoGridSpec(
        crs="EPSG:4326",
        transform=(0.0, 1.0, 0.0, 8.0, 0.0, -1.0),
        width=shape[1],
        height=shape[0],
        resolution_m=(1.0, 1.0),
    )
    secondary = np.memmap(
        tmp_path / "secondary.complex64",
        mode="w+",
        dtype=np.complex64,
        shape=shape,
    )
    valid = np.memmap(
        tmp_path / "valid.bool",
        mode="w+",
        dtype=np.bool_,
        shape=shape,
    )
    secondary[:] = 1.0 + 0.0j
    valid[:] = True
    seen_heights: list[np.ndarray] = []

    def fake_geometric_phase(
        _reference: object,
        _secondary: object,
        latitude: np.ndarray,
        longitude: np.ndarray,
        height: np.ndarray,
        reference_azimuth: np.ndarray,
        secondary_azimuth_values: np.ndarray,
        *,
        reference_range_index: np.ndarray | None = None,
    ) -> np.ndarray:
        assert reference_range_index is not None
        seen_heights.append(np.asarray(height, dtype=np.float64).copy())
        return (
            latitude + longitude + height + reference_azimuth + secondary_azimuth_values
        )

    monkeypatch.setattr(
        production,
        "compute_geometric_phase_from_geo",
        fake_geometric_phase,
    )
    monkeypatch.setattr(
        "faninsar.processing.geocoding.geo_lut.grid_lonlat_rows",
        lambda _grid, row_start, row_stop: (
            np.arange(32, dtype=np.float64).reshape(shape)[row_start:row_stop],
            np.full(shape, 1.0)[row_start:row_stop],
        ),
    )
    phase, _height = _apply_geo_topographic_phase_chunked(
        state,
        lut,
        offsets,
        None,
        secondary,
        valid,
        grid=grid,
        output_dir=tmp_path,
        chunk_size=3,
        watchdog=None,
    )

    assert np.all(valid)
    assert np.all(np.isfinite(secondary.real))
    assert np.all(np.isfinite(phase))
    stacked = np.concatenate([item.reshape(-1) for item in seen_heights])
    assert np.all(np.isfinite(stacked))
    assert np.any(np.isclose(stacked, 7.5))


def test_stage_interferogram_masks_zero_power_edge_as_nan() -> None:
    """Shipped ifg stage must not paint zero-power looks as phase=0 black edge.

    Zero-filled full-res rows (burst margin / coreg shift) multilook to invalid
    looks that must be NaN in complex_ifg, coherence and wrapped_phase.
    """
    ref = _make_mock_scene((16, 32))
    sec = _make_mock_scene((16, 32))
    state = ProductionPairState(
        pair_id="edge",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    primary = np.ones((16, 32), dtype=np.complex64)
    secondary = np.ones((16, 32), dtype=np.complex64)
    # Last two full-res rows → last ML look row (az_looks=2) has zero power.
    primary[-2:, :] = 0
    secondary[-2:, :] = 0
    # First two range samples of secondary → first ML range look invalid.
    secondary[:, :2] = 0
    state.primary_deramped = primary
    state.secondary_aligned = secondary
    result = stage_interferogram(state, multilook=(4, 2), goldstein_alpha=0.0)
    assert result.complex is not None
    assert result.wrapped_phase is not None
    assert result.coherence is not None
    assert result.complex.shape == (8, 8)
    # Bottom ML row fully invalid → NaN, not phase 0.
    assert np.all(~np.isfinite(result.complex[-1].real))
    assert np.all(np.isnan(result.wrapped_phase[-1]))
    assert np.all(np.isnan(result.coherence[-1]))
    # Interior remains finite.
    assert np.all(np.isfinite(result.complex[2:6, 2:6].real))
    assert np.all(np.isfinite(result.wrapped_phase[2:6, 2:6]))


def test_stage_flatten_wrapped_phase_matches_flat_not_unflat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stage_flatten must set wrapped_phase from the flattened ifg (NaN-masked).

    stage_write archives complex_ifg_flat as the product complex layer; the
    matching wrapped_phase must be angle(flat), not angle(unflattened), and
    zero-power edge looks must remain NaN (not phase=0).
    """
    import faninsar.missions.s1.processing as production_mod

    h, w = 8, 8
    ref = _make_mock_scene((16, 32))  # full-res shape for look-index scaling
    sec = _make_mock_scene((16, 32))
    state = ProductionPairState(
        pair_id="flat_edge",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    # Unflattened phase ≈ 0.5 rad; zero-power bottom row (black-edge risk).
    ifg = (np.exp(1j * 0.5) * np.ones((h, w))).astype(np.complex64)
    ifg[-1, :] = 0
    state.complex = ifg
    state.coherence = np.ones((h, w), dtype=np.float32)
    state.coherence[-1, :] = 0

    topo = np.full((h, w), 0.3, dtype=np.float64)
    monkeypatch.setattr(
        production_mod,
        "compute_topographic_phase",
        lambda *_args, **_kwargs: topo,
    )
    monkeypatch.setattr(
        production_mod,
        "estimate_residual_azimuth_ramp",
        lambda *_args, **_kwargs: 0.0,
    )

    result = stage_flatten(state)
    assert result.complex_ifg_flat is not None
    assert result.wrapped_phase is not None
    assert result.complex is not None
    complex_ifg_flat = result.complex_ifg_flat
    wrapped_phase = result.wrapped_phase
    # Edge: invalid looks are NaN on both flat product and wrapped phase.
    assert np.all(~np.isfinite(complex_ifg_flat[-1].real))
    assert np.all(np.isnan(wrapped_phase[-1]))
    # Interior: wrapped_phase == angle(flat), not unflattened phase.
    flat_ph = np.angle(complex_ifg_flat[0, 0])
    unflat_ph = np.angle(result.complex[0, 0])
    assert np.isclose(wrapped_phase[0, 0], flat_ph, atol=1e-5)
    assert abs(float(wrapped_phase[0, 0]) - float(unflat_ph)) > 0.1
    # Topo removal shifts phase by ~0.3 rad relative to unflattened.
    assert np.isclose(float(unflat_ph - flat_ph), 0.3, atol=1e-4)


def test_stage_flatten_does_not_repeat_slc_domain_flattening(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Range-offset-flattened IFG is kept unchanged by stage_flatten.

    When ``secondary_aligned_is_flattened`` the range-offset screen applied
    during coregistration is ISCE2's complete flatten (fact * range offset
    with the DEM), so stage_flatten preserves the product phase instead of
    removing a spurious residual. Full topographic phase is not re-applied
    as if coreg never flattened.
    """
    import faninsar.missions.s1.processing as production_mod

    shape = (8, 8)
    ref = _make_mock_scene((16, 32))
    sec = _make_mock_scene((16, 32))
    state = ProductionPairState(
        pair_id="preflattened_slc",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    phase = np.linspace(-1.0, 1.0, 64, dtype=np.float32).reshape(shape)
    state.complex = np.exp(1j * phase).astype(np.complex64)
    state.coherence = np.ones(shape, dtype=np.float32)
    state.secondary_aligned_is_flattened = True
    # Full-res range-offset phase that cancels the dual-orbit topo after ML
    # (az_looks=rg_looks=2 for 16x32 → 8x8). Residual topo = topo + range_ml ≈ 0.
    topo_ml = np.full(shape, 0.4, dtype=np.float64)
    range_full = -np.full((16, 32), 0.4, dtype=np.float32)
    state.range_offset_flatten_phase = range_full
    monkeypatch.setattr(
        production_mod,
        "compute_topographic_phase",
        lambda *_args, **_kwargs: topo_ml,
    )

    result = stage_flatten(state)

    assert result.complex_ifg_flat is not None
    assert result.wrapped_phase is not None
    # ISCE2-parity: no residual removal; phase is preserved exactly.
    np.testing.assert_allclose(np.angle(result.complex_ifg_flat), phase, atol=1e-5)
    np.testing.assert_allclose(result.wrapped_phase, phase, atol=1e-5)
    notes = " ".join(result.log)
    assert "range-offset screen only" in notes


def test_staged_ifg_only_never_enters_unwrap(tmp_path: Path) -> None:
    """Composed deramp→ifg path yields finite wrapped products without unwrap.

    Mirrors the external campaign stop-gate recorded by Waymark NOTE-0004:
    stages are composed explicitly so ``stage_unwrap`` is never called.
    Coregistration is stubbed by supplying already-aligned secondaries so the
    unit under test remains the staged ifg stop-gate (not the geometry engine).
    """
    import zarr

    from faninsar.processing.runtime.memory import MemoryWatchdog

    shape = (32, 64)
    ref = _make_mock_scene(shape)
    sec = _make_mock_scene(shape)
    # Known phase ramp between scenes → finite non-trivial ifg after multilook
    az = np.arange(shape[0], dtype=np.float32)[:, None]
    rg = np.arange(shape[1], dtype=np.float32)[None, :]
    phase = 0.15 * az + 0.05 * rg
    ref.array.samples = np.ones(shape, dtype=np.complex64)
    sec.array.samples = np.exp(1j * phase).astype(np.complex64)

    state = ProductionPairState(
        pair_id="IFG_ONLY",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    wd = MemoryWatchdog(limit_mib=2048.0)
    state = wd.run_stage("deramp", stage_deramp, state)
    # Stub coreg: aligned secondary equals deramped secondary (identity shift)
    state.secondary_aligned = state.secondary_deramped
    state = wd.run_stage("interferogram", stage_interferogram, state, multilook=(2, 4))

    assert state.wrapped_phase is not None
    assert state.coherence is not None
    assert state.complex is not None
    assert state.unwrapped_phase is None
    assert state.connected_components is None
    assert np.isfinite(state.wrapped_phase).all()
    assert np.isfinite(state.coherence).all()
    assert state.wrapped_phase.size > 0
    assert float(np.nanmean(state.coherence)) > 0.5
    log_text = " ".join(state.log)
    assert "DERAMP" in log_text
    assert "IFG" in log_text
    assert "UNWRAP" not in log_text
    assert not wd.killed

    # Persist ifg-only layers the same way the production driver does
    zpath = tmp_path / "IFG_ONLY.zarr"
    root = zarr.open_group(str(zpath), mode="w")
    root.create_array("wrapped_phase", data=state.wrapped_phase, overwrite=True)
    root.create_array("coherence", data=state.coherence, overwrite=True)
    root.create_array("complex", data=state.complex, overwrite=True)
    root.attrs["unwrap_executed"] = "False"
    root.attrs["stop_after"] = "interferogram"
    reopened = zarr.open_group(str(zpath), mode="r")
    assert "unwrapped_phase" not in reopened
    assert reopened.attrs["unwrap_executed"] == "False"


def test_stage_unwrap_with_synthetic() -> None:
    """stage_unwrap unwraps a flattened interferogram."""
    ref = _make_mock_scene((8, 8))
    sec = _make_mock_scene((8, 8))
    state = ProductionPairState(
        pair_id="TEST",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    # Create a simple ramp phase for reliable unwrapping
    az = np.arange(8)
    rg = np.arange(8)
    phase = (az[:, None] * 0.5 + rg[None, :] * 0.3).astype(np.float32)
    state.complex_ifg_flat = np.exp(1j * phase).astype(np.complex64)
    state.coherence = np.ones((8, 8), dtype=np.float32)
    result = stage_unwrap(state, config=SnaphuConfig(nlooks=1.0))
    assert result.unwrapped_phase is not None
    assert result.connected_components is not None
    assert "method=snaphu" in " ".join(result.log)
    assert "UNWRAP" in " ".join(result.log)


def test_stage_unwrap_selects_irls_for_geo_products() -> None:
    """The geo workflow can select the GPU-capable IRLS backend explicitly."""
    ref = _make_mock_scene((16, 16))
    sec = _make_mock_scene((16, 16))
    state = ProductionPairState(
        pair_id="GEO_IRLS",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
        coregistration_grid="geo",
        unwrap_method="irls",
    )
    y, x = np.mgrid[0:16, 0:16]
    phase = 0.35 * x + 0.15 * y
    state.complex_ifg_flat = np.exp(1j * phase).astype(np.complex64)
    state.coherence = np.ones((16, 16), dtype=np.float32)

    result = stage_unwrap(
        state,
        method="irls",
        irls_kwargs={"device": "cpu", "max_iter": 5},
    )

    assert result.unwrapped_phase is not None
    assert result.unwrap_method == "irls"
    assert "method=irls" in " ".join(result.log)


def test_stage_unwrap_passes_native_labels_and_support_to_residual_screen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The screen fitter receives zero-based labels and explicit support."""
    import torch

    import faninsar.missions.s1.processing as production
    import faninsar.processing.interferometry.flatten as flatten
    from faninsar.processing.unwrapping.common import SpatialUnwrapResult

    shape = (16, 16)
    state = ProductionPairState(
        pair_id="TEST_COMPONENTS",
        primary=_make_mock_scene(shape),
        secondary=_make_mock_scene(shape),
        dem=ConstantDEM(0.0),
    )
    y, x = np.mgrid[0:16, 0:16]
    phase = (0.2 * x + 0.1 * y).astype(np.float32)
    labels = np.zeros(shape, dtype=np.int64)
    labels[:, 12:] = 1
    labels[0, 0] = -1
    support = labels >= 0
    phase[labels == 1] += 2 * np.pi
    phase[~support] = np.nan
    state.complex_ifg_flat = np.exp(1j * phase).astype(np.complex64)
    state.coherence = np.ones(shape, dtype=np.float32)
    result = SpatialUnwrapResult(
        phase=torch.from_numpy(phase),
        valid_mask=torch.from_numpy(support),
        component_labels=torch.from_numpy(labels),
        reference_values=torch.zeros(2),
        converged=True,
        iterations=0,
        pcg_iterations=0,
        residual_norm=0.0,
        failure_reason=None,
    )
    monkeypatch.setattr(production, "unwrap_dispatch", lambda *args, **kwargs: result)
    original_fit = flatten.apply_residual_phase_screen_to_products
    captured = {}

    def capture_fit(**kwargs: object) -> object:
        captured["labels"] = kwargs["connected_components"]
        captured["valid_mask"] = kwargs["valid_mask"]
        return original_fit(**kwargs)

    monkeypatch.setattr(flatten, "apply_residual_phase_screen_to_products", capture_fit)
    stage_unwrap(state, method="irls")

    np.testing.assert_array_equal(captured["labels"], labels)
    np.testing.assert_array_equal(captured["valid_mask"], support)
    np.testing.assert_array_equal(state.connected_components, labels)
    assert "residual phase screen span=" in " ".join(state.log)
    assert np.std(state.unwrapped_phase[labels == 0]) < 1e-5
    assert np.mean(state.unwrapped_phase[labels == 1]) == pytest.approx(
        np.mean(state.unwrapped_phase[labels == 0]) + 2 * np.pi, abs=1e-5
    )


def test_stage_write_with_synthetic(tmp_path: Path) -> None:
    """stage_write persists radar products and metadata to Zarr/STAC."""
    ref = _make_mock_scene((8, 8))
    sec = _make_mock_scene((8, 8))
    state = ProductionPairState(
        pair_id="TEST_PAIR",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    state.complex = np.ones((8, 8), dtype=np.complex64)
    state.complex_ifg_flat = np.ones((8, 8), dtype=np.complex64)
    state.coherence = np.ones((8, 8), dtype=np.float32)
    state.wrapped_phase = np.zeros((8, 8), dtype=np.float32)
    state.unwrapped_phase = np.zeros((8, 8), dtype=np.float32)
    state.connected_components = np.zeros((8, 8), dtype=np.int32)
    state.unwrapped_valid_mask = np.ones((8, 8), dtype=bool)
    state.range_shift_px = 1.0
    state.azimuth_shift_px = 2.0
    state.coregistration_timings_s = {"dense_geometry_offsets": 0.25}

    result = stage_write(state, tmp_path)
    assert result.zarr_path is not None
    assert result.zarr_path.exists()
    assert (result.zarr_path / "zarr.json").is_file()
    assert not (result.zarr_path / ".zgroup").exists()
    assert result.stac_path is not None
    assert result.stac_path.exists()
    assert "WRITE" in " ".join(result.log)

    root = zarr.open_group(str(result.zarr_path), mode="r")
    assert "complex" in root
    assert "coherence" in root
    assert "unwrapped_phase" in root
    assert "valid_mask" in root
    assert root["connected_components"].dtype == np.dtype("uint8")
    assert "dense_geometry_offsets" in str(root.attrs["coregistration_timings_s"])


def test_stage_write_persists_geocoded_slcs(tmp_path: Path) -> None:
    """Geo products retain both coregistered SLCs on their native grid."""
    ref = _make_mock_scene((8, 8))
    sec = _make_mock_scene((8, 8))
    state = ProductionPairState(
        pair_id="GEO_PAIR",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
        coregistration_grid="geo",
    )
    state.complex = np.ones((4, 4), dtype=np.complex64)
    state.complex_ifg_flat = np.ones((4, 4), dtype=np.complex64)
    state.coherence = np.ones((4, 4), dtype=np.float32)
    state.wrapped_phase = np.zeros((4, 4), dtype=np.float32)
    state.unwrapped_phase = np.zeros((4, 4), dtype=np.float32)
    state.connected_components = np.zeros((4, 4), dtype=np.int32)
    state.unwrapped_valid_mask = np.ones((4, 4), dtype=bool)
    state.primary_geocoded_slc = np.ones((8, 8), dtype=np.complex64)
    state.secondary_geocoded_slc = np.full((8, 8), 2 + 1j, dtype=np.complex64)
    state.geocoded_slc_valid = np.ones((8, 8), dtype=bool)
    state.geo_grid = GeoGridSpec(
        crs="EPSG:32647",
        transform=(446_120.0, 10.0, 0.0, 4_133_680.0, 0.0, 40.0),
        width=8,
        height=8,
        resolution_m=(10.0, 40.0),
    )

    result = stage_write(state, tmp_path)

    assert result.zarr_path is not None
    root = zarr.open_group(str(result.zarr_path), mode="r")
    assert root.metadata.zarr_format == 3
    assert root["slc"].metadata.zarr_format == 3
    assert np.asarray(root["slc/reference"]).shape == (8, 8)
    assert np.asarray(root["slc/secondary"]).shape == (8, 8)
    assert np.asarray(root["slc/valid"]).shape == (8, 8)
    assert root["slc"].attrs["crs"] == "EPSG:32647"
    np.testing.assert_array_equal(root["slc/x"][:], 446_125.0 + 10.0 * np.arange(8))
    np.testing.assert_array_equal(root["slc/y"][:], 4_133_980.0 - 40.0 * np.arange(8))


@pytest.mark.parametrize("branch", ["slc", "geocoded"])
def test_stage_write_rejects_legacy_group_without_modifying_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, branch: str
) -> None:
    """An unexpected legacy group cannot acquire new-format metadata or children."""
    store = tmp_path / "legacy.zarr"
    zarr.open_group(str(store), mode="w", zarr_format=2)
    before = {
        path.relative_to(store): path.read_bytes()
        for path in store.rglob("*")
        if path.is_file()
    }
    monkeypatch.setattr(
        "faninsar.missions.s1.processing.write_pair_zarr", lambda *_: store
    )
    state = ProductionPairState(
        pair_id="LEGACY",
        primary=_make_mock_scene((4, 4)),
        secondary=_make_mock_scene((4, 4)),
        dem=ConstantDEM(0.0),
    )
    state.complex = np.ones((4, 4), dtype=np.complex64)
    state.complex_ifg_flat = state.complex
    state.coherence = np.ones((4, 4), dtype=np.float32)
    state.wrapped_phase = np.zeros((4, 4), dtype=np.float32)
    state.unwrapped_phase = np.zeros((4, 4), dtype=np.float32)
    state.connected_components = np.zeros((4, 4), dtype=np.int32)
    state.unwrapped_valid_mask = np.ones((4, 4), dtype=bool)
    if branch == "slc":
        state.primary_geocoded_slc = state.complex
        state.secondary_geocoded_slc = state.complex
        state.geo_grid = GeoGridSpec(
            crs="EPSG:32647",
            transform=(0.0, 10.0, 0.0, 0.0, 0.0, 10.0),
            width=4,
            height=4,
            resolution_m=(10.0, 10.0),
        )
    else:
        state.geocoded = {"coherence": state.coherence}

    with pytest.raises(zarr.errors.GroupNotFoundError):
        stage_write(state, tmp_path)
    after = {
        path.relative_to(store): path.read_bytes()
        for path in store.rglob("*")
        if path.is_file()
    }
    assert after == before


@pytest.mark.skipif(len(SCENES) < 1, reason="local S1 ZIP corpus unavailable")
def test_load_production_scene_burst() -> None:
    """load_production_scene returns a full burst with geometry and carrier."""
    scene = load_production_scene(SCENES[0], swath="IW1", scope="burst", burst_index=0)
    assert scene.scene_id is not None
    assert scene.array.samples.ndim == 2
    assert scene.array.samples.dtype == np.complex64
    assert scene.carrier is not None
    assert scene.geometry is not None


@pytest.mark.slow
@pytest.mark.skipif(len(SCENES) < 2, reason="need two local S1 ZIP scenes")
def test__produce_interferogram_pair_single_burst(tmp_path: Path) -> None:
    """Stack interferogram production writes an explicit burst selection."""
    pair = _first_common_pair()
    assert pair is not None
    reference, secondary = pair
    state = _produce_interferogram_pair(
        reference,
        secondary,
        output_dir=tmp_path / "pair",
        swaths=("IW1",),
        bursts={"IW1": [0]},
        multilook=(4, 20),
        esd_enabled=True,
        control_spacing=64,
    )
    assert state.zarr_path is not None
    assert state.zarr_path.exists()
    assert state.stac_path is not None
    assert state.stac_path.exists()
    assert state.complex is not None
    assert state.coherence is not None
    assert state.wrapped_phase is not None
    assert state.unwrapped_phase is not None
    assert state.geocoded is None
    assert state.coregistration_grid == "radar"

    log_text = " ".join(state.log)
    assert "PAIR" in log_text
    assert "UNWRAP" in log_text
    assert "WRITE" in log_text

    root = zarr.open_group(str(state.zarr_path), mode="r")
    assert "complex" in root
    assert "coherence" in root
    assert "geocoded" not in root


def test_stage_coregister_conforms_short_secondary_to_reference_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A shorter secondary is padded; the shared Reference grid is never cropped."""
    import faninsar.missions.s1.processing as production_mod
    from faninsar.processing.coregistration.offsets import OffsetFieldResult

    shape = (64, 96)
    ref = _make_mock_scene(shape)
    sec = _make_mock_scene((60, 96))
    for scene in (ref, sec):
        scene.geometry.range_spacing_m = 2.3
        scene.geometry.wavelength_m = 0.056
    observed: dict[str, tuple[int, int]] = {}

    def fake_dense_geometry_offsets(**kwargs: object) -> OffsetFieldResult:
        observed["geometry_shape"] = kwargs["shape"]  # type: ignore[assignment]
        return OffsetFieldResult(
            range_offset_px=np.zeros(shape, dtype=np.float32),
            azimuth_offset_px=np.zeros(shape, dtype=np.float32),
            coverage=np.ones(shape, dtype=bool),
            uncertainty_px=np.zeros(shape, dtype=np.float32),
        )

    def fake_resample(
        samples: np.ndarray, source_valid: np.ndarray, **_kwargs: object
    ) -> tuple[np.ndarray, np.ndarray]:
        observed["secondary_shape"] = samples.shape
        observed["source_valid_shape"] = np.asarray(source_valid).shape
        observed["source_valid"] = np.asarray(source_valid, dtype=bool)
        return samples.copy(), np.asarray(source_valid, dtype=bool)

    monkeypatch.setattr(
        production_mod, "dense_geometry_offsets", fake_dense_geometry_offsets
    )
    _patch_mask_aware_resample(monkeypatch, fake_resample)
    state = ProductionPairState(
        pair_id="short-secondary",
        primary=ref,
        secondary=sec,
        dem=ConstantDEM(0.0),
    )
    state.primary_deramped = np.ones(shape, dtype=np.complex64)
    state.secondary_deramped = np.ones((60, 96), dtype=np.complex64)

    result = stage_coregister(state, device="cpu")

    assert observed["geometry_shape"] == shape
    assert observed["secondary_shape"] == shape
    assert observed["source_valid_shape"] == shape
    assert not observed["source_valid"][60:].any()
    assert result.primary_deramped is not None
    assert result.primary_deramped.shape == shape
    assert result.secondary_aligned is not None
    assert result.secondary_aligned.shape == shape
    assert result.secondary_aligned_valid is not None
    assert not result.secondary_aligned_valid[60:].any()
    assert np.isnan(result.secondary_aligned.real[60:]).all()
    assert np.isnan(result.secondary_aligned.imag[60:]).all()


def test_reference_window_crop_is_contained_in_every_pair_crop() -> None:
    """The persisted Reference ROI crop never depends on pair offsets."""
    from faninsar.missions.s1.processing import (
        _WINDOW_HALO_FLOOR_PX,
        _window_crop_bounds,
        reference_window_crop,
    )

    shape = (1500, 22000)
    window = (300, 700, 5000, 9000)
    reference = reference_window_crop(window, shape)
    assert reference == _window_crop_bounds(window, shape, 8, _WINDOW_HALO_FLOOR_PX)
    for halo in (_WINDOW_HALO_FLOOR_PX, 80, 157, 400):
        pair = _window_crop_bounds(window, shape, 8, halo)
        assert pair[0] <= reference[0]
        assert pair[1] >= reference[1]
        assert pair[2] <= reference[2]
        assert pair[3] >= reference[3]
