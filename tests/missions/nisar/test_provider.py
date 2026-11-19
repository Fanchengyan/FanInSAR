"""Executable bounded NISAR provider tests (PROPOSAL-0035)."""

# Test modules intentionally import runtime fixtures directly.

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from faninsar.io.storage.scene_store import CoregisteredSceneStore
from faninsar.missions.nisar import NisarSensor, NISARStack
from faninsar.missions.nisar.provider import (
    _apply_range_offset_flatten,
    _dense_secondary_mapping,
    _full_stack_reference_bounds,
    _geo_tile_for_radar_crop,
    _geometry_shared_radar_window,
    _lanczos_source_coverage,
    _radar_crop,
    _tile_resume_identity,
    make_nisar_scene_provider,
)
from faninsar.processing.errors import InvalidProcessingStateError
from faninsar.processing.geometry import ConstantDEM
from faninsar.processing.geometry.coordinates import GeoGrid
from faninsar.processing.mosaicking.grid import GeoGridSpec
from faninsar.processing.slc import GeoSLC, RadarSLC

from .test_stack import _result


def test_nisar_range_offset_flatten_applies_nisar_ifg_sign() -> None:
    """ISCE3 secondary-minus-reference offset produces exp(-j*phase)."""
    secondary = np.ones((2, 3), dtype=np.complex64)
    secondary_range = np.array([[10.0, 12.0, 14.0], [10.0, 12.0, 14.0]])
    flattened, phase = _apply_range_offset_flatten(
        secondary,
        secondary_range,
        primary_col_origin=12,
        range_spacing_m=2.0,
        wavelength_m=4.0,
    )
    expected_phase = (
        4.0 * np.pi * 2.0 / 4.0 * np.array([[-2.0, -1.0, 0.0], [-2.0, -1.0, 0.0]])
    )
    assert np.allclose(phase, expected_phase)
    ifg_phase = np.angle(np.conj(flattened))
    assert np.allclose(np.angle(np.exp(1j * (ifg_phase + expected_phase))), 0.0)


class _Dataset:
    """Small reader-like dataset that records bounded selections."""

    shape = (4, 5)
    dtype = np.dtype("complex64")

    def __init__(self, value: complex) -> None:
        self.samples = np.full(self.shape, value, dtype=np.complex64)
        self.selections: list[tuple[slice, slice]] = []

    def __getitem__(self, selection: tuple[slice, slice]) -> np.ndarray:
        self.selections.append(selection)
        return self.samples[selection]


def _identity_dense_mapping(
    bounds: tuple[int, int, int, int],
) -> SimpleNamespace:
    """Return an identity dense mapping for one synthetic radar tile."""
    row_start, row_stop, col_start, col_stop = bounds
    azimuth, range_index = np.meshgrid(
        np.arange(row_stop - row_start, dtype=np.float64),
        np.arange(col_stop - col_start, dtype=np.float64),
        indexing="ij",
    )
    return SimpleNamespace(
        azimuth=azimuth,
        range_index=range_index,
        valid=np.ones(azimuth.shape, dtype=bool),
        source_bounds=bounds,
    )


def _stack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    domain: str = "radar",
) -> tuple[NISARStack, tuple[Path, Path], dict[Path, SimpleNamespace]]:
    """Construct a Stack with two fake lazily-read RSLCs."""
    paths = tuple(
        tmp_path / f"NISAR_RSLC_{date_id}.h5" for date_id in ("20240101", "20240113")
    )
    for path in paths:
        path.touch()
    handles = {
        path: SimpleNamespace(
            filename=str(path),
            dataset=_Dataset(index + 1),
        )
        for index, path in enumerate(paths)
    }
    monkeypatch.setattr(
        NisarSensor,
        "open_product",
        lambda _sensor, uri, **_kwargs: handles[Path(uri)],
    )

    def read_product(
        _sensor: object,
        handle: object,
        **_kwargs: object,
    ) -> object:
        result = _result(
            Path(handle.filename),  # type: ignore[attr-defined]
            Path(handle.filename).stem.rsplit("_", 1)[-1],  # type: ignore[attr-defined]
        )
        # Keep the ordinary lifecycle fixture on one relative radar timeline;
        # the dedicated regression below covers absolute sensing-time offsets.
        grid = replace(
            result.product.grid,
            sensing_start=datetime(2024, 1, 1, tzinfo=UTC),
        )
        orbit = replace(
            result.product.orbit,
            vectors=tuple(
                replace(
                    vector,
                    time=datetime(2024, 1, 1, tzinfo=UTC) + timedelta(seconds=index),
                )
                for index, vector in enumerate(result.product.orbit.vectors)
            ),
        )
        return replace(result, product=replace(result.product, grid=grid, orbit=orbit))

    monkeypatch.setattr(NisarSensor, "to_slc_product", read_product)
    monkeypatch.setattr(
        NisarSensor,
        "read_slc_window",
        lambda _sensor, handle, window, **_kwargs: handle.dataset[window],
    )
    # The tiny lifecycle fixture has synthetic orbit metadata; the geometry
    # seam itself is covered by dedicated tests below.
    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._geometry_shared_radar_window",
        lambda *_args, **_kwargs: (1, 4, 1, 5),
    )
    config: dict[str, object] = {
        "extra": {"nisar_window": (1, 4, 1, 5)},
        "nisar_admission": {
            "trusted_roots": [tmp_path],
            "max_size_bytes": 1024,
        },
        "dem": ConstantDEM(0.0),
        "multilook": (1, 1),
        "goldstein_alpha": 0.0,
        "coregistration_grid": domain,
    }
    if domain == "geo":
        config["geo_grid"] = GeoGridSpec(
            crs="EPSG:32633",
            transform=(100.0, 10.0, 0.0, 200.0, 0.0, -10.0),
            width=3,
            height=2,
            resolution_m=(10.0, 10.0),
        )
    stack = NISARStack.from_rslc(paths, work_dir=tmp_path / "work", **config)
    stack.prepare_data()
    return stack, paths, handles


def test_nisar_radar_provider_runs_shared_stack_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Radar RSLC windows publish scenes consumed by shared IFG formation."""
    stack, paths, handles = _stack(tmp_path, monkeypatch)

    stack.coregister_scenes().form_interferograms(multilook=(1, 1))

    store = CoregisteredSceneStore.open(tmp_path / "work" / "coreg" / "20240113")
    assert store.domain == "radar"
    assert store.grid_shape == (3, 4)
    assert stack.ifg_dirs == [
        tmp_path / "work" / "ifg" / "ml_1x1" / "20240101_20240113"
    ]
    expected = (slice(1, 4), slice(1, 5))
    assert handles[paths[0]].dataset.selections == [expected]
    assert handles[paths[1]].dataset.selections == [expected]


def test_nisar_geo_provider_uses_one_shared_geo_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Geo RSLC windows are converted through the common RadarSLC API."""
    calls: list[tuple[tuple[int, int], str, object]] = []

    def fake_rdr2geo(
        slc: RadarSLC,
        *,
        geo_grid: GeoGrid,
        dem: object,
        **_kwargs: object,
    ) -> GeoSLC:
        calls.append((geo_grid.shape, geo_grid.crs, dem))
        product = replace(
            slc.product,
            grid=geo_grid,
            samples=replace(slc.product.samples, shape=geo_grid.shape),
        )
        return GeoSLC(product=product, samples=np.ones(geo_grid.shape, np.complex64))

    monkeypatch.setattr(RadarSLC, "rdr2geo", fake_rdr2geo)
    stack, _paths, _handles = _stack(tmp_path, monkeypatch, domain="geo")

    stack.coregister_scenes().form_interferograms(multilook=(1, 1))

    store = CoregisteredSceneStore.open(tmp_path / "work" / "coreg" / "20240113")
    assert store.domain == "geo"
    assert store.grid_shape == (2, 3)
    assert calls == [
        ((2, 3), "EPSG:32633", stack.config.dem),
        ((2, 3), "EPSG:32633", stack.config.dem),
    ]


def test_nisar_provider_maps_secondary_physical_window_and_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Secondary reads follow sensing time and update crop grid metadata."""
    reference_path = tmp_path / "NISAR_RSLC_20240101.h5"
    secondary_path = tmp_path / "NISAR_RSLC_20240113.h5"
    reference_path.touch()
    secondary_path.touch()
    reference_result = _result(reference_path, "20240101")
    secondary_result = _result(secondary_path, "20240113")
    reference_grid = replace(
        reference_result.product.grid,
        shape=(8, 8),
        sensing_start=datetime(2024, 1, 1, tzinfo=UTC),
    )
    secondary_grid = replace(
        secondary_result.product.grid,
        shape=(8, 10),
        starting_slant_range_m=799_997.1,
        sensing_start=datetime(2024, 1, 1, 0, 0, 0, 4000, tzinfo=UTC),
    )
    reference_product = replace(
        reference_result.product,
        grid=reference_grid,
        samples=replace(reference_result.product.samples, shape=reference_grid.shape),
    )
    secondary_product = replace(
        secondary_result.product,
        grid=secondary_grid,
        samples=replace(secondary_result.product.samples, shape=secondary_grid.shape),
    )
    reference_array = np.arange(64, dtype=np.float32).reshape(8, 8).astype(np.complex64)
    secondary_array = (
        np.arange(80, dtype=np.float32).reshape(8, 10).astype(np.complex64)
    )
    handles = {"reference": object(), "secondary": object()}
    selections: list[tuple[str, tuple[slice, slice]]] = []

    class Sensor:
        """Fake normalized NISAR window reader."""

        def read_slc_window(
            self,
            handle: object,
            window: tuple[slice, slice],
            **_kwargs: object,
        ) -> np.ndarray:
            key = "reference" if handle is handles["reference"] else "secondary"
            selections.append((key, window))
            return (reference_array if key == "reference" else secondary_array)[window]

    mapping_inputs: dict[str, object] = {}

    def fake_mapping(*_args: object, **kwargs: object) -> tuple[int, int, int, int]:
        mapping_inputs.update(kwargs)
        return (3, 6, 3, 7)

    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._geometry_shared_radar_window",
        fake_mapping,
    )
    configured_dem = ConstantDEM(55.0)
    callback = make_nisar_scene_provider(
        sensor=Sensor(),
        handles={
            reference_path: handles["reference"],
            secondary_path: handles["secondary"],
        },
        products={"20240101": reference_product, "20240113": secondary_product},
        lineage={
            "20240101": str(reference_path),
            "20240113": str(secondary_path),
        },
        reference="20240101",
        channel=("B", "HH"),
        configured_window=(5, 8, 2, 6),
        configured_dem=configured_dem,
    )

    callback(
        reference_path,
        secondary_path,
        output_dir=tmp_path / "pair",
        options={"coregistration_grid": "radar"},
    )

    assert mapping_inputs["dem"] is configured_dem
    assert mapping_inputs["height_m"] is None
    assert selections == [
        ("reference", (slice(5, 8), slice(2, 6))),
        ("secondary", (slice(3, 6), slice(3, 7))),
    ]
    secondary_crop = _radar_crop(
        secondary_product,
        secondary_array[3:6, 3:7],
        (3, 6, 3, 7),
    )
    assert secondary_crop.grid.shape == (3, 4)
    assert secondary_crop.grid.starting_slant_range_m == pytest.approx(800_004.0)
    assert secondary_crop.grid.sensing_start == datetime(
        2024, 1, 1, 0, 0, 0, 10_000, tzinfo=UTC
    )
    np.testing.assert_array_equal(secondary_crop.samples, secondary_array[3:6, 3:7])

    item = (tmp_path / "pair" / "item.json").read_text()
    assert "source_id" in item
    assert "source_digest" not in item
    assert "range_offset_phase_array_digest" not in item
    assert "dem_identity" in item
    assert "B/HH" in item
    assert "range_offset_phase_rms_rad" in item
    assert "tile_identity" in item
    assert "range_offset_phase_sign" in item
    reference = CoregisteredSceneStore.open(tmp_path / "20240101")
    secondary = CoregisteredSceneStore.open(tmp_path / "pair")
    assert reference.is_reference
    assert secondary.inputs["reference"] == reference.write_id


def test_nisar_geometry_mapping_passes_dem_and_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Radar→Geo→Radar seam uses the admitted DEM and device unchanged."""
    reference = _result(tmp_path / "reference.h5", "20240101").product
    secondary = _result(tmp_path / "secondary.h5", "20240113").product
    dem = ConstantDEM(123.0)
    seen: dict[str, object] = {}

    def fake_rdr2geo(*args: object, **kwargs: object) -> object:
        seen["dem"] = args[3]
        seen["rdr2geo_device"] = kwargs["device"]
        seen["rdr2geo_doppler_tol_hz"] = kwargs["doppler_tol_hz"]
        return SimpleNamespace(
            latitude_deg=np.array([[10.0]]),
            longitude_deg=np.array([[20.0]]),
            height_m=np.array([[123.0]]),
            converged=np.array([[True]]),
        )

    def fake_geo2rdr(*args: object, **kwargs: object) -> object:
        seen["height"] = args[3]
        seen["geo2rdr_device"] = kwargs["device"]
        seen["geo2rdr_doppler_tol_hz"] = kwargs["doppler_tol_hz"]
        return SimpleNamespace(
            azimuth_index=np.array([[2.0]]),
            range_index=np.array([[2.0]]),
            converged=np.array([[True]]),
        )

    # The helpers are imported lazily, so patch their defining module.
    monkeypatch.setattr(
        "faninsar.processing.geometry.prepare_production.run_rdr2geo",
        fake_rdr2geo,
    )
    monkeypatch.setattr(
        "faninsar.processing.geometry.prepare_production.run_geo2rdr",
        fake_geo2rdr,
    )

    bounds = _geometry_shared_radar_window(
        reference,
        secondary,
        (1, 3, 1, 3),
        device="cuda:0",
        dem=dem,
    )

    assert bounds == (1, 3, 1, 3)
    assert seen["dem"] is dem
    np.testing.assert_array_equal(seen["height"], np.array([123.0]))
    assert seen["rdr2geo_device"] == "cuda:0"
    assert seen["geo2rdr_device"] == "cuda:0"
    assert seen["rdr2geo_doppler_tol_hz"] == 0.1
    assert seen["geo2rdr_doppler_tol_hz"] == 0.1


def test_nisar_geometry_mapping_materializes_noncontiguous_outputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """NISAR normalizes strided Radar→Geo outputs before Geo→Radar dispatch."""
    reference = _result(tmp_path / "reference.h5", "20240101").product
    secondary = _result(tmp_path / "secondary.h5", "20240113").product
    seen: dict[str, object] = {}

    def strided(value: float) -> np.ndarray:
        """Return a non-contiguous one-pixel float64 array."""
        backing = np.full((2, 2), value, dtype=np.float64)
        return backing[::2, ::2]

    def fake_rdr2geo(*args: object, **_kwargs: object) -> object:
        assert all(
            isinstance(value, np.ndarray)
            and value.ndim == 1
            and value.shape == (1,)
            and value.flags.c_contiguous
            for value in args[1:3]
        )
        return SimpleNamespace(
            latitude_deg=strided(10.0),
            longitude_deg=strided(20.0),
            height_m=strided(123.0),
            converged=np.array([[True]]),
        )

    def fake_geo2rdr(*args: object, **_kwargs: object) -> object:
        geometry_inputs = args[1:4]
        seen["inputs"] = geometry_inputs
        assert all(
            isinstance(value, np.ndarray)
            and value.ndim == 1
            and value.shape == (1,)
            and value.flags.c_contiguous
            for value in geometry_inputs
        )
        return SimpleNamespace(
            azimuth_index=np.array([[2.0]]),
            range_index=np.array([[2.0]]),
            converged=np.array([[True]]),
        )

    monkeypatch.setattr(
        "faninsar.processing.geometry.prepare_production.run_rdr2geo",
        fake_rdr2geo,
    )
    monkeypatch.setattr(
        "faninsar.processing.geometry.prepare_production.run_geo2rdr",
        fake_geo2rdr,
    )

    bounds = _geometry_shared_radar_window(
        reference,
        secondary,
        (1, 3, 1, 3),
        device="cuda:0",
        height_m=123.0,
    )

    assert bounds == (1, 3, 1, 3)
    assert len(seen["inputs"]) == 3  # type: ignore[arg-type]


def test_nisar_geometry_mapping_rejects_full_window_outside_secondary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mapped crop with no overlap of the secondary grid is rejected."""
    reference = _result(tmp_path / "reference.h5", "20240101").product
    secondary = _result(tmp_path / "secondary.h5", "20240113").product

    def fake_rdr2geo(*_args: object, **_kwargs: object) -> object:
        return SimpleNamespace(
            latitude_deg=np.array([[10.0]]),
            longitude_deg=np.array([[20.0]]),
            height_m=np.array([[0.0]]),
            converged=np.array([[True]]),
        )

    def fake_geo2rdr(*_args: object, **_kwargs: object) -> object:
        return SimpleNamespace(
            azimuth_index=np.array([[99.0]]),
            range_index=np.array([[99.0]]),
            converged=np.array([[True]]),
        )

    monkeypatch.setattr(
        "faninsar.processing.geometry.prepare_production.run_rdr2geo",
        fake_rdr2geo,
    )
    monkeypatch.setattr(
        "faninsar.processing.geometry.prepare_production.run_geo2rdr",
        fake_geo2rdr,
    )

    with pytest.raises(InvalidProcessingStateError, match="outside the source grid"):
        _geometry_shared_radar_window(
            reference,
            secondary,
            (1, 3, 1, 3),
            device="cpu",
            height_m=0.0,
        )


def test_nisar_geometry_mapping_rejects_missing_height_and_nonconvergence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing height and failed geometry lanes produce explicit errors."""
    reference = _result(tmp_path / "reference.h5", "20240101").product
    secondary = _result(tmp_path / "secondary.h5", "20240113").product

    with pytest.raises(InvalidProcessingStateError, match="explicit DEM or height"):
        _geometry_shared_radar_window(
            reference,
            secondary,
            (1, 3, 1, 3),
            device="cpu",
        )

    monkeypatch.setattr(
        "faninsar.processing.geometry.prepare_production.run_rdr2geo",
        lambda *_args, **_kwargs: SimpleNamespace(converged=np.array([[False]])),
    )
    with pytest.raises(
        InvalidProcessingStateError, match="did not converge in rdr2geo"
    ):
        _geometry_shared_radar_window(
            reference,
            secondary,
            (1, 3, 1, 3),
            device="cpu",
            height_m=0.0,
        )


def test_nisar_provider_promotes_full_scene_without_bounded_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Omitting the bounded window publishes the common full-scene overlap."""
    stack, paths, _handles = _stack(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._dense_secondary_mapping",
        lambda _reference, _secondary, bounds, **_kwargs: _identity_dense_mapping(
            bounds
        ),
    )
    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._lanczos_source_coverage",
        lambda _samples, azimuth, _range_index: np.ones(azimuth.shape, dtype=bool),
    )
    stack.scene_provider(
        paths[0],
        paths[1],
        output_dir=tmp_path / "pair",
        options={
            "nisar_window": None,
            "coregistration_grid": "radar",
        },
    )

    store = CoregisteredSceneStore.open(tmp_path / "pair")
    assert store.grid_shape == (4, 5)
    assert [unit.tag for unit in store.units] == ["NISAR_b000000"]
    assert store.units[0].row_origin == 0
    assert store.units[0].col_origin == 0


def test_nisar_full_scene_uses_deterministic_row_major_tiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Full-scene tile reads and manifest placements cover the common grid."""
    reference_path = tmp_path / "NISAR_RSLC_20240101.h5"
    secondary_path = tmp_path / "NISAR_RSLC_20240113.h5"
    reference_path.write_bytes(b"reference")
    secondary_path.write_bytes(b"secondary")
    reference_result = _result(reference_path, "20240101")
    secondary_result = _result(secondary_path, "20240113")
    handles = {reference_path: object(), secondary_path: object()}
    selections: list[tuple[slice, slice]] = []

    class Sensor:
        """Record every normalized window read."""

        def read_slc_window(
            self,
            _handle: object,
            window: tuple[slice, slice],
            **_kwargs: object,
        ) -> np.ndarray:
            selections.append(window)
            return np.ones(
                (window[0].stop - window[0].start, window[1].stop - window[1].start),
                dtype=np.complex64,
            )

    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._dense_secondary_mapping",
        lambda _reference, _secondary, bounds, **_kwargs: _identity_dense_mapping(
            bounds
        ),
    )
    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._lanczos_source_coverage",
        lambda _samples, azimuth, _range_index: np.ones(azimuth.shape, dtype=bool),
    )
    callback = make_nisar_scene_provider(
        sensor=Sensor(),
        handles=handles,
        products={
            "20240101": reference_result.product,
            "20240113": secondary_result.product,
        },
        lineage={
            "20240101": str(reference_path),
            "20240113": str(secondary_path),
        },
        reference="20240101",
        channel=("B", "HH"),
        configured_tile_shape=(2, 3),
        configured_height=0.0,
    )
    callback(
        reference_path,
        secondary_path,
        output_dir=tmp_path / "full",
        options={"coregistration_grid": "radar", "device": "cpu"},
    )

    store = CoregisteredSceneStore.open(tmp_path / "full")
    assert store.grid_shape == (4, 5)
    assert [unit.tag for unit in store.units] == [
        "NISAR_b000000",
        "NISAR_b000001",
        "NISAR_b000002",
        "NISAR_b000003",
    ]
    assert [(unit.row_origin, unit.col_origin, unit.shape) for unit in store.units] == [
        (0, 0, (2, 3)),
        (0, 3, (2, 2)),
        (2, 0, (2, 3)),
        (2, 3, (2, 2)),
    ]
    assert len(selections) == 8
    reference = CoregisteredSceneStore.open(tmp_path / "20240101")
    first_reference_id = reference.write_id

    callback(
        reference_path,
        secondary_path,
        output_dir=tmp_path / "full",
        options={"coregistration_grid": "radar", "device": "cpu"},
    )
    # The committed Reference is reused, never re-read or rewritten; Stack
    # (not the provider) decides whether a secondary is recomputed.
    assert len(selections) == 16
    assert CoregisteredSceneStore.open(tmp_path / "20240101").write_id == (
        first_reference_id
    )


def test_nisar_full_scene_masks_edge_no_overlap_and_resumes_mixed_tiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Edge tiles may be empty while valid dense tiles still publish."""
    stack, paths, handles = _stack(tmp_path, monkeypatch)
    calls = 0

    def mixed_mapping(
        _reference: object,
        _secondary: object,
        bounds: tuple[int, int, int, int],
        **_kwargs: object,
    ) -> SimpleNamespace:
        nonlocal calls
        calls += 1
        if calls % 4 == 2:
            rows = bounds[1] - bounds[0]
            cols = bounds[3] - bounds[2]
            return SimpleNamespace(
                azimuth=np.zeros((rows, cols), dtype=np.float64),
                range_index=np.zeros((rows, cols), dtype=np.float64),
                valid=np.zeros((rows, cols), dtype=bool),
                source_bounds=None,
            )
        return _identity_dense_mapping(bounds)

    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._dense_secondary_mapping",
        mixed_mapping,
    )
    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._lanczos_source_coverage",
        lambda _samples, azimuth, _range_index: np.ones(azimuth.shape, dtype=bool),
    )
    callback = make_nisar_scene_provider(
        sensor=stack._nisar_sensor,
        handles=handles,
        products=stack.products,
        lineage=stack.source_lineage,
        reference=stack.reference,
        channel=stack.channel,
        configured_tile_shape=(2, 3),
        configured_height=0.0,
    )
    output_dir = tmp_path / "mixed"
    options = {"nisar_window": None, "coregistration_grid": "radar"}
    callback(paths[0], paths[1], output_dir=output_dir, options=options)

    store = CoregisteredSceneStore.open(output_dir)
    empty_secondary, empty_unit = store.read("NISAR_b000001")
    assert np.isnan(empty_secondary).all()
    assert empty_unit.phase_state is not None
    assert empty_unit.phase_state["pair_valid_pixels"] == 0
    valid_secondary, valid_unit = store.read("NISAR_b000000")
    assert np.isfinite(valid_secondary).all()
    assert valid_unit.phase_state is not None
    assert valid_unit.phase_state["pair_valid_pixels"] > 0

    first_secondary = store.write_id
    callback(paths[0], paths[1], output_dir=output_dir, options=options)
    assert calls == 8
    assert CoregisteredSceneStore.open(output_dir).write_id != first_secondary


def test_nisar_full_scene_rejects_pair_without_physical_overlap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An all-empty dense pair fails explicitly instead of publishing success."""
    stack, paths, _handles = _stack(tmp_path, monkeypatch)

    def empty_mapping(
        _reference: object,
        _secondary: object,
        bounds: tuple[int, int, int, int],
        **_kwargs: object,
    ) -> SimpleNamespace:
        rows = bounds[1] - bounds[0]
        cols = bounds[3] - bounds[2]
        return SimpleNamespace(
            azimuth=np.zeros((rows, cols), dtype=np.float64),
            range_index=np.zeros((rows, cols), dtype=np.float64),
            valid=np.zeros((rows, cols), dtype=bool),
            source_bounds=None,
        )

    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._dense_secondary_mapping",
        empty_mapping,
    )
    with pytest.raises(
        InvalidProcessingStateError, match="no physical secondary overlap"
    ):
        stack.scene_provider(
            paths[0],
            paths[1],
            output_dir=tmp_path / "empty",
            options={"nisar_window": None, "coregistration_grid": "radar"},
        )


def test_nisar_full_stack_uses_complete_reference_grid(tmp_path: Path) -> None:
    """All coregistered dates share the complete Reference-grid extent."""
    products = {
        date_id: _result(tmp_path / f"{date_id}.h5", date_id).product
        for date_id in ("20240101", "20240113", "20240125")
    }
    assert _full_stack_reference_bounds(
        products,
        "20240101",
        device="cpu",
        dem=None,
        height_m=0.0,
    ) == (0, 4, 0, 5)


def test_nisar_dense_mapping_uses_spatially_varying_per_pixel_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dense mapping retains fractional, spatially varying secondary indices."""
    reference = _result(tmp_path / "reference.h5", "20240101").product
    secondary = _result(tmp_path / "secondary.h5", "20240113").product

    def fake_rdr2geo(
        _model: object,
        azimuth: np.ndarray,
        range_index: np.ndarray,
        _dem: object,
        **_kwargs: object,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            converged=np.ones(azimuth.shape, dtype=bool),
            latitude_deg=np.asarray(azimuth, dtype=np.float64),
            longitude_deg=np.asarray(range_index, dtype=np.float64),
            height_m=np.zeros(azimuth.shape, dtype=np.float64),
        )

    def fake_geo2rdr(
        _model: object,
        latitude: np.ndarray,
        longitude: np.ndarray,
        _height: np.ndarray,
        **_kwargs: object,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            converged=np.ones(latitude.shape, dtype=bool),
            azimuth_index=latitude + 0.1 * longitude,
            range_index=longitude + 0.1 * latitude,
        )

    monkeypatch.setattr(
        "faninsar.processing.geometry.prepare_production.run_rdr2geo",
        fake_rdr2geo,
    )
    monkeypatch.setattr(
        "faninsar.processing.geometry.prepare_production.run_geo2rdr",
        fake_geo2rdr,
    )

    mapping = _dense_secondary_mapping(
        reference,
        secondary,
        (1, 3, 1, 4),
        device="cpu",
        dem=ConstantDEM(0.0),
    )

    assert mapping.source_bounds == (0, 4, 0, 5)
    assert np.all(mapping.valid)
    assert mapping.azimuth[0, 0] == pytest.approx(1.1)
    assert mapping.azimuth[0, -1] == pytest.approx(1.3)
    assert mapping.range_index[0, 0] == pytest.approx(1.1)
    assert mapping.range_index[-1, 0] == pytest.approx(1.2)


def test_nisar_tile_resume_identity_binds_scientific_configuration() -> None:
    """DEM, channel, geometry, and tile changes invalidate tile resume."""
    base = {
        "dem_identity": "constant:0",
        "channel": ["B", "HH"],
        "geometry": "per_pixel_rdr2geo_geo2rdr_lanczos4",
        "tile_shape": [2048, 2048],
    }
    identity = _tile_resume_identity(base)
    for key, value in (
        ("dem_identity", "constant:10"),
        ("channel", ["B", "VV"]),
        ("geometry", "different"),
        ("tile_shape", [1024, 1024]),
    ):
        changed = dict(base)
        changed[key] = value
        assert _tile_resume_identity(changed) != identity


def test_nisar_lanczos_coverage_rejects_invalid_source_support() -> None:
    """Dense resampling masks a destination touching invalid SLC support."""
    samples = np.ones((20, 20), dtype=np.complex64)
    samples[10, 10] = 0.0
    azimuth = np.array([[5.0, 10.0, 15.0]], dtype=np.float64)
    ranges = np.array([[5.0, 10.0, 15.0]], dtype=np.float64)

    coverage = _lanczos_source_coverage(samples, azimuth, ranges)

    assert coverage.tolist() == [[True, False, True]]


def test_nisar_geo_tile_preserves_projected_global_origin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A UTM tile keeps its placement in the configured full Geo grid."""
    from pyproj import Transformer

    longitude = np.array([-147.001, -147.0, -146.999], dtype=np.float64)
    latitude = np.array([65.001, 65.0, 64.999], dtype=np.float64)
    longitude_grid, latitude_grid = np.meshgrid(longitude, latitude)
    x_coordinates, y_coordinates = Transformer.from_crs(
        "EPSG:4326", "EPSG:32606", always_xy=True
    ).transform(longitude_grid, latitude_grid)
    x_min = float(np.min(x_coordinates)) - 100.0
    y_max = float(np.max(y_coordinates)) + 100.0
    target = GeoGrid(
        shape=(30, 30),
        crs="EPSG:32606",
        transform=(20.0, 0.0, x_min, 0.0, -20.0, y_max),
    )
    monkeypatch.setattr(
        "faninsar.processing.geometry.prepare_production.run_rdr2geo",
        lambda *_args, **_kwargs: SimpleNamespace(
            converged=np.ones(9, dtype=bool),
            latitude_deg=latitude_grid.reshape(-1),
            longitude_deg=longitude_grid.reshape(-1),
        ),
    )

    local, row_origin, col_origin = _geo_tile_for_radar_crop(
        _result(tmp_path / "reference.h5", "20240101").product,
        (0, 4, 0, 5),
        target,
        device="cpu",
        dem=ConstantDEM(0.0),
    )

    assert row_origin > 0
    assert col_origin > 0
    assert local.transform[2] == pytest.approx(
        target.transform[2] + col_origin * target.transform[0]
    )
    assert local.transform[5] == pytest.approx(
        target.transform[5] + row_origin * target.transform[4]
    )
    assert row_origin + local.shape[0] <= target.shape[0]
    assert col_origin + local.shape[1] <= target.shape[1]


def test_nisar_three_date_multitile_radar_and_projected_geo_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three dates complete Radar and projected-Geo lifecycle without gaps."""
    dates = ("20240101", "20240113", "20240125")
    paths = tuple(tmp_path / f"NISAR_RSLC_{date_id}.h5" for date_id in dates)
    for path in paths:
        path.write_bytes(path.name.encode())
    handles = {
        path: SimpleNamespace(
            filename=str(path),
            dataset=_Dataset(complex(index + 1)),
        )
        for index, path in enumerate(paths)
    }
    monkeypatch.setattr(
        NisarSensor,
        "open_product",
        lambda _sensor, uri, **_kwargs: handles[Path(uri)],
    )
    monkeypatch.setattr(
        NisarSensor,
        "to_slc_product",
        lambda _sensor, handle, **_kwargs: _result(
            Path(handle.filename), Path(handle.filename).stem.rsplit("_", 1)[-1]
        ),
    )
    monkeypatch.setattr(
        NisarSensor,
        "read_slc_window",
        lambda _sensor, handle, window, **_kwargs: handle.dataset[window],
    )
    mapping_calls: list[tuple[str, tuple[int, int, int, int]]] = []

    def varying_dense_mapping(
        _reference: object,
        secondary: object,
        bounds: tuple[int, int, int, int],
        **_kwargs: object,
    ) -> SimpleNamespace:
        mapping_calls.append((secondary.acquisition_id, bounds))
        row_start, row_stop, col_start, col_stop = bounds
        rows, cols = np.meshgrid(
            np.arange(row_start, row_stop, dtype=np.float64),
            np.arange(col_start, col_stop, dtype=np.float64),
            indexing="ij",
        )
        date_shift = 0.15 if secondary.acquisition_id == "20240113" else 0.3
        return SimpleNamespace(
            azimuth=rows + date_shift * (cols / 5.0),
            range_index=cols + date_shift * (rows / 4.0),
            valid=np.ones(rows.shape, dtype=bool),
            source_bounds=(0, 4, 0, 5),
        )

    def fake_resample(
        source: np.ndarray,
        azimuth: np.ndarray,
        range_index: np.ndarray,
        *,
        valid: np.ndarray,
        **_kwargs: object,
    ) -> tuple[np.ndarray, np.ndarray]:
        assert np.ptp(azimuth) > 0.0 or np.ptp(range_index) > 0.0
        value = np.complex64(source[0, 0])
        return np.full(azimuth.shape, value, np.complex64), valid.copy()

    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._dense_secondary_mapping",
        varying_dense_mapping,
    )
    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._lanczos_source_coverage",
        lambda _samples, azimuth, _range_index: np.ones(azimuth.shape, dtype=bool),
    )
    monkeypatch.setattr(
        "faninsar.processing.geocoding.geo_resample.resample_complex_at_coordinates",
        fake_resample,
    )

    radar_stack = NISARStack.from_rslc(
        paths,
        work_dir=tmp_path / "radar_work",
        dem=ConstantDEM(0.0),
        multilook=(1, 1),
        goldstein_alpha=0.0,
        coregistration_grid="radar",
        extra={"nisar_tile_shape": (2, 3)},
    )
    radar_stack.prepare_data()
    radar_stack.coregister_scenes().form_interferograms(multilook=(1, 1))
    assert len(radar_stack.ifg_dirs) == 3
    reference_write_id = radar_stack.reference_scene.write_id
    for date_id in dates:
        store = radar_stack._scene_provider()[date_id].store
        assert store.grid_shape == (4, 5)
        assert len(store.units) == 4
        assert store.is_reference == (date_id == radar_stack.reference)
        if not store.is_reference:
            assert store.inputs["reference"] == reference_write_id
    assert radar_stack.coreg_paths[radar_stack.reference].name == (
        radar_stack.reference
    )

    full_geo_grid = GeoGrid(
        shape=(4, 5),
        crs="EPSG:32606",
        transform=(20.0, 0.0, 500_000.0, 0.0, -20.0, 7_200_000.0),
    )

    def overlapping_geo_tile(
        _product: object,
        bounds: tuple[int, int, int, int],
        target: GeoGrid,
        **_kwargs: object,
    ) -> tuple[GeoGrid, int, int]:
        row_start = max(0, bounds[0] - 1)
        row_stop = min(target.shape[0], bounds[1] + 1)
        col_start = max(0, bounds[2] - 1)
        col_stop = min(target.shape[1], bounds[3] + 1)
        return (
            GeoGrid(
                shape=(row_stop - row_start, col_stop - col_start),
                crs=target.crs,
                transform=(
                    target.transform[0],
                    0.0,
                    target.transform[2] + col_start * target.transform[0],
                    0.0,
                    target.transform[4],
                    target.transform[5] + row_start * target.transform[4],
                ),
            ),
            row_start,
            col_start,
        )

    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._geo_tile_for_radar_crop",
        overlapping_geo_tile,
    )

    def fake_geocode_aligned(
        _product: object,
        reference: np.ndarray,
        secondary: np.ndarray,
        bounds: tuple[int, int, int, int],
        target: GeoGrid,
        **_kwargs: object,
    ) -> tuple[np.ndarray, np.ndarray]:
        reference_value = reference[np.isfinite(reference)][0]
        secondary_value = secondary[np.isfinite(secondary)][0]
        reference_geo = np.full(target.shape, reference_value, np.complex64)
        secondary_geo = np.full(target.shape, secondary_value, np.complex64)
        if bounds[2] == 0:
            # Reference-only validity at this overlap must not claim half a pair;
            # the following range tile owns the pixel jointly instead.
            secondary_geo[:, -1] = np.complex64(np.nan + 1j * np.nan)
        return reference_geo, secondary_geo

    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._geocode_aligned_radar_tile",
        fake_geocode_aligned,
    )
    geo_stack = NISARStack.from_rslc(
        paths,
        work_dir=tmp_path / "geo_work",
        dem=ConstantDEM(0.0),
        geo_grid=GeoGridSpec(
            crs=full_geo_grid.crs,
            transform=(500_000.0, 20.0, 0.0, 7_200_000.0, 0.0, -20.0),
            width=5,
            height=4,
            resolution_m=(20.0, 20.0),
        ),
        multilook=(1, 1),
        goldstein_alpha=0.0,
        coregistration_grid="geo",
        extra={"nisar_tile_shape": (2, 3)},
    )
    geo_stack.prepare_data()
    geo_stack.coregister_scenes().form_interferograms(multilook=(1, 1))
    assert len(geo_stack.ifg_dirs) == 3
    reference_store = geo_stack.reference_scene
    reference_coverage = np.zeros(reference_store.grid_shape, dtype=np.int8)
    reference_valid: dict[str, np.ndarray] = {}
    for unit in reference_store.units:
        reference, _ = reference_store.read(unit.tag)
        row_slice = slice(unit.row_origin, unit.row_origin + unit.shape[0])
        col_slice = slice(unit.col_origin, unit.col_origin + unit.shape[1])
        reference_valid[unit.tag] = np.isfinite(reference.real)
        reference_coverage[row_slice, col_slice] += reference_valid[unit.tag]
        assert unit.phase_state is not None
        assert unit.phase_state["coverage_policy"] == (
            "reference_first_valid_row_major_v1"
        )
    # Reference tiles own every grid sample exactly once, independent of any
    # secondary's coverage.
    assert np.all(reference_coverage == 1)
    for date_id in dates:
        if date_id == geo_stack.reference:
            continue
        store = geo_stack._scene_provider()[date_id].store
        secondary_coverage = np.zeros(store.grid_shape, dtype=np.int8)
        for unit in store.units:
            secondary, _ = store.read(unit.tag)
            row_slice = slice(unit.row_origin, unit.row_origin + unit.shape[0])
            col_slice = slice(unit.col_origin, unit.col_origin + unit.shape[1])
            secondary_valid = np.isfinite(secondary.real)
            secondary_coverage[row_slice, col_slice] += secondary_valid
            assert not np.any(secondary_valid & ~reference_valid[unit.tag])
            assert unit.phase_state is not None
            assert unit.phase_state["pair_valid_pixels"] == int(np.sum(secondary_valid))
        assert np.all(secondary_coverage <= 1)
        # The reference-only overlap column is covered by the left tile's
        # Reference, where this secondary is invalid.
        assert np.count_nonzero(secondary_coverage) < secondary_coverage.size
    assert {date_id for date_id, _bounds in mapping_calls} == {
        "20240113",
        "20240125",
    }


def _spy_source_reads(monkeypatch: pytest.MonkeyPatch, *sources: Path) -> list[str]:
    """Record read-binary opens of the given RSLC paths."""
    targets = {path.expanduser().resolve(strict=False) for path in sources}
    opens: list[str] = []
    real_open = Path.open

    def wrapped(
        self: Path,
        mode: str = "r",
        *args: object,
        **kwargs: object,
    ) -> object:
        path = Path(self).expanduser().resolve(strict=False)
        text = str(mode)
        if path in targets and "b" in text and "r" in text and "w" not in text:
            opens.append(f"{path.name}:{text}")
        return real_open(self, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", wrapped)
    return opens


def test_nisar_provider_does_not_reject_source_content_mutation_after_admission(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Same-path source edits no longer reject pair execution after admission.

    PROPOSAL-0082 withdraws full-file provider snapshots and pair rechecks.
    Unadmitted paths still fail; explicit overwrite remains the rerun control.
    """
    reference_path = tmp_path / "NISAR_RSLC_20240101.h5"
    secondary_path = tmp_path / "NISAR_RSLC_20240113.h5"
    reference_path.write_bytes(b"reference-v1")
    secondary_path.write_bytes(b"secondary-v1")
    reference_result = _result(reference_path, "20240101")
    secondary_result = _result(secondary_path, "20240113")
    handles = {reference_path: object(), secondary_path: object()}

    class Sensor:
        """Fake normalized NISAR window reader."""

        def read_slc_window(
            self,
            _handle: object,
            window: tuple[slice, slice],
            **_kwargs: object,
        ) -> np.ndarray:
            return np.ones(
                (window[0].stop - window[0].start, window[1].stop - window[1].start),
                dtype=np.complex64,
            )

    opens = _spy_source_reads(monkeypatch, reference_path, secondary_path)
    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._geometry_shared_radar_window",
        lambda *_args, **_kwargs: (0, 2, 0, 2),
    )
    callback = make_nisar_scene_provider(
        sensor=Sensor(),
        handles=handles,
        products={
            "20240101": reference_result.product,
            "20240113": secondary_result.product,
        },
        lineage={
            "20240101": str(reference_path),
            "20240113": str(secondary_path),
        },
        reference="20240101",
        channel=("B", "HH"),
        configured_window=(0, 2, 0, 2),
        configured_dem=ConstantDEM(0.0),
    )
    secondary_path.write_bytes(b"secondary-v2")
    callback(
        reference_path,
        secondary_path,
        output_dir=tmp_path / "pair",
        options={"coregistration_grid": "radar"},
    )
    store = CoregisteredSceneStore.open(tmp_path / "pair")
    payload, unit = store.read("NISAR_b0")
    np.testing.assert_array_equal(payload, np.ones((2, 2), dtype=np.complex64))
    assert unit.phase_state is not None
    assert "range_offset_phase_array_digest" not in unit.phase_state
    assert "tile_identity" in unit.phase_state
    assert "source_digest" not in (tmp_path / "pair" / "item.json").read_text()
    assert opens == []


def test_nisar_provider_still_rejects_unadmitted_source_path(
    tmp_path: Path,
) -> None:
    """Path identity remains; only content snapshots are withdrawn."""
    reference_path = tmp_path / "NISAR_RSLC_20240101.h5"
    secondary_path = tmp_path / "NISAR_RSLC_20240113.h5"
    other_path = tmp_path / "NISAR_RSLC_other.h5"
    for path in (reference_path, secondary_path, other_path):
        path.write_bytes(path.name.encode())
    reference_result = _result(reference_path, "20240101")
    secondary_result = _result(secondary_path, "20240113")

    class Sensor:
        """Fake normalized NISAR window reader."""

        def read_slc_window(
            self,
            _handle: object,
            window: tuple[slice, slice],
            **_kwargs: object,
        ) -> np.ndarray:
            return np.ones(
                (window[0].stop - window[0].start, window[1].stop - window[1].start),
                dtype=np.complex64,
            )

    callback = make_nisar_scene_provider(
        sensor=Sensor(),
        handles={reference_path: object(), secondary_path: object()},
        products={
            "20240101": reference_result.product,
            "20240113": secondary_result.product,
        },
        lineage={
            "20240101": str(reference_path),
            "20240113": str(secondary_path),
        },
        reference="20240101",
        channel=("B", "HH"),
        configured_window=(0, 2, 0, 2),
    )
    with pytest.raises(InvalidProcessingStateError, match="unadmitted source path"):
        callback(
            reference_path,
            other_path,
            output_dir=tmp_path / "pair",
            options={"coregistration_grid": "radar", "height": 0.0},
        )


def test_nisar_window_reference_is_independent_of_secondary_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Reference-only window yields the same Reference whatever runs first.

    The window fits the Reference but not the smaller secondary grid; the
    Reference product is written once by the first secondary and reused by
    the second, so its write id and payload never depend on the order.
    """
    dates = ("20240101", "20240113", "20240125")
    shapes = {"20240101": (8, 8), "20240113": (6, 8), "20240125": (8, 8)}
    paths = {date_id: tmp_path / f"NISAR_RSLC_{date_id}.h5" for date_id in dates}
    products = {}
    arrays = {}
    for index, date_id in enumerate(dates):
        paths[date_id].write_bytes(date_id.encode())
        result = _result(paths[date_id], date_id)
        grid = replace(result.product.grid, shape=shapes[date_id])
        products[date_id] = replace(
            result.product,
            grid=grid,
            samples=replace(result.product.samples, shape=grid.shape),
        )
        arrays[date_id] = np.full(shapes[date_id], index + 1.0, np.complex64)
    handles = {paths[date_id]: date_id for date_id in dates}

    class Sensor:
        """Fake normalized NISAR window reader."""

        def read_slc_window(
            self, handle: str, window: tuple[slice, slice], **_kwargs: object
        ) -> np.ndarray:
            return arrays[handle][window]

    monkeypatch.setattr(
        "faninsar.missions.nisar.provider._geometry_shared_radar_window",
        lambda _primary, _secondary, bounds, **_kwargs: bounds,
    )

    def run(order: tuple[str, ...], root: Path) -> list[str]:
        callback = make_nisar_scene_provider(
            sensor=Sensor(),
            handles=handles,
            products=products,
            lineage={date_id: str(paths[date_id]) for date_id in dates},
            reference="20240101",
            channel=("B", "HH"),
            configured_window=(1, 7, 0, 8),
            configured_dem=ConstantDEM(0.0),
        )
        write_ids = []
        for date_id in order:
            callback(
                paths["20240101"],
                paths[date_id],
                output_dir=root / date_id,
                options={"coregistration_grid": "radar"},
            )
            write_ids.append(CoregisteredSceneStore.open(root / "20240101").write_id)
        return write_ids

    forward = run(("20240113", "20240125"), tmp_path / "forward")
    backward = run(("20240125", "20240113"), tmp_path / "backward")
    assert forward[0] == forward[1]
    assert backward[0] == backward[1]
    first = CoregisteredSceneStore.open(tmp_path / "forward" / "20240101")
    second = CoregisteredSceneStore.open(tmp_path / "backward" / "20240101")
    assert first.grid_shape == second.grid_shape == (6, 8)
    for tag in first.unit_map():
        np.testing.assert_array_equal(first.read(tag)[0], second.read(tag)[0])
    short = CoregisteredSceneStore.open(tmp_path / "forward" / "20240113")
    payload = short.read("NISAR_b0")[0]
    # Window rows 1..6 on a 6-row secondary: its last row is outside the
    # secondary grid and therefore invalid, never zero-filled.
    assert np.isnan(payload[-1]).all()
    assert np.isfinite(payload[:-1]).all()
