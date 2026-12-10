"""Scientific state checks for typed Dataset viewers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np
import pytest
import xarray as xr
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import QuadMesh
from matplotlib.figure import Figure

from faninsar.data.query import Points
from faninsar.interferograms.readers._indexed import SceneDataset
from faninsar.plotting.viewer.model import FrameModel
from faninsar.timeseries.dataset import TimeSeriesDataset

if TYPE_CHECKING:
    from pathlib import Path


def _timeseries() -> TimeSeriesDataset:
    values = np.array([[[0.0, 10.0], [20.0, 30.0]], [[2.0, 12.0], [22.0, 32.0]]])
    return TimeSeriesDataset(
        {"cumulative_phase": (("dates", "y", "x"), values, {"units": "rad"})},
        coords={
            "dates": [1, 2],
            "y": [1.5, 0.5],
            "x": [0.5, 1.5],
            "valid_mask": (("y", "x"), np.ones((2, 2), dtype=bool)),
        },
        attrs={"crs": "EPSG:4326", "transform": (1, 0, 0, 0, -1, 2)},
    )


@pytest.mark.parametrize("units", ["rad", "radian", "radians"])
def test_native_wrapped_phase_display_role(units: str) -> None:
    """A narrow native phase convention affects only viewer presentation."""
    ds = xr.Dataset(
        {"wrapped_phase": (("y", "x"), [[0.1, 0.4], [0.2, 0.3]], {"units": units})}
    )
    frame = FrameModel(ds, ref_points=None).current
    assert frame.role == "circular_phase"
    assert (frame.vmin, frame.vmax) == (-np.pi, np.pi)
    assert "faninsar:role" not in ds.wrapped_phase.attrs


@pytest.mark.parametrize(
    ("name", "values", "attrs"),
    [
        ("phase", [[0.1]], {"units": "rad"}),
        ("wrapped_phase", [[1]], {"units": "rad"}),
        ("wrapped_phase", [[0.1]], {}),
        ("wrapped_phase", [[0.1]], {"units": "degrees"}),
        ("wrapped_phase", [[0.1]], {"units": "rad", "faninsar:role": None}),
    ],
)
def test_native_phase_heuristic_is_narrow(name: str, values: Any, attrs: Any) -> None:
    """Unqualified or explicitly neutral native data remain generic."""
    ds = xr.Dataset({name: (("y", "x"), values, attrs)})
    assert FrameModel(ds, ref_points=None).current.role is None


def test_native_declared_role_and_invalid_metadata() -> None:
    """Native role declarations are validated before display."""
    ds = xr.Dataset(
        {"other": (("y", "x"), [[0.1]], {"units": "rad", "faninsar:role": "phase"})}
    )
    assert FrameModel(ds, ref_points=None).current.role == "circular_phase"
    ds.other.attrs["units"] = "m"
    invalid = FrameModel(ds, ref_points=None)
    assert invalid.current is None
    assert "radians" in invalid.error


def test_mask_broadcast_and_managed_phase_without_support() -> None:
    """Optional coordinate support broadcasts without requiring a managed mask."""
    raw = xr.Dataset(
        {"wrapped_phase": (("y", "x"), [[0.1, 0.2], [0.3, 0.4]], {"units": "rad"})},
        coords={"valid_mask": ("x", [True, False])},
    )
    frame = FrameModel(raw, ref_points=None).current
    np.testing.assert_array_equal(frame.valid_mask, [[True, False], [True, False]])
    managed = SceneDataset.from_dataset(raw.drop_vars("valid_mask"))
    assert FrameModel(managed, ref_points=None).current.role is None


def test_native_dataset_mask_variable_and_invalid_mask() -> None:
    """A boolean Dataset variable can supply support but cannot mask itself."""
    ds = xr.Dataset(
        {
            "value": (("y", "x"), [[1.0, 2.0], [3.0, 4.0]]),
            "valid_mask": (("y", "x"), [[True, False], [True, True]]),
        }
    )
    frame = FrameModel(ds, variable="value", ref_points=None).current
    np.testing.assert_array_equal(frame.valid_mask, ds.valid_mask.values)
    mask_frame = FrameModel(ds, variable="valid_mask", ref_points=None).current
    assert mask_frame.valid_mask.all()
    ds["valid_mask"] = ds.valid_mask.astype(int)
    invalid = FrameModel(ds, variable="value", ref_points=None)
    assert invalid.current is None
    assert "boolean" in invalid.error


def test_native_public_plot_uses_phase_and_explicit_palette() -> None:
    """The public Matplotlib viewer respects role defaults and caller colors."""
    import faninsar as fi

    ds = xr.Dataset({"wrapped_phase": (("y", "x"), [[0.1, 0.4]], {"units": "rad"})})
    view = fi.DatasetPlot(ds, ref_points=None, interactive=False, cmap="viridis")
    try:
        assert view.model.current.role == "circular_phase"
        assert view.image.get_cmap().name == "viridis"
        assert view.image.get_clim() == (-np.pi, np.pi)
    finally:
        view.close()


@pytest.mark.parametrize(
    ("declared", "expected", "palette"),
    [
        ("phase", "circular_phase", "twilight"),
        ("circular_phase", "circular_phase", "twilight"),
        ("unwrapped_phase", "linear_phase", "RdBu_r"),
        ("linear_phase", "linear_phase", "RdBu_r"),
    ],
)
def test_native_phase_declarations_select_plot_palette(
    declared: str, expected: str, palette: str
) -> None:
    """Both historical and canonical roles select their physical display."""
    import faninsar as fi

    ds = xr.Dataset(
        {
            "other": (
                ("y", "x"),
                [[-8.0, 10.0]],
                {"units": "rad", "faninsar:role": declared},
            )
        }
    )
    view = fi.DatasetPlot(ds, ref_points=None, interactive=False)
    try:
        assert view.model.current.role == expected
        assert view.image.get_cmap().name == palette
        low, high = view.image.get_clim()
        if expected == "circular_phase":
            assert (low, high) == (-np.pi, np.pi)
        else:
            assert low == -high and high > np.pi
    finally:
        view.close()


def test_reference_and_limits_are_temporary() -> None:
    """Geographic references sample full-resolution pixels and preserve source."""
    ds = _timeseries()
    original = ds.cumulative_phase.values.copy()
    model = FrameModel(ds, ref_points=Points([[0.5, 1.5]], crs="EPSG:4326"))
    np.testing.assert_array_equal(model.current.values, original[0])
    second = model.set_observation_index(1)
    np.testing.assert_array_equal(second.values, original[1] - 2)
    np.testing.assert_array_equal(ds.cumulative_phase.values, original)
    assert (second.vmin, second.vmax) == pytest.approx((-29.4, 29.4))


def test_zero_first_frame_does_not_lock_scale() -> None:
    """First informative frame locks limits, including revisiting zero."""
    ds = _timeseries()
    ds["cumulative_phase"].data[0] = 0
    model = FrameModel(ds, ref_points=None)
    assert (model.current.vmin, model.current.vmax) == (-1, 1)
    second = model.set_observation_index(1)
    assert (second.vmin, second.vmax) == pytest.approx((-31.4, 31.4))
    zero = model.set_observation_index(0)
    assert (zero.vmin, zero.vmax) == pytest.approx((-31.4, 31.4))


def test_managed_plot_and_explicit_native_artist() -> None:
    """Managed plots are owned; explicit conversion provides native artists."""
    ds = SceneDataset.from_dataset(
        xr.Dataset(
            {
                "a": ("n", [1, 2]),
                "b": ("n", [3, 4]),
                "phase": (("dates", "y", "x"), np.ones((1, 2, 2))),
            }
        )
    )
    fig = Figure()
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    with pytest.raises(AttributeError, match="to_xarray"):
        ds.plot.scatter(x="a", y="b", ax=ax)
    scatter = ds.to_xarray().plot.scatter(x="a", y="b", ax=ax)
    assert scatter.axes is ax
    other = fig.subplots()
    managed = ds["phase"].isel(dates=0)
    view = managed.plot(ax=other, interactive=False)
    assert view.ax is other
    assert view.hist_colorbar is not None
    view.close()
    artist = managed.to_xarray().plot(ax=other)
    assert isinstance(artist, QuadMesh)
    assert artist.axes is other


def test_empty_reference_does_not_leave_stale_frame() -> None:
    """A reference with no valid point fails instead of keeping old data."""
    ds = _timeseries()
    model = FrameModel(ds, ref_points=Points([[0.5, 1.5]], crs="EPSG:4326"))
    ds.coords["valid_region"].data[:] = False
    with pytest.raises(ValueError, match="no requested reference point"):
        model.set_reference_policy("common")
    assert model.current is None


def test_real_scene_selection_preserves_session_and_role(tmp_path: Path) -> None:
    """A committed scene uses its live session and supported phase role."""
    from tests.interferograms.test_indexed_collections import _stack_with_bursts

    stack = _stack_with_bursts(tmp_path)
    selected = stack.scenes.default.isel(bursts=0)
    assert selected._faninsar_session is stack
    model = FrameModel(selected, ref_points=None)
    assert str(model.current.role) == "circular_phase"
    assert model.current.valid_mask[0, 0]
    assert not model.current.valid_mask[0, 1]


def test_cropped_view_references_original_grid() -> None:
    """A reference outside the crop remains sampled from the full leaf."""
    ds = _timeseries()
    from faninsar.plotting.viewer.accessor import remember_view

    remember_view(ds, ds)
    cropped = ds.isel(y=slice(1, 2), x=slice(1, 2))
    model = FrameModel(cropped, ref_points=Points([[0.5, 1.5]], crs="EPSG:4326"))
    np.testing.assert_array_equal(model.current.values, [[30.0]])
    np.testing.assert_array_equal(model.set_observation_index(1).values, [[30.0]])


def test_explicit_complex_projection_and_finite_limits() -> None:
    """Complex data supports explicit projections and rejects nonfinite limits."""
    values = np.array([[[3 + 4j, 0 + 1j]]])
    ds = TimeSeriesDataset(
        {"custom": (("dates", "y", "x"), values)},
        coords={"dates": [1], "y": [0], "x": [0, 1]},
    )
    model = FrameModel(ds, variable="custom", ref_points=None)
    assert len(model.frames) == 2
    amplitude = model.set_component("amplitude")
    np.testing.assert_allclose(amplitude.values, [[5, 1]])
    phase = model.set_component("phase")
    np.testing.assert_allclose(phase.values, np.angle(values[0]))
    assert phase.vmin == -np.pi
    assert phase.vmax == np.pi
    with pytest.raises(ValueError, match="limits"):
        model.set_limits(np.nan, 1)
    with pytest.raises(ValueError, match="limits"):
        model.set_limits(0, np.inf)


def test_modified_crop_does_not_reference_stale_parent() -> None:
    """Replacing cropped values cannot silently reference the old parent."""
    from faninsar.plotting.viewer.accessor import remember_view

    ds = _timeseries()
    remember_view(ds, ds)
    cropped = ds.isel(y=slice(1, 2), x=slice(1, 2))
    cropped["cumulative_phase"] = cropped["cumulative_phase"] + 100
    model = FrameModel(cropped, ref_points=Points([[0.5, 1.5]], crs="EPSG:4326"))
    assert model.current.role is None
    np.testing.assert_array_equal(model.current.values, [[130.0]])


def test_timeseries_roles_are_not_reinferred_after_computation() -> None:
    """Explicit retention preserves declarations while arithmetic clears them."""
    ds = _timeseries()
    assert ds.cumulative_phase.role == "cumulative_phase"
    assert ds.isel(dates=0).cumulative_phase.role == "cumulative_phase"
    assert ds.cumulative_phase.mean("dates", keep_attrs=True).role == "cumulative_phase"
    assert ds.mean("dates", keep_attrs=True).cumulative_phase.role == "cumulative_phase"
    assert (ds + 1).cumulative_phase.role is None
    assert (
        FrameModel(ds.mean("dates", keep_attrs=True), ref_points=None).current.role
        == "cumulative_phase"
    )


def test_reference_policy_uses_per_observation_support() -> None:
    """Common empty intersections recover when switching to per-image."""
    from faninsar.interferograms.readers._indexed import InterferogramDataset

    pairs = ["20240101_20240113", "20240113_20240125"]
    data = np.array([[[0.0, 10.0, 20.0]], [[0.0, 10.0, 20.0]]])
    coords = {"pairs": pairs, "y": [0.5], "x": [0.5, 1.5, 2.5]}
    raw = xr.Dataset(
        {
            "unwrapped_phase": (
                ("pairs", "y", "x"),
                data,
                {"units": "rad", "faninsar:role": "unwrapped_phase"},
            )
        },
        coords=coords,
        attrs={"crs": "EPSG:4326", "transform": (1, 0, 0, 0, -1, 1)},
    )
    support = xr.DataArray(
        np.array([[[True, False, True]], [[False, True, True]]]),
        dims=("pairs", "y", "x"),
        coords=coords,
    )
    ds = InterferogramDataset.from_dataset(raw, supports={"unwrapped_phase": support})
    model = FrameModel(ds, ref_points=Points([[0.5, 0.5], [1.5, 0.5]], crs="EPSG:4326"))
    assert model.current is None
    assert "valid" in model.error
    first = model.set_reference_policy("per_image")
    assert first.values[0, 2] == 20
    second = model.set_observation_index(1)
    assert second.values[0, 2] == 10
    with pytest.raises(ValueError, match="no requested reference point"):
        model.set_reference_policy("common")
    assert model.current is None
    assert model.set_reference_policy("per_image").values[0, 2] == 10


@pytest.mark.parametrize(
    ("x", "y", "expected"),
    [
        ([10, 20], [10, 20], (5, 25, 25, 5)),
        ([20, 10], [20, 10], (25, 5, 5, 25)),
        ([10, 20], [20, 10], (5, 25, 5, 25)),
    ],
)
def test_extent_respects_coordinate_direction(
    x: list[int], y: list[int], expected: tuple[int, int, int, int]
) -> None:
    """Coordinate centers and signed spacing determine pixel edge extents."""
    ds = TimeSeriesDataset(
        {
            "cumulative_phase": (
                ("dates", "y", "x"),
                np.ones((1, 2, 2)),
                {"units": "rad"},
            )
        },
        coords={"dates": [1], "y": y, "x": x},
    )
    frame = FrameModel(ds, ref_points=None).current
    assert frame.extent == expected
    assert frame.crs is None


def test_affine_direction_and_rotated_crop() -> None:
    """A signed or rotated affine retains pixel centers through a crop."""
    ds = TimeSeriesDataset(
        {
            "cumulative_phase": (
                ("dates", "y", "x"),
                np.ones((1, 3, 3)),
                {"units": "rad"},
            )
        },
        coords={"dates": [1], "y": [0, 1, 2], "x": [0, 1, 2]},
        attrs={"crs": "EPSG:4326", "transform": (2, 1, 100, 0.5, -3, 200)},
    )
    frame = FrameModel(ds.isel(y=slice(1, 3), x=slice(1, 3)), ref_points=None).current
    assert frame.extent is None
    assert frame.crs == "EPSG:4326"
    assert frame.transform == (2, 1, 103, 0.5, -3, 197.5)


def test_signed_geo_affine_extent() -> None:
    """Imshow extent preserves negative x and ascending y directions."""
    ds = TimeSeriesDataset(
        {
            "cumulative_phase": (
                ("dates", "y", "x"),
                np.ones((1, 2, 2)),
                {"units": "rad"},
            )
        },
        coords={"dates": [1], "y": [10, 20], "x": [20, 10]},
        attrs={"crs": "EPSG:4326", "transform": (-10, 0, 25, 0, 10, 5)},
    )
    frame = FrameModel(ds, ref_points=None).current
    assert frame.extent == (25, 5, 25, 5)


def test_robust_limits_clip_outlier_and_report_overflow() -> None:
    """A rare outlier does not dominate a robust signed color scale."""
    data = np.ones((1, 10, 10))
    data[0, 0, 0] = 1000
    ds = TimeSeriesDataset(
        {"cumulative_phase": (("dates", "y", "x"), data, {"units": "rad"})},
        coords={"dates": [1], "y": np.arange(10), "x": np.arange(10)},
    )
    frame = FrameModel(ds, ref_points=None).current
    assert frame.vmin == -1
    assert frame.vmax == 1
    assert frame.clipped_high
    assert not frame.clipped_low


def test_empty_spatial_selection_is_no_data() -> None:
    """An empty view reports no data without indexing coordinate zero."""
    model = FrameModel(_timeseries().isel(x=slice(0, 0)), ref_points=None)
    assert model.current is None
    assert "spatial selection" in model.error


def test_large_preview_streams_only_selected_observation() -> None:
    """A 16k source streams 512 windows and bounds the preview buffer."""
    import dask.array as da

    class CountingArray:
        shape = (2, 16384, 16384)
        ndim = 3
        dtype = np.dtype("float32")

        def __init__(self) -> None:
            self.reads = []

        def __getitem__(self, key: tuple[slice, ...]) -> np.ndarray:
            self.reads.append(key)
            shape = tuple(
                len(range(*part.indices(size)))
                for part, size in zip(key, self.shape, strict=True)
            )
            return np.zeros(shape, dtype=self.dtype)

    source = CountingArray()
    data = da.from_array(
        source,
        chunks=(1, 512, 512),
        asarray=False,
        fancy=False,
        meta=np.empty((0, 0, 0), dtype="float32"),
    )
    ds = TimeSeriesDataset(
        {"cumulative_phase": (("dates", "y", "x"), data, {"units": "rad"})},
        coords={"dates": [1, 2]},
    )
    source.reads.clear()
    model = FrameModel(ds, ref_points=None)
    assert model.current.values.shape == (1024, 1024)
    assert model.current.sampled
    assert len(source.reads) == 1024
    for key in source.reads:
        assert key[0] == slice(0, 1)
        assert key[1].stop - key[1].start <= 512
        assert key[2].stop - key[2].start <= 512


def test_sequential_scale_is_locked() -> None:
    """Amplitude and generic numeric previews keep first useful limits."""
    data = np.array([[[1.0, 2.0], [3.0, 4.0]], [[10.0, 20.0], [30.0, 40.0]]])
    ds = TimeSeriesDataset(
        {"custom": (("dates", "y", "x"), data)},
        coords={"dates": [1, 2], "y": [0, 1], "x": [0, 1]},
    )
    model = FrameModel(ds, ref_points=None)
    first = (model.current.vmin, model.current.vmax)
    second = model.set_observation_index(1)
    assert (second.vmin, second.vmax) == first
    assert second.clipped_high


def test_transposed_nonsquare_support_and_crop_scalar_reference() -> None:
    """Transpose keeps support, session and full leaf for scalar-date crop."""
    from faninsar.plotting.viewer.accessor import remember_view

    data = np.array(
        [
            [[0.0, 10.0, 20.0], [30.0, 40.0, 50.0]],
            [[2.0, 12.0, 22.0], [32.0, 42.0, 52.0]],
        ]
    )
    ds = TimeSeriesDataset(
        {"cumulative_phase": (("dates", "y", "x"), data, {"units": "rad"})},
        coords={
            "dates": [1, 2],
            "y": [1.5, 0.5],
            "x": [0.5, 1.5, 2.5],
            "valid_mask": (("y", "x"), [[True, True, False], [True, True, True]]),
        },
        attrs={"crs": "EPSG:4326", "transform": (1, 0, 0, 0, -1, 2)},
    )
    session = object()
    ds._faninsar_session = session
    remember_view(ds, ds)
    transposed = ds.isel(dates=1, y=slice(0, 2), x=slice(1, 3)).transpose("x", "y")
    assert transposed._faninsar_session is session
    model = FrameModel(transposed, ref_points=Points([[0.5, 1.5]], crs="EPSG:4326"))
    np.testing.assert_allclose(
        model.current.values, [[10, np.nan], [40, 50]], equal_nan=True
    )
    assert model.current.valid_mask.shape == (2, 2)


def test_categorical_integer_exactness_and_full_resolution() -> None:
    """Large integer category identifiers survive preview and full mode."""
    values = np.array([[[2**63 + 1, 2**63 + 9]]], dtype=np.uint64)
    ds = TimeSeriesDataset(
        {"labels": (("dates", "y", "x"), values, {"faninsar:role": "labels"})},
        coords={"dates": [1], "y": [0], "x": [0, 1]},
    )
    model = FrameModel(ds, variable="labels", ref_points=None)
    assert model.current.values.dtype == np.uint64
    np.testing.assert_array_equal(model.current.values, values[0])
    assert not model.set_full_resolution(True).sampled


def test_nonsquare_transposed_mask() -> None:
    """Mask axes are transposed by label, not interpreted positionally."""
    data = np.arange(6.0).reshape(1, 2, 3)
    valid = np.array([[True, False, True], [False, True, True]])
    ds = TimeSeriesDataset(
        {"cumulative_phase": (("dates", "y", "x"), data, {"units": "rad"})},
        coords={
            "dates": [1],
            "y": [0, 1],
            "x": [0, 1, 2],
            "valid_mask": (("y", "x"), valid),
        },
    )
    model = FrameModel(ds.transpose("dates", "x", "y"), ref_points=None)
    np.testing.assert_array_equal(model.current.valid_mask, valid)
    np.testing.assert_allclose(
        model.current.values, np.where(valid, data[0], np.nan), equal_nan=True
    )


def test_radar_timeseries_uses_matching_stack_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Radar reference uses authoritative grid identity and stored looks."""
    from types import SimpleNamespace

    from faninsar.data.reference import ReferencePixelMap
    from faninsar.stack import reference

    monkeypatch.setattr(reference, "origin_from_layer", lambda _layer: (2, 10))

    class RadarFrame:
        domain = "radar"
        grid_identity = "grid-a"
        multilook = (5, 1)
        shape = (2, 3)
        crs = None
        transform = None

        def pixel_coords(self) -> dict[str, np.ndarray]:
            return {"y": np.arange(2), "x": np.arange(3)}

    class Inventory:
        available_looks: ClassVar[list[tuple[int, int]]] = [(5, 1)]

        def sel(self, **kwargs: Any) -> SimpleNamespace:
            assert kwargs["looks"] == (5, 1)
            observation = SimpleNamespace(layer=object(), origin=(1, 2))
            source = SimpleNamespace(
                _frame=RadarFrame(), _sources={"phase": {"a": observation}}
            )
            return SimpleNamespace(_faninsar_source=source)

    class Session:
        ref_points = None
        ref_policy = "common"
        interferograms = SimpleNamespace(default=Inventory())

        def map_reference_points_to_radar(
            self,
            _points: object,
            *,
            origin: tuple[int, int],
            looks: tuple[int, int],
            shape: tuple[int, int],
        ) -> ReferencePixelMap:
            assert origin == (1, 0)
            assert looks == (5, 1)
            assert shape == (2, 3)
            return ReferencePixelMap(
                np.array([0.0]),
                np.array([0.0]),
                np.array([0]),
                np.array([0]),
                np.array([True]),
            )

    ds = TimeSeriesDataset(
        {
            "cumulative_phase": (
                ("dates", "y", "x"),
                np.arange(6.0).reshape(1, 2, 3),
                {"units": "rad"},
            )
        },
        coords={"dates": [1], "y": [0, 1], "x": [0, 1, 2]},
        attrs={"domain": "radar", "grid_identity": "grid-a"},
    )
    ds._faninsar_session = Session()
    model = FrameModel(ds, ref_points=Points([[10, 20]], crs="EPSG:4326"))
    assert model.current is not None
    ds.attrs["grid_identity"] = "other"
    mismatch = FrameModel(ds, ref_points=Points([[10, 20]], crs="EPSG:4326"))
    assert mismatch.current is None
    assert "uniquely match" in mismatch.error


def test_explicit_full_resolution_exceeds_preview_target() -> None:
    """Explicit full resolution reads all pixels without preview decimation."""
    data = np.zeros((1, 1025, 1025), dtype=np.float32)
    ds = TimeSeriesDataset(
        {"cumulative_phase": (("dates", "y", "x"), data, {"units": "rad"})},
        coords={"dates": [1]},
    )
    model = FrameModel(ds, ref_points=None)
    assert model.current.sampled
    assert model.current.values.shape == (513, 513)
    frame = model.set_full_resolution(True)
    assert not frame.sampled
    assert frame.values.shape == (1025, 1025)
    assert model.set_full_resolution(False).sampled


def test_real_ifg_source_origin_is_derived(tmp_path: Path) -> None:
    """Committed IFG layers supply a consistent full-grid radar origin."""
    from tests.stack.test_indexed_stack import _stack_with_ifg

    stack = _stack_with_ifg(tmp_path)
    ds = stack.interferograms.default
    source = ds._faninsar_source
    assert FrameModel._radar_source_origin(source, source._frame) == (0, 0)


def test_radar_timeseries_matches_real_ifg_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A Stack-backed radar series recovers looks from its committed IFG."""
    from faninsar.data.reference import ReferencePixelMap
    from tests.stack.test_indexed_stack import _stack_with_ifg

    stack = _stack_with_ifg(tmp_path)
    leaf = stack.interferograms.default
    source = leaf._faninsar_source
    assert source is not None
    physical = source._frame
    coords = physical.pixel_coords()
    calls = []

    def map_points(
        self: object,
        points: object,
        *,
        origin: tuple[int, int],
        looks: tuple[int, int],
        shape: tuple[int, int],
    ) -> ReferencePixelMap:
        calls.append((origin, looks, shape))
        return ReferencePixelMap(
            np.array([0.0]),
            np.array([0.0]),
            np.array([0]),
            np.array([0]),
            np.array([True]),
        )

    monkeypatch.setattr(type(stack), "map_reference_points_to_radar", map_points)
    data = np.arange(np.prod(physical.shape), dtype=float).reshape((1, *physical.shape))
    ds = TimeSeriesDataset(
        {"cumulative_phase": (("dates", "y", "x"), data, {"units": "rad"})},
        coords={"dates": [1], **coords},
        attrs={"domain": "radar", "grid_identity": physical.grid_identity},
    )
    ds._faninsar_session = stack
    model = FrameModel(ds, ref_points=Points([[10, 20]], crs="EPSG:4326"))
    assert model.current is not None, model.error
    assert calls == [((0, 0), physical.multilook, physical.shape)]


def test_complex_default_pair_and_iq_scale() -> None:
    """Complex comparisons share support and use one symmetric I/Q scale."""
    values = np.array([[[3 + 4j, 1 - 2j]]])
    ds = TimeSeriesDataset(
        {"custom": (("dates", "y", "x"), values)},
        coords={"dates": [1], "y": [0], "x": [0, 1]},
    )
    model = FrameModel(ds, variable="custom", ref_points=None)
    assert [frame.component for frame in model.frames] == ["amplitude", "phase"]
    np.testing.assert_allclose(model.frames[0].values, [[5, np.sqrt(5)]])
    model.set_component("iq")
    assert [frame.component for frame in model.frames] == ["real", "imag"]
    assert (model.frames[0].vmin, model.frames[0].vmax) == (
        model.frames[1].vmin,
        model.frames[1].vmax,
    )
    assert model.frames[0].vmin == -model.frames[0].vmax


def test_complex_switches_reuse_selected_data_and_preserve_limits() -> None:
    """Changing projections and scales does not reload the selected pixels."""
    import dask.array as da

    class Source:
        shape = (1, 1, 3)
        ndim = 3
        dtype = np.dtype("complex64")

        def __init__(self) -> None:
            self.reads = 0

        def __getitem__(self, key: tuple[slice, ...]) -> np.ndarray:
            self.reads += 1
            return np.array([[[1 + 4j, 1 + 4j, 1 + 4j]]], dtype=self.dtype)[key]

    source = Source()
    values = da.from_array(
        source,
        chunks=(1, 1, 3),
        asarray=False,
        meta=np.empty((0, 0, 0), dtype="complex64"),
    )
    ds = TimeSeriesDataset(
        {"custom": (("dates", "y", "x"), values)}, coords={"dates": [1]}
    )
    model = FrameModel(ds, variable="custom", ref_points=None)
    reads = source.reads
    model.set_component("iq")
    assert (model.frames[0].vmin, model.frames[0].vmax) == (
        model.frames[1].vmin,
        model.frames[1].vmax,
    )
    model.set_limits(-2, 3, component="imag")
    assert [(f.vmin, f.vmax) for f in model.frames] == [(-3, 3), (-3, 3)]
    model.set_component("phase")
    model.set_limits(-1, 1, component="phase")
    model.set_component("iq")
    assert [(f.vmin, f.vmax) for f in model.frames] == [(-3, 3), (-3, 3)]
    model.set_component("phase")
    assert (model.current.vmin, model.current.vmax) == (-1, 1)
    assert source.reads == reads


def test_complex_projection_changes_do_not_probe_references() -> None:
    """Reference markers are sampled once for a selected complex buffer."""
    import dask.array as da

    class Source:
        shape = (1, 2, 2)
        ndim = 3
        dtype = np.dtype("complex64")

        def __init__(self) -> None:
            self.reads = []

        def __getitem__(self, key: tuple[slice, ...]) -> np.ndarray:
            self.reads.append(key)
            return np.full(self.shape, 3 + 4j, dtype=self.dtype)[key]

    source = Source()
    values = da.from_array(
        source,
        chunks=(1, 1, 1),
        asarray=False,
        meta=np.empty((0, 0, 0), dtype="complex64"),
    )
    ds = TimeSeriesDataset(
        {"custom": (("dates", "y", "x"), values)},
        coords={"dates": [1], "y": [1.5, 0.5], "x": [0.5, 1.5]},
        attrs={"crs": "EPSG:4326", "transform": (1, 0, 0, 0, -1, 2)},
    )
    model = FrameModel(
        ds, variable="custom", ref_points=Points([[0.5, 1.5]], crs="EPSG:4326")
    )
    assert model.current.reference_markers is not None
    reads = list(source.reads)
    model.set_component("iq")
    model.set_component("phase")
    model.set_limits(-1, 1, component="phase")
    assert source.reads == reads


def test_iq_invalid_frames_preserve_shared_scale_and_truthful_roles() -> None:
    """I/Q uses symmetric limits without claiming phase semantics."""
    data = np.array([[[1 + 2j, 3 - 4j]], [[np.nan + 1j * np.nan] * 2]])
    ds = TimeSeriesDataset(
        {"custom": (("dates", "y", "x"), data, {"units": "volts"})},
        coords={"dates": [1, 2]},
    )
    model = FrameModel(ds, variable="custom", ref_points=None, component="iq")
    assert all(frame.role is None and frame.units == "volts" for frame in model.frames)
    locked = (model.current.vmin, model.current.vmax)
    model.set_observation_index(1)
    assert [(f.vmin, f.vmax) for f in model.frames] == [locked, locked]
    model.set_limits(-2, 3, component="real")
    assert [(f.vmin, f.vmax) for f in model.frames] == [(-3, 3), (-3, 3)]
    empty = FrameModel(
        ds.isel(dates=[1]), variable="custom", ref_points=None, component="iq"
    )
    assert [(f.vmin, f.vmax) for f in empty.frames] == [(-1, 1), (-1, 1)]
    empty.set_component("phase")
    assert str(empty.current.role) == "circular_phase"
    assert empty.current.units == "rad"
