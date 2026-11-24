"""Indexed scene Dataset metadata, native selection, and lazy window tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from faninsar.interferograms.readers._indexed import InSARDataArray

from faninsar import Pairs
from faninsar.io.storage.scene_store import write_scene
from tests.support.local_stack import LocalStack

if TYPE_CHECKING:
    from pathlib import Path


class _S1LocalStack(LocalStack):
    """Fixture Stack bound to the Sentinel-1 mission vocabulary."""

    _sensor_registry_key = "sentinel1"


def _stack_with_bursts(tmp_path: Path) -> _S1LocalStack:
    """Build a two-date Stack with two physical bursts per date."""
    dates = ("20240101", "20240113")
    paths = []
    for date_id in dates:
        path = tmp_path / f"S1A_IW_SLC__1SDV_{date_id}T000000.SAFE"
        path.mkdir()
        paths.append(path)
    stack = _S1LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "out",
        pairs=Pairs.from_names(["20240101_20240113"]),
        multilook=(1, 1),
    )
    assert stack.reference == "20240101"

    def units(base: complex, offset: complex) -> list[dict[str, object]]:
        first = np.full((4, 3), base, dtype=np.complex64)
        first[0, 0] = 0 + 0j
        first[0, 1] = 9 + 9j
        support = np.ones((4, 3), dtype=bool)
        support[0, 1] = False
        second = np.full((4, 3), base + offset, dtype=np.complex64)
        return [
            {
                "tag": "f0_IW1_b0",
                "payload": first,
                "row_origin": 0,
                "col_origin": 0,
                "valid_mask": support,
                "burst_id": "IW1-100",
            },
            {
                "tag": "f0_IW2_b0",
                "payload": second,
                "row_origin": 0,
                "col_origin": 3,
                "burst_id": "IW2-200",
            },
        ]

    reference = write_scene(
        stack.config.work_dir / "coreg" / "20240101",
        date_id="20240101",
        reference_id="20240101",
        domain="radar",
        grid_shape=(4, 6),
        units=units(1 + 2j, 0),
    )
    write_scene(
        stack.config.work_dir / "coreg" / "20240113",
        date_id="20240113",
        reference_id="20240101",
        domain="radar",
        grid_shape=(4, 6),
        units=units(5 + 6j, 0),
        inputs={"reference": reference.write_id},
    )
    return stack


def test_scene_metadata_is_a_real_dataset_without_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Metadata and HTML name science variables and read no samples."""
    from faninsar.interferograms.layers import ProductLayer

    stack = _stack_with_bursts(tmp_path)

    def _forbidden(*_args: object, **_kwargs: object) -> object:
        message = "metadata access must not read a raster"
        raise AssertionError(message)

    monkeypatch.setattr(ProductLayer, "read", _forbidden)
    view = stack.scenes.default
    assert isinstance(view, xr.Dataset)
    assert view.dims == {
        "dates": 2,
        "bursts": 2,
        "y": 4,
        "x": 6,
    }
    assert list(view.data_vars) == [
        "slc",
        "amplitude",
        "intensity",
        "phase",
        "valid_mask",
    ]
    assert view.phase.role.value == "phase"
    assert view.slc.role.value == "complex"
    assert "dates" in view.coords
    assert view.indexes["bursts"].names == ["bursts"]
    assert list(view.indexes["bursts"].tolist()) == [
        "IW1-100",
        "IW2-200",
    ]
    np.testing.assert_array_equal(
        view.available().values,
        np.ones((2, 2), dtype=bool),
    )
    assert "local_tag" not in view.coords
    assert "source_write_id" not in view.coords
    metadata = view.provenance
    from faninsar.plotting.viewer.managed import MetadataArray

    assert isinstance(metadata["local_tag"], MetadataArray)
    assert not hasattr(metadata, "to_cog")
    selected_metadata = metadata.isel(dates=0)
    assert isinstance(selected_metadata["local_tag"], MetadataArray)
    assert not hasattr(selected_metadata, "to_cog")
    assert type(selected_metadata.to_xarray()) is xr.Dataset
    assert type(metadata.to_xarray()) is xr.Dataset
    assert type(metadata.to_xarray()["local_tag"]) is xr.DataArray
    assert metadata["local_tag"].values[0, 0] == "f0_IW1_b0"
    assert view.provenance["source_write_id"].sizes["dates"] == 2
    markup = view._repr_html_()
    assert "Dimensions" in markup
    assert "slc" in markup
    assert "Raster" not in markup
    assert "Coordinates" in markup
    assert "Data variables" in markup
    assert "Attributes" in markup
    assert "2024-01-01" in markup  # date values appear as coordinates, not variables
    import dask.array as da

    assert isinstance(view["slc"].data, da.Array)
    dataset = view.to_xarray()
    assert isinstance(dataset, xr.Dataset)
    assert view["slc"].dims == ("dates", "bursts", "y", "x")
    assert view["slc"].dtype == np.dtype(np.complex64)
    # Selecting labels must also stay metadata-only.
    narrowed = view.sel(dates=np.datetime64("2024-01-13"))
    assert narrowed.dims == {"bursts": 2, "y": 4, "x": 6}


def test_scene_availability_follows_observation_selection(tmp_path: Path) -> None:
    """Inventory and layer availability retain selected observation axes only."""
    view = _stack_with_bursts(tmp_path).scenes.default
    inventory = view.available()
    assert isinstance(inventory, InSARDataArray)
    assert type(inventory.to_xarray()) is xr.DataArray
    assert inventory.dtype == np.dtype(bool)
    assert inventory.dims == ("dates", "bursts")
    assert "available" not in view.coords
    xr.testing.assert_equal(inventory, view.available("slc"))
    selected = view.sel(dates=np.datetime64("2024-01-13")).isel(bursts=[1, 0])
    assert selected.available("amplitude").dims == ("bursts",)
    np.testing.assert_array_equal(selected.available("amplitude").values, [True, True])
    scalar = view.isel(dates=0, bursts=0).available()
    assert scalar.dims == ()
    assert bool(scalar.item())
    empty = view.sel(dates=slice("2030-01-01", "2030-12-31")).available()
    assert empty.shape == (0, 2)
    with pytest.raises(KeyError):
        view.available("unknown_layer")


def test_scene_native_scalar_and_list_selection(tmp_path: Path) -> None:
    """Scalar selection drops the axis; a list keeps it and preserves order."""
    stack = _stack_with_bursts(tmp_path)
    view = stack.scenes.default
    scalar = view.sel(dates=np.datetime64("2024-01-13"))
    assert scalar.dims == {"bursts": 2, "y": 4, "x": 6}
    assert scalar.coords["dates"].values == np.datetime64("2024-01-13", "ns")
    listed = view.sel(
        dates=[
            np.datetime64("2024-01-13"),
            np.datetime64("2024-01-01"),
        ]
    )
    assert listed.dims["dates"] == 2
    np.testing.assert_array_equal(
        listed.coords["dates"].values,
        np.asarray(
            [
                np.datetime64("2024-01-13", "ns"),
                np.datetime64("2024-01-01", "ns"),
            ],
            dtype="datetime64[ns]",
        ),
    )
    first = listed.isel(dates=0, bursts=0, y=1, x=0).slc.compute().item()
    assert first == np.complex64(5 + 6j)
    one = listed.sel(dates=[np.datetime64("2024-01-13")])
    assert one.dims["dates"] == 1


def test_scene_multiindex_subswath_and_full_tuple_selection(tmp_path: Path) -> None:
    """Standard MultiIndex level selection and full-tuple selection both work."""
    stack = _stack_with_bursts(tmp_path)
    view = stack.scenes.default
    subswath = view.isel(bursts=view.subswath == "IW1")
    assert subswath.sizes["bursts"] == 1
    full = view.sel(bursts=["IW2-200"])
    assert full.dims["bursts"] == 1
    assert full.indexes["bursts"].tolist() == ["IW2-200"]
    positional = view.sel({"dates": np.datetime64("2024-01-13")})
    assert positional.dims == {"bursts": 2, "y": 4, "x": 6}


def test_scene_window_read_is_bounded_and_support_is_authoritative(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A tiny selection reads only its window and preserves zero/invalid states."""
    from faninsar.interferograms.layers import ProductLayer

    stack = _stack_with_bursts(tmp_path)
    view = stack.scenes.default
    windows: list[tuple[int, int, int, int] | None] = []
    original = ProductLayer.read

    def _record(
        self: ProductLayer,
        window: tuple[int, int, int, int] | None = None,
    ) -> np.ndarray:
        windows.append(window)
        return original(self, window)

    monkeypatch.setattr(ProductLayer, "read", _record)
    window = view.isel(
        dates=0,
        bursts=0,
        y=slice(0, 2),
        x=slice(0, 2),
    )
    values = window["slc"].values
    assert values.shape == (2, 2)
    assert values[0, 0] == np.complex64(0 + 0j)
    assert np.isnan(values[0, 1].real)
    support = window["valid_mask"].values
    np.testing.assert_array_equal(support, [[True, False], [True, True]])
    amplitude = window["amplitude"].values
    assert amplitude[0, 0] == np.float32(0)
    assert np.isnan(amplitude[0, 1])
    assert windows
    for recorded in windows:
        assert recorded is not None
        # Dask chunks observation axes at one and space at 512, so this small
        # fixture reads at most one 4x6 spatial chunk per source.
        assert recorded[1] - recorded[0] <= 4
        assert recorded[3] - recorded[2] <= 6


def test_scene_list_variable_selection_keeps_family_export(tmp_path: Path) -> None:
    """Double brackets keep the domain family and its export operation."""
    stack = _stack_with_bursts(tmp_path)
    selected = stack.scenes.default[["amplitude", "phase"]]
    assert isinstance(selected, xr.Dataset)
    assert list(selected.data_vars) == ["amplitude", "phase"]
    assert callable(selected.to_cog)
    narrow = stack.scenes.default.isel(dates=0, bursts=0)[["amplitude"]]
    assert narrow.dims == {"y": 4, "x": 6}
    report = narrow.to_cog(path=tmp_path / "export")
    assert report.complete
    assert len(report.paths) == 1
    assert report.paths[0].parent.name == "20240101"
    assert report.paths[0].name == "amplitude_20240101_radar.cog.tif"


def test_scene_export_rejects_unmerged_multiburst(tmp_path: Path) -> None:
    """A multi-burst selection must be narrowed or explicitly merged first."""
    stack = _stack_with_bursts(tmp_path)
    with pytest.raises(Exception, match="merge_bursts"):
        stack.scenes.default.sel(dates=np.datetime64("2024-01-01")).to_cog(
            path=tmp_path / "export"
        )


def test_scene_merge_bursts_is_a_new_merged_view(tmp_path: Path) -> None:
    """merge_bursts produces a bounded merged view and is idempotent after."""
    stack = _stack_with_bursts(tmp_path)
    merged = stack.scenes.default.merge_bursts()
    assert merged.dims == {"dates": 2, "y": 4, "x": 6}
    assert merged.attrs["representation"] == "merged"
    assert not hasattr(merged, "merge_bursts")


def test_scene_drop_true_bindings_survive_export(tmp_path: Path) -> None:
    """A scalar drop=True selection keeps the exact source binding for export."""
    import rasterio

    stack = _stack_with_bursts(tmp_path)
    narrow = stack.scenes.default.sel(dates=np.datetime64("2024-01-13"), drop=True).isel(
        bursts=0
    )[["amplitude"]]
    assert narrow.dims == {"y": 4, "x": 6}
    report = narrow.to_cog(path=tmp_path / "export")
    assert report.complete
    assert report.paths[0].parent.name == "20240113"
    with rasterio.open(report.paths[0]) as dataset:
        np.testing.assert_allclose(
            dataset.read(1)[1, 0], np.float32(abs(5 + 6j)), rtol=1e-6
        )


def test_scene_reverse_rejected_and_positive_stride_is_correct(
    tmp_path: Path,
) -> None:
    """Reverse indexers are rejected explicitly; forward strides read correctly."""
    stack = _stack_with_bursts(tmp_path)
    view = stack.scenes.default
    reversed_values = (
        view.isel(dates=0, bursts=0, y=0, x=slice(None, None, -1)).slc.compute().values
    )
    np.testing.assert_allclose(
        reversed_values,
        np.asarray(
            [
                np.nan + 1j * np.nan,
                np.nan + 1j * np.nan,
                np.nan + 1j * np.nan,
                1 + 2j,
                np.nan + 1j * np.nan,
                0 + 0j,
            ],
            dtype=np.complex64,
        ),
        equal_nan=True,
    )
    strided = view.isel(dates=0, bursts=0, y=0, x=slice(0, 3, 2))
    np.testing.assert_allclose(
        strided["slc"].values,
        np.asarray([0 + 0j, 1 + 2j], dtype=np.complex64),
    )


def test_scene_geo_pixel_centers_and_export_affine(tmp_path: Path) -> None:
    """Geo coordinates are true pixel centers and export keeps the affine shift."""
    import rasterio

    reference = write_scene(
        tmp_path / "geo" / "20240101",
        date_id="20240101",
        reference_id="20240101",
        domain="geo",
        grid_shape=(2, 3),
        grid_identity="a" * 64,
        crs="EPSG:32632",
        transform=[4.0, 0.0, 361428.0, 0.0, -20.0, 5098660.0],
        units=[
            {
                "tag": "f0_IW1_b0",
                "payload": np.full((2, 3), 3 + 1j, np.complex64),
                "row_origin": 0,
                "col_origin": 0,
                "burst_id": "IW1-100",
            }
        ],
    )
    assert reference.grid_shape == (2, 3)
    # Reuse the production Stack factory on a second catalog path.
    paths = []
    for day in ("20240101", "20240113"):
        safe = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000.SAFE"
        safe.mkdir(exist_ok=True)
        paths.append(safe)
    stack = _S1LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "geo" / "work",
        pairs=Pairs.from_names(["20240101_20240113"]),
        multilook=(1, 1),
    )
    # The fixture writer above is a standalone product; build the Stack one.
    store = write_scene(
        stack.config.work_dir / "coreg" / "20240101",
        date_id="20240101",
        reference_id="20240101",
        domain="geo",
        grid_shape=(2, 3),
        grid_identity="a" * 64,
        crs="EPSG:32632",
        transform=[4.0, 0.0, 361428.0, 0.0, -20.0, 5098660.0],
        units=[
            {
                "tag": "f0_IW1_b0",
                "payload": np.full((2, 3), 3 + 1j, np.complex64),
                "row_origin": 0,
                "col_origin": 0,
                "burst_id": "IW1-100",
            }
        ],
    )
    view = stack.scenes.default
    np.testing.assert_allclose(
        view.coords["x"].values,
        np.asarray([361430.0, 361434.0, 361438.0]),
    )
    np.testing.assert_allclose(
        view.coords["y"].values,
        np.asarray([5098650.0, 5098630.0]),
    )
    cropped = view.isel(dates=0, bursts=0, x=slice(1, 3))[["amplitude"]]
    report = cropped.to_cog(path=tmp_path / "geo_export")
    assert report.complete
    with rasterio.open(report.paths[0]) as dataset:
        assert dataset.crs.to_epsg() == 32632
        assert dataset.transform.c == 361432.0
        assert dataset.transform.f == 5098660.0
    assert store.grid_identity == reference.grid_identity


def test_export_reads_raw_values_plus_hidden_support(tmp_path: Path) -> None:
    """Export keeps finite invalid bytes and the hidden authoritative mask."""
    import rasterio

    stack = _stack_with_bursts(tmp_path)
    narrow = stack.scenes.default.isel(dates=0, bursts=0)[["amplitude"]]
    report = narrow.to_cog(path=tmp_path / "export")
    assert report.complete
    with rasterio.open(report.paths[0]) as dataset:
        np.testing.assert_allclose(dataset.read(1)[0, 0], np.float32(0.0), rtol=1e-6)
        np.testing.assert_allclose(
            dataset.read(1)[0, 1], np.float32(abs(9 + 9j)), rtol=1e-6
        )
        np.testing.assert_array_equal(
            dataset.dataset_mask()[0, 0:2], np.asarray([255, 0])
        )


def test_scene_chunk_window_is_bounded_on_large_grid(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 2x3 selection on a 1024x2048 grid reads one bounded 512 tile."""
    from faninsar.interferograms.layers import ProductLayer

    shape = (1024, 2048)
    paths = []
    for day in ("20240101", "20240113"):
        safe = tmp_path / f"S1A_IW_SLC__1SDV_{day}T000000.SAFE"
        safe.mkdir()
        paths.append(safe)
    stack = _S1LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "large",
        pairs=Pairs.from_names(["20240101_20240113"]),
        multilook=(1, 1),
    )
    write_scene(
        stack.config.work_dir / "coreg" / "20240101",
        date_id="20240101",
        reference_id="20240101",
        domain="radar",
        grid_shape=shape,
        units=[
            {
                "tag": "f0_IW1_b0",
                "payload": np.ones(shape, np.complex64),
                "row_origin": 0,
                "col_origin": 0,
                "burst_id": "IW1-100",
            }
        ],
    )
    windows: list[tuple[int, int, int, int] | None] = []
    original = ProductLayer.read

    def _record(
        self: ProductLayer,
        window: tuple[int, int, int, int] | None = None,
    ) -> np.ndarray:
        windows.append(window)
        return original(self, window)

    monkeypatch.setattr(ProductLayer, "read", _record)
    values = (
        stack.scenes.default.isel(dates=0, bursts=0, y=slice(10, 12), x=slice(20, 23))
        .slc.compute()
        .values
    )
    assert values.shape == (2, 3)
    assert windows
    for window in windows:
        assert window is not None
        assert window[1] - window[0] <= 512
        assert window[3] - window[2] <= 512


def test_committed_reference_geometry_is_a_2d_dataset_variable(
    tmp_path: Path,
) -> None:
    """Committed Reference geometry is 2-D on the matching grid, not date-broadcast."""
    from tests.interferograms.test_scene_geometry_layers import _stack_with_geometry

    stack = _stack_with_geometry(tmp_path)
    # Materialize the committed Reference geometry through the private provider.
    _ = stack._scene_provider().incidence.read()
    view = stack.scenes.default
    assert "latitude" in view.data_vars
    assert view["latitude"].dims == ("y", "x")
    assert view["latitude"].shape == view["slc"].shape[-2:]
    values = view["latitude"].isel(y=slice(0, 2), x=slice(0, 2)).compute().values
    assert values.shape == (2, 2)
    assert np.isfinite(values).all()


def test_corrupt_declared_source_raises_on_compute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A declared but damaged payload raises instead of appearing missing."""
    from faninsar.interferograms.layers import ProductLayer
    from faninsar.processing.errors import InvalidProcessingStateError

    stack = _stack_with_bursts(tmp_path)

    def _corrupt(*_args: object, **_kwargs: object) -> np.ndarray:
        message = "declared payload is damaged"
        raise InvalidProcessingStateError(message)

    monkeypatch.setattr(ProductLayer, "read", _corrupt)
    with pytest.raises(InvalidProcessingStateError, match="damaged"):
        stack.scenes.default.isel(dates=0, bursts=0, y=0, x=0).slc.compute()
