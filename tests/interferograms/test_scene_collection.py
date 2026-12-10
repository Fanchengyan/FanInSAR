"""Public indexed scene Dataset and private StackSceneCollection tests."""

from __future__ import annotations

import json
from html import escape
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from faninsar.interferograms.readers.stack import StackSceneCollection
from faninsar.io.storage.scene_store import CoregisteredSceneStore, SceneLayers
from faninsar.processing.errors import InvalidProcessingStateError
from tests.support.local_stack import LocalStack

if TYPE_CHECKING:
    from pathlib import Path


class _MissionLocalStack(LocalStack):
    """Fixture Stack that explicitly declares its Sentinel-1 scene vocabulary."""

    _sensor_registry_key = "sentinel1"


def _stack_with_scenes(tmp_path: Path, *, mission: bool = True) -> LocalStack:
    """Build a two-date Stack with committed scene products."""
    from faninsar import Pairs

    dates = ("20240101", "20240113", "20240125")
    paths = []
    for date_id in dates:
        path = tmp_path / f"S1A_IW_SLC__1SDV_{date_id}T000000.SAFE"
        path.mkdir()
        paths.append(path)
    stack_cls = _MissionLocalStack if mission else LocalStack
    stack = stack_cls.from_paths(
        paths,
        work_dir=tmp_path / "out",
        pairs=Pairs.from_names(["20240101_20240113", "20240113_20240125"]),
        multilook=(1, 1),
    )

    def units() -> list[dict[str, object]]:
        # Two bursts side by side: union bbox (8, 16) == declared grid.
        return [
            {
                "tag": "f0_IW1_b0",
                "payload": np.ones((8, 8), np.complex64),
                "row_origin": 0,
                "col_origin": 0,
            },
            {
                "tag": "f0_IW2_b0",
                "payload": np.ones((8, 8), np.complex64),
                "row_origin": 0,
                "col_origin": 8,
            },
        ]

    from faninsar.io.storage.scene_store import write_scene
    from tests.support.scene_stores import coreg_dir

    reference_root = coreg_dir(stack.config.work_dir, stack.reference)
    reference = write_scene(
        reference_root,
        date_id=stack.reference,
        reference_id=stack.reference,
        domain="radar",
        units=units(),
        grid_shape=(8, 16),
    )
    for date_id in dates:
        if date_id == stack.reference:
            continue
        write_scene(
            coreg_dir(stack.config.work_dir, date_id),
            date_id=date_id,
            reference_id=stack.reference,
            domain="radar",
            units=units(),
            grid_shape=(8, 16),
            inputs={"reference": reference.write_id},
        )
    return stack


def _raw_scenes(stack: LocalStack) -> StackSceneCollection:
    """Return the complete private scene provider, not the public Dataset view."""
    return stack._scene_provider()


def _date_labels(view: xr.Dataset) -> list[str]:
    """Return canonical YYYYMMDD labels of one public dates coordinate."""
    values = np.atleast_1d(np.asarray(view.coords["dates"].values))
    return [np.datetime_as_string(value, unit="D").replace("-", "") for value in values]


def test_scenes_returns_indexed_dataset_with_scientific_variables(
    tmp_path: Path,
) -> None:
    """Public scenes is a Dataset view whose data_vars are science names."""
    stack = _stack_with_scenes(tmp_path)
    scenes = stack.scenes.default
    assert isinstance(scenes, xr.Dataset)
    assert list(scenes.data_vars) == [
        "slc",
        "amplitude",
        "intensity",
        "phase",
    ]
    assert "valid_region" in scenes.coords
    assert "dates" in scenes.sizes
    assert scenes.sizes["dates"] == 3
    assert "bursts" not in scenes.sizes
    assert "20240101" not in scenes.data_vars
    assert "20240113" not in scenes.data_vars
    slc = scenes["slc"]
    assert isinstance(slc, xr.DataArray)
    assert slc.dims[0] == "dates"
    assert not hasattr(slc, "read")
    assert callable(slc.fis.geocode)
    assert callable(slc.fis.to_cog)
    assert not hasattr(slc, "plotdomain")
    selected = scenes[["slc", "amplitude"]]
    assert isinstance(selected, xr.Dataset)
    assert list(selected.data_vars) == ["slc", "amplitude"]
    with pytest.raises((KeyError, TypeError)):
        scenes["20240113"]


@pytest.mark.parametrize("keep_mask", [True, False])
def test_public_scene_reads_optional_support(tmp_path: Path, keep_mask: bool) -> None:
    """Public scene views preserve zero and use stored support when present."""
    stack = _stack_with_scenes(tmp_path)
    import zarr

    from tests.support.scene_stores import coreg_dir

    root = coreg_dir(stack.config.work_dir, stack.reference)
    item_path = root / "item.json"
    item = json.loads(item_path.read_text(encoding="utf-8"))
    tag = "f0_IW1_b0"
    array = zarr.open(str(root / item["assets"][tag]["href"]), mode="r+")
    array[0, 0] = 0j
    array[0, 1] = 7 + 3j
    mask = zarr.open(str(root / item["assets"][f"{tag}.valid"]["href"]), mode="r+")
    mask[0, 1] = False
    if not keep_mask:
        del item["assets"][f"{tag}.valid"]
    item_path.write_text(json.dumps(item), encoding="utf-8")

    scene = stack.scenes.default.sel(dates=stack.reference)
    slc = np.asarray(scene["slc"].values)
    assert ("valid_region" in scene.coords) == keep_mask
    support = np.asarray(scene["slc"]._faninsar_support.values)
    assert slc[0, 0] == 0j
    assert support[0, 0]
    assert support[0, 1] == (not keep_mask)
    if keep_mask:
        assert np.isnan(slc[0, 1])
    else:
        assert slc[0, 1] == 7 + 3j

    viewer = stack.scenes.default.explore(variable="phase", ref_points=None)
    try:
        assert viewer.model.variable == "phase"
    finally:
        viewer.close()


def test_scenes_date_coordinate_and_reference(tmp_path: Path) -> None:
    """Dates live on the dates axis; reference is the registration coordinate."""
    stack = _stack_with_scenes(tmp_path)
    scenes = stack.scenes.default
    assert _date_labels(scenes) == ["20240101", "20240113", "20240125"]
    assert "reference" not in scenes.attrs
    assert scenes.coords["reference"].values == np.datetime64("2024-01-01", "ns")


def test_scenes_sel_date_list_and_slice(tmp_path: Path) -> None:
    """sel(dates=) narrows the view by list or date slice and keeps the family."""
    stack = _stack_with_scenes(tmp_path)
    scenes = stack.scenes.default

    view = scenes.sel(dates=["2024-01-13", "2024-01-25"])
    assert isinstance(view, xr.Dataset)
    assert "dates" in view.sizes
    assert view.sizes["dates"] == 2
    assert _date_labels(view) == ["20240113", "20240125"]
    assert _date_labels(scenes) == ["20240101", "20240113", "20240125"]

    sliced = scenes.sel(dates=slice("2024-01-10", "2024-12-31"))
    assert _date_labels(sliced) == ["20240113", "20240125"]
    open_ended = scenes.sel(dates=slice("2024-01-10", None))
    assert _date_labels(open_ended) == ["20240113", "20240125"]


def test_scenes_sel_scalar_drops_date_axis(tmp_path: Path) -> None:
    """A scalar date drops the axis; a one-element list keeps it."""
    stack = _stack_with_scenes(tmp_path)
    scenes = stack.scenes.default

    selected = scenes.sel(dates="20240113")
    listed = scenes.sel(dates=["20240113"])

    assert isinstance(selected, xr.Dataset)
    assert "dates" not in selected.sizes
    assert selected.coords["dates"].values == np.datetime64("2024-01-13", "ns")
    assert isinstance(listed, xr.Dataset)
    assert listed.sizes["dates"] == 1
    assert _date_labels(listed) == ["20240113"]
    assert isinstance(selected["slc"], xr.DataArray)


def test_scenes_sel_rejects_invalid_args(tmp_path: Path) -> None:
    """Sel() rejects unknown dates, empty slices, and retired singular aliases."""
    stack = _stack_with_scenes(tmp_path)
    scenes = stack.scenes.default

    with pytest.raises(
        (KeyError, ValueError, InvalidProcessingStateError), match="dates"
    ):
        scenes.sel(date="20240113")
    with pytest.raises(KeyError):
        scenes.sel(dates="20250101")
    with pytest.raises(KeyError):
        scenes.sel(dates=["20250101"])
    empty = scenes.sel(dates=slice("2030-01-01", "2030-12-31"))
    assert empty.sizes["dates"] == 0
    with pytest.raises((KeyError, TypeError, ValueError)):
        scenes.sel(dates=123)


def test_scenes_repr_and_html_name_data_variables_not_raster_layers(
    tmp_path: Path,
) -> None:
    """Repr/HTML describe scientific variables on a date axis, never Raster layers."""
    stack = _stack_with_scenes(tmp_path)
    scenes = stack.scenes.default
    text = repr(scenes)
    assert "<faninsar.RadarSceneDataset>" in text
    assert "Data variables:" in text
    with xr.set_options(display_default_indexes=True):
        html = scenes._repr_html_()
    for section in (
        "Dimensions",
        "Coordinates",
        "Data variables",
        "Indexes",
        "Attributes",
    ):
        assert section in html
    assert "Raster layers" not in html
    assert "slc" in html
    assert "amplitude" in html
    assert "2024-01-01" in html
    assert "2024-01-13" in html


def test_scene_metadata_display_does_not_read_or_materialize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Public repr/HTML never read a raster or materialize Reference geometry."""
    from faninsar.interferograms.layers import ProductLayer

    stack = _stack_with_scenes(tmp_path)
    scenes = stack.scenes.default

    def explode(*_args: object, **_kwargs: object) -> None:
        msg = "metadata display must not read samples"
        raise AssertionError(msg)

    monkeypatch.setattr(ProductLayer, "read", explode)
    monkeypatch.setattr(CoregisteredSceneStore, "read", explode)
    monkeypatch.setattr(CoregisteredSceneStore, "read_valid_mask", explode)
    text = repr(scenes)
    with xr.set_options(display_default_indexes=True):
        html = scenes._repr_html_()
    assert "<faninsar.RadarSceneDataset>" in text
    assert "Data variables" in html
    assert "Indexes" in html
    assert "Attributes" in html
    assert "Raster layers" not in html
    assert "2024-01-01" in html
    assert "latitude" not in scenes.data_vars
    assert "los_east" not in scenes.data_vars


def test_unknown_mission_public_view_is_collapsed_mosaic(tmp_path: Path) -> None:
    """Without a bound mission, public scenes do not fabricate a burst axis."""
    stack = _stack_with_scenes(tmp_path, mission=False)
    scenes = stack.scenes.default
    assert isinstance(scenes, xr.Dataset)
    assert "bursts" not in scenes.sizes
    assert list(scenes.data_vars) == [
        "slc",
        "amplitude",
        "intensity",
        "phase",
    ]


def test_raw_scenes_returns_collection_and_scalar_read_view(tmp_path: Path) -> None:
    """The private provider still returns date-keyed SceneLayers."""
    stack = _stack_with_scenes(tmp_path)
    scenes = _raw_scenes(stack)
    assert isinstance(scenes, StackSceneCollection)
    view = scenes["20240113"]
    assert isinstance(view, SceneLayers)
    assert isinstance(view.store, CoregisteredSceneStore)
    assert view._session is stack
    assert view.slc._session is stack


def test_raw_scenes_getitem_acquisition_index(tmp_path: Path) -> None:
    """An Acquisition index returns per-date SceneLayers keyed on dates."""
    import pandas as pd

    from faninsar.core.acquisition import Acquisition

    stack = _stack_with_scenes(tmp_path)
    index = Acquisition(pd.DatetimeIndex(["2024-01-01", "2024-01-13"]))
    out = _raw_scenes(stack)[index]
    assert set(out) == {"20240101", "20240113"}
    for view in out.values():
        assert isinstance(view, SceneLayers)
        assert view._session is stack


def test_raw_scenes_acquisitions_and_reference(tmp_path: Path) -> None:
    """The private acquisitions index and reference property describe the view."""
    import pandas as pd

    stack = _stack_with_scenes(tmp_path)
    scenes = _raw_scenes(stack)
    expected = pd.DatetimeIndex(["2024-01-01", "2024-01-13", "2024-01-25"])
    pd.testing.assert_index_equal(pd.DatetimeIndex(scenes.acquisitions), expected)
    assert scenes.reference == stack.reference
    assert scenes.dates == ["20240101", "20240113", "20240125"]


def test_raw_scenes_sel_dates_list_and_slice(tmp_path: Path) -> None:
    """Private sel(dates=) narrows the view by list or date slice."""
    stack = _stack_with_scenes(tmp_path)
    scenes = _raw_scenes(stack)

    view = scenes.sel(dates=["2024-01-13", "2024-01-25"])
    assert isinstance(view, StackSceneCollection)
    assert view.dates == ["20240113", "20240125"]
    assert scenes.dates == ["20240101", "20240113", "20240125"]

    sliced = scenes.sel(dates=slice("2024-01-10", "2024-12-31"))
    assert sliced.dates == ["20240113", "20240125"]
    open_ended = scenes.sel(dates=slice("2024-01-10", None))
    assert open_ended.dates == ["20240113", "20240125"]


def test_raw_scenes_sel_scalar_agrees_with_subscript(tmp_path: Path) -> None:
    """Private sel(dates=scalar) and scenes[date] are the same request and type."""
    stack = _stack_with_scenes(tmp_path)
    scenes = _raw_scenes(stack)

    selected = scenes.sel(dates="20240113")
    subscripted = scenes["20240113"]

    assert isinstance(selected, SceneLayers)
    assert type(selected) is type(subscripted)
    assert selected.store.date_id == subscripted.store.date_id
    assert selected.store.write_id == subscripted.store.write_id
    assert selected.slc.extent == subscripted.slc.extent


def test_raw_scenes_sel_rejects_invalid_args(tmp_path: Path) -> None:
    """Private sel() rejects empty, unknown, and malformed selectors."""
    stack = _stack_with_scenes(tmp_path)
    scenes = _raw_scenes(stack)

    with pytest.raises(TypeError, match="dates"):
        scenes.sel()
    with pytest.raises(KeyError):
        scenes.sel(dates="20250101")
    with pytest.raises(KeyError, match="not committed"):
        scenes.sel(dates=["20250101"])
    with pytest.raises(ValueError, match="empty"):
        scenes.sel(dates=slice("2030-01-01", "2030-12-31"))
    with pytest.raises(TypeError, match="dates must be"):
        scenes.sel(dates=123)


def test_raw_scenes_mapping_retrieval_exits_return_read_views(tmp_path: Path) -> None:
    """Private values/items/get/list-subscript keep the same view vocabulary."""
    stack = _stack_with_scenes(tmp_path)
    scenes = _raw_scenes(stack)

    stores = scenes[["2024-01-13", "2024-01-25"]]
    assert set(stores) == {"20240113", "20240125"}
    for view in stores.values():
        assert isinstance(view, SceneLayers)

    for view in scenes.values():
        assert isinstance(view, SceneLayers)
    for date, view in scenes.items():
        assert date in scenes.dates
        assert isinstance(view, SceneLayers)

    got = scenes.get("20240113")
    assert isinstance(got, SceneLayers)
    assert got.store.date_id == "20240113"
    assert scenes.get("20250101") is None
    assert scenes.sel(dates="20240113").store is not None

    assert isinstance(scenes.reference, str)
    assert scenes.reference == stack.reference


def test_raw_scenes_getitem_acquisition_record(tmp_path: Path) -> None:
    """A record-shaped Acquisition returns the bound read view."""
    import pandas as pd

    from faninsar.core.acquisition import Acquisition
    from faninsar.interferograms.products import AcquisitionKey

    stack = _stack_with_scenes(tmp_path)
    key = AcquisitionKey(
        acquisition_id="20240113",
        frame="f0",
        swath="IW1",
        channel="slc",
        polarization="VV",
    )
    record = Acquisition(key, pd.Timestamp("2024-01-13"))
    view = _raw_scenes(stack)[record]
    assert isinstance(view, SceneLayers)
    assert view.store.date_id == "20240113"
    assert view._session is stack


def test_raw_scene_view_exposes_xarray_style_metadata(tmp_path: Path) -> None:
    """Private dims/sizes/coords/indexes/attrs are genuine and detached."""
    import pandas as pd

    stack = _stack_with_scenes(tmp_path)
    view = _raw_scenes(stack)["20240113"]

    assert dict(view.dims) == {"unit": 2, "y": 8, "x": 16}
    assert dict(view.sizes) == dict(view.dims)
    with pytest.raises(TypeError):
        view.dims["unit"] = 99  # type: ignore[index]

    assert tuple(view.coords["unit"].values) == ("f0_IW1_b0", "f0_IW2_b0")
    assert view.coords["date"].values.item() == "20240113"
    assert tuple(view.coords["swath"].values) == ("IW1", "IW2")
    unit_index = view.indexes["unit"]
    assert isinstance(unit_index, pd.Index)
    assert list(unit_index) == ["f0_IW1_b0", "f0_IW2_b0"]
    assert "swath" not in view.indexes

    attrs = view.attrs
    assert attrs["mission"] == "sentinel1"
    assert attrs["domain"] == "radar"
    assert attrs["date"] == "20240113"
    assert attrs["reference"] == "20240101"
    assert attrs["common_grid_shape"] == (8, 16)
    assert attrs["source_write_id"] == view.store.write_id
    assert attrs["aliases"] == ("bursts", "swaths")
    attrs["date"] = "changed"
    assert view.attrs["date"] == "20240113"


def test_raw_scene_layers_list_is_a_flat_name_list(tmp_path: Path) -> None:
    """Private layer discovery is a list of names, never a navigation hop."""
    stack = _stack_with_scenes(tmp_path)
    view = _raw_scenes(stack)["20240113"]

    assert isinstance(view.layers, list)
    assert view.layers == ["amplitude", "intensity", "phase", "slc"]


def test_raw_scene_reference_lists_only_committed_geometry(tmp_path: Path) -> None:
    """Uncommitted geometry is not advertised as available data."""
    stack = _stack_with_scenes(tmp_path)
    reference = _raw_scenes(stack)[stack.reference]
    assert "latitude" not in reference.layers
    assert "los_east" not in reference.layers
    html = reference._repr_html_()
    assert "Dimensions without coordinates: y, x" in html


def test_raw_scene_view_selection_uses_unit_and_mission_aliases(tmp_path: Path) -> None:
    """unit= is canonical; bursts= aliases units; swaths= intersects."""
    stack = _stack_with_scenes(tmp_path)
    view = _raw_scenes(stack)["20240113"]

    canonical = view.sel(unit="f0_IW1_b0")
    assert canonical.unit_tags == ("f0_IW1_b0",)
    aliased = view.sel(bursts=("f0_IW2_b0",))
    assert aliased.unit_tags == ("f0_IW2_b0",)
    burst_chars = view.sel(unit="f0_IW1_b0")
    assert burst_chars.unit_tags == ("f0_IW1_b0",)

    swath = view.sel(swaths=("IW1",))
    assert swath.unit_tags == ("f0_IW1_b0",)
    intersection = view.sel(units=("f0_IW1_b0", "f0_IW2_b0"), swaths=("IW2",))
    assert intersection.unit_tags == ("f0_IW2_b0",)

    with pytest.raises(InvalidProcessingStateError, match="unknown scene selector"):
        view.sel(tiles=("x",))
    with pytest.raises(InvalidProcessingStateError, match="cannot be combined"):
        view.sel(units=("f0_IW1_b0",), bursts=("f0_IW2_b0",))
    with pytest.raises(InvalidProcessingStateError, match="not in this view"):
        view.sel(unit=("nope",))
    with pytest.raises(
        InvalidProcessingStateError, match="requires at least one selector"
    ):
        view.sel()


def test_raw_unknown_mission_stays_neutral(tmp_path: Path) -> None:
    """S1-looking tags are not inferred as a mission vocabulary."""
    stack = _stack_with_scenes(tmp_path, mission=False)
    view = _raw_scenes(stack)["20240113"]
    assert view.mission is None
    assert view.unit_kind == "unit"
    assert view.attrs["aliases"] == ()
    assert view.swaths == ()
    with pytest.raises(InvalidProcessingStateError, match="unknown scene selector"):
        view.sel(bursts=("f0_IW1_b0",))
    narrowed = view.sel(units=("f0_IW1_b0",))
    assert narrowed.unit_tags == ("f0_IW1_b0",)


def test_raw_scene_metadata_display_does_not_read_or_materialize(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Private repr/HTML never read a raster or materialize Reference geometry."""
    stack = _stack_with_scenes(tmp_path)
    view = _raw_scenes(stack)[stack.reference]

    def explode(*_args: object, **_kwargs: object) -> None:
        msg = "metadata display must not read samples"
        raise AssertionError(msg)

    monkeypatch.setattr(CoregisteredSceneStore, "read", explode)
    monkeypatch.setattr(CoregisteredSceneStore, "read_valid_mask", explode)
    before = sorted(path.name for path in view.store.root.iterdir())
    text = repr(view)
    html = view._repr_html_()
    assert "Raster layers" in html
    assert "Indexes" in html
    assert "xr-var-dtype'>bbox" in html
    height, width = view._layer_shape("slc")
    assert f"xr-var-dims'>(y: {height}, x: {width})" in html
    assert "<span>slc</span>" in html
    assert view.store.date_id in html
    with xr.set_options(display_style="text"):
        assert view._repr_html_() == f"<pre>{escape(text)}</pre>"
    after = sorted(path.name for path in view.store.root.iterdir())
    assert "SceneLayers" in text
    assert "latitude" not in view.layers
    assert before == after


def test_raw_scenes_getitem_str_binds_geocode(tmp_path: Path) -> None:
    """A str date returns a view bound to the geocode session."""
    stack = _stack_with_scenes(tmp_path)
    view = _raw_scenes(stack)["20240113"]
    assert view.slc._session is stack
    assert view.slc.extent == (8, 16)  # union bbox of both bursts
    assert view.slc.values.shape == (8, 16)


def test_unbound_store_layers_geocode_raises(tmp_path: Path) -> None:
    """An unbound store's layers raise on geocode()."""
    stack = _stack_with_scenes(tmp_path)
    store = CoregisteredSceneStore.open(stack.config.work_dir / "coreg" / "20240113")
    layer = store.layers.slc
    assert layer._session is None
    with pytest.raises(
        InvalidProcessingStateError, match="not bound to a Stack session"
    ):
        layer.geocode()


def test_raw_scene_layer_extent_and_origin(tmp_path: Path) -> None:
    """sel(bursts=) narrows the layer extent to the union bbox."""
    stack = _stack_with_scenes(tmp_path)
    sel = _raw_scenes(stack)["20240113"].sel(bursts=("f0_IW1_b0",))
    assert sel.slc.extent == (8, 8)
    assert sel.slc.origin == (0, 0)
    assert sel.slc.values.shape == (8, 8)


def test_store_owns_complete_inventory_and_view_owns_selection(
    tmp_path: Path,
) -> None:
    """A product names the whole acquisition; only the view can narrow."""
    stack = _stack_with_scenes(tmp_path)
    view = _raw_scenes(stack)["20240113"]
    store = view.store
    everything = tuple(unit.tag for unit in store.units)

    assert everything
    assert type(store.units[0]).__name__ == "SceneUnit"
    assert view.unit_tags == everything
    narrowed = view.sel(units=(everything[0],))
    assert narrowed.unit_tags == (everything[0],)
    assert view.unit_tags == everything, "narrowing must not touch the product"
    assert tuple(unit.tag for unit in store.units) == everything
    assert narrowed.store is store

    assert not hasattr(store, "select_units")
    assert not hasattr(store, "sel")

    assert narrowed.store.write_id == store.write_id
    assert narrowed.store.date_id == store.date_id


def test_store_and_view_keep_their_own_responsibilities(tmp_path: Path) -> None:
    """The view is an immutable selection over one complete committed store."""
    from faninsar.io.storage.scene_store import CoregisteredSceneStore, SceneLayers

    stack = _stack_with_scenes(tmp_path)
    view = _raw_scenes(stack)["20240113"]
    store = view.store

    assert isinstance(store, CoregisteredSceneStore)
    assert isinstance(view, SceneLayers)
    assert view.root == store.root
    assert view.date_id == store.date_id
    assert view.domain == store.domain
    assert view.crs == store.crs
    assert view.store is store
    assert not hasattr(store, "select_units")
    assert not hasattr(store, "sel")
    assert not hasattr(store, "export_cog")
    assert not hasattr(view, "export_cog")

    narrowed = view.sel(unit="f0_IW1_b0")
    assert narrowed.unit_tags == ("f0_IW1_b0",)
    assert view.unit_tags == ("f0_IW1_b0", "f0_IW2_b0")
    assert tuple(unit.tag for unit in store.units) == view.unit_tags
    assert narrow_dims(narrowed) != narrow_dims(view)


def narrow_dims(view: SceneLayers) -> tuple[int, int]:
    """Return the selected view's y/x frame sizes."""
    return (view.sizes["y"], view.sizes["x"])
