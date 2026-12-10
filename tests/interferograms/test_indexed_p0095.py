"""P0095 plural axes, truthful metadata, provenance, and typed acquisitions."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from faninsar import Pairs
from faninsar.core.acquisition import Acquisition, AcquisitionRecord, Acquisitions
from faninsar.interferograms.products import AcquisitionKey
from faninsar.interferograms.readers._indexed import InSARDataArray
from faninsar.io.storage.ifg_store import InterferogramArtifactStore, ifg_artifact_dir
from faninsar.io.storage.scene_store import write_scene
from faninsar.processing.errors import InvalidProcessingStateError
from faninsar.stack import StackConfig
from faninsar.stack.catalog import SceneCatalog
from tests.interferograms.test_indexed_collections import (
    _S1LocalStack,
    _stack_with_bursts,
)
from tests.stack.test_indexed_stack import _stack_with_ifg
from tests.support.local_stack import LocalStack

if TYPE_CHECKING:
    from pathlib import Path


class _NisarLocalStack(LocalStack):
    """Fixture Stack bound to the NISAR adapter without committed mission headers."""

    _sensor_registry_key = "nisar"


def _record(acquisition_id: str, day: str, hour: int = 0) -> AcquisitionRecord:
    """Return one timezone-aware physical acquisition record."""
    year, month, day_n = int(day[:4]), int(day[4:6]), int(day[6:8])
    return AcquisitionRecord(
        AcquisitionKey(acquisition_id, "f0", "IW1", "slc", "VV"),
        datetime(year, month, day_n, hour, tzinfo=UTC),
    )


def _stack_with_physical_acquisitions(
    tmp_path: Path,
    records: Acquisitions,
) -> _S1LocalStack:
    """Build a two-date burst Stack whose resolved inputs pin physical records."""
    dates = ("20240101", "20240113")
    paths = []
    for date_id in dates:
        path = tmp_path / f"S1A_IW_SLC__1SDV_{date_id}T000000.SAFE"
        path.mkdir()
        paths.append(path)
    stack = _S1LocalStack(
        catalog=SceneCatalog.from_paths(paths),
        config=StackConfig(
            work_dir=tmp_path / "physical",
            multilook=(1, 1),
            device="cpu",
        ),
        pairs=Pairs.from_names(["20240101_20240113"]),
        misreg_pairs=Pairs.from_names([]),
        reference="20240101",
        acquisitions=records,
    )

    def units(base: complex) -> list[dict[str, object]]:
        return [
            {
                "tag": "f0_IW1_b0",
                "payload": np.full((4, 3), base, dtype=np.complex64),
                "row_origin": 0,
                "col_origin": 0,
                "burst_id": "IW1-100",
            },
            {
                "tag": "f0_IW2_b0",
                "payload": np.full((4, 3), base + 1, dtype=np.complex64),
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
        units=units(1 + 2j),
    )
    write_scene(
        stack.config.work_dir / "coreg" / "20240113",
        date_id="20240113",
        reference_id="20240101",
        domain="radar",
        grid_shape=(4, 6),
        units=units(5 + 6j),
        inputs={"reference": reference.write_id},
    )
    return stack


def test_public_axes_are_plural_and_singular_aliases_are_rejected(
    tmp_path: Path,
) -> None:
    """Public dims, coords, sel, isel, and to_xarray use dates/pairs/bursts only."""
    scenes = _stack_with_bursts(tmp_path).scenes.default
    assert dict(scenes.dims) == {"dates": 2, "bursts": 2, "y": 4, "x": 6}
    assert "date" not in scenes.dims
    assert "burst" not in scenes.dims
    assert "dates" in scenes.coords
    assert "bursts" in scenes.indexes
    assert scenes.indexes["bursts"].names == ["bursts"]
    dataset = scenes.to_xarray()
    assert "dates" in dataset.dims
    assert "date" not in dataset.dims
    scalar = scenes.sel(dates=np.datetime64("2024-01-13"))
    assert "dates" not in scalar.dims
    listed = scenes.sel(
        dates=[np.datetime64("2024-01-13"), np.datetime64("2024-01-01")]
    )
    assert listed.sizes["dates"] == 2
    dropped = scenes.sel(dates=np.datetime64("2024-01-13"), drop=True)
    assert "dates" not in dropped.dims
    assert "dates" not in dropped.coords
    reduced = scenes.isel(bursts=scenes.subswath == "IW1")
    assert reduced.sizes["bursts"] == 1
    empty = scenes.sel(dates=slice("2030-01-01", "2030-12-31"))
    assert empty.sizes["dates"] == 0
    with pytest.raises(
        (KeyError, ValueError, InvalidProcessingStateError), match="dates"
    ):
        scenes.sel(date=np.datetime64("2024-01-13"))
    with pytest.raises(
        (KeyError, ValueError, InvalidProcessingStateError), match="bursts"
    ):
        scenes.sel(burst=[("IW1", "IW1-100")])
    with pytest.raises((KeyError, ValueError)):
        dataset.sel(date=np.datetime64("2024-01-13"))

    ifg_root = tmp_path / "ifg"
    ifg_root.mkdir()
    ifgs = _stack_with_ifg(ifg_root).interferograms.default
    assert "pairs" in ifgs.dims
    assert "pair" not in ifgs.dims
    assert ifgs.sel(pairs="20240101_20240113").dims == {"y": 12, "x": 16}
    with pytest.raises(
        (KeyError, ValueError, InvalidProcessingStateError), match="pairs"
    ):
        ifgs.sel(pair="20240101_20240113")


def test_getattr_forwards_data_vars_and_coords_but_keeps_methods(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Attribute access returns managed arrays; method names stay methods."""
    from faninsar.interferograms.layers import ProductLayer

    view = _stack_with_bursts(tmp_path).scenes.default

    def _forbidden(*_args: object, **_kwargs: object) -> object:
        message = "typed metadata access must not read a raster"
        raise AssertionError(message)

    monkeypatch.setattr(ProductLayer, "read", _forbidden)
    assert isinstance(view.slc, xr.DataArray)
    assert isinstance(view.dates, xr.DataArray)
    assert isinstance(view.bursts, xr.DataArray)
    assert callable(view.available)
    assert isinstance(view.available(), xr.DataArray)
    assert isinstance(view.reference, xr.DataArray)
    assert isinstance(view.dates, InSARDataArray)
    native = view.to_xarray()
    assert type(native.dates) is xr.DataArray
    xr.testing.assert_equal(view.dates.to_xarray(), native.dates)
    np.testing.assert_array_equal(
        native.dates.values,
        np.array(["2024-01-01", "2024-01-13"], dtype="datetime64[ns]"),
    )
    assert view.sel(dates=native.dates.values[1]).dates.values == native.dates.values[1]
    assert not isinstance(view.dates, Acquisition)
    assert not isinstance(view.dates, Acquisitions)
    assert callable(view.merge_bursts)
    assert callable(view.sel)
    assert view[["amplitude", "phase"]].data_vars.keys() == {"amplitude", "phase"}
    with pytest.raises(AttributeError):
        _ = view.not_a_variable


def test_mission_uses_sensor_name_not_legacy_headers_or_filenames(
    tmp_path: Path,
) -> None:
    """Bound adapters supply Sensor.name; missing headers are not filename guesses."""
    stack = _stack_with_bursts(tmp_path)
    s1 = stack.scenes.default
    store = stack._scene_provider()["20240101"].store
    assert "faninsar:mission" not in store.properties
    assert s1.attrs["mission"] == "sentinel1"

    paths = []
    for date_id in ("20240101", "20240113"):
        path = tmp_path / "plain" / f"S1A_IW_SLC__1SDV_{date_id}T000000.SAFE"
        path.mkdir(parents=True)
        paths.append(path)
    plain = LocalStack.from_paths(
        paths,
        work_dir=tmp_path / "plain" / "out",
        pairs=Pairs.from_names(["20240101_20240113"]),
        multilook=(1, 1),
    )
    write_scene(
        plain.config.work_dir / "coreg" / "20240101",
        date_id="20240101",
        reference_id="20240101",
        domain="radar",
        grid_shape=(2, 2),
        units=[
            {
                "tag": "f0_IW1_b0",
                "payload": np.ones((2, 2), np.complex64),
                "row_origin": 0,
                "col_origin": 0,
            }
        ],
    )
    assert plain.scenes.default.attrs.get("mission") in {None, ""}

    nisar_paths = []
    for date_id in ("20240101", "20240113"):
        path = tmp_path / "nisar" / f"S1A_IW_SLC__1SDV_{date_id}T000000.SAFE"
        path.mkdir(parents=True)
        nisar_paths.append(path)
    nisar = _NisarLocalStack.from_paths(
        nisar_paths,
        work_dir=tmp_path / "nisar" / "out",
        pairs=Pairs.from_names(["20240101_20240113"]),
        multilook=(1, 1),
    )
    write_scene(
        nisar.config.work_dir / "coreg" / "20240101",
        date_id="20240101",
        reference_id="20240101",
        domain="radar",
        grid_shape=(2, 2),
        units=[
            {
                "tag": "f0_IW1_b0",
                "payload": np.ones((2, 2), np.complex64),
                "row_origin": 0,
                "col_origin": 0,
            }
        ],
    )
    assert nisar.scenes.default.attrs["mission"] == "nisar"


def test_reference_available_labels_and_hidden_source_coords(
    tmp_path: Path,
) -> None:
    """Reference stays a scalar coord, available is inventory, labels are readable."""
    view = _stack_with_bursts(tmp_path).scenes.default
    assert "reference" not in view.attrs
    assert "reference" in view.coords
    assert view.reference.values == np.datetime64("2024-01-01", "ns")
    assert view.coords["reference"].dims == ()
    assert "present" not in view.coords
    assert "available" not in view.coords
    assert view.available().dims == ("dates", "bursts")
    assert "source_write_id" not in view.coords
    assert "local_tag" not in view.coords
    assert view["amplitude"].attrs["long_name"] == "SLC amplitude"
    assert view["intensity"].attrs["long_name"] == "SLC intensity"
    assert view["phase"].attrs["long_name"] == "SLC phase"
    assert view["valid_region"].attrs["long_name"] == "Valid pixel mask"
    assert "valid_mask" not in view.variables


def test_provenance_is_detached_selection_aligned_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Provenance follows hidden bindings and never carries raster handles."""
    from faninsar.interferograms.layers import ProductLayer

    stack = _stack_with_bursts(tmp_path)
    view = stack.scenes.default
    write_ids = {
        date_id: stack._scene_provider()[date_id].store.write_id
        for date_id in ("20240101", "20240113")
    }

    def _forbidden(*_args: object, **_kwargs: object) -> object:
        message = "provenance access must not read a raster"
        raise AssertionError(message)

    monkeypatch.setattr(ProductLayer, "read", _forbidden)
    provenance = view.provenance
    assert isinstance(provenance, xr.Dataset)
    assert "source_write_id" in provenance
    assert "local_tag" in provenance
    assert set(provenance.dims) >= {"dates", "bursts"}
    assert provenance.sizes["dates"] == 2
    assert not hasattr(provenance, "to_cog")
    np.testing.assert_array_equal(
        provenance["source_write_id"].values,
        np.asarray(
            [
                [write_ids["20240101"], write_ids["20240101"]],
                [write_ids["20240113"], write_ids["20240113"]],
            ],
            dtype=object,
        ),
    )
    np.testing.assert_array_equal(
        provenance["local_tag"].values,
        np.asarray(
            [["f0_IW1_b0", "f0_IW2_b0"], ["f0_IW1_b0", "f0_IW2_b0"]],
            dtype=object,
        ),
    )
    mutated = np.asarray(provenance["source_write_id"].values)
    mutated[0, 0] = "mutated-write-id"
    reread = view.provenance
    assert reread["source_write_id"].values[0, 0] == write_ids["20240101"]
    np.testing.assert_array_equal(
        reread["local_tag"].values, provenance["local_tag"].values
    )

    dropped = view.sel(dates=np.datetime64("2024-01-13"), drop=True)
    assert "dates" not in dropped.dims
    dropped_prov = dropped.provenance
    assert "dates" in dropped_prov.coords or "dates" in dropped_prov.dims
    date_labels = np.atleast_1d(np.asarray(dropped_prov.coords["dates"].values))
    assert date_labels.size == 1
    assert np.datetime_as_string(date_labels[0], unit="D") == "2024-01-13"
    np.testing.assert_array_equal(
        np.atleast_1d(dropped_prov["source_write_id"].values).ravel(),
        np.asarray([write_ids["20240113"], write_ids["20240113"]], dtype=object),
    )
    np.testing.assert_array_equal(
        np.atleast_1d(dropped_prov["local_tag"].values).ravel(),
        np.asarray(["f0_IW1_b0", "f0_IW2_b0"], dtype=object),
    )

    reordered = view.sel(
        dates=[np.datetime64("2024-01-13"), np.datetime64("2024-01-01")]
    ).provenance
    order = [
        np.datetime_as_string(value, unit="D")
        for value in np.atleast_1d(np.asarray(reordered.coords["dates"].values))
    ]
    assert order == ["2024-01-13", "2024-01-01"]
    np.testing.assert_array_equal(
        reordered["source_write_id"].values[:, 0],
        np.asarray([write_ids["20240113"], write_ids["20240101"]], dtype=object),
    )
    np.testing.assert_array_equal(
        reordered["local_tag"].values,
        np.asarray(
            [["f0_IW1_b0", "f0_IW2_b0"], ["f0_IW1_b0", "f0_IW2_b0"]],
            dtype=object,
        ),
    )

    reduced = view.isel(bursts=view.subswath == "IW1").provenance
    assert reduced.sizes["dates"] == 2
    np.testing.assert_array_equal(
        np.atleast_1d(reduced["local_tag"].values).ravel(),
        np.asarray(["f0_IW1_b0", "f0_IW1_b0"], dtype=object),
    )
    np.testing.assert_array_equal(
        np.atleast_1d(reduced["source_write_id"].values).ravel(),
        np.asarray([write_ids["20240101"], write_ids["20240113"]], dtype=object),
    )

    empty = view.sel(dates=slice("2030-01-01", "2030-12-31"))
    assert empty.sizes["dates"] == 0
    assert empty.sizes["bursts"] == 2
    empty_prov = empty.provenance
    assert empty_prov.sizes["dates"] == 0
    assert empty_prov.sizes["bursts"] == 2

    duplicated = view.sel(
        dates=[np.datetime64("2024-01-01"), np.datetime64("2024-01-01")]
    )
    dup_prov = duplicated.provenance
    assert dup_prov.sizes["dates"] == 2
    np.testing.assert_array_equal(
        dup_prov["source_write_id"].values[0],
        dup_prov["source_write_id"].values[1],
    )
    np.testing.assert_array_equal(
        dup_prov["source_write_id"].values[0],
        np.asarray([write_ids["20240101"], write_ids["20240101"]], dtype=object),
    )
    np.testing.assert_array_equal(
        dup_prov["local_tag"].values[0],
        np.asarray(["f0_IW1_b0", "f0_IW2_b0"], dtype=object),
    )
    assert (dup_prov["source_write_id"].values != "").all()


def test_display_is_native_xarray(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """HTML and text identify the native Datasets without creating supports."""
    from html import escape

    from faninsar.interferograms.layers import ProductLayer
    from faninsar.interferograms.readers import _indexed

    view = _stack_with_bursts(tmp_path).scenes.default

    def _forbidden(*_args: object, **_kwargs: object) -> object:
        message = "display must not read a raster"
        raise AssertionError(message)

    monkeypatch.setattr(ProductLayer, "read", _forbidden)
    monkeypatch.setattr(_indexed, "_array_support", _forbidden)
    text = repr(view)
    assert "faninsar.BurstRadarSceneDataset" in text
    assert "Data variables:" in text
    with xr.set_options(display_default_indexes=True):
        html = view._repr_html_()
    assert "faninsar.BurstRadarSceneDataset" in html
    for section in ("Dimensions", "Coordinates", "Data variables", "Indexes"):
        assert section in html
    assert "Raster" not in html
    with xr.set_options(display_style="text"):
        markup = view._repr_html_()
    assert markup == f"<pre>{escape(repr(view))}</pre>"
    assert "faninsar.BurstRadarSceneDataset" in markup

    ifg_root = tmp_path / "ifg"
    ifg_root.mkdir()
    ifgs = _stack_with_ifg(ifg_root).interferograms.default
    assert "faninsar.RadarInterferogramDataset" in repr(ifgs)
    assert "faninsar.RadarInterferogramDataset" in ifgs._repr_html_()


def test_legacy_scenes_document_missing_physical_acquisitions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Date-only construction does not invent AcquisitionKey values."""
    from faninsar.interferograms.layers import ProductLayer

    view = _stack_with_bursts(tmp_path).scenes.default

    def _forbidden(*_args: object, **_kwargs: object) -> object:
        message = "typed acquisition access must not read a raster"
        raise AssertionError(message)

    monkeypatch.setattr(ProductLayer, "read", _forbidden)
    with pytest.raises(InvalidProcessingStateError, match="physical"):
        _ = view.acquisitions
    empty = view.sel(dates=slice("2030-01-01", "2030-12-31"))
    assert isinstance(empty.acquisitions, Acquisitions)
    assert len(empty.acquisitions) == 0


def test_physical_acquisitions_follow_pinned_records_and_selection(
    tmp_path: Path,
) -> None:
    """Pinned input records follow selection and survive later Stack edits."""
    records = Acquisitions(
        (
            _record("s1-ref-unique", "20240101", hour=10),
            _record("s1-sec-unique", "20240113", hour=22),
        )
    )
    stack = _stack_with_physical_acquisitions(tmp_path, records)
    view = stack.scenes.default
    assert isinstance(view, xr.Dataset)
    acquired = view.acquisitions
    assert isinstance(acquired, Acquisitions)
    assert [item.key.acquisition_id for item in acquired] == [
        "s1-ref-unique",
        "s1-sec-unique",
    ]
    assert acquired[0].key.acquisition_id != "20240101"
    assert acquired[0].sensing_time.hour == 10
    assert acquired[1].sensing_time.hour == 22
    reordered = view.sel(
        dates=[np.datetime64("2024-01-13"), np.datetime64("2024-01-01")]
    ).acquisitions
    assert [item.key.acquisition_id for item in reordered] == [
        "s1-sec-unique",
        "s1-ref-unique",
    ]
    dropped = view.sel(dates=np.datetime64("2024-01-13"), drop=True).acquisitions
    assert len(dropped) == 1
    assert dropped[0].key.acquisition_id == "s1-sec-unique"
    from faninsar.stack.preparation import PreparedStackData

    mutated = PreparedStackData(
        stack._resolved_inputs().catalog,
        stack._resolved_inputs().pairs,
        stack._resolved_inputs().misreg_pairs,
        stack._resolved_inputs().reference,
        Acquisitions((_record("mutated-later", "20240101"),)),
    )
    stack._inputs_state = mutated
    assert view.acquisitions[0].key.acquisition_id == "s1-ref-unique"
    merged = view.merge_bursts()
    assert [item.key.acquisition_id for item in merged.acquisitions] == [
        "s1-ref-unique",
        "s1-sec-unique",
    ]
    with pytest.raises(InvalidProcessingStateError, match="duplicate"):
        _ = view.sel(
            dates=[np.datetime64("2024-01-01"), np.datetime64("2024-01-01")]
        ).acquisitions


def test_same_day_physical_records_are_ambiguous(tmp_path: Path) -> None:
    """Two records that normalize to one date fail instead of choosing the first."""
    records = Acquisitions(
        (
            _record("morning", "20240101", hour=10),
            _record("afternoon", "20240101", hour=15),
            _record("next-day", "20240113"),
        )
    )
    view = _stack_with_physical_acquisitions(tmp_path, records).scenes.default
    with pytest.raises(InvalidProcessingStateError, match="ambiguous"):
        _ = view.sel(dates=np.datetime64("2024-01-01")).acquisitions
    later = view.sel(dates=np.datetime64("2024-01-13")).acquisitions
    assert len(later) == 1
    assert later[0].key.acquisition_id == "next-day"
    assert later[0].sensing_time.hour == 0


def test_pin_copies_record_shaped_acquisition(tmp_path: Path) -> None:
    """Frozen AcquisitionRecord may be shared; record-shaped Acquisition is copied."""
    frozen = _record("frozen-ref", "20240101", hour=10)
    shaped = Acquisition(
        AcquisitionKey("shaped-sec", "f0", "IW1", "slc", "VV"),
        datetime(2024, 1, 13, 22, tzinfo=UTC),
    )
    stack = _stack_with_physical_acquisitions(tmp_path, Acquisitions((frozen, shaped)))
    view = stack.scenes.default
    acquired = view.acquisitions
    assert acquired[0] is frozen
    assert acquired[1] is not shaped
    assert acquired[1].key.acquisition_id == "shaped-sec"
    assert acquired[1].sensing_time.hour == 22


def test_ifg_and_merged_provenance_follows_committed_layout(tmp_path: Path) -> None:
    """IFG and post-merge provenance keep source write ids without raster handles."""
    from tests.interferograms.test_indexed_burst_regressions import (
        _scene_stack,
        _write_burst_ifgs,
    )

    ifg_root = tmp_path / "merged-ifg"
    ifg_root.mkdir()
    merged_stack = _stack_with_ifg(ifg_root)
    merged_ifgs = merged_stack.interferograms.default
    merged_prov = merged_ifgs.provenance
    assert "source_write_id" in merged_prov
    assert "local_tag" not in merged_prov
    assert "pairs" in merged_prov.dims or "pairs" in merged_prov.coords
    pair = ("20240101", "20240113")
    merged_path = ifg_artifact_dir(merged_stack.config.work_dir, (1, 1), pair)
    expected_write = InterferogramArtifactStore.open(merged_path).write_id
    assert merged_prov["source_write_id"].values.ravel()[0] == expected_write
    mutated = np.asarray(merged_prov["source_write_id"].values)
    mutated.ravel()[0] = "mutated-ifg"
    assert merged_ifgs.provenance["source_write_id"].values.ravel()[0] == expected_write

    burst_root = tmp_path / "burst-ifg"
    burst_root.mkdir()
    burst_stack = _scene_stack(burst_root)
    _write_burst_ifgs(burst_stack)
    burst_ifgs = burst_stack.interferograms.default
    burst_prov = burst_ifgs.provenance
    assert set(burst_prov.dims) >= {"pairs", "bursts"}
    assert "source_write_id" in burst_prov
    assert burst_prov.sizes["pairs"] == 1
    assert burst_prov.sizes["bursts"] == 2
    first_burst = burst_ifgs.indexes["bursts"][0]
    first_path = ifg_artifact_dir(
        burst_stack.config.work_dir,
        (1, 1),
        pair,
        representation="burst",
        burst_id=first_burst,
    )
    assert (
        burst_prov["source_write_id"].values.ravel()[0]
        == InterferogramArtifactStore.open(first_path).write_id
    )
    after_merge = burst_ifgs.merge_bursts().provenance
    assert "bursts" not in after_merge.dims
    assert "source_write_id" in after_merge
    assert after_merge.sizes["pairs"] == 1
