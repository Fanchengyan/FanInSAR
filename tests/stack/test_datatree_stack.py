"""Exercise the live Stack root and its native xarray product views."""

# ruff: noqa: INP001

from __future__ import annotations

import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from html import escape
from threading import Event
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr
from dask.base import is_dask_collection

from faninsar import Pairs
from faninsar.core import Look
from faninsar.interferograms.layers import ProductLayer
from faninsar.io.storage.ifg_store import write_ifg_artifact
from faninsar.missions.nisar import NISARStack
from faninsar.missions.s1 import S1Stack
from faninsar.processing.errors import InvalidProcessingStateError
from faninsar.stack import Stack, StackConfig
from faninsar.stack.catalog import SceneCatalog
from faninsar.stack.identity import save_stack_identity
from tests.missions.nisar.test_provider import _stack as _nisar_fixture
from tests.stack.test_indexed_stack import _stack_with_ifg
from tests.support.scene_stores import write_test_scene

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from faninsar.interferograms.readers._indexed import IndexedSceneCollection

DATES = ("20240101", "20240113")
PAIR = "_".join(DATES)


def test_tree_refreshes_when_another_look_is_committed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Display new independently gridded products without reading rasters."""
    stack = _stack_with_ifg(tmp_path)
    stack.config.multilook = Look(9, 9)
    assert "looks" not in stack["/interferograms/default"].sizes
    reference = stack.reference_scene
    secondary = stack._scene_provider()._raw_stores()[DATES[1]]
    write_ifg_artifact(
        stack.config.work_dir / "ifg" / "ml_2x2" / PAIR,
        pair=DATES,
        looks=(2, 2),
        grid_identity=reference.grid_identity,
        filter_name="none",
        filter_parameters={},
        source_manifest_digests={
            "primary": reference.write_id,
            "secondary": secondary.write_id,
        },
        complex_ifg=np.full((6, 8), 2, dtype=np.complex64),
        valid_mask=np.ones((6, 8), dtype=bool),
    )

    def fail_read(*_args: object, **_kwargs: object) -> None:
        message = "Display must not read raster data"
        raise AssertionError(message)

    monkeypatch.setattr(ProductLayer, "read", fail_read)
    direct = stack.interferograms.default
    leaf = stack["/interferograms/default"].dataset
    assert direct.sizes["looks"] == leaf.sizes["looks"] == 2
    assert leaf.xindexes["looks"].values == (Look(1, 1), Look(2, 2))
    assert "complex" in leaf.data_vars
    assert set(direct.data_vars) == set(leaf.data_vars)
    assert {"x", "y"}.isdisjoint(leaf.dims)
    assert {"x", "y"}.isdisjoint(leaf.coords)
    assert "looks" in repr(direct)
    assert "looks" in repr(stack)
    assert "looks" in stack._repr_html_()


def _safe_paths(tmp_path: Path) -> list[Path]:
    paths = [tmp_path / f"S1A_IW_SLC__1SDV_{date_id}T000000.SAFE" for date_id in DATES]
    for path in paths:
        path.mkdir()
    return paths


@pytest.fixture
def s1_stack(tmp_path: Path) -> S1Stack:
    """Persist synthetic S1 scenes and reopen the real mission class."""
    stack = S1Stack(
        config=StackConfig(
            work_dir=tmp_path / "work",
            device="cpu",
            multilook=(1, 1),
            extra={"selected_footprints": ()},
        ),
        catalog=SceneCatalog.from_paths(_safe_paths(tmp_path)),
        pairs=Pairs.from_names([PAIR]),
        reference=DATES[0],
    )
    for index, date_id in enumerate(DATES):
        write_test_scene(
            stack.config.work_dir,
            date_id=date_id,
            reference_id=DATES[0],
            payload=np.full((3, 4), 1j**index, dtype=np.complex64),
        )
    save_stack_identity(stack)
    return S1Stack.open(stack.config.work_dir)


def _assert_stack_headers(stack: S1Stack | NISARStack) -> None:
    """Check default and explicit names across all public display formats."""
    class_name = type(stack).__name__
    assert stack.name is None
    for name in (None, "<custom & name>", class_name, None):
        stack.name = name
        bundle = stack._repr_mimebundle_()
        text = repr(stack)
        html = stack._repr_html_()
        heading = f"<faninsar.{class_name}"
        if name is None:
            assert text.startswith(heading + ">")
            assert "<div class='xr-obj-name'>" not in html
        else:
            assert text.startswith(heading + f" {name!r}>")
            assert escape(name) in html
        assert bundle["text/plain"] == text
        assert (
            "<div class='xr-obj-type'>faninsar." + class_name + "</div>"
            in bundle["text/html"]
        )
        assert ("<div class='xr-obj-name'>" in bundle["text/html"]) == (
            name is not None
        )
        with xr.set_options(display_style="text"):
            assert stack._repr_html_() == "<pre>" + escape(repr(stack)) + "</pre>"
            assert stack._repr_mimebundle_()["text/html"] == stack._repr_html_()


def test_configured_stack_can_show_an_empty_tree(tmp_path: Path) -> None:
    """An unprepared source request can be displayed after reopen."""
    stack = S1Stack.from_safes(_safe_paths(tmp_path), work_dir=tmp_path / "work")
    assert stack.name is None
    reopened = Stack.open(stack.config.work_dir)

    assert type(reopened) is S1Stack
    assert isinstance(reopened, xr.DataTree)
    _assert_stack_headers(reopened)
    assert not reopened.data_ready
    with pytest.raises(KeyError, match="No default"):
        _ = reopened.scenes.default
    with pytest.raises(KeyError, match="No default"):
        _ = reopened.interferograms.default
    for width in (35, 40, 80):
        for max_rows in (4, 12):
            with (
                xr.set_options(display_width=width, display_max_rows=max_rows),
                reopened._display_current_products(),
            ):
                assert (
                    repr(reopened).partition("\n")[2]
                    == xr.DataTree.__repr__(reopened).partition("\n")[2]
                )
    assert not reopened["/scenes"].children
    assert not reopened["/interferograms"].children


def test_stack_display_preserves_native_tree_body_and_escapes_name(
    s1_stack: S1Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep the xarray body for unavailable nodes and escape the title."""
    monkeypatch.setattr(
        s1_stack,
        "_scene_collection",
        lambda: (_ for _ in ()).throw(InvalidProcessingStateError("<bad & reason>")),
    )
    s1_stack._product_node_stamps.clear()
    s1_stack.name = "<stack & name>"
    with s1_stack._display_current_products():
        native = xr.DataTree.__repr__(s1_stack)
        text = repr(s1_stack)
        html = s1_stack._repr_html_()
    assert text.split("\n", 1)[1] == native.split("\n", 1)[1]
    assert text.startswith("<faninsar.S1Stack '<stack & name>'>")
    assert "unavailable" in text
    assert "&lt;stack &amp; name&gt;" in html
    assert "&lt;bad &amp; reason&gt;" in html
    assert "xr-section-item" in html
    assert "xr-group" in html


def test_s1_tree_and_typed_leaves_compute_only_on_request(
    s1_stack: S1Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tree inspection and selection keep committed scene and IFG data lazy."""
    s1_stack.form_interferograms(phase_filter=None)
    reads: list[tuple[int, int, int, int] | None] = []
    original_read = ProductLayer.read

    def read(
        layer: ProductLayer, window: tuple[int, int, int, int] | None = None
    ) -> np.ndarray:
        reads.append(window)
        return original_read(layer, window)

    monkeypatch.setattr(ProductLayer, "read", read)
    stack = S1Stack.open(s1_stack.config.work_dir)

    assert isinstance(stack, xr.DataTree)
    assert isinstance(stack.scenes.default, xr.Dataset)
    assert isinstance(stack.interferograms.default, xr.Dataset)
    assert isinstance(stack.scenes.default.slc, xr.DataArray)
    assert isinstance(stack.interferograms.default.wrapped_phase, xr.DataArray)
    assert callable(stack.scenes.default.fis.merge_bursts)
    assert callable(stack.interferograms.default.fis.to_cog)
    assert is_dask_collection(stack.scenes.default.slc.data)
    assert is_dask_collection(stack.interferograms.default.wrapped_phase.data)
    for width in (35, 40, 80):
        for max_rows in (4, 12):
            with (
                xr.set_options(display_width=width, display_max_rows=max_rows),
                stack._display_current_products(),
            ):
                text = repr(stack)
                assert "SceneDataset: /scenes" in text
                assert "Group: /scenes/default" not in text
                assert "InterferogramDataset: /interferograms" in text
                assert "Group: /interferograms/default" not in text
                assert "Group: /timeseries" in text
                assert PAIR in text
    for display in (repr(stack), stack._repr_html_()):
        assert "scenes" in display
        assert "interferograms" in display
    scenes = stack["/scenes/default"].to_dataset()
    ifgs = stack["/interferograms/default"].to_dataset()
    phase = stack.interferograms.default.wrapped_phase.sel(pairs=PAIR).isel(y=1, x=1)
    assert is_dask_collection(phase.data)
    assert not reads

    np.testing.assert_allclose(phase.compute(), -np.pi / 2)
    assert reads
    assert scenes.identical(stack.scenes.default)
    assert ifgs.identical(stack.interferograms.default)


def test_stack_rendering_refreshes_product_nodes_once(
    s1_stack: S1Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each text or HTML render uses one current product-node snapshot."""
    s1_stack.form_interferograms(phase_filter=None)
    stack = S1Stack.open(s1_stack.config.work_dir)
    calls: list[tuple[str, ...]] = []
    original_refresh = stack._refresh_product_nodes

    def refresh(
        *names: str, allow_unavailable: bool = False
    ) -> Mapping[str, xr.DataTree]:
        calls.append(names)
        return original_refresh(*names, allow_unavailable=allow_unavailable)

    monkeypatch.setattr(stack, "_refresh_product_nodes", refresh)

    assert repr(stack).startswith("<faninsar.S1Stack")
    assert calls == [("scenes", "interferograms")]

    calls.clear()
    assert str(stack).startswith("<faninsar.S1Stack")
    assert calls == [("scenes", "interferograms")]

    calls.clear()
    html = stack._repr_html_()
    assert "faninsar.S1Stack" in html
    assert "interferograms" in html
    assert calls == [("scenes", "interferograms")]

    calls.clear()
    with xr.set_options(display_style="text"):
        assert "&lt;faninsar.S1Stack" in stack._repr_html_()
    assert calls == [("scenes", "interferograms")]


def test_stack_ipython_display_probes_and_mimebundle_refresh_once(
    s1_stack: S1Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing IPython probes stay metadata-free and MIME rendering stays coherent."""
    s1_stack.form_interferograms(phase_filter=None)
    stack = S1Stack.open(s1_stack.config.work_dir)
    calls: list[tuple[str, ...]] = []
    original_refresh = stack._refresh_product_nodes

    def refresh(
        *names: str, allow_unavailable: bool = False
    ) -> Mapping[str, xr.DataTree]:
        calls.append(names)
        return original_refresh(*names, allow_unavailable=allow_unavailable)

    monkeypatch.setattr(stack, "_refresh_product_nodes", refresh)
    for name in (
        "_ipython_canary_method_should_not_exist_",
        "_repr_png_",
        "_repr_jpeg_",
        "_repr_svg_",
    ):
        with pytest.raises(AttributeError):
            getattr(stack, name)
    assert not calls

    bundle = stack._repr_mimebundle_()
    assert set(bundle) == {"text/plain", "text/html"}
    assert bundle["text/plain"].startswith("<faninsar.S1Stack")
    assert "faninsar.S1Stack" in bundle["text/html"]
    assert calls == [("scenes", "interferograms")]

    calls.clear()
    plain = stack._repr_mimebundle_(exclude={"text/html"})
    assert set(plain) == {"text/plain"}
    assert calls == [("scenes", "interferograms")]

    calls.clear()
    with xr.set_options(display_style="text"):
        html = stack._repr_mimebundle_(include={"text/html"})["text/html"]
    assert "&lt;faninsar.S1Stack" in html
    assert calls == [("scenes", "interferograms")]


def test_ifg_product_stamp_tracks_each_merged_branch_and_removal(
    s1_stack: S1Stack,
) -> None:
    """The merged IFG stamp includes every supported branch without globbing."""
    s1_stack.form_interferograms(phase_filter=None)
    product_root = s1_stack.config.work_dir / "ifg" / "ml_1x1" / PAIR
    branch_items = tuple(
        product_root / branch / "item.json"
        for branch in ("", "unwrap", "complex_ion", "unwrap_ion")
    )
    for path in branch_items:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            path.write_text("{}")

    initial_paths = {
        record[0] for record in s1_stack._product_node_stamp("interferograms")[-1]
    }
    assert set(branch_items) <= initial_paths

    branch_items[-1].unlink()
    refreshed_paths = {
        record[0] for record in s1_stack._product_node_stamp("interferograms")[-1]
    }
    assert set(branch_items[:-1]) <= refreshed_paths
    assert branch_items[-1] not in refreshed_paths


def test_xarray_tree_operations_return_detached_snapshots(s1_stack: S1Stack) -> None:
    """A native tree operation returns data without a live session handle."""
    s1_stack.name = "custom root"
    snapshot = s1_stack.copy(deep=True)
    copied = copy.copy(s1_stack)
    selected = s1_stack.sel(dates="2024-01-13")
    mapped = s1_stack.map_over_datasets(
        lambda dataset: dataset.assign_attrs(mapped=True)
    )

    assert all(
        type(tree) is xr.DataTree for tree in (snapshot, copied, selected, mapped)
    )
    assert repr(snapshot).startswith("<xarray.DataTree")
    assert snapshot.name == copied.name == "custom root"
    assert snapshot.identical(s1_stack)
    assert copied.identical(s1_stack)
    assert "dates" not in selected["/scenes"].sizes
    assert is_dask_collection(selected["/scenes/default/slc"].data)
    assert mapped["/scenes"].attrs["mapped"]
    assert "mapped" not in s1_stack["/scenes"].attrs

    snapshot["/scenes"].attrs["local_edit"] = True
    snapshot["/scenes/default"].coords["x"].attrs["local_edit"] = True
    assert "local_edit" not in s1_stack["/scenes"].attrs
    assert "local_edit" not in s1_stack["/scenes/default"].coords["x"].attrs


def test_successful_stage_updates_live_tree_and_failed_stage_preserves_it(
    s1_stack: S1Stack,
) -> None:
    """A prior snapshot does not grow when a later stage commits an IFG."""
    initial = s1_stack.copy()
    assert not s1_stack["/interferograms"].data_vars

    s1_stack.form_interferograms(phase_filter=None)

    assert s1_stack["/interferograms/default"].coords["pairs"].values.tolist() == [PAIR]
    assert not initial["/interferograms"].data_vars
    committed = s1_stack.copy()

    with pytest.raises(InvalidProcessingStateError, match="processing parameters"):
        s1_stack.form_interferograms()

    assert s1_stack.identical(committed)
    assert s1_stack["/interferograms/default"].dataset.identical(
        s1_stack.interferograms.default
    )


def test_lazy_snapshot_cannot_silently_read_a_replacement_generation(
    s1_stack: S1Stack,
) -> None:
    """A deferred raster read fails after its generation is replaced."""
    s1_stack.form_interferograms(phase_filter=None)
    snapshot = s1_stack.copy()
    phase_before = snapshot["/interferograms/default/wrapped_phase"].isel(
        pairs=0, y=1, x=1
    )
    write_test_scene(
        s1_stack.config.work_dir,
        date_id=DATES[1],
        reference_id=DATES[0],
        payload=np.full((3, 4), -1j, dtype=np.complex64),
    )
    s1_stack.form_interferograms(phase_filter=None, overwrite=True)
    phase_after = s1_stack.interferograms.default.wrapped_phase.isel(pairs=0, y=1, x=1)

    np.testing.assert_allclose(phase_after.compute(), np.pi / 2)
    with pytest.raises(InvalidProcessingStateError, match="replaced source"):
        phase_before.compute()


def test_stale_ifg_does_not_block_inspection_of_the_scene_tree(
    s1_stack: S1Stack,
) -> None:
    """A stale product is visible in the tree without breaking its siblings."""
    s1_stack.form_interferograms(phase_filter=None)
    assert s1_stack.interferograms.default.sizes["pairs"] == 1
    write_test_scene(
        s1_stack.config.work_dir,
        date_id=DATES[1],
        reference_id=DATES[0],
        payload=np.full((3, 4), -1j, dtype=np.complex64),
    )

    assert "scenes" in repr(s1_stack)
    assert s1_stack["/scenes/default"].sizes["dates"] == 2
    unavailable = s1_stack["/interferograms"]
    assert unavailable.attrs["representation"] == "unavailable"
    assert not unavailable.data_vars
    with pytest.raises(InvalidProcessingStateError, match="recompute the IFG"):
        _ = s1_stack.interferograms.default


def test_concurrent_initial_product_reads_return_complete_nodes(
    s1_stack: S1Stack, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A concurrent observer can read the same node during its admission."""
    building = Event()
    release = Event()
    observing = Event()
    original = s1_stack._scene_collection

    def delayed_collection() -> IndexedSceneCollection:
        building.set()
        assert release.wait(timeout=5), "test did not release collection admission"
        return original()

    def observe() -> xr.Dataset:
        observing.set()
        return s1_stack.scenes.default

    monkeypatch.setattr(s1_stack, "_scene_collection", delayed_collection)
    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(lambda: s1_stack.scenes.default)
        try:
            assert building.wait(timeout=5), "collection admission did not start"
            second = executor.submit(observe)
            assert observing.wait(timeout=5), "concurrent observer did not start"
            with suppress(TimeoutError):
                second.result(timeout=0.25)
        finally:
            release.set()

        assert first.result(timeout=5).sizes["dates"] == 2
        assert second.result(timeout=5).sizes["dates"] == 2


def test_nisar_reopen_exposes_the_same_tree_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The NISAR preparation candidate and stage lifecycle retain tree behavior."""
    stack, _, _ = _nisar_fixture(tmp_path, monkeypatch)
    assert stack.name is None
    stack.coregister_scenes().form_interferograms(phase_filter=None)
    reopened = Stack.open(stack.config.work_dir)

    assert type(reopened) is NISARStack
    _assert_stack_headers(reopened)
    assert repr(reopened).startswith("<faninsar.NISARStack")
    assert (
        "<div class='xr-obj-type'>faninsar.NISARStack</div>" in reopened._repr_html_()
    )
    assert isinstance(reopened, xr.DataTree)
    assert reopened.scenes.default.slc.dims == ("dates", "y", "x")
    assert reopened.interferograms.default.wrapped_phase.dims == ("pairs", "y", "x")
    assert is_dask_collection(reopened.scenes.default.slc.data)
    assert is_dask_collection(reopened.interferograms.default.wrapped_phase.data)
    assert reopened["/scenes/default"].dataset.identical(reopened.scenes.default)
    assert reopened["/interferograms/default"].dataset.identical(
        reopened.interferograms.default
    )
