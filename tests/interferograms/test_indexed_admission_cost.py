"""Admission-cost and renderer-parity regressions for indexed Stack views."""

from __future__ import annotations

import shutil
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import xarray as xr

from faninsar import Pairs
from faninsar.io.storage.ifg_store import (
    InterferogramArtifactStore,
    write_ifg_artifact,
    write_unwrapped_artifact,
)
from faninsar.io.storage.scene_store import write_scene
from tests.support.local_stack import LocalStack

if TYPE_CHECKING:
    from collections.abc import Iterable

DATES = ("20240101", "20240113", "20240125", "20240206", "20240218")
PAIR_NAMES = tuple(
    f"{DATES[first]}_{DATES[second]}"
    for first in range(len(DATES))
    for second in range(first + 1, len(DATES))
)
SHAPE = (4, 5)


class _S1LocalStack(LocalStack):
    """Fixture Stack bound to the Sentinel-1 mission vocabulary."""

    _sensor_registry_key = "sentinel1"


def _stack_with_committed_ifgs(tmp_path: Path) -> _S1LocalStack:
    """Build a five-date Stack with ten committed merged IFG products."""
    safe_paths = []
    for date_id in DATES:
        path = tmp_path / f"S1A_IW_SLC__1SDV_{date_id}T000000.SAFE"
        path.mkdir()
        safe_paths.append(path)
    stack = _S1LocalStack.from_paths(
        safe_paths,
        work_dir=tmp_path / "work",
        pairs=Pairs.from_names(list(PAIR_NAMES)),
        multilook=(1, 1),
    )
    units = [
        {
            "tag": "f0_IW1_b0",
            "payload": np.ones(SHAPE, dtype=np.complex64),
            "row_origin": 0,
            "col_origin": 0,
        }
    ]
    reference = write_scene(
        stack.config.work_dir / "coreg" / DATES[0],
        date_id=DATES[0],
        reference_id=DATES[0],
        domain="radar",
        grid_shape=SHAPE,
        units=units,
    )
    scenes = {DATES[0]: reference}
    for date_id in DATES[1:]:
        scenes[date_id] = write_scene(
            stack.config.work_dir / "coreg" / date_id,
            date_id=date_id,
            reference_id=DATES[0],
            domain="radar",
            grid_shape=SHAPE,
            units=units,
            inputs={"reference": reference.write_id},
        )
    for pair_id in PAIR_NAMES:
        primary, secondary = pair_id.split("_")
        write_ifg_artifact(
            stack.config.work_dir / "ifg" / "ml_1x1" / pair_id,
            pair=(primary, secondary),
            looks=(1, 1),
            grid_identity=reference.grid_identity,
            filter_name="none",
            filter_parameters={},
            source_manifest_digests={
                "primary": scenes[primary].write_id,
                "secondary": scenes[secondary].write_id,
            },
            complex_ifg=np.full(SHAPE, np.exp(0.2j), dtype=np.complex64),
            coherence=np.full(SHAPE, 0.5, dtype=np.float32),
            valid_mask=np.ones(SHAPE, dtype=bool),
        )
    return stack


def _write_unwrap(stack: _S1LocalStack, pair_id: str) -> Path:
    """Commit one ordinary unwrap sibling and return its product root."""
    store = InterferogramArtifactStore.open(
        stack.config.work_dir / "ifg" / "ml_1x1" / pair_id
    )
    product = write_unwrapped_artifact(
        store.root,
        unwrapped_phase=np.full(SHAPE, 0.2, dtype=np.float32),
        connected_components=np.ones(SHAPE, dtype=np.int32),
        method="SpatialIRLS",
        method_parameters={},
        ifg_manifest_digest=store.write_id,
    )
    return product.path


def test_public_ifg_metadata_parses_planned_network_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Public IFG metadata must not rebuild the planned Pairs once per Pair."""
    stack = _stack_with_committed_ifgs(tmp_path)
    calls: list[int] = []
    name_calls: list[int] = []
    original = Pairs.from_names.__func__
    original_to_names = Pairs.to_names

    def _counting(
        cls: type[Pairs],
        names: Iterable[str],
        *args: Any,
        **kwargs: Any,
    ) -> Pairs:
        calls.append(1)
        return original(cls, names, *args, **kwargs)

    def _counting_names(self: Pairs, *args: Any, **kwargs: Any) -> np.ndarray:
        name_calls.append(1)
        return original_to_names(self, *args, **kwargs)

    monkeypatch.setattr(Pairs, "from_names", classmethod(_counting))
    monkeypatch.setattr(Pairs, "to_names", _counting_names)
    view = stack.interferograms.default
    assert view.sizes["pairs"] == len(PAIR_NAMES)
    assert len(calls) <= 1, (
        "public IFG metadata reconstructed the planned network "
        f"{len(calls)} times for {len(PAIR_NAMES)} pairs"
    )
    assert len(name_calls) <= 8, (
        f"public IFG metadata converted the Pair labels {len(name_calls)} times"
    )

    provider = stack._interferogram_provider()
    narrowed = provider.sel(pairs=Pairs.from_names([PAIR_NAMES[0]]))
    assert narrowed.pairs.to_names().tolist() == [PAIR_NAMES[0]]
    with pytest.raises(KeyError):
        provider._pair_store("20240101_20990101")

    # An immutable view keeps its own plan snapshot after Stack.pairs changes.
    stack.set_plan(pairs=Pairs.from_names([PAIR_NAMES[-1]]))
    assert provider.pairs.to_names().tolist() == list(PAIR_NAMES)
    assert narrowed.pairs.to_names().tolist() == [PAIR_NAMES[0]]

    # A missing product for another Pair must not block a one-Pair read.
    shutil.rmtree(stack.config.work_dir / "ifg" / "ml_1x1" / PAIR_NAMES[-1])
    assert provider._pair_store(PAIR_NAMES[0]).pair == tuple(PAIR_NAMES[0].split("_"))


def test_public_ifg_metadata_deduplicates_endpoint_scene_admission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One indexed admission validates each endpoint scene only once."""
    from faninsar.io.storage import product as product_module

    stack = _stack_with_committed_ifgs(tmp_path)
    calls: list[Path] = []
    original = product_module._read_product_item

    def _counting(path: str | Path, *args: Any, **kwargs: Any) -> Any:
        calls.append(Path(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(product_module, "_read_product_item", _counting)
    view = stack.interferograms.default
    assert view.sizes["pairs"] == len(PAIR_NAMES)

    scene_roots = [stack.config.work_dir / "coreg" / date_id for date_id in DATES]
    # The direct Product read and CoregisteredSceneStore schema validation
    # each parse an Item once.  No scene is reopened for every IFG endpoint.
    assert all(calls.count(root) == 2 for root in scene_roots)
    ifg_roots = [stack.config.work_dir / "ifg" / "ml_1x1" / pair for pair in PAIR_NAMES]
    assert all(calls.count(root) == 1 for root in ifg_roots)


def test_public_ifg_metadata_rechecks_replaced_reference_on_next_admission(
    tmp_path: Path,
) -> None:
    """A subsequent admission must reject IFGs bound to an old Reference."""
    from faninsar.processing.errors import InvalidProcessingStateError

    stack = _stack_with_committed_ifgs(tmp_path)
    assert stack.interferograms.default.sizes["pairs"] == len(PAIR_NAMES)
    write_scene(
        stack.config.work_dir / "coreg" / DATES[0],
        date_id=DATES[0],
        reference_id=DATES[0],
        domain="radar",
        grid_shape=SHAPE,
        units=[
            {
                "tag": "f0_IW1_b0",
                "payload": np.full(SHAPE, 2 + 0j, dtype=np.complex64),
                "row_origin": 0,
                "col_origin": 0,
            }
        ],
        overwrite=True,
    )
    with pytest.raises(InvalidProcessingStateError, match="replaced Reference"):
        _ = stack.interferograms.default


def test_public_ifg_metadata_admits_ordinary_unwrap_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One admitted unwrap Product builds both ordinary unwrap variables."""
    from faninsar.io.storage import product as product_module

    stack = _stack_with_committed_ifgs(tmp_path)
    unwrap_root = _write_unwrap(stack, PAIR_NAMES[0])
    calls: list[Path] = []
    original = product_module._read_product_item

    def _counting(path: str | Path, *args: Any, **kwargs: Any) -> Any:
        calls.append(Path(path))
        return original(path, *args, **kwargs)

    monkeypatch.setattr(product_module, "_read_product_item", _counting)
    view = stack.interferograms.default
    assert calls.count(unwrap_root) == 1
    np.testing.assert_allclose(
        view["unwrapped_phase"].sel(pairs=PAIR_NAMES[0]).compute(), 0.2
    )
    assert bool(
        (view["connected_components"].sel(pairs=PAIR_NAMES[0]).compute() == 1).all()
    )


def test_public_ifg_metadata_excludes_stale_ordinary_unwrap(tmp_path: Path) -> None:
    """An unwrap bound to a replaced IFG is absent from the next admission."""
    stack = _stack_with_committed_ifgs(tmp_path)
    _write_unwrap(stack, PAIR_NAMES[0])
    root = stack.config.work_dir / "ifg" / "ml_1x1" / PAIR_NAMES[0]
    store = InterferogramArtifactStore.open(root)
    write_ifg_artifact(
        root,
        pair=store.pair,
        looks=store.looks,
        grid_identity=store.grid_identity,
        filter_name=store.filter_name,
        filter_parameters=store.filter_parameters,
        source_manifest_digests=store.source_manifest_digests,
        complex_ifg=np.full(SHAPE, np.exp(0.3j), dtype=np.complex64),
        coherence=np.full(SHAPE, 0.5, dtype=np.float32),
        valid_mask=np.ones(SHAPE, dtype=bool),
        replace_existing=True,
    )
    view = stack.interferograms.default
    assert "unwrapped_phase" not in view
    assert "connected_components" not in view


def test_indexed_repr_html_honors_xarray_text_display_style(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Text display delegates to the Dataset repr without reading rasters."""
    from faninsar.interferograms.layers import ProductLayer

    stack = _stack_with_committed_ifgs(tmp_path)
    view = stack.interferograms.default

    def _forbidden(*_args: object, **_kwargs: object) -> object:
        message = "rendering must not read a raster"
        raise AssertionError(message)

    monkeypatch.setattr(ProductLayer, "read", _forbidden)
    with xr.set_options(display_style="text"):
        markup = view._repr_html_()
    assert markup == f"<pre>{escape(repr(view))}</pre>"
    assert "<div class='xr-obj-type'>" not in markup

    with xr.set_options(display_default_indexes=True):
        html = view._repr_html_()
    assert html.startswith("<div class='faninsar-display'>")
    assert "Dimensions" in html
    assert "Coordinates" in html
    assert "Data variables" in html
    assert "<div class='xr-obj-type'>" in html
    assert "Attributes" in html
    assert "Indexes" in html


def test_ifg_display_and_support_do_not_tokenize_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Display and support access avoid serializing the source collection."""
    import dask.array.core as dask_core

    from faninsar.interferograms.readers._indexed import _VariableArray

    view = _stack_with_committed_ifgs(tmp_path).interferograms.default
    original_tokenize = dask_core.tokenize

    def _guard_tokenize(*args: Any, **kwargs: Any) -> str:
        if any(isinstance(arg, _VariableArray) for arg in args):
            message = "support reader must not be tokenized"
            raise AssertionError(message)
        return original_tokenize(*args, **kwargs)

    monkeypatch.setattr(dask_core, "tokenize", _guard_tokenize)
    assert "InterferogramDataset" in repr(view)
    assert "InterferogramDataset" in view._repr_html_()
    support = view["complex"].valid_mask.compute()
    assert support.shape == (len(PAIR_NAMES), *SHAPE)
    assert bool(support.all())


def test_legacy_ifg_stack_admits_signed_labels_without_mask(tmp_path: Path) -> None:
    """The public Stack preserves legacy label bytes and does not infer support."""
    import json
    import zarr

    stack = _stack_with_committed_ifgs(tmp_path)
    pair = PAIR_NAMES[0]
    root = _write_unwrap(stack, pair)
    item_path = root / "item.json"
    item = json.loads(item_path.read_text())
    item["properties"].pop("faninsar:storage_profile", None)
    item["assets"].pop("valid_mask")
    labels = np.zeros(SHAPE, dtype=np.int64)
    labels[0, 0] = -3
    labels[0, 1] = 2**40
    asset = item["assets"]["connected_components"]
    asset["faninsar:dtype"] = "int64"
    target = zarr.open_array(
        store=str(root / asset["href"]), mode="w", shape=SHAPE, dtype=labels.dtype
    )
    target[:] = labels
    item_path.write_text(json.dumps(item))
    view = stack.interferograms.default
    selected = view.connected_components.sel(pairs=pair)
    np.testing.assert_array_equal(selected.values, labels)
    assert selected.valid_mask.values.all()
