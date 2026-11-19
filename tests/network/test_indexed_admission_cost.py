"""Admission-cost and renderer-parity regressions for indexed Stack views."""

from __future__ import annotations

import shutil
from html import escape
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import xarray as xr

from faninsar import Pairs
from faninsar.io.storage.ifg_store import write_ifg_artifact
from faninsar.io.storage.scene_store import write_scene
from tests.support.local_stack import LocalStack

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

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
    view = stack.interferograms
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
    stack.pairs = Pairs.from_names([PAIR_NAMES[-1]])
    assert provider.pairs.to_names().tolist() == list(PAIR_NAMES)
    assert narrowed.pairs.to_names().tolist() == [PAIR_NAMES[0]]

    # A missing product for another Pair must not block a one-Pair read.
    shutil.rmtree(stack.config.work_dir / "ifg" / "ml_1x1" / PAIR_NAMES[-1])
    assert provider._pair_store(PAIR_NAMES[0]).pair == tuple(PAIR_NAMES[0].split("_"))


def test_indexed_repr_html_honors_xarray_text_display_style(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Text display delegates to the Dataset repr without reading rasters."""
    from faninsar.network.layers import ProductLayer

    stack = _stack_with_committed_ifgs(tmp_path)
    view = stack.interferograms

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
    assert html.startswith("<div>")
    assert "<div class='xr-obj-type'>" in html
    assert "Attributes" in html
    assert "Indexes" in html
