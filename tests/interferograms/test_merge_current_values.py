"""Current-value midpoint merging for P0099."""

from __future__ import annotations

from typing import TYPE_CHECKING, Self

import numpy as np
import pytest
import xarray as xr

from faninsar.interferograms.readers._indexed import IndexedCollection, _source_view
from faninsar.interferograms.readers._merge_views import merge_current_array
from tests.interferograms.test_indexed_burst_regressions import (
    FIRST_ID,
    SECOND_ID,
    _scene_stack,
)
from tests.interferograms.test_merge_views_p0074 import _merge_scope, _write_date_units

if TYPE_CHECKING:
    from pathlib import Path


class _View(xr.DataArray):
    """Minimal companion typed-view contract for independent kernel tests."""

    __slots__ = ("_faninsar_source", "_faninsar_support")

    @classmethod
    def from_array(
        cls,
        array: xr.DataArray,
        *,
        source: IndexedCollection | None = None,
        support: xr.DataArray | None = None,
    ) -> Self:
        """Attach qualified source and support to an existing array."""
        result = cls(
            array.variable,
            array._coords,
            name=array.name,
            indexes=array._indexes,
            fastpath=True,
        )
        result._faninsar_source = source
        result._faninsar_support = support
        return result


def test_current_values_selection_and_integer_dtype(tmp_path: Path) -> None:
    """Selected transformed values retain their dtype, support, and date order."""
    stack = _scene_stack(tmp_path)
    dataset = stack.scenes.default.isel(dates=[2, 0], x=slice(2, 14))
    source = _source_view(dataset)
    raw = dataset.amplitude.astype(np.int16) * np.int16(3)
    support = dataset.amplitude._faninsar_support
    view = _View.from_array(raw, source=source, support=support)
    result = merge_current_array(view)
    assert result.dtype == np.dtype("int16")
    assert hasattr(result.data, "dask")
    assert result.dims == ("dates", "y", "x")
    np.testing.assert_array_equal(result.dates, dataset.dates)
    values = result.compute().values
    np.testing.assert_array_equal(values[:, :, :6], 3)
    np.testing.assert_array_equal(values[:, :, 6:], 6)
    assert result._faninsar_support.compute().values.all()


def test_scalar_burst_bool_support_is_not_resurrected(tmp_path: Path) -> None:
    """A selected burst and expression mask stay authoritative after merging."""
    stack = _scene_stack(tmp_path)
    dataset = stack.scenes.default.sel(bursts=[FIRST_ID]).isel(dates=0)
    source = _source_view(dataset)
    raw = dataset.amplitude > 0
    support = dataset.amplitude._faninsar_support & (dataset.x != 3)
    result = merge_current_array(_View.from_array(raw, source=source, support=support))
    assert result.dtype == np.dtype(bool)
    assert not result._faninsar_support.sel(x=3).compute().values.any()
    assert not result._faninsar_support.isel(x=slice(8, None)).compute().values.any()
    assert not result.compute().isel(x=3).values.any()


def test_midpoint_and_fallback_follow_current_support(tmp_path: Path) -> None:
    """Preferred and fallback values follow physical IDs after reordering."""
    from faninsar.io.storage.merge_layout import publish_merge_layout
    from faninsar.processing.mosaicking import (
        LayoutSourceWindow,
        MergeSeam,
        build_merge_layout,
    )

    stack = _scene_stack(tmp_path)
    _write_date_units(
        stack,
        "20240113",
        [
            {
                "tag": f"f0_IW{i}_b0",
                "burst_id": burst_id,
                "payload": np.full((8, 10), i, dtype=np.complex64),
                "row_origin": 0,
                "col_origin": col,
            }
            for i, col, burst_id in ((1, 0, FIRST_ID), (2, 6, SECOND_ID))
        ],
    )
    layout = build_merge_layout(
        [
            LayoutSourceWindow(FIRST_ID, (0, 8, 0, 10), np.ones((8, 10), bool), "IW1"),
            LayoutSourceWindow(SECOND_ID, (0, 8, 6, 16), np.ones((8, 10), bool), "IW2"),
        ],
        scope=_merge_scope(stack),
        seams=[MergeSeam("range", 8, FIRST_ID, SECOND_ID)],
    )
    publish_merge_layout(
        stack.config.work_dir / "layout" / str(stack.reference), layout, overwrite=True
    )
    dataset = stack.scenes.default.isel(dates=1, bursts=[1, 0], x=slice(6, 10))
    source = _source_view(dataset)
    values = dataset.amplitude * 10
    valid = dataset.amplitude._faninsar_support & ~(
        (dataset.bursts == FIRST_ID) & (dataset.x == 7)
    )
    result = merge_current_array(_View.from_array(values, source=source, support=valid))
    np.testing.assert_array_equal(result.compute().values[0], [10, 20, 20, 20])
    assert result._faninsar_support.compute().values.all()


def test_layout_read_is_deferred_and_bounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The layout pixel reader runs on computation for the selected frame."""
    from faninsar.interferograms.readers import _merge_views

    stack = _scene_stack(tmp_path)
    dataset = stack.scenes.default.isel(dates=0, y=slice(2, 4), x=slice(3, 7))
    source = _source_view(dataset)
    calls: list[tuple[list[int], list[int]]] = []
    original = _merge_views._layout_pixels

    def record(*args: object) -> tuple[np.ndarray, np.ndarray]:
        calls.append((args[1], args[2]))
        return original(*args)

    monkeypatch.setattr(_merge_views, "_layout_pixels", record)
    result = merge_current_array(
        _View.from_array(
            dataset.amplitude * 2,
            source=source,
            support=dataset.amplitude._faninsar_support,
        )
    )
    assert calls == []
    result.compute()
    assert calls == [([2, 3], [3, 4, 5, 6])]


def test_current_values_do_not_reread_original_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An expression independent of payloads never reads source values."""
    from faninsar.interferograms.readers._indexed import _ObservationSource

    stack = _scene_stack(tmp_path)
    dataset = stack.scenes.default.isel(dates=0)
    source = _source_view(dataset)
    current = xr.full_like(dataset.amplitude, 7)
    result = merge_current_array(
        _View.from_array(
            current, source=source, support=dataset.amplitude._faninsar_support
        )
    )

    def reject_read(*args: object, **kwargs: object) -> None:
        raise AssertionError("source values were reread")

    monkeypatch.setattr(_ObservationSource, "values", reject_read)
    np.testing.assert_array_equal(result.compute().values, 7)
