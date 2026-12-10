"""Public selection-aware array operations from P0099."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from tests.interferograms.test_indexed_burst_regressions import _scene_stack

if TYPE_CHECKING:
    from pathlib import Path


def test_transformed_array_merge_uses_current_values(tmp_path: Path) -> None:
    """A reordered lazy expression merges its own values and preserves dtype."""
    amplitude = _scene_stack(tmp_path).scenes.default.amplitude.isel(dates=[2, 0])
    transformed = amplitude * np.float32(2)
    merged = transformed.merge_bursts()
    assert merged.dtype == transformed.dtype
    assert merged.data.chunks is not None
    assert merged.dates.values.tolist() == amplitude.dates.values.tolist()
    np.testing.assert_allclose(merged.values[:, :, :8], 2)
    np.testing.assert_allclose(merged.values[:, :, 8:], 4)
    assert merged._faninsar_support.values.all()


def test_array_selection_and_where_preserve_support(tmp_path: Path) -> None:
    """Scalar and list selection retain native dimensions and effective support."""
    array = _scene_stack(tmp_path).scenes.default.amplitude
    selected = array.isel(dates=0, drop=True).isel(bursts=[0])
    assert "dates" not in selected.coords
    assert selected.sizes["bursts"] == 1
    masked = selected.where(selected.x < 4)
    assert not masked._faninsar_support.isel(x=slice(4, None)).values.any()
    merged = masked.merge_bursts()
    assert merged._faninsar_support.isel(x=slice(0, 4)).values.all()
    assert not merged._faninsar_support.isel(x=slice(4, None)).values.any()


def test_binary_expression_intersects_independent_support(tmp_path: Path) -> None:
    """Matching physical selections retain only samples valid on both sides."""
    amplitude = _scene_stack(tmp_path).scenes.default.amplitude.isel(dates=0)
    left = amplitude.where(amplitude.x < 6)
    right = amplitude.where(amplitude.x >= 2)
    result = (left + right).merge_bursts()
    mask = result._faninsar_support.values
    assert not mask[:, :2].any()
    assert mask[:, 2:6].all()
    assert not mask[:, 6:].any()


def test_geographic_dataset_support_follows_selection() -> None:
    """Geographic variables retain their own support through Dataset selection."""
    import xarray as xr

    from faninsar.interferograms.readers._indexed import SceneDataset

    data = xr.Dataset({"amplitude": (("dates", "y", "x"), np.ones((2, 2, 2)))})
    support = xr.DataArray(
        np.array([[[True, False], [True, True]], [[False, True], [True, True]]]),
        dims=("dates", "y", "x"),
    )
    view = SceneDataset.from_dataset(data, supports={"amplitude": support})
    selected = view.isel(dates=1, drop=True).amplitude
    np.testing.assert_array_equal(
        selected._faninsar_support.values, support.isel(dates=1).values
    )


def test_dataset_expression_merges_current_variable_values(tmp_path: Path) -> None:
    """Dataset arithmetic and masking use current values and variable support."""
    source = _scene_stack(tmp_path).scenes.default[["amplitude"]].isel(dates=[2, 0])
    expression = (source * np.float32(3)).where(source.x < 10)
    result = expression.merge_bursts()
    amplitude = result.amplitude
    np.testing.assert_allclose(amplitude.values[:, :, :8], 3)
    np.testing.assert_allclose(amplitude.values[:, :, 8:10], 6)
    assert not amplitude._faninsar_support.values[:, :, 10:].any()


def test_merge_reads_only_selected_layout_chunks(
    tmp_path: Path, monkeypatch: object
) -> None:
    """A small computed crop reads only its corresponding layout window."""
    from faninsar.interferograms.readers import _merge_views

    original = _merge_views._layout_pixels
    reads = []

    def record(
        product: object, rows: list[int], cols: list[int], ids: tuple[str, ...]
    ) -> object:
        reads.append((rows, cols))
        return original(product, rows, cols, ids)

    monkeypatch.setattr(_merge_views, "_layout_pixels", record)
    array = (
        _scene_stack(tmp_path).scenes.default.amplitude.isel(dates=0).chunk({"y": 2, "x": 4})
    )
    merged = (array * np.float32(2)).merge_bursts()
    merged.isel(y=slice(0, 2), x=slice(0, 4)).compute()
    assert len(reads) == 1
    assert len(reads[0][0]) == 2 and len(reads[0][1]) == 4


def test_incompatible_burst_selection_loses_merge_capability(tmp_path: Path) -> None:
    """Arithmetic cannot merge operands selected from different bursts."""
    array = _scene_stack(tmp_path).scenes.default.amplitude.isel(dates=0)
    left = array.isel(bursts=0, drop=True)
    right = array.isel(bursts=1, drop=True)
    assert not hasattr(left + right, "merge_bursts")
