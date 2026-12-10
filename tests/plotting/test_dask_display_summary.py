"""Public notebook display summaries do not execute lazy data."""

from __future__ import annotations

from html.parser import HTMLParser

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask import delayed
from dask.callbacks import Callback

from faninsar.interferograms import InSARDataArray
from faninsar.timeseries import TimeSeriesDataset


class _Controls(HTMLParser):
    """Record checkbox state and data summary elements."""

    def __init__(self) -> None:
        super().__init__()
        self.inputs: list[dict[str, str | None]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "input":
            self.inputs.append(dict(attrs))


def _source() -> np.ndarray:
    message = "Notebook display must not read source data"
    raise AssertionError(message)


def _assert_summary(html: str, *, empty: bool = False) -> None:
    body = html.split("</style>", 1)[-1]
    for label in ("Array", "Chunk", "Bytes", "Shape", "Dask graph", "Data type"):
        assert label in body
    assert "<table aria-label='Dask array metadata'>" in body
    if empty:
        assert "Empty array; no layout shown." in body
    else:
        assert "role='img' aria-label='Schematic chunk grid" in body


def test_public_lazy_displays_and_native_conversion_do_not_compute() -> None:
    """Dataset and array reveal metadata in their existing data controls."""
    data = da.from_delayed(delayed(_source)(), shape=(5, 7), dtype=np.float32).rechunk(
        (3, 4)
    )
    dataset = TimeSeriesDataset({"phase": (("y", "x"), data)})
    array = dataset["phase"]
    tasks: list[object] = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        dataset_html = dataset._repr_html_()
        array_html = array._repr_html_()
        native_dataset = dataset.to_xarray()
        native_array = array.to_xarray()
    assert not tasks
    assert type(native_dataset) is xr.Dataset
    assert type(native_array) is xr.DataArray
    assert native_dataset["phase"].data is data
    assert native_array.data is data
    for html in (dataset_html, array_html):
        _assert_summary(html)
    assert "chunksize=(3, 4) · 4 chunks" in dataset_html
    for html in (dataset_html, array_html):
        assert "<td>140B</td><td>48B</td>" in html
        assert "<td>(5, 7)</td><td>(3, 4)</td>" in html
        assert "full grid (2, 2)" in html
        assert html.count("<line ") >= 2
    controls = _Controls()
    controls.feed(dataset_html)
    data_controls = [
        item for item in controls.inputs if item.get("class") == "xr-var-data-in"
    ]
    assert len(data_controls) == 1
    assert "checked" not in data_controls[0]
    controls = _Controls()
    controls.feed(array_html)
    array_controls = [
        item for item in controls.inputs if item.get("class") == "xr-array-in"
    ]
    assert len(array_controls) == 1
    assert "checked" in array_controls[0]


@pytest.mark.parametrize(
    ("shape", "chunks"), [((0,), (1,)), ((2, 3, 4, 5), (1, 2, 3, 4))]
)
def test_lazy_summary_handles_empty_and_high_dimensional_arrays(
    shape: tuple[int, ...], chunks: tuple[int, ...]
) -> None:
    """Empty and higher-dimensional chunk grids render without computation."""
    data = da.empty(shape, chunks=chunks)
    array = InSARDataArray(data, dims=tuple(f"d{i}" for i in range(len(shape))))
    tasks: list[object] = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        html = array._repr_html_()
    assert not tasks
    _assert_summary(html, empty=0 in shape)


def test_three_dimensional_chunk_grid() -> None:
    """The schematic identifies all axes and draws the displayed grid."""
    data = da.empty((5, 7, 9), chunks=(3, 4, 5))
    array = InSARDataArray(data, dims=("time", "y", "x"))
    html = array._repr_html_()
    _assert_summary(html)
    assert "full grid (2, 2, 2)" in html
    for label in ("time: 2", "y: 2", "x: 2"):
        assert label in html
    assert html.count("<line ") >= 2


def test_unknown_chunk_sizes_do_not_compute() -> None:
    """Unknown lazy shapes still render from available metadata alone."""
    source = da.arange(10, chunks=5)
    array = InSARDataArray(source[source > 5], dims="x")
    tasks: list[object] = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        html = array._repr_html_()
    assert not tasks
    _assert_summary(html)
    assert "unknown" in html.lower() or "nan" in html.lower()


def test_eager_array_retains_value_display() -> None:
    """Eager data keep their ordinary value representation."""
    html = InSARDataArray(np.array([17, 29]), dims="x")._repr_html_()
    body = html.split("</style>", 1)[-1]
    assert "17" in body
    assert "29" in body
    assert "Dask graph" not in body
