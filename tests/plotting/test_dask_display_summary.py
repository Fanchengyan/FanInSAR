"""Public notebook display summaries match Dask without executing lazy data."""

from __future__ import annotations

from html.parser import HTMLParser
from xml.etree import ElementTree as ET

import dask.array as da
import numpy as np
import pytest
import xarray as xr
from dask import delayed
from dask.array.svg import svg as native_svg
from dask.callbacks import Callback

from faninsar.interferograms import InSARDataArray
from faninsar.timeseries import TimeSeriesDataset


class _Markup(HTMLParser):
    """Extract table cells and controls independently of HTML whitespace."""

    def __init__(self) -> None:
        super().__init__()
        self.inputs: list[dict[str, str | None]] = []
        self.tables: list[list[list[tuple[str, str, str | None]]]] = []
        self._stack: list[list[list[tuple[str, str, str | None]]]] = []
        self._cell: tuple[str, dict[str, str | None], list[str]] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "input":
            self.inputs.append(attributes)
        elif tag == "table":
            table: list[list[tuple[str, str, str | None]]] = []
            self.tables.append(table)
            self._stack.append(table)
        elif tag == "tr" and self._stack:
            self._stack[-1].append([])
        elif tag in ("th", "td") and self._stack and self._stack[-1]:
            self._cell = (tag, attributes, [])

    def handle_data(self, data: str) -> None:
        if self._cell is not None:
            self._cell[2].append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag in ("th", "td") and self._cell is not None and self._stack:
            cell_tag, attrs, parts = self._cell
            if tag == cell_tag:
                self._stack[-1][-1].append(
                    (tag, " ".join("".join(parts).split()), attrs.get("colspan"))
                )
                self._cell = None
        elif tag == "table" and self._stack:
            self._stack.pop()


def _metadata_table(html: str) -> list[list[tuple[str, str, str | None]]]:
    parser = _Markup()
    parser.feed(html)
    matches = [
        table
        for table in parser.tables
        if any([cell[1] for cell in row] == ["", "Array", "Chunk"] for row in table)
    ]
    assert len(matches) == 1
    return matches[0]


def _svg_tree(svg: str) -> tuple:
    """Compare SVG visual properties and geometry, allowing root accessibility attrs."""
    root = ET.fromstring(svg)

    def node(element: ET.Element) -> tuple:
        tag = element.tag.rsplit("}", 1)[-1]
        attrs = tuple(
            sorted(
                (key, value)
                for key, value in element.attrib.items()
                if key not in {"role", "aria-label", "xmlns"}
            )
        )
        return tag, attrs, (element.text or "").strip(), tuple(map(node, element))

    return node(root)


def _source() -> np.ndarray:
    message = "Notebook display must not read source data"
    raise AssertionError(message)


def _assert_native_table(html: str, data: da.Array) -> None:
    assert _metadata_table(html) == _metadata_table(data._repr_html_())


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
        _assert_native_table(html, data)
    assert "chunksize=(3, 4) · 4 chunks" in dataset_html
    for html, control_class, checked in (
        (dataset_html, "xr-var-data-in", False),
        (array_html, "xr-array-in", True),
    ):
        controls = _Markup()
        controls.feed(html)
        matching = [
            item for item in controls.inputs if item.get("class") == control_class
        ]
        assert len(matching) == 1
        assert ("checked" in matching[0]) is checked


@pytest.mark.parametrize(
    "chunks",
    [
        ((3, 1, 2),),
        ((3, 2), (4, 3)),
        ((2, 1), (3, 2), (4, 1)),
        ((1, 2), (2, 1), (3, 1), (4, 1)),
        (tuple([1] * 25), (2, 1)),
    ],
)
def test_chunk_svg_matches_native_geometry(chunks: tuple[tuple[int, ...], ...]) -> None:
    """Irregular chunk boundaries, labels, palette and geometry match Dask."""
    from faninsar.plotting.render._chunk_svg import ChunkGridSVG

    actual = ChunkGridSVG(chunks, size=120).to_svg()
    expected = native_svg(chunks, size=120)
    assert _svg_tree(actual) == _svg_tree(expected)
    data = da.empty(tuple(map(sum, chunks)), chunks=chunks)
    array = InSARDataArray(data, dims=tuple(f"d{i}" for i in range(len(chunks))))
    html = array._repr_html_()
    _assert_native_table(html, data)
    details = html.split("<div class='xr-dask-details'>", 1)[1]
    start, end = details.index("<svg"), details.index("</svg>") + len("</svg>")
    assert _svg_tree(details[start:end]) == _svg_tree(expected)


@pytest.mark.parametrize("case", ["empty", "unknown", "scalar"])
def test_unsupported_svg_shapes_match_native_without_computation(case: str) -> None:
    """Empty, unknown and scalar arrays retain metadata without a chunk SVG."""
    if case == "empty":
        data = da.empty((0,), chunks=(1,))
    elif case == "unknown":
        source = da.arange(10, chunks=5)
        data = source[source > 5]
    else:
        data = da.asarray(1)
    array = InSARDataArray(data, dims=tuple(f"d{i}" for i in range(data.ndim)))
    tasks: list[object] = []
    with Callback(pretask=lambda key, *_: tasks.append(key)):
        html = array._repr_html_()
    assert not tasks
    _assert_native_table(html, data)
    assert "<svg" not in data._repr_html_()
    assert "<svg" not in html.split("<div class='xr-dask-details'>", 1)[1]


def test_eager_array_retains_value_display() -> None:
    """Eager data keep their ordinary value representation."""
    html = InSARDataArray(np.array([17, 29]), dims="x")._repr_html_()
    body = html.split("</style>", 1)[-1]
    assert "17" in body
    assert "29" in body
    assert "Dask graph" not in body
