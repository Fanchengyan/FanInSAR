"""Frozen native layouts and safety checks for owned metadata and text."""

from __future__ import annotations

import numpy as np
import xarray as xr
from xarray.backends import BackendArray
from xarray.core import indexing

from faninsar.plotting.render._metadata import DisplaySettings, project_display
from faninsar.plotting.render.formatting import render_text


# Captured from xarray 2025.12.0 before replacing the owned rendering path.
DATASET_REFERENCE = """<xarray.Dataset> Size: 48B
Dimensions:  (x: 3)
Coordinates:
  * x        (x) int64 24B 10 20 30
Data variables:
    signal   (x) int64 24B 1 2 3
Attributes:
    note:     demo"""
ARRAY_REFERENCE = """<xarray.DataArray 'signal' (x: 3)> Size: 24B
array([1, 2, 3])
Coordinates:
  * x        (x) int64 24B 10 20 30"""
TREE_REFERENCE = """<xarray.DataTree>
Group: /
│   Dimensions:  (x: 3)
│   Coordinates:
│     * x        (x) int64 24B 10 20 30
│   Data variables:
│       signal   (x) int64 24B 1 2 3
│   Attributes:
│       note:     demo
└── Group: /child
        Dimensions:  ()
        Data variables:
            b        int64 8B 1"""


def test_frozen_native_layouts() -> None:
    dataset = xr.Dataset(
        {"signal": ("x", np.array([1, 2, 3]))},
        coords={"x": [10, 20, 30]},
        attrs={"note": "demo"},
    )
    tree = xr.DataTree.from_dict({"/": dataset, "/child": xr.Dataset({"b": ((), 1)})})
    for view, reference, title in (
        (dataset, DATASET_REFERENCE, "Dataset"),
        (dataset.signal, ARRAY_REFERENCE, "DataArray"),
        (tree, TREE_REFERENCE, "DataTree"),
    ):
        actual = render_text(project_display(view, title=f"faninsar.{title}"))
        assert actual == reference.replace("xarray.", "faninsar.", 1)


def test_lazy_backend_never_reads_and_inherited_coordinates_are_marked() -> None:
    class FailOnRead(BackendArray):
        shape = (3,)
        dtype = np.dtype("int64")

        def __getitem__(self, key: object) -> object:
            raise AssertionError("display read lazy backend")

    variable = xr.Variable("x", indexing.LazilyIndexedArray(FailOnRead()))
    dataset = xr.Dataset({"lazy": variable}, coords={"x": [10, 20, 30]})
    tree = xr.DataTree.from_dict({"/": dataset, "/child": xr.Dataset()})
    model = project_display(tree, title="faninsar.Tree")
    assert model.node.data_vars[0].preview == "[3 values with dtype=int64]"
    assert model.node.children[0].coordinates[0].inherited
    assert "10 20 30" in render_text(model)


def test_eager_values_are_bounded_and_preserve_2d_shape() -> None:
    view = xr.DataArray(np.arange(6).reshape(2, 3), dims=("y", "x"))
    model = project_display(view, title="faninsar.Array")
    assert model.variable is not None
    assert model.variable.details == "array([[0, 1, 2],\n       [3, 4, 5]])"
    assert "Dimensions without coordinates: y, x" in render_text(model)
    bounded = project_display(
        view, title="faninsar.Array", settings=DisplaySettings(max_preview=2)
    )
    assert bounded.variable is not None
    assert bounded.variable.preview == "0 1 ..."


def test_dask_preview_does_not_compute() -> None:
    import dask.array as da
    from dask import delayed

    @delayed
    def fail() -> np.ndarray:
        raise AssertionError("display computed data")

    view = xr.DataArray(da.from_delayed(fail(), shape=(3,), dtype=np.int64), dims="x")
    model = project_display(view, title="faninsar.Array")
    assert model.variable is not None
    assert "chunksize=(3,)" in model.variable.preview


def test_memmap_views_are_not_read(tmp_path) -> None:
    mapped = np.memmap(tmp_path / "mapped.bin", dtype="i4", mode="w+", shape=(3,))
    mapped[:] = [1234, 2345, 3456]
    view = np.asarray(mapped)
    assert type(view) is np.ndarray
    model = project_display(xr.Dataset({"v": ("x", view)}), title="faninsar.Dataset")
    assert "1234" not in render_text(model)
    assert "[3 values with dtype=int32]" in model.node.data_vars[0].preview


def test_collapsed_sections_and_tree_inherited_dimensions() -> None:
    ds = xr.Dataset({"a": ("x", [1]), "b": ("x", [2])}, coords={"x": [1]})
    with xr.set_options(display_expand_coords=False, display_max_rows=1):
        actual = render_text(project_display(ds, title="faninsar.Dataset"))
        assert actual == repr(ds).replace("xarray.Dataset", "faninsar.Dataset", 1)
    tree = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(coords={"x": [1, 2]}),
            "/child": xr.Dataset({"y": ("x", [3, 4])}),
        }
    )
    child = render_text(project_display(tree, title="faninsar.Tree")).split(
        "Group: /child"
    )[1]
    assert "Dimensions without coordinates" not in child


def test_eager_large_matrix_keeps_native_shape() -> None:
    view = xr.DataArray(np.arange(25).reshape(5, 5), dims=("y", "x"))
    actual = render_text(project_display(view, title="faninsar.DataArray"))
    assert actual == repr(view).replace("xarray.DataArray", "faninsar.DataArray", 1)


def test_numeric_multiindex_matches_native() -> None:
    import pandas as pd

    index = pd.MultiIndex.from_product([[1, 2], [3, 4]], names=["a", "b"])
    view = xr.Dataset(
        {"v": ("z", np.arange(4))},
        coords=xr.Coordinates.from_pandas_multiindex(index, "z"),
    )
    assert render_text(project_display(view, title="faninsar.Dataset")) == repr(
        view
    ).replace("xarray.Dataset", "faninsar.Dataset", 1)


def test_memoryview_buffer_is_not_sampled() -> None:
    raw = bytearray(np.array([1234, 2345], dtype=np.int32).tobytes())
    view = np.frombuffer(memoryview(raw), dtype=np.int32)
    model = project_display(xr.Dataset({"v": ("x", view)}), title="faninsar.Dataset")
    assert "1234" not in render_text(model)
    assert model.node.data_vars[0].preview == "[2 values with dtype=int32]"


def test_range_index_preview_is_bounded() -> None:
    import pandas as pd

    from faninsar.plotting.render._metadata import _variable

    index = xr.indexes.PandasIndex(pd.RangeIndex(0, 10**12), "x")
    variable = xr.Variable("x", np.arange(2))
    result = _variable("x", variable, DisplaySettings(max_preview=2), index=index)
    assert result.preview == "0 1 ..."


def test_numpy_backed_string_and_date_values() -> None:
    strings = xr.Dataset({"value": ("x", np.array(["one", "two"]))})
    assert "'one' 'two'" in render_text(project_display(strings, title="Dataset"))
    dates = xr.Dataset(
        coords={"date": np.array(["2020-01-01", "2020-01-02"], dtype="datetime64[ns]")}
    )
    rendered = render_text(project_display(dates, title="Dataset"))
    assert "2020-01-01" in rendered and "2020-01-02" in rendered


def test_string_multiindex_and_index_details_match_values() -> None:
    import pandas as pd

    index = pd.MultiIndex.from_product(
        [["IW1_001", "IW1_002"], ["20200101_20200113", "20200113_20200125"]],
        names=["burst", "pair"],
    )
    view = xr.Dataset(coords=xr.Coordinates.from_pandas_multiindex(index, "z"))
    settings = DisplaySettings(max_preview=2)
    model = project_display(view, title="faninsar.Dataset", settings=settings)
    text = render_text(model)
    assert "'IW1_001' 'IW1_001'" in text
    assert "'20200101_20200113'" in text
    summary = model.node.indexes[0].summary
    assert "burst" in summary and "pair" in summary
    assert "('IW1_001', '20200101_20200113')" in summary
    assert "..." in summary
    plain = xr.Dataset(coords={"pair": ["20200101_20200113", "20200113_20200125"]})
    assert (
        "20200101_20200113" in project_display(plain, title="x").node.indexes[0].summary
    )


def test_index_memmap_is_opaque(tmp_path) -> None:
    import pandas as pd

    from faninsar.plotting.render._metadata import _index_items

    mapped = np.memmap(tmp_path / "index.bin", dtype="i4", mode="w+", shape=(2,))
    mapped[:] = [1234, 2345]
    index = pd.Index(np.asarray(mapped), copy=False)
    assert _index_items(index, DisplaySettings()) is None


def test_dask_does_not_invent_meta_type() -> None:
    """Masked Dask metadata stays truthful without executing tasks."""
    import dask.array as da
    from dask.callbacks import Callback

    masked = da.from_array(np.ma.array([1, 2], mask=[False, True]), chunks=1)
    view = xr.DataArray(masked, dims="x")
    actual_data = view.data
    assert isinstance(actual_data, da.Array)

    def forbid_task(*_args: object, **_kwargs: object) -> None:
        message = "display must not compute Dask tasks"
        raise AssertionError(message)

    with Callback(pretask=forbid_task):
        model = project_display(view, title="x")
    assert model.variable is not None
    expected_type = (
        "np.MaskedArray"
        if type(actual_data._meta) is np.ma.MaskedArray
        else "np.ndarray"
    )
    assert f"meta={expected_type}" in model.variable.preview
    assert model.variable.details == repr(actual_data)


def test_tree_named_root_and_subtree_full_frozen_text() -> None:
    """Match original xarray 2025.12 tree layout, including attr-only leaves."""
    tree = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(coords={"x": [1, 2]}),
            "/child": xr.Dataset({"y": ("x", [3, 4])}, attrs={"a": (1, 2)}),
            "/child/leaf": xr.Dataset(attrs={"description": "error"}),
        }
    )
    tree.name = "root"
    expected_root = """<faninsar.Tree 'root'>
Group: /
│   Dimensions:  (x: 2)
│   Coordinates:
│     * x        (x) int64 16B 1 2
└── Group: /child
    │   Dimensions:  (x: 2)
    │   Data variables:
    │       y        (x) int64 16B 3 4
    │   Attributes:
    │       a:        (1, 2)
    └── Group: /child/leaf
            Attributes:
                description:  error"""
    expected_child = """<faninsar.Tree 'child'>
Group: /child
│   Dimensions:  (x: 2)
│   Inherited coordinates:
│     * x        (x) int64 16B 1 2
│   Data variables:
│       y        (x) int64 16B 3 4
│   Attributes:
│       a:        (1, 2)
└── Group: /child/leaf
        Attributes:
            description:  error"""
    assert render_text(project_display(tree, title="faninsar.Tree")) == expected_root
    assert (
        render_text(project_display(tree["child"], title="faninsar.Tree"))
        == expected_child
    )


def test_attribute_metadata_is_complete_with_text_row_limits() -> None:
    """Keep all attributes for HTML while text shows the requested rows."""
    attrs = {f"attribute_{i}": f"value_{i}" for i in range(20)}
    tree = xr.DataTree(dataset=xr.Dataset(attrs=attrs))
    settings = DisplaySettings(width=35, max_rows=4)
    model = project_display(tree, title="faninsar.Tree", settings=settings)
    assert len(model.node.attrs) == 20
    from faninsar.plotting.render.formatting_html import render_html

    html = render_html(model, settings)
    assert all(key in html for key in attrs)
    text = render_text(model, settings)
    assert "Attributes: (4/20)" in text
    assert "attribute_0" in text and "attribute_19" in text
    assert "attribute_10" not in text


def test_bound_pair_preview_is_bounded_without_pandas_projection(monkeypatch) -> None:
    """Pair labels remain visible without projecting or formatting the full graph."""
    from faninsar.interferograms.readers._product_indexes import BoundPairs
    from faninsar.plotting.render._metadata import (
        DisplaySettings,
        _index_summary,
        _variable,
    )

    index = BoundPairs(["20200101_20200113", "20200113_20200125", "20200125_20200206"])
    variable = index.create_variables()["pairs"]

    def fail_projection(_self):
        raise AssertionError("display must not project the full pair index")

    monkeypatch.setattr(BoundPairs, "to_pandas_index", fail_projection)
    settings = DisplaySettings(max_preview=2)
    preview = _variable("pairs", variable, settings, index=index).preview
    summary = _index_summary(index, ["pairs"], settings)
    assert "20200101_20200113" in preview and "20200113_20200125" in preview
    assert "20200125_20200206" not in preview and preview.endswith("...")
    assert "20200101_20200113" in summary and "20200125_20200206" not in summary
