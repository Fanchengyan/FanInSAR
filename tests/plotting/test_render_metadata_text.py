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
