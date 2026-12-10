"""Pair index identity, selection, and explicit codec contracts."""

from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from faninsar import Look, Looks, Pair, Pairs
from faninsar.interferograms.readers._indexed import (
    InSARDataArray,
    InterferogramDataset,
)
from faninsar.interferograms.readers._product_indexes import (
    decode_product_indexes,
    encode_product_indexes,
)

A = "20200101_20200113"
B = "20200113_20200125"
C = "20200125_20200206"


def product() -> InterferogramDataset:
    """Build a small view with independent support."""
    data = xr.Dataset({"v": ("pairs", [1, 2, 3])}, coords={"pairs": [A, B, C]})
    support = xr.DataArray(
        [True, False, True], dims="pairs", coords={"pairs": [A, B, C]}
    )
    return InterferogramDataset.from_dataset(data, supports={"v": support})


def test_pair_selection_orders_complete_rows_and_preserves_identity() -> None:
    """Typed and positional selectors keep all rows in requested order."""
    ds = product()
    for result in (ds.sel(pairs=[C, A, A]), ds.isel(pairs=[2, 0, 0])):
        assert result.pairs.names.tolist() == [C, A, A]
        assert result.v.values.tolist() == [3, 1, 1]
        assert result.v._faninsar_support.values.tolist() == [True, True, True]
        assert result.pairs is result.xindexes["pairs"]
        assert result.coords["pairs"].xindexes["pairs"] is result.pairs
        assert result["pairs"].xindexes["pairs"] is result.pairs
        assert result.v.pairs is result.v.xindexes["pairs"]
    assert ds.sel(pairs=Pair.from_name(B)).v.item() == 2
    assert ds.sel(pairs=Pairs.from_names([C, A])).v.values.tolist() == [3, 1]
    assert ds.isel(pairs=[-1, 0]).v.values.tolist() == [3, 1]
    assert ds.isel(pairs=slice(None, None, -1)).v.values.tolist() == [3, 2, 1]
    assert ds.sel(pairs=slice(C, A, -1)).v.values.tolist() == [3, 2, 1]
    assert ds.sel(pairs=[]).sizes["pairs"] == 0
    with pytest.raises(ValueError, match=r".+"):
        ds.sel(pairs="20200113_20200101")
    with pytest.raises(KeyError):
        ds.sel(pairs="20210101_20210113")


def test_bound_pair_collection_selection_and_index_protocol() -> None:
    """Collection calls return pairs while dataset calls retain xarray semantics."""
    ds = product()
    bound = ds.pairs
    assert bound is ds.xindexes["pairs"]
    selected = bound.sel(pairs=[C, A], dates=["2020-01-01", "2020-01-13"])
    assert type(selected) is Pairs
    assert selected.names.tolist() == [A]
    assert bound.isel(pairs=[2, 0], dates=[0, 1]).names.tolist() == [A]
    assert bound.sel(pairs=B).names.tolist() == [B]
    assert bound.isel(pairs=1).names.tolist() == [B]
    assert bound.sel(labels={"pairs": B}).dim_indexers == {"pairs": 1}
    assert bound.isel(indexers={"pairs": [2, 0]}).names.tolist() == [C, A]
    with pytest.raises(TypeError):
        bound.sel({"pairs": A}, dates=["2020-01-01"])
    with pytest.raises(TypeError):
        bound.isel({"pairs": [0]}, pairs=[0])
    with pytest.raises(TypeError):
        bound.sel(A)
    with pytest.raises(TypeError):
        bound.isel([0])
    view = ds.sel(pairs=[C, A])
    assert view.pairs is view.xindexes["pairs"]
    assert view.v._faninsar_support.values.tolist() == [True, True]
    assert ds.sel(pairs=B).sel(pairs=B).v.item() == 2


def test_pair_sortedness_is_derived_and_selection_preserves_rows() -> None:
    """Sortedness reflects current values, including duplicates and mutations."""
    assert Pairs.from_names([]).is_sorted
    assert Pairs.from_names([A]).is_sorted
    assert Pairs.from_names([A, A, C]).is_sorted
    canonical = Pairs(Pairs.from_names([C, A, A]).values)
    assert canonical.names.tolist() == [A, A, C]
    assert canonical.is_sorted
    graph = Pairs.from_names([C, A, C])
    assert not graph.is_sorted
    assert graph.copy().names.tolist() == [C, A, C]
    assert graph[::-1].names.tolist() == [C, A, C]
    assert graph[[1, 0, 1]].names.tolist() == [A, C, A]
    graph.values[:] = Pairs.from_names([A, A, C]).values
    assert graph.is_sorted
    with pytest.raises(AttributeError):
        graph.is_sorted = False


def test_array_pair_index_identity_and_coordinate_fallback() -> None:
    """Expose scientific indexes without changing ordinary coordinates."""
    ds = product()
    views = [
        ds.v,
        ds.v.sel(pairs=B),
        ds.v.sel(pairs=[]),
        ds.v.sel(pairs=[C, A]),
        ds.v.isel(pairs=[2, 0, 0]),
    ]
    for view in views:
        assert view.pairs is view.xindexes["pairs"]
        assert view.coords["pairs"].xindexes["pairs"] is view.pairs
        assert (
            view.pairs.to_pandas_index().tolist()
            == np.atleast_1d(view.coords["pairs"].values).tolist()
        )
    assert views[0].pairs.sbas_matrix().shape == (3, 3)
    np.testing.assert_equal(views[-1].values, [3, 1, 1])
    np.testing.assert_equal(views[-1]._faninsar_support.values, [True, True, True])
    ordinary = xr.DataArray([1, 2], dims="pairs", coords={"pairs": ["x", "y"]})
    typed = InSARDataArray.from_array(ordinary)
    assert isinstance(typed.pairs, xr.DataArray)
    assert isinstance(ordinary.pairs, xr.DataArray)
    missing = InSARDataArray.from_array(xr.DataArray([1], dims="x"))
    assert not hasattr(missing, "pairs")
    spatial = InterferogramDataset.from_dataset(
        xr.Dataset(
            {"v": (("pairs", "y", "x"), np.arange(12).reshape(3, 2, 2))},
            coords={"pairs": [A, B, C], "y": [0, 1], "x": [0, 1]},
        )
    ).v.isel(y=slice(0, 1), x=1)
    assert spatial.pairs is spatial.xindexes["pairs"]
    assert spatial.coords["pairs"].xindexes["pairs"] is spatial.pairs
    np.testing.assert_equal(spatial.values, [[1], [5], [9]])


def test_scalar_copy_alignment_and_codec(tmp_path: Path) -> None:
    """Scalar and vector indexes survive xarray and storage operations."""
    ds = product()
    scalar = ds.sel(pairs=B)
    assert scalar.sel(pairs=B).v.item() == 2
    with pytest.raises(ValueError, match=r".+"):
        scalar.isel(pairs=0)
    assert ds.isel(pairs=[1]).sizes["pairs"] == 1
    assert ds.copy().pairs.sbas_matrix().shape == (3, 3)
    with pytest.raises(ValueError, match=r".+"):
        ds.isel(pairs=[0, 0]).pairs.sbas_matrix()
    for buffer in (ds.pairs.values, ds.pairs.names, ds.pairs.edge_index):
        with pytest.raises(ValueError, match=r".+"):
            buffer.setflags(write=True)
    with pytest.raises(TypeError):
        ds.pairs.sort()
    left, right = xr.align(ds.isel(pairs=[0, 1]), ds.isel(pairs=[1, 2]), join="outer")
    np.testing.assert_equal(left.v.values, [1, 2, np.nan])
    np.testing.assert_equal(right.v.values, [np.nan, 2, 3])
    combined = xr.concat([ds.isel(pairs=[0, 1]), ds.isel(pairs=[2])], dim="pairs")
    assert combined.pairs.names.tolist() == [A, B, C]
    for value in (ds, scalar, ds.isel(pairs=[]), ds.isel(pairs=[2, 0, 2])):
        path = tmp_path / "index.nc"
        encode_product_indexes(value).to_netcdf(path, engine="scipy")
        with xr.open_dataset(path, engine="scipy") as stored:
            decoded = InterferogramDataset.from_dataset(
                decode_product_indexes(stored.load())
            )
        assert decoded.pairs.names.tolist() == value.pairs.names.tolist()
        np.testing.assert_equal(decoded.v.values, value.v.values)
        assert decoded.v.pairs is decoded.v.xindexes["pairs"]


def test_array_alignment_and_concat_keep_index_and_fail_closed_support() -> None:
    """Generic xarray operations preserve labels and values, not unproven support."""
    array = product().v
    left, right = xr.align(
        array.isel(pairs=[0, 1]), array.isel(pairs=[1, 2]), join="outer"
    )
    combined = xr.concat([array.isel(pairs=[2]), array.isel(pairs=[0, 1])], dim="pairs")
    for result, values in (
        (left, [1, 2, np.nan]),
        (right, [np.nan, 2, 3]),
        (combined, [3, 1, 2]),
    ):
        assert result.pairs is result.xindexes["pairs"]
        assert result.coords["pairs"].xindexes["pairs"] is result.pairs
        np.testing.assert_equal(result.values, values)
        assert getattr(result, "_faninsar_support", None) is None


def test_look_collection_is_distinct_from_one_look() -> None:
    """A one-item Looks remains a collection."""
    assert Looks([(5, 1), (10, 2)]) == Looks([Look(5, 1), Look(10, 2)])
    assert list(Looks([(5, 1)])) == [Look(5, 1)]


def test_look_index_and_codec(tmp_path: Path) -> None:
    """Range and azimuth are stored as integers for all index shapes."""
    from faninsar.interferograms.readers._product_indexes import BoundLooks

    for values, scalar in (([(5, 1), (10, 2)], False), ([(5, 1)], True), ([], False)):
        index = BoundLooks(values, scalar)
        dataset = xr.Dataset(coords=index.create_variables())
        if "looks" in dataset.xindexes:
            dataset = dataset.drop_indexes("looks")
        dataset = dataset.set_xindex("looks", BoundLooks)
        bound = dataset.xindexes["looks"]
        assert isinstance(bound, Looks)
        assert isinstance(bound, xr.Index)
        assert bound == Looks(values)
        assert hash(bound) == hash(BoundLooks(values, scalar))
        with pytest.raises(TypeError, match="read-only"):
            bound._values = ()
        with pytest.raises(TypeError, match="read-only"):
            bound.scalar = False
        if values:
            selected = dataset.sel(looks=(5, 1))
            assert selected.coords["looks"].ndim == 0
            assert selected.sel(looks=Look(5, 1)).coords["looks"].item() == (5, 1)
            assert isinstance(selected.xindexes["looks"], Looks)
        path = tmp_path / "looks.nc"
        encoded = encode_product_indexes(dataset)
        assert encoded.coords["_faninsar_look_range"].dtype.kind == "i"
        encoded.to_netcdf(path, engine="scipy")
        with xr.open_dataset(path, engine="scipy") as stored:
            decoded = decode_product_indexes(stored.load())
        assert decoded.xindexes["looks"].values == index.values
        assert decoded.coords["looks"].ndim == int(not scalar)


def test_look_index_alignment_concat_and_selection() -> None:
    """Bound collections retain labels and values across xarray operations."""
    from faninsar.interferograms.readers._product_indexes import bind_look_index

    dataset = bind_look_index(
        xr.Dataset({"v": ("looks", [1, 2, 3])}), [(5, 1), (10, 2), (20, 4)]
    )
    for selector in ([(20, 4), (5, 1)], Looks([Look(20, 4), Look(5, 1)])):
        selected = dataset.sel(looks=selector)
        assert selected.xindexes["looks"] == Looks([(20, 4), (5, 1)])
        assert selected.v.values.tolist() == [3, 1]
    assert dataset.sel(looks=[5, 1]).v.item() == 1
    left, right = xr.align(
        dataset.isel(looks=[0, 1]), dataset.isel(looks=[1, 2]), join="outer"
    )
    np.testing.assert_equal(left.v.values, [1, 2, np.nan])
    np.testing.assert_equal(right.v.values, [np.nan, 2, 3])
    combined = xr.concat(
        [dataset.isel(looks=[2]), dataset.isel(looks=[0, 1])], dim="looks"
    )
    assert combined.xindexes["looks"] == Looks([(20, 4), (5, 1), (10, 2)])
    assert combined.v.values.tolist() == [3, 1, 2]


@pytest.mark.parametrize("method", ["compute", "load"])
def test_look_inventory_compute_retains_lazy_independent_grids(method: str) -> None:
    """Loading inventory metadata preserves look selection without reading leaves."""
    import dask.array as da
    from dask import delayed

    from faninsar.interferograms.readers._indexed import build_look_inventory

    def unreadable() -> np.ndarray:
        message = "inventory metadata must not read raster payloads"
        raise AssertionError(message)

    leaves = {}
    for look, shape in (((5, 1), (1, 2)), ((10, 2), (2, 1))):
        data = da.from_delayed(
            delayed(unreadable)(), shape=(1, *shape), dtype=np.float32
        )
        leaves[look] = InterferogramDataset.from_dataset(
            xr.Dataset({"v": (("pairs", "y", "x"), data)}, coords={"pairs": [A]})
        )
    inventory = build_look_inventory(leaves)
    expected = {look: inventory.sel(looks=look) for look in leaves}
    result = getattr(inventory, method)()
    assert result.available_looks == inventory.available_looks
    xr.testing.assert_equal(result.coords["pairs"], inventory.coords["pairs"])
    xr.testing.assert_equal(result.available("v"), inventory.available("v"))
    for look, leaf in leaves.items():
        selected = result.sel(looks=look)
        xr.testing.assert_equal(selected.coords, expected[look].coords)
        assert selected.v.shape == leaf.v.shape
        xr.testing.assert_equal(
            selected.coords["pairs"].variable, leaf.coords["pairs"].variable
        )
        assert isinstance(selected.v.data, da.Array)


def test_look_inventory_preserves_grid_scope_and_availability() -> None:
    """Different grids expose availability without constructing a dense raster."""
    from faninsar.interferograms.readers._indexed import build_look_inventory

    first = InterferogramDataset.from_dataset(
        xr.Dataset({"v": ("pairs", [1, 2])}, coords={"pairs": [A, B]})
    )
    second = InterferogramDataset.from_dataset(
        xr.Dataset({"v": ("pairs", [20, 30])}, coords={"pairs": [B, C]})
    )
    inventory = build_look_inventory({(5, 1): first, (10, 2): second})
    assert set(inventory.data_vars) == {"v"}
    assert not any(name.startswith("available_") for name in inventory.variables)
    assert inventory.looks is inventory.xindexes["looks"]
    assert isinstance(inventory.looks, Looks)
    assert inventory.coords["looks"].xindexes["looks"] is inventory.looks
    assert inventory.available("v").values.tolist() == [
        [True, True, False],
        [False, True, True],
    ]
    ordered = inventory.sel(looks=[(10, 2), (5, 1)])
    assert ordered.looks is ordered.xindexes["looks"]
    assert ordered.looks == Looks([(10, 2), (5, 1)])
    assert ordered.coords["looks"].values.tolist() == [(10, 2), (5, 1)]
    assert inventory.sel(looks=[]).sizes["looks"] == 0
    singleton = inventory.isel(looks=[1])
    assert singleton.looks is singleton.xindexes["looks"]
    assert singleton.sizes["looks"] == 1
    scalar = singleton.sel(looks=(10, 2))
    assert scalar.looks == Look(10, 2)
    assert isinstance(scalar.xindexes["looks"], Looks)
    assert list(scalar.xindexes["looks"]) == [scalar.looks]
    assert "looks" not in scalar.dims
    assert scalar.sel(looks=(10, 2)).v.values.tolist() == [20, 30]
    with pytest.raises(ValueError, match=r".+"):
        scalar.isel(looks=0)
    with pytest.raises(KeyError):
        singleton.sel(looks=(5, 1))
    with pytest.raises(ValueError, match="unique"):
        inventory.sel(looks=[(5, 1), (5, 1)])
    narrowed = inventory.sel(pairs=[C, A]).sel(looks=(10, 2))
    assert narrowed.pairs.names.tolist() == [C]
    assert narrowed.v.values.tolist() == [30]
    with pytest.raises(KeyError):
        inventory.sel(looks=(99, 99))


def test_scoped_inventory_leaf_roundtrip(tmp_path: Path) -> None:
    """Persist independent selected leaves and restore their inventory."""
    from faninsar.interferograms.readers._indexed import (
        build_look_inventory,
        selected_look_leaves,
    )

    first = InterferogramDataset.from_dataset(
        xr.Dataset({"v": ("pairs", [1, 2])}, coords={"pairs": [A, B]})
    )
    second = InterferogramDataset.from_dataset(
        xr.Dataset({"v": ("pairs", [20, 30])}, coords={"pairs": [B, C]})
    )
    scoped = build_look_inventory({(5, 1): first, (10, 2): second}).sel(
        pairs=[A, C], looks=[(10, 2), (5, 1)]
    )
    recovered = {}
    for look, leaf in selected_look_leaves(scoped).items():
        path = tmp_path / f"{look.range}-{look.azimuth}.nc"
        encode_product_indexes(leaf).to_netcdf(path, engine="scipy")
        with xr.open_dataset(path, engine="scipy") as stored:
            recovered[look] = InterferogramDataset.from_dataset(
                decode_product_indexes(stored.load())
            )
    restored = build_look_inventory(recovered)
    assert restored.coords["looks"].values.tolist() == [(10, 2), (5, 1)]
    assert restored.pairs.names.tolist() == [A, C]
    assert restored.sel(looks=(10, 2)).v.values.tolist() == [30]
    assert restored.sel(looks=(5, 1)).v.values.tolist() == [1]
    assert selected_look_leaves(scoped.sel(looks=[])) == {}
    with pytest.raises(ValueError, match="unique"):
        scoped.isel(looks=[0, 0])


def test_inventory_variable_retains_pairs_and_native_grid_metadata() -> None:
    """Variable-first pair selection reaches each independently gridded raster."""
    from faninsar.interferograms.readers._indexed import build_look_inventory

    attrs = {"units": "1", "faninsar:role": "complex"}
    first_values = np.arange(12, dtype=np.complex64).reshape(2, 2, 3)
    second_values = (100 + np.arange(4, dtype=np.complex128)).reshape(2, 1, 2)
    first = InterferogramDataset.from_dataset(
        xr.Dataset(
            {"complex": (("pairs", "y", "x"), first_values, attrs)},
            coords={"pairs": [A, B], "y": [0, 1], "x": [0, 1, 2]},
        )
    )
    second = InterferogramDataset.from_dataset(
        xr.Dataset(
            {"complex": (("pairs", "y", "x"), second_values, attrs)},
            coords={"pairs": [B, C], "y": [0], "x": [0, 1]},
        )
    )
    inventory = build_look_inventory({(5, 1): first, (10, 2): second})
    variable = inventory.complex
    assert variable.sizes["pairs"] == inventory.sizes["pairs"] == 3
    assert variable.coords["pairs"].values.tolist() == [A, B, C]
    assert inventory.pairs.names.tolist() == [A, B, C]
    assert {"x", "y"}.isdisjoint(variable.dims)
    assert {"x", "y"}.isdisjoint(variable.coords)
    assert variable.attrs["units"] == "1"
    assert variable.attrs["faninsar:role"] == "complex"
    native_dtypes = variable.attrs["faninsar:grid_dtypes"]
    assert {dtype for _, dtype in native_dtypes} == {"complex64", "complex128"}
    for look, expected in (((5, 1), first_values[:1]), ((10, 2), second_values[1:])):
        actual = variable.sel(pairs=[C, A]).sel(looks=look)
        dataset_first = inventory.sel(pairs=[C, A], looks=look).complex
        xr.testing.assert_equal(actual, dataset_first)
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual.values, expected)


def test_empty_grid_inventory_has_known_variable_availability() -> None:
    """Empty planned graphs still expose explicit zero-row availability."""
    from faninsar.interferograms.readers._indexed import build_look_inventory

    empty = InterferogramDataset.from_dataset(xr.Dataset(coords={"pairs": []}))
    inventory = build_look_inventory({(1, 1): empty})
    assert inventory.available("complex").shape == (1, 0)
    assert inventory.available("coherence").shape == (1, 0)
    assert inventory.sel(looks=(1, 1)).pairs.names.tolist() == []


def test_inventory_sparse_custom_variable_and_selection() -> None:
    """Availability remains metadata for sparse and newly named variables."""
    from faninsar.interferograms.readers._indexed import build_look_inventory

    first = InterferogramDataset.from_dataset(
        xr.Dataset({"new_field": ("pairs", [1, 2])}, coords={"pairs": [A, B]})
    )
    second = InterferogramDataset.from_dataset(
        xr.Dataset({"other": ("pairs", [3])}, coords={"pairs": [C]})
    )
    inventory = build_look_inventory({(5, 1): first, (10, 2): second})
    assert set(inventory.data_vars) == {"new_field", "other"}
    assert inventory.available("new_field").values.tolist() == [
        [True, True, False],
        [False, False, False],
    ]
    selected = inventory.sel(looks=[(10, 2), (5, 1)], pairs=[C, A])
    assert set(selected.data_vars) == {"new_field", "other"}
    assert selected.available("new_field").values.tolist() == [
        [False, False],
        [False, True],
    ]
    scalar_pair = inventory.sel(pairs=A)
    assert scalar_pair.available("new_field").dims == ("looks",)
    assert scalar_pair.available("new_field").values.tolist() == [True, False]
    scalar_look = inventory.sel(looks=(5, 1))
    assert scalar_look.new_field.values.tolist() == [1, 2]
    assert not any(name.startswith("available_") for name in scalar_look.variables)
    with pytest.raises(KeyError):
        inventory.available("missing")
