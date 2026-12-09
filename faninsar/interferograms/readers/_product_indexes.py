"""Domain indexes and their explicit storage codec for product datasets."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, overload

import numpy as np
import pandas as pd
import xarray as xr
from xarray.core.indexes import PandasIndex
from xarray.core.indexing import IndexSelResult

from faninsar.core.pair import Pair, Pairs, PositionSelector
from faninsar.core.sar_tools import Look, Looks, normalize_look_selection
from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from datetime import date

logger = setup_logger(__name__)
_UNSET = object()


class BoundPairs(Pairs, xr.Index):
    """Read-only scientific pair collection bound to an xarray coordinate."""

    __slots__ = ("_frozen", "_pd", "_scalar")

    def __init__(self, names: Any, scalar: bool = False) -> None:
        object.__setattr__(self, "_frozen", False)
        parsed = Pairs.from_names(list(names))
        Pairs.__init__(self, parsed.values, sort=False)
        for name in ("_values", "_dates", "_edge_index", "_names"):
            value = getattr(self, name)
            object.__setattr__(
                self,
                name,
                np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape),
            )
        object.__setattr__(
            self, "_pd", PandasIndex(pd.Index(self.names, name="pairs"), "pairs")
        )
        object.__setattr__(self, "_scalar", scalar)
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            logger.error("cannot mutate a bound pair index")
            message = "bound pairs are read-only"
            raise TypeError(message)
        object.__setattr__(self, name, value)

    def sort(self, *args: Any, **kwargs: Any) -> Any:
        """Reject in-place sorting of the bound index."""
        if kwargs.get("inplace", args[2] if len(args) > 2 else True):
            logger.error("cannot sort a bound pair index in place")
            message = "bound pairs are read-only"
            raise TypeError(message)
        return Pairs(self.values, sort=False).sort(*args, **kwargs)

    @classmethod
    def from_variables(cls, variables: Any, *, options: Any) -> BoundPairs:
        """Construct from the pair coordinate."""
        del options
        variable = variables["pairs"]
        return cls(np.atleast_1d(variable.values).tolist(), variable.ndim == 0)

    def create_variables(self, variables: Any = None) -> dict[str, xr.Variable]:
        """Create the scalar or dimensioned pair coordinate."""
        del variables
        values = self.names[0] if self._scalar else self.names
        return {"pairs": xr.Variable(() if self._scalar else ("pairs",), values)}

    def to_pandas_index(self) -> pd.Index:
        """Return the pandas projection."""
        return self._pd.to_pandas_index().copy()

    def _pair_name_index(self) -> pd.Index:
        """Reuse the immutable pandas index to resolve pair labels."""
        return self._pd.index

    def _current_dates(self) -> np.ndarray:
        """Reuse the immutable acquisition axis of the bound index."""
        return self._dates

    @overload
    def isel(self, indexers: Mapping[Any, Any]) -> BoundPairs: ...

    @overload
    def isel(
        self,
        *,
        pairs: PositionSelector | None = None,
        dates: PositionSelector | None = None,
    ) -> Pairs: ...

    def isel(
        self, indexers: Any = _UNSET, *, pairs: Any = _UNSET, dates: Any = _UNSET
    ) -> Pairs | BoundPairs:
        """Select a detached collection or resolve xarray index positions."""
        if indexers is _UNSET:
            return Pairs.isel(
                self,
                pairs=None if pairs is _UNSET else pairs,
                dates=None if dates is _UNSET else dates,
            )
        if pairs is not _UNSET or dates is not _UNSET:
            message = "cannot combine xarray indexers with pair or date selectors"
            logger.error(message)
            raise TypeError(message)
        if not isinstance(indexers, Mapping):
            message = "xarray indexers must be a mapping"
            logger.error(message)
            raise TypeError(message)
        if "pairs" not in indexers:
            return self
        index = indexers["pairs"]
        if hasattr(index, "data") and not isinstance(index, np.ndarray):
            index = index.data
        if isinstance(index, slice) and index.indices(len(self)) == (0, len(self), 1):
            return self
        result = np.asarray(self.names[index])
        return type(self)(np.atleast_1d(result), result.ndim == 0)

    @overload
    def sel(
        self,
        labels: Mapping[Any, Any],
        method: Any = None,
        tolerance: Any = None,
    ) -> IndexSelResult: ...

    @overload
    def sel(
        self,
        *,
        pairs: Pair | Pairs | str | Iterable[Pair | str] | slice | None = None,
        dates: str
        | date
        | np.datetime64
        | Iterable[str | date | np.datetime64]
        | slice
        | None = None,
    ) -> Pairs: ...

    def sel(
        self,
        labels: Any = _UNSET,
        method: Any = None,
        tolerance: Any = None,
        *,
        pairs: Any = _UNSET,
        dates: Any = _UNSET,
    ) -> Pairs | IndexSelResult:
        """Select a detached collection or resolve xarray index labels."""
        if method is not None or tolerance is not None:
            message = "pair selection supports exact labels only"
            logger.error(message)
            raise ValueError(message)
        if labels is _UNSET:
            return Pairs.sel(
                self,
                pairs=None if pairs is _UNSET else pairs,
                dates=None if dates is _UNSET else dates,
            )
        if pairs is not _UNSET or dates is not _UNSET:
            message = "cannot combine xarray labels with pair or date selectors"
            logger.error(message)
            raise TypeError(message)
        if not isinstance(labels, Mapping):
            message = "xarray labels must be a mapping"
            logger.error(message)
            raise TypeError(message)
        selector = labels["pairs"]
        if self._scalar and isinstance(selector, slice):
            raise KeyError(selector)
        positions = self._pair_label_indexer(selector)
        if self._scalar:
            if isinstance(positions, (int, np.integer)):
                return IndexSelResult({})
            raise KeyError(selector)
        return IndexSelResult({"pairs": positions})

    def equals(self, other: Any, *, exclude: Any = None) -> bool:
        """Compare index values and dimensionality."""
        del exclude
        return (
            isinstance(other, BoundPairs)
            and self._scalar == other._scalar
            and self._pd.equals(other._pd)
        )

    def join(self, other: BoundPairs, how: str = "inner") -> BoundPairs:
        """Join pair indexes using pandas alignment semantics."""
        return type(self)(self._pd.join(other._pd, how).index)

    def reindex_like(self, other: BoundPairs) -> Any:
        """Resolve positions for xarray alignment."""
        return self._pd.reindex_like(other._pd)

    @classmethod
    def concat(cls, indexes: Any, dim: str, positions: Any = None) -> BoundPairs:
        """Concatenate pair indexes."""
        return cls(
            PandasIndex.concat([index._pd for index in indexes], dim, positions).index
        )

    def _copy(self, deep: bool = True, memo: Any = None) -> BoundPairs:
        del deep, memo
        # The index and all backing buffers are immutable.
        return self

    def __copy__(self) -> BoundPairs:
        return self._copy()

    def __deepcopy__(self, memo: Any) -> BoundPairs:
        return self._copy()


class BoundLooks(Looks, xr.Index):
    """Index range-first look identities without aligning physical grids."""

    __slots__ = ("_frozen", "_scalar")

    def __init__(self, values: Any, scalar: bool = False) -> None:
        object.__setattr__(self, "_frozen", False)
        Looks.__init__(self, values)
        object.__setattr__(self, "_scalar", scalar)
        object.__setattr__(self, "_frozen", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_frozen", False):
            logger.error("cannot mutate a bound look index")
            message = "bound looks are read-only"
            raise TypeError(message)
        object.__setattr__(self, name, value)

    def __hash__(self) -> int:
        """Hash immutable identities consistently with collection equality."""
        return hash(self._values)

    @property
    def values(self) -> tuple[Look, ...]:
        """Return immutable ordered look identities."""
        return self._values

    @property
    def scalar(self) -> bool:
        """Return whether the coordinate has scalar shape."""
        return self._scalar

    @classmethod
    def from_variables(cls, variables: Any, *, options: Any) -> BoundLooks:
        """Build the index from a tuple-valued coordinate."""
        del options
        variable = variables["looks"]
        values = (
            [variable.values.item()] if variable.ndim == 0 else variable.values.tolist()
        )
        return cls(values, variable.ndim == 0)

    def create_variables(self, variables: Any = None) -> dict[str, xr.Variable]:
        """Create a scalar or vector coordinate of look tuples."""
        del variables
        values = np.empty(len(self.values), dtype=object)
        values[:] = [tuple(value) for value in self.values]
        if self.scalar:
            scalar = np.empty((), dtype=object)
            scalar[()] = values[0]
            return {"looks": xr.Variable((), scalar)}
        return {"looks": xr.Variable(("looks",), values)}

    def to_pandas_index(self) -> pd.Index:
        """Project to a pandas index of tuple identities."""
        return pd.Index(
            [tuple(value) for value in self.values], tupleize_cols=False, name="looks"
        )

    def isel(self, indexers: Any) -> BoundLooks:
        """Select positional identities."""
        if "looks" not in indexers:
            return self
        selected = np.arange(len(self.values))[indexers["looks"]]
        return type(self)(
            [self.values[i] for i in np.atleast_1d(selected)], np.ndim(selected) == 0
        )

    def sel(
        self, labels: Any, method: Any = None, tolerance: Any = None
    ) -> IndexSelResult:
        """Resolve scalar or vector look labels in requested order."""
        if method is not None or tolerance is not None:
            message = "look selection supports exact labels only"
            logger.error(message)
            raise ValueError(message)
        value = labels["looks"]
        selected, scalar = normalize_look_selection(value)
        positions = []
        for look in selected:
            if look not in self.values:
                logger.error("look is unavailable: %s", look)
                raise KeyError(look)
            positions.append(self.values.index(look))
        if self.scalar:
            if scalar and positions == [0]:
                return IndexSelResult({})
            raise KeyError(value)
        return IndexSelResult(
            {"looks": positions[0] if scalar else np.asarray(positions, dtype=np.intp)}
        )

    def equals(self, other: Any, *, exclude: Any = None) -> bool:
        """Compare look values and dimensionality."""
        del exclude
        return (
            isinstance(other, BoundLooks)
            and self.values == other.values
            and self.scalar == other.scalar
        )

    def join(self, other: BoundLooks, how: str = "inner") -> BoundLooks:
        """Join look identities without changing their factors."""
        joined = self.to_pandas_index().join(other.to_pandas_index(), how=how)
        return type(self)(joined.tolist())

    def reindex_like(self, other: BoundLooks) -> dict[str, np.ndarray]:
        """Find the source positions for an aligned look index."""
        return {"looks": self.to_pandas_index().get_indexer(other.to_pandas_index())}

    @classmethod
    def concat(cls, indexes: Any, dim: str, positions: Any = None) -> BoundLooks:
        """Concatenate ordered look indexes."""
        pandas_indexes = [
            PandasIndex(index.to_pandas_index(), dim) for index in indexes
        ]
        return cls(PandasIndex.concat(pandas_indexes, dim, positions).index.tolist())

    def _copy(self, deep: bool = True, memo: Any = None) -> BoundLooks:
        del deep, memo
        return self

    def __copy__(self) -> BoundLooks:
        return self._copy()

    def __deepcopy__(self, memo: Any) -> BoundLooks:
        return self._copy(memo=memo)


def encode_product_indexes(dataset: xr.Dataset) -> xr.Dataset:
    """Encode product indexes as storage-native coordinates."""
    result = dataset
    if isinstance(result.xindexes.get("pairs"), BoundPairs):
        result = result.drop_indexes("pairs")
    looks = result.xindexes.get("looks")
    if isinstance(looks, BoundLooks):
        result = result.drop_indexes("looks").drop_vars("looks")
        dims = () if looks.scalar else ("looks",)
        range_values = np.array([value.range for value in looks.values], dtype=np.int64)
        azimuth_values = np.array(
            [value.azimuth for value in looks.values], dtype=np.int64
        )
        if looks.scalar:
            range_values, azimuth_values = range_values[0], azimuth_values[0]
        result = result.assign_coords(
            _faninsar_look_range=(dims, range_values),
            _faninsar_look_azimuth=(dims, azimuth_values),
        )
    return result


def decode_product_indexes(dataset: xr.Dataset) -> xr.Dataset:
    """Rebind stored pair and look coordinates to scientific indexes."""
    if (
        "_faninsar_look_range" in dataset.coords
        and "_faninsar_look_azimuth" in dataset.coords
    ):
        ranges = dataset.coords["_faninsar_look_range"]
        azimuths = dataset.coords["_faninsar_look_azimuth"]
        scalar = ranges.ndim == 0
        values = [
            Look(int(r), int(a))
            for r, a in zip(
                np.atleast_1d(ranges.values),
                np.atleast_1d(azimuths.values),
                strict=True,
            )
        ]
        index = BoundLooks(values, scalar)
        dataset = dataset.drop_vars(["_faninsar_look_range", "_faninsar_look_azimuth"])
        dataset = dataset.assign_coords(index.create_variables())
        if "looks" in dataset.xindexes:
            dataset = dataset.drop_indexes("looks")
        dataset = dataset.set_xindex("looks", BoundLooks)
    if "pairs" not in dataset.coords or isinstance(
        dataset.xindexes.get("pairs"), BoundPairs
    ):
        return dataset
    if "pairs" in dataset.xindexes:
        dataset = dataset.drop_indexes("pairs")
    return dataset.set_xindex("pairs", BoundPairs)


def bind_look_index(
    dataset: xr.Dataset, values: Any, *, scalar: bool = False
) -> xr.Dataset:
    """Attach a scalar or dimensioned range-first look coordinate."""
    index = BoundLooks(values, scalar)
    if "looks" in dataset.xindexes:
        dataset = dataset.drop_indexes("looks")
    if "looks" in dataset.coords:
        dataset = dataset.drop_vars("looks")
    dataset = dataset.assign_coords(index.create_variables())
    if "looks" in dataset.xindexes:
        dataset = dataset.drop_indexes("looks")
    return dataset.set_xindex("looks", BoundLooks)
