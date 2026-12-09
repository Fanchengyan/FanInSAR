"""Pair and loop tools for InSAR time series analysis."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from datetime import date as calendar_date
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, overload

import numpy as np
import pandas as pd
import xarray as xr
from xarray.core.indexes import Indexes

from faninsar.core.acquisition import Acquisition
from faninsar.core.dates import DateManager, DaySpan
from faninsar.logging import setup_logger
from faninsar.plotting._canvas import notebook_plot
from faninsar.plotting.render import formatting_html

if TYPE_CHECKING:
    from numpy._typing import _ArrayLikeInt_co
    from numpy.typing import DTypeLike, NDArray

    from faninsar.core.baseline import BaselinePlotResult, Baselines
    from faninsar.core.loops import Loops, TripletLoops
    from faninsar.core.types import PairLike, PairsLike, PairsOrder

logger = setup_logger(__name__)

PositionSelector: TypeAlias = (
    int | np.integer | slice | Iterable[int | bool] | np.ndarray
)


class Pair:
    """Pair class for one pair."""

    _values: np.ndarray
    _name: str
    _days: int

    __slots__ = ["_days", "_name", "_values"]

    def __init__(
        self,
        pair: Iterable[datetime, datetime],
    ) -> None:
        """Initialize the Pair class.

        Parameters
        ----------
        pair: Iterable[datetime, datetime]
            Iterable object of two dates. Each date is a datetime object.
            For example, (date1, date2).

        """
        self._values = np.sort(pair).astype("M8[D]")
        self._name = "_".join(
            [i.strftime("%Y%m%d") for i in self._values.astype("O")],
        )
        self._days = (self._values[1] - self._values[0]).astype(int)

    def __str__(self) -> str:
        """Return the name of the pair."""
        return self._name

    def __repr__(self) -> str:
        """Return the representation of the pair."""
        return f"Pair({self._name})"

    def __eq__(self, other: Pair) -> bool:
        """Compare the pair with another pair."""
        return self.name == other.name

    def __hash__(self) -> int:
        """Return the hash of the pair."""
        return hash(self._name)

    def __array__(self, dtype: DTypeLike = None) -> np.ndarray:
        """Return the pair as a numpy array."""
        return np.asarray(self._values, dtype=dtype)

    @property
    def values(self) -> NDArray[np.datetime64]:
        """The values of the pair with format of datetime."""
        return self._values

    @property
    def name(self) -> str:
        """String of the pair with format of '%Y%m%d_%Y%m%d'."""
        return self._name

    @property
    def days(self) -> int:
        """The time span of the pair in days."""
        return self._days

    @property
    def primary(self) -> pd.Timestamp:
        """The primary dates of all pairs."""
        return pd.Timestamp(self.values[0])

    @property
    def secondary(self) -> pd.Timestamp:
        """The secondary dates of all pairs."""
        return pd.Timestamp(self.values[1])

    def primary_string(self, date_format: str = "%Y%m%d") -> str:
        """Return the primary dates of all pairs in string format.

        Parameters
        ----------
        date_format: str
            Format of the date string. Default is '%Y%m%d'. See more at
            `strftime Format Codes <https://docs.python.org/3/library/datetime.html#strftime-and-strptime-format-codes>`_.

        """
        return pd.to_datetime(self.values[0]).strftime(date_format)

    def secondary_string(self, date_format: str = "%Y%m%d") -> str:
        """Return the secondary dates of all pairs in string format.

        Parameters
        ----------
        date_format: str
            Format of the date string. Default is '%Y%m%d'. See more at
            `strftime Format Codes <https://docs.python.org/3/library/datetime.html#strftime-and-strptime-format-codes>`_.

        """
        return pd.to_datetime(self.values[1]).strftime(date_format)

    @classmethod
    def from_name(
        cls,
        name: str,
        parse_function: Callable | None = None,
        date_args: dict | None = None,
    ) -> Pair:
        """Initialize the pair class from a pair name.

        Parameters
        ----------
        name: str
            Pair name.
        parse_function: Callable, optional
            Function to parse the date strings from the pair name.
            If None, the pair name will be split by '_' and
            the last 2 items will be used. Default is None.
        date_args: dict, optional
            Keyword arguments for pd.to_datetime() to convert the date strings
            to datetime objects. For example, {'format': '%Y%m%d'}.
            Default is {}.

        Returns
        -------
        pair: Pair
            Pair class.

        """
        if date_args is None:
            date_args = {}
        dates = DateManager.str_to_dates(name, 2, parse_function, date_args)
        return cls(dates)

    def to_numpy(self, dtype: DTypeLike = None) -> NDArray[np.datetime64]:
        """Return the pair as a numpy array."""
        return np.asarray(self._values, dtype=dtype)


class Pairs:
    """Pairs class to handle pairs.

    .. note::
        - Each pair will be sorted in the acquisition order. The primary date
          will be always earlier than the secondary date.
        - Construction sorts rows lexicographically by default. Pass
          ``sort=False`` to retain their order and multiplicity. ``from_names``
          preserves the input sequence.



    Examples
    --------
    prepare dates and pairs for examples:

    >>> dates = pd.date_range("20130101", "20231231").values
    >>> n = len(dates)
    >>> pair_ls = []
    >>> loop_ls = []
    >>> for i in range(5):
    ...     np.random.seed(i)
    ...     pair_ls.append(dates[np.random.randint(0, n, 2)])

    initialize pairs from a list of pairs

    >>> pairs = Pairs(pair_ls)
    >>> print(pairs)
        primary  secondary
    0 2013-06-24 2016-02-21
    1 2013-08-24 2015-11-28
    2 2017-08-16 2018-03-14
    3 2020-01-20 2021-11-15
    4 2020-02-21 2020-06-25

    select pairs by date slice

    >>> pairs1 = pairs["2018-03-09":]
    >>> print(pairs1)
        primary  secondary
    0 2020-01-20 2021-11-15
    1 2020-02-21 2020-06-25

    pairs can be added (union)  and subtracted (difference)

    >>> pairs2 = pairs - pairs1
    >>> pairs3 = pairs1 + pairs2
    >>> print(pairs2)
        primary  secondary
    0 2013-06-24 2016-02-21
    1 2013-08-24 2015-11-28
    2 2017-08-16 2018-03-14
    >>> print(pairs3)
        primary  secondary
    0 2013-06-24 2016-02-21
    1 2013-08-24 2015-11-28
    2 2017-08-16 2018-03-14
    3 2020-01-20 2021-11-15
    4 2020-02-21 2020-06-25

    pairs can be compared with `==`and `!=`

    >>> print(pairs3 == pairs)
    >>> print(pairs3 != pairs)
    True
    False

    """

    _values: np.ndarray
    _dates: np.ndarray
    _length: int
    _edge_index: np.ndarray
    _names: np.ndarray

    __slots__ = ["_dates", "_edge_index", "_length", "_names", "_values"]

    def __init__(
        self,
        pairs: PairsLike,
        sort: bool = True,
    ) -> None:
        """Initialize the pairs class.

        Parameters
        ----------
        pairs: Iterable
            Iterable object of pairs. Each pair is an Iterable or Pair
            object of two dates with format of datetime. For example,
            [(date1, date2), ...].
        sort: bool, optional
            Whether to sort the pairs. Default is True.

        """
        if pairs is None:
            pairs = []

        values = np.array(pairs, dtype="M8[D]")

        self._values = self._format_pair_values(values)
        if sort and len(self._values):
            order = np.lexsort((self._values[:, 1], self._values[:, 0]))
            self._values = self._values[order]
        self._parse_pair_meta()

    def _format_pair_values(
        self,
        values: NDArray[np.datetime64],
    ) -> NDArray[np.datetime64]:
        """Format the pair values.

        This function is used to make sure the primary date is earlier than the
        secondary date.
        """
        # Handle empty array case
        if values.size == 0:
            return values.reshape(0, 2)

        if values.ndim == 1:
            values = values.reshape(-1, 2)

        # Handle case where we have pairs to process
        if values.shape[0] > 0:
            idx = values[:, 0] > values[:, 1]
            values[idx] = values[idx, ::-1]

        return values

    def _parse_pair_meta(self) -> None:
        # Handle empty pairs case
        if self._values.size == 0:
            self._dates = np.array([], dtype="datetime64[D]")
            self._length = 0
            self._edge_index = np.array([], dtype=np.int64).reshape(0, 2)
            self._names = np.array([], dtype=np.str_)
        else:
            self._dates = np.unique(self._values.flatten())
            self._length = self._values.shape[0]
            self._edge_index = np.searchsorted(self._dates, self._values)
            self._names = self.to_names()

    def __len__(self) -> int:
        """Return the number of pairs."""
        return self._length

    def __str__(self) -> str:
        """Return the string representation of the pairs."""
        return f"Pairs({self._length})"

    def __repr__(self) -> str:
        """Return the representation of the pairs."""
        return self._to_frame().__repr__()

    def _repr_html_(self) -> str:
        """Return the HTML representation of the pairs."""
        return formatting_html.pairs_repr(self)

    def __eq__(self, other: Pairs) -> bool:
        """Compare the pairs with another pairs."""
        return np.array_equal(self.values, other.values)

    def __add__(self, other: Pairs | Pair) -> Pairs:
        """Return the unique, sorted union of the pairs."""
        if isinstance(other, Pair):
            other = Pairs([other])
        pairs = np.union1d(self.names, other.names)
        return Pairs.from_names(pairs)

    def __sub__(self, other: Pairs | Pair) -> Pairs:
        """Return the difference of the pairs."""
        if isinstance(other, Pair):
            other = Pairs([other])
        pairs = np.setdiff1d(self.names, other.names)

        return Pairs.from_names(pairs.tolist())

    @overload
    def __getitem__(self, index: int | np.integer) -> Pair: ...

    @overload
    def __getitem__(self, index: slice) -> Pairs | None: ...

    @overload
    def __getitem__(self, index: np.ndarray) -> Pairs: ...

    def __getitem__(  # noqa: PLR0911
        self,
        index: int | slice | datetime | str | PairLike | Iterable,
    ) -> Pair | Pairs | None:
        """Return the pair or pairs by index or slice."""
        if isinstance(index, slice):
            start, stop, step = index.start, index.stop, index.step
            if isinstance(start, (int, np.integer, type(None))) and isinstance(
                stop,
                (int, np.integer, type(None)),
            ):
                return Pairs(self._values[start:stop:step].tolist(), sort=False)
            if isinstance(
                start,
                (datetime, np.datetime64, pd.Timestamp, str, type(None)),
            ) and isinstance(
                stop,
                (datetime, np.datetime64, pd.Timestamp, str, type(None)),
            ):
                if isinstance(start, str):
                    start = DateManager.ensure_datetime(start)
                if isinstance(stop, str):
                    stop = DateManager.ensure_datetime(stop)
                if start is None:
                    start = (
                        self._dates[0]
                        if len(self._dates) > 0
                        else np.datetime64("1970-01-01")
                    )
                if stop is None:
                    stop = (
                        self._dates[-1]
                        if len(self._dates) > 0
                        else np.datetime64("1970-01-01")
                    )

                start, stop = (np.datetime64(start, "s"), np.datetime64(stop, "s"))

                if start > stop:
                    msg = (
                        f"Index start {start} should be earlier than index stop {stop}."
                    )
                    raise ValueError(msg)
                pairs = []
                for pair in self._values:
                    pair = pair.astype("M8[s]")  # noqa: PLW2901
                    if start <= pair[0] <= stop and start <= pair[1] <= stop:
                        pairs.append(pair)
                if len(pairs) > 0:
                    return Pairs(pairs, sort=False)
                return None
            msg = f"Unsupported slice index {index} for Pairs."
            logger.warning(msg)
            return None
        if isinstance(index, (int, np.integer)):
            if index >= self._length:
                msg = f"Index {index} out of range. Pairs number is {self._length}."
                raise IndexError(
                    msg,
                )
            return Pair(self._values[index])
        if isinstance(index, (datetime, np.datetime64, pd.Timestamp, str)):
            if isinstance(index, str):
                try:
                    index = pd.to_datetime(index)
                except Exception as e:
                    msg = f"String {index} cannot be converted to datetime."
                    raise ValueError(msg) from e
            pairs = [pair for pair in self._values if index in pair]
            if len(pairs) > 0:
                return Pairs(pairs, sort=False)
            return None
        if isinstance(index, Iterable):
            index = np.array(index)
            return Pairs(self._values[index].tolist(), sort=False)
        msg = (
            "Index should be int, slice, datetime, str, or bool or int array"
            f" indexing, but got {type(index)}."
        )
        raise TypeError(
            msg,
        )

    def __hash__(self) -> int:
        """Return the hash of the pairs."""
        return hash("".join(self.names))

    def __iter__(self) -> iter[Pair]:
        """Iterate the pairs."""
        pairs_ls = [Pair(i) for i in self._values]
        return iter(pairs_ls)

    def __array__(self, dtype: DTypeLike = None) -> NDArray:
        """Return the pairs as a numpy array."""
        return np.asarray(self._values, dtype=dtype)

    def _pair_label_indexer(
        self,
        selector: Pair | Pairs | str | Iterable[Pair | str] | slice | xr.DataArray,
    ) -> int | slice | np.ndarray:
        """Resolve canonical pair labels to positions in the current values."""
        if isinstance(selector, xr.DataArray):
            if selector.ndim > 1:
                message = "Pair label selectors must be scalar or one-dimensional"
                logger.error(message)
                raise ValueError(message)
            selector = selector.values.tolist()
        index = self._pair_name_index()

        def label_name(label: Any) -> str:
            normalized, _ = normalize_pair_selection(label)
            if len(normalized) != 1:
                message = "Pair slice endpoints must be scalar labels"
                logger.error(message)
                raise ValueError(message)
            return str(normalized.names[0])

        if isinstance(selector, slice):
            start = None if selector.start is None else label_name(selector.start)
            stop = None if selector.stop is None else label_name(selector.stop)
            try:
                return index.slice_indexer(start, stop, selector.step)
            except (KeyError, TypeError, ValueError):
                logger.error("Invalid pair label slice: %r", selector)  # noqa: TRY400
                raise
        normalized, scalar = normalize_pair_selection(selector)
        labels = normalized.names
        result, missing = index.get_indexer_non_unique(labels)
        if len(missing):
            message = f"Unknown pair labels: {labels[missing].tolist()}"
            logger.error(message)
            raise KeyError(message)
        if scalar and len(result) == 1:
            return int(result[0])
        return result

    def _pair_name_index(self) -> pd.Index:
        """Return the label axis for the current pair values."""
        return pd.Index(self.to_names())

    @staticmethod
    def _position_indexer(
        selector: PositionSelector, size: int
    ) -> int | slice | np.ndarray:
        """Validate a positional selector without expanding scalar or slice inputs."""
        if isinstance(selector, slice):
            return selector
        if isinstance(selector, Iterable) and not isinstance(
            selector, (np.ndarray, xr.DataArray, pd.Index, str, bytes)
        ):
            selector = list(selector)
        array = np.asarray(selector)
        if array.ndim == 0 and array.dtype.kind == "b":
            message = "Boolean positional selectors must be one-dimensional"
            logger.error(message)
            raise IndexError(message)
        if array.ndim == 0:
            array = array.reshape(1)
        if array.ndim != 1:
            message = "Position selectors must be one-dimensional"
            logger.error(message)
            raise IndexError(message)
        if array.dtype.kind == "b":
            if len(array) != size:
                message = f"Boolean selector has length {len(array)}, expected {size}"
                logger.error(message)
                raise IndexError(message)
            return array
        if not array.size:
            return np.array([], dtype=np.int64)
        if array.dtype.kind not in "iu":
            message = "Position selectors must contain integers or booleans"
            logger.error(message)
            raise TypeError(message)
        return array

    def _select(
        self,
        pair_positions: int | slice | np.ndarray,
        selected_dates: np.ndarray | None,
    ) -> Pairs:
        """Intersect selected rows with the requested acquisition dates."""
        try:
            values = np.asarray(self._values[pair_positions]).reshape(-1, 2)
        except IndexError:
            logger.error("Pair position selector is out of bounds")  # noqa: TRY400
            raise
        if selected_dates is not None:
            values = values[np.isin(values, selected_dates).all(axis=1)]
        return Pairs(values, sort=False)

    def sel(
        self,
        *,
        pairs: Pair
        | Pairs
        | str
        | Iterable[Pair | str]
        | slice
        | xr.DataArray
        | None = None,
        dates: str
        | calendar_date
        | np.datetime64
        | Iterable[str | calendar_date | np.datetime64]
        | slice
        | None = None,
    ) -> Pairs:
        """Select pair labels and acquisitions, returning a new collection.

        Parameters
        ----------
        pairs : Pair, Pairs, str, sequence, or slice, optional
            Canonical pair labels. Repeated labels retain all matching rows.
        dates : date-like, sequence, or slice, optional
            Acquisition labels on the sorted unique date axis. Both endpoints
            of each retained pair must be selected; slices include both bounds.

        Returns
        -------
        Pairs
            Selected pairs, preserving requested row order and multiplicity.

        """
        indexer = slice(None) if pairs is None else self._pair_label_indexer(pairs)
        selected_dates = None
        if dates is not None:
            values = self._current_dates()
            axis = xr.DataArray(values, dims=("dates",), coords={"dates": values})
            if isinstance(dates, slice):
                for bound in (dates.start, dates.stop):
                    if bound is not None and not isinstance(
                        bound, (str, calendar_date, np.datetime64)
                    ):
                        message = "Date slice bounds must be date-like"
                        logger.error(message)
                        raise TypeError(message)
                try:
                    selected_dates = np.atleast_1d(axis.sel(dates=dates).values)
                except (KeyError, TypeError, ValueError):
                    logger.error("Invalid acquisition date slice: %r", dates)  # noqa: TRY400
                    raise
            else:
                if isinstance(dates, Iterable) and not isinstance(
                    dates, (np.ndarray, xr.DataArray, pd.Index, str, bytes)
                ):
                    dates = list(dates)
                labels = np.asarray(dates)
                if labels.ndim == 0:
                    labels = labels.reshape(1)
                if labels.ndim != 1 or (
                    labels.dtype.kind != "M"
                    and any(
                        not isinstance(item, (str, calendar_date, np.datetime64))
                        for item in labels
                    )
                ):
                    message = "Date labels must be a one-dimensional date-like sequence"
                    logger.error(message)
                    raise TypeError(message)
                try:
                    requested = pd.DatetimeIndex(pd.to_datetime(labels, format="mixed"))
                    selected_dates = np.atleast_1d(axis.sel(dates=requested).values)
                except (KeyError, TypeError, ValueError):
                    logger.error("Invalid acquisition date labels: %r", dates)  # noqa: TRY400
                    raise
        return self._select(indexer, selected_dates)

    def isel(
        self,
        *,
        pairs: PositionSelector | None = None,
        dates: PositionSelector | None = None,
    ) -> Pairs:
        """Select pair and acquisition positions, returning a new collection.

        Parameters
        ----------
        pairs, dates : int, slice, or one-dimensional sequence, optional
            Integer positions or boolean masks on the respective original axis.
            Both endpoints must be in the selected acquisitions.

        Returns
        -------
        Pairs
            Selected pairs in requested row order.

        """
        rows = self._position_indexer(
            slice(None) if pairs is None else pairs, len(self)
        )
        selected_dates = None
        if dates is not None:
            values = self._current_dates()
            axis = xr.DataArray(values, dims=("dates",))
            try:
                selected_dates = np.atleast_1d(
                    axis.isel(dates=self._position_indexer(dates, len(values))).values
                )
            except IndexError:
                logger.error("Date position selector is out of bounds")  # noqa: TRY400
                raise
        return self._select(rows, selected_dates)

    def _to_frame(self) -> pd.DataFrame:
        """Return the pairs as a DataFrame."""
        pairs_str = "Pairs"
        columns = pd.MultiIndex.from_tuples(
            [(pairs_str, "primary"), (pairs_str, "secondary")],
        )
        return pd.DataFrame(self._values, columns=columns)

    @staticmethod
    def _ensure_pairs(
        pairs: PairsLike,
    ) -> Pairs:
        """Ensure the pairs are in the Pairs object."""
        if isinstance(pairs, str):
            pairs = Pairs.from_names([pairs])
        elif isinstance(pairs, Pair):
            pairs = Pairs([pairs])
        elif isinstance(pairs, Pairs):
            return pairs
        elif isinstance(pairs, Iterable):
            pairs = np.asarray(pairs)
            if pairs.ndim == 1:
                pairs = Pairs.from_names(pairs)
            elif pairs.ndim == 2 and pairs.shape[1] == 2:
                pairs = Pairs(pairs)
            else:
                msg = (
                    "pairs should be 1D array of str, 2D array of datetime, "
                    f"or Pairs, but got {pairs}."
                )
                raise ValueError(msg)
        else:
            msg = (
                "pairs should be str, Pair, list of str, list of Pair, "
                f"or Pairs, but got {type(pairs)}."
            )
            raise TypeError(msg)
        return pairs

    @property
    def values(self) -> NDArray[np.datetime64]:
        """The numpy array of the pairs."""
        return self._values

    @property
    def names(self) -> NDArray[np.str_]:
        """The names (string format) of the pairs."""
        return self._names

    @property
    def dates(self) -> Acquisition:
        """The sorted dates array of all pairs in type of np.datetime64[D]."""
        return Acquisition(pd.to_datetime(self._current_dates()))

    def _current_dates(self) -> np.ndarray:
        """Return the acquisition axis for the current pair values."""
        return np.unique(self._values)

    @property
    def days(self) -> DaySpan:
        """The time span of all pairs in days."""
        if len(self._values) == 0:
            return DaySpan(np.array([], dtype=np.int32))
        days = (self._values[:, 1] - self._values[:, 0]).astype(int)
        return DaySpan(days, dtype=np.int32)

    @property
    def primary(self) -> Acquisition:
        """The primary dates of all pairs."""
        if len(self._values) == 0:
            return Acquisition([])
        return Acquisition(pd.to_datetime(self._values[:, 0]))

    @property
    def secondary(self) -> Acquisition:
        """The secondary dates of all pairs."""
        if len(self._values) == 0:
            return Acquisition([])
        return Acquisition(pd.to_datetime(self._values[:, 1]))

    @property
    def xindexes(self) -> Indexes:
        """The xarray indexes of the pairs."""
        indexes = {
            "primary": self.primary,
            "secondary": self.secondary,
            "days": self.days,
            "dates": self.dates,
        }
        variables = {
            "primary": self.primary.to_xarray(),
            "secondary": self.secondary.to_xarray(),
            "days": self.days.to_xarray(),
            "dates": self.dates.to_xarray(),
        }
        return Indexes(indexes=indexes, variables=variables, index_type=pd.Index)

    def primary_string(self, date_format: str = "%Y%m%d") -> pd.Index:
        """Return the primary dates of all pairs in string format.

        Parameters
        ----------
        date_format: str
            Format of the date string. Default is '%Y%m%d'. See more at
            `strftime Format Codes <https://docs.python.org/3/library/datetime.html#strftime-and-strptime-format-codes>`_.

        """
        return self.primary.strftime(date_format)

    def secondary_string(self, date_format: str = "%Y%m%d") -> pd.Index:
        """Return the secondary dates of all pairs in string format.

        Parameters
        ----------
        date_format: str
            Format of the date string. Default is '%Y%m%d'. See more at
            `strftime Format Codes <https://docs.python.org/3/library/datetime.html#strftime-and-strptime-format-codes>`_.

        """
        return self.secondary.strftime(date_format)

    @property
    def edge_index(self) -> NDArray[np.int64]:
        """The index of the pairs in the dates coordinate.

        This is useful to construct the edge index in graph theory.
        """
        return self._edge_index

    @property
    def shape(self) -> tuple[int, int]:
        """The shape of the pairs array."""
        return self._values.shape

    @property
    def is_sorted(self) -> bool:
        """Whether rows are in nondecreasing primary, secondary order."""
        values = self._values
        if len(values) < 2:
            return True
        return bool(
            np.all(
                (values[:-1, 0] < values[1:, 0])
                | (
                    (values[:-1, 0] == values[1:, 0])
                    & (values[:-1, 1] <= values[1:, 1])
                )
            )
        )

    @classmethod
    def from_names(
        cls,
        names: Iterable[str],
        parse_function: Callable | None = None,
        date_args: dict | None = None,
    ) -> Pairs:
        """Initialize the pair class from a pair name.

        .. note::
            The pairs will be in the order of the input names. If you want to
            sort the pairs, you can call the :meth:`Pairs.sort()` method to
            achieve it.

        Parameters
        ----------
        names: str
            Pair names.
        parse_function: Callable, optional
            Function to parse the date strings from the pair name.
            If None, the pair name will be split by '_' and
            the last 2 items will be used. Default is None.
        date_args: dict, optional
            Keyword arguments for pd.to_datetime() to convert the date strings
            to datetime objects. For example, {'format': '%Y%m%d'}.
            Default is {}.

        Returns
        -------
        pairs: Pairs
            unsorted Pairs object.

        """
        if date_args is None:
            date_args = {}
        pairs = []
        # Parse the names
        for name in names:
            pair = Pair.from_name(name, parse_function, date_args)
            pairs.append(pair.values)
        return cls(pairs, sort=False)

    def where(
        self,
        pairs: PairsLike,
        return_type: Literal["index", "mask"] = "index",
    ) -> NDArray[np.int64 | np.bool_]:
        """Return the index of the pairs.

        Parameters
        ----------
        pairs: list of str or Pair, or Pairs
            Pair names or Pair objects, or Pairs object.
        return_type: str, optional
            Whether to return the index or mask of the pairs. Default is 'index'.

        """
        if return_type not in {"index", "mask"}:
            msg = (
                "return_type should be one of ['index', 'mask'], "
                f"but got {return_type}."
            )
            raise ValueError(msg)

        pairs = self._ensure_pairs(pairs)
        con = np.isin(self.names, pairs.names)
        if return_type == "index":
            con = np.where(con)[0]
        return con

    def intersect(self, pairs: PairsLike) -> Pairs:
        """Return the intersection of the pairs.

        The pairs both in self and input pairs.

        Parameters
        ----------
        pairs: list of str or Pair, or Pairs
            Pair names or Pair objects, or Pairs object.

        """
        pairs = self._ensure_pairs(pairs)
        return self[self.where(pairs)]

    def union(self, pairs: PairsLike) -> Pairs:
        """Return the unique, sorted union of the pairs.

        All pairs that in self and input pairs. Same as addition.

        Parameters
        ----------
        pairs: list of str or Pair, or Pairs
            Pair names or Pair objects, or Pairs object.

        """
        pairs = self._ensure_pairs(pairs)
        return self + pairs

    def difference(self, pairs: PairsLike) -> Pairs:
        """Return the difference of the pairs.

        The pairs in self but not in pairs. Same as subtraction.

        Parameters
        ----------
        pairs: list of str or Pair, or Pairs
            Pair names or Pair objects, or Pairs object.

        """
        pairs = self._ensure_pairs(pairs)
        return self - pairs

    def copy(self) -> Pairs:
        """Return a copy of the pairs."""
        return Pairs(self._values.tolist(), sort=False)

    @overload
    def sort(
        self,
        order: PairsOrder = ...,
        ascending: bool = ...,
        inplace: Literal[False] = ...,
    ) -> tuple[Pairs, NDArray[np.int64]]: ...

    @overload
    def sort(
        self,
        order: PairsOrder = ...,
        ascending: bool = ...,
        inplace: Literal[True] = ...,
    ) -> None: ...

    def sort(
        self,
        order: PairsOrder = "pairs",
        ascending: bool = True,
        inplace: bool = True,
    ) -> tuple[Pairs, NDArray[np.int64]] | None:
        """Sort the pairs.

        This legacy operation removes duplicates. To preserve observation
        multiplicity, construct or select rows without calling this method.

        Parameters
        ----------
        order: str or list of str, optional
            By which fields to sort the pairs. This argument specifies
            which fields to compare first, second, etc. Default is 'pairs'.

            The available options are one or a list of:
            ['pairs', 'primary', 'secondary', 'days'].
        ascending: bool, optional
            Whether to sort ascending. Default is True.
        inplace: bool, optional
            Whether to sort the pairs inplace. Default is True.

        Returns
        -------
        None or (Pairs, np.ndarray). if inplace is True, return the sorted pairs
        and the index of the sorted pairs in the original pairs. Otherwise,
        return None.

        """
        # for null pairs
        if len(self) == 0:
            if inplace:
                return None
            return self, np.arange(len(self))

        # for valid pairs
        item_map = {
            "pairs": self._values,
            "primary": self._values[:, 0],
            "secondary": self._values[:, 1],
            "days": self.days.data,
        }
        if isinstance(order, str):
            order = [order]
        values_ = []
        for i in order:
            if i not in item_map:
                msg = (
                    f"order should be one of {list(item_map.keys())}, but got {order}."
                )
                raise ValueError(
                    msg,
                )
            values_.append(item_map[i].reshape(self._length, -1))
        values_ = np.hstack(values_)
        values, index = np.unique(values_, axis=0, return_index=True)
        if not ascending:
            index = index[::-1]
        if inplace:
            self._values = values
            self._parse_pair_meta()
            return None
        return Pairs(values.tolist()), index

    def to_names(self, prefix: str | None = None) -> NDArray[np.str_]:
        """Generate pairs names string with prefix.

        Parameters
        ----------
        prefix: str
            Prefix of the pair file names. Default is None.

        Returns
        -------
        names: np.ndarray
            Pairs names string with format of '%Y%m%d_%Y%m%d'.

        """
        if len(self._values) == 0:
            return np.array([], dtype=np.str_)

        names = (
            pd.DatetimeIndex(self.primary).strftime("%Y%m%d")
            + "_"
            + pd.DatetimeIndex(self.secondary).strftime("%Y%m%d")
        )
        if prefix:
            names = prefix + "_" + names

        return names.to_numpy(dtype=np.str_)

    def to_numpy(self, dtype: DTypeLike = None) -> NDArray[np.datetime64]:
        """Return the pairs as a numpy array."""
        return np.asarray(self._values, dtype=dtype)

    def to_dataframe(self) -> pd.DataFrame:
        """Return the pairs as a DataFrame."""
        frame = pd.DataFrame()
        frame["primary"] = self.primary
        frame["secondary"] = self.secondary
        frame["days"] = self.days
        return frame

    def to_xarray(self) -> xr.DataArray:
        """Return a detached native xarray DataArray with pair coordinates."""
        values = self._values.copy()
        return xr.DataArray(
            values,
            dims=("pairs", "primary-secondary"),
            coords={
                "pairs": self.to_names(),
                "primary-secondary": ["primary", "secondary"],
                "primary": ("pairs", values[:, 0].copy()),
                "secondary": ("pairs", values[:, 1].copy()),
                "days": ("pairs", np.asarray(self.days).copy()),
            },
        )

    def build_triplet_loops(self) -> TripletLoops:
        """Return all possible triplet loops from the pairs."""
        from faninsar import TripletLoops

        loops = []
        for i, pair12 in enumerate(self._values):
            for pair23 in self._values[i + 1 :]:
                if pair12[1] == pair23[0] and Pair([pair12[0], pair23[1]]) in self:
                    loops.append([pair12[0], pair12[1], pair23[1]])  # noqa: PERF401
        return TripletLoops(loops)

    def build_loops(
        self,
        max_acquisition: int = 5,
        max_days: int | None = None,
        edge_pairs: Pairs | None = None,
        edge_days: int | None = None,
    ) -> Loops:
        r"""Return all possible loops from the pairs.

        .. important::
            The pairs in the loops may be fewer than the input pairs. You can use
            the :meth:`Pairs.where` method to get the index/mask of the pairs
            in the loops from the input pairs.

            **Example**:

            >>> loops = pairs.build_loops()
            >>> mask = pairs.where(loops.pairs, return_type="mask")

        Parameters
        ----------
        max_acquisition: int
            The maximum number of acquisitions in the loops. It should be at least 3.

            .. note::
                The number of acquisitions is equal to the number of intervals + 1
                :math:`n (acquisition) = n (edge\ pairs) + 1 (diagonal\ pair) =
                n (intervals) + 1`.
        max_days: int, optional
            The maximum number of days for the pairs in the loops. If None, all
            available pairs will be used. Default is None.
        edge_pairs: Pairs, optional
            The edge pairs to form loops. If None, ``edge_days`` must be provided.
        edge_days: int, optional
            The maximum number of days used to identify the edge pairs. If None,
            ``edge_pairs`` must be provided. Default is None.

            .. note::
                This parameter will be ignored if ``edge_pairs`` is provided.

        """
        if edge_pairs is None:
            if edge_days is None:
                msg = "Either edge_days or edge_pairs should be provided."
                raise ValueError(msg)
            edge_mask = np.asarray(self.days <= edge_days)
        else:
            edge_mask = self.where(edge_pairs, return_type="mask")

        dates = np.asarray(self.dates, dtype="M8[D]")
        u_all = np.searchsorted(dates, np.asarray(self.primary, dtype="M8[D]"))
        v_all = np.searchsorted(dates, np.asarray(self.secondary, dtype="M8[D]"))

        diag_mask = ~edge_mask
        if max_days is not None:
            diag_mask &= np.asarray(self.days <= max_days)

        edges = np.stack([u_all[edge_mask], v_all[edge_mask]], axis=1)
        diag = np.stack([u_all[diag_mask], v_all[diag_mask]], axis=1)

        # CSR adjacency of the edge pairs sorted by (primary, secondary)
        order = np.lexsort((edges[:, 1], edges[:, 0]))
        edges = edges[order]
        indptr = np.zeros(len(dates) + 1, dtype=np.int64)
        np.add.at(indptr, edges[:, 0] + 1, 1)
        indptr = np.cumsum(indptr)
        neighbors = edges[:, 1]

        # level-wise enumeration of all bounded-length paths from every
        # diagonal pair's primary to its secondary date
        closed: list[np.ndarray] = []
        partial = diag[:, :1].copy()
        bounds = diag[:, 1]
        while len(partial) and partial.shape[1] < max_acquisition:
            tails = partial[:, -1]
            starts = indptr[tails]
            degrees = indptr[tails + 1] - starts
            total = int(degrees.sum())
            if total == 0:
                break
            owner = np.repeat(np.arange(len(tails)), degrees)
            offsets = np.arange(total) - np.repeat(
                np.concatenate(([0], np.cumsum(degrees)[:-1])), degrees
            )
            candidates = neighbors[starts[owner] + offsets]
            within = candidates <= bounds[owner]
            owner, candidates = owner[within], candidates[within]
            expanded = np.concatenate([partial[owner], candidates[:, None]], axis=1)
            new_bounds = bounds[owner]
            closing = candidates == new_bounds
            if closing.any():
                closed.append(expanded[closing])
            continuing = ~closing
            partial, bounds = expanded[continuing], new_bounds[continuing]

        max_width = max((chunk.shape[1] for chunk in closed), default=3)
        date_idx = np.full(
            (sum(len(chunk) for chunk in closed), max_width), -1, dtype=np.int64
        )
        row = 0
        for chunk in closed:
            date_idx[row : row + len(chunk), : chunk.shape[1]] = chunk
            row += len(chunk)

        from faninsar.core.loops import Loops

        return Loops.from_date_indices(date_idx, dates, sort=True)

    def sbas_matrix(self, dtype: DTypeLike = None) -> NDArray[np.number]:
        """Return the SBAS matrix.

        Parameters
        ----------
        matrix: np.ndarray
            SBAS matrix in shape of (n_pairs, n_dates-1). The dates between
            pairs are set to 1, otherwise 0.
        dtype: np.dtype, optional
            Data type of the matrix. Default is None.

        """
        if len(np.unique(self.names)) != len(self):
            logger.error("SBAS graph contains duplicate pair edges")
            message = "SBAS graph requires unique pair edges"
            raise ValueError(message)
        n_dates = len(self.dates)
        if n_dates == 0:
            return np.zeros((0, 0), dtype=dtype)

        matrix = np.zeros((len(self), n_dates - 1), dtype=dtype)
        if len(self) > 0:
            col_idxs = self.edge_index.copy()
            for row_idx, col_idx in enumerate(col_idxs):
                matrix[row_idx, col_idx[0] : col_idx[1]] = 1

        return matrix

    def parse_gaps(self, pairs_removed: Pairs | None = None) -> np.ndarray:
        """Parse network gaps where the acquisitions are not covered by any pairs.

        .. note::
            Theoretically, gaps should be represented as temporal spans/intervals
            between the consecutive acquisitions. For simplicity, the end dates
            of the gaps are returned here.

        Parameters
        ----------
        pairs_removed: Pairs, optional
            Pairs that are removed from the original pairs. Default is None,
            which means all pairs are used.

        Returns
        -------
        gaps : np.ndarray
            Acquisition/date gaps that are not covered by any pairs.

        """
        if len(self.dates) <= 1:
            return np.array([], dtype="datetime64[D]")

        dates = self.dates[1:]
        pairs_valid = self - pairs_removed if pairs_removed is not None else self

        if len(pairs_valid) == 0:
            return dates.to_numpy(dtype="datetime64[D]")

        matrix = pairs_valid.sbas_matrix()
        interval_coverage = matrix.sum(axis=0)
        gap_indices = np.where(interval_coverage == 0)[0]

        if len(gap_indices) == 0:
            return np.array([], dtype="datetime64[D]")

        return self.dates[gap_indices + 1].to_numpy(dtype="datetime64[D]")

    @notebook_plot
    def plot(
        self,
        *,
        baseline: Baselines | None = None,
        seed: _ArrayLikeInt_co = 1,
        **kwargs,
    ) -> BaselinePlotResult:
        """Plot the pairs.

        Parameters
        ----------
        baseline: Baselines, optional
            Baselines object to plot. If None, a random dummy baseline will be
            generated. Default is None.
        seed: {None, int, array_like[ints], SeedSequence, BitGenerator, Generator}, optional
            Random seed used to generate a random dummy baseline if ``baseline``
            is not provided. Default is 1.
        kwargs: dict, optional
            Keyword arguments passed to :meth:`Baselines.plot()`.

        Returns
        -------
        result: BaselinePlotResult
            The result of the baseline plot.

        """  # noqa: E501
        if baseline is None:
            from faninsar.core.baseline import Baselines

            rng = np.random.default_rng(seed=seed)
            vals = rng.standard_normal(len(self.dates)) * 1000
            val_pairs = vals[self.edge_index[:, 1]] - vals[self.edge_index[:, 0]]
            baseline = Baselines.from_pair_wise(self, val_pairs)
            return baseline.plot(self, **kwargs).set_ylabel(
                "Perpendicular baseline (dummy)"
            )
        return baseline.plot(self, **kwargs)


# TODO: 1. keep only from_interval and from_period
# TODO: 2. give more examples to get subset by primary/secondary/days from full_pairs
class PairsFactory:
    """A class used to generate interferometric pairs for InSAR processing."""

    def __init__(self, dates: Iterable, **kwargs) -> None:
        """Initialize the PairGenerator class.

        Parameters
        ----------
        dates: Iterable
            Iterable object that contains the dates. Can be any object that
            accepted by :func:`pd.to_datetime`
        kwargs: dict, optional
            Keyword arguments passed to :func:`pd.to_datetime`

        """
        self.dates = pd.to_datetime(dates, **kwargs).unique().sort_values()

    @property
    def full_pairs(self) -> Pairs:
        """Date pairs in full combination."""
        i, j = np.triu_indices(len(self.dates), k=1)
        return Pairs(np.column_stack((self.dates[i], self.dates[j])))

    def from_interval(self, max_interval: int = 2, max_days: int = 180) -> Pairs:
        """Generate interferometric pairs by limiting maximum interval/day.

        Parameters
        ----------
        max_interval: int
            max interval between two SAR acquisitions for interferometric pair.
            interval is defined as the number of SAR acquisitions between two SAR
            acquisitions.
        max_days: int
            max day between two SAR acquisitions for interferometric pair

        Returns
        -------
        pairs: Pairs object

        """
        num = len(self.dates)
        pairs = []
        for i, date in enumerate(self.dates):
            n_interval = 1
            while n_interval <= max_interval:
                if i + n_interval < num:
                    if (self.dates[i + n_interval] - date).days < max_days:
                        pair = (date, self.dates[i + n_interval])
                        pairs.append(pair)
                        n_interval += 1
                    else:
                        break
                else:
                    break

        return Pairs(pairs)

    def linking_winter(
        self,
        start: str = "0101",
        end: str = "0331",
        n_per_winter: int = 5,
        max_interval: int = 1,
    ) -> Pairs:
        """Generate interferometric pairs linking winter in each year.

        winter is defined by month and day for each year. For instance,
        start='0101', end='0331' means the winter is from Jan 1 to
        Mar 31 for each year in the time series. This will be useful to add pairs
        for completely frozen period across years in permafrost region.

        Parameters
        ----------
        start, end:  str
            start and end date for the winter which expressed as month and day
            with format '%m%d'
        n_per_winter: int
            how many dates will be used for each winter. Those dates will be
            selected randomly in each winter. Default is 5
        max_interval: int
            max interval between winters for interferometric pair. If
            max_interval=1, hen the interferometric pairs will be generated
            between neighboring winters.

        Returns
        -------
        pairs: Pairs object

        """
        years = sorted(set(self.dates.year))
        df_dates = pd.Series(self.dates, index=self.dates)

        # check if start and end are in the same year. If not,
        # the end should be in the next year
        same_year = int(start) < int(end)

        # randomly select n_per_period dates in each period/year
        date_years = []
        for year in years:
            start = pd.to_datetime(f"{year}{start}", format="%Y%m%d")
            if same_year:
                end = pd.to_datetime(f"{year}{end}", format="%Y%m%d")
            else:
                end = pd.to_datetime(f"{year + 1}{end}", format="%Y%m%d")

            dt_year = df_dates[start:end]
            if len(dt_year) > 0:
                np.random.default_rng().shuffle(dt_year)
                date_years.append(dt_year[:n_per_winter].to_list())

        n_years = len(date_years)

        pairs = []
        for i, date_year in enumerate(date_years):
            # primary/reference dates
            for date_primary in date_year:
                # secondary dates
                for j in range(1, max_interval + 1):
                    if i + j < n_years:
                        for date_secondary in date_years[i + j]:
                            pairs.append((date_primary, date_secondary))  # noqa: PERF401
        return Pairs(pairs)

    def from_period(
        self,
        start: str = "0101",
        end: str = "0331",
        n_per_period: int | None = None,
        n_primary_period: str | None = None,
        primary_years: list[int] | None = None,
    ) -> Pairs:
        """Generate interferometric pairs between periods for all years.

        period is defined by month and day for each year. For example,
        start='0101', end='0331' means the period is from Dec 1
        to Mar 31 for each year in the time series. This function will randomly
        select n_per_period dates in each period and generate interferometric
        pairs between those dates. This will be useful to mitigate the temporal
        cumulative bias.

        Parameters
        ----------
        start, end:  str
            start and end date for the period which expressed as month and day
            with format '%m%d'
        n_per_period: int | None
            how many dates will be used for each period. Those dates will be
            selected randomly in each period. If None, all dates in the period
            will be used. Default is None.
        n_primary_period: int, optional
            how many periods/years used as primary date of ifg. For example, if
            n_primary_period=2, then the interferometric pairs will be generated
            between the first two periods and the rest periods. If None, all
            periods will be used. Default is None.
        primary_years: list, optional
            years used as primary date of ifg. If None, all years in the time
            series will be used. Default is None.

        Returns
        -------
        pairs: Pairs object

        """
        years = sorted(set(self.dates.year))
        df_dates = pd.Series(self.dates, index=self.dates)

        # check if start and end are in the same year. If not,
        # the end should be in the next year
        same_year = int(start) < int(end)

        # randomly select n_per_period dates in each period/year
        date_years = []
        for year in years:
            start = pd.to_datetime(f"{year}{start}", format="%Y%m%d")
            if same_year:
                end = pd.to_datetime(f"{year}{end}", format="%Y%m%d")
            else:
                end = pd.to_datetime(f"{year + 1}{end}", format="%Y%m%d")

            dt_year = df_dates[start:end]
            if (n_year := len(dt_year)) > 0:
                n = n_year if n_per_period is None else n_per_period
                np.random.default_rng().shuffle(dt_year)
                date_years.append(dt_year[:n].to_list())

        # generate interferometric pairs between primary period and the rest periods
        pairs = []
        for i, date_year in enumerate(date_years):
            # only generate pairs for n_primary_period
            if n_primary_period is not None and i + 1 > n_primary_period:
                break
            if primary_years is not None and years[i] not in primary_years:
                continue
            for date_primary in date_year:
                # all rest periods
                for date_year1 in date_years[i + 1 :]:
                    for date_secondary in date_year1:
                        pair = (date_primary, date_secondary)
                        pairs.append(pair)

        return Pairs(pairs)

    def from_summer_winter(
        self,
        summer_start: str = "0801",
        summer_end: str = "1001",
        start: str = "1201",
        end: str = "0331",
    ) -> Pairs:
        """Generate interferometric pairs between summer and winter in each year.

        summer and winter are defined by month and day for each year. For example,
        summer_start='0801', summer_end='1001' means the summer is from Aug 1to
        Oct 1 for each year in the time series. This will be useful to add pairs
        for whole thawing and freezing process.

        Parameters
        ----------
        summer_start, summer_end:  str
            start and end date for the summer which expressed as month and day
            with format '%m%d'
        start, end:  str
            start and end date for the winter which expressed as month and day
            with format '%m%d'

        Returns
        -------
        Pairs object

        """
        years = sorted(set(self.dates.year))
        df_dates = pd.Series(self.dates.strftime("%Y%m%d"), index=self.dates)

        pairs = []
        for year in years:
            s_start = pd.to_datetime(f"{year}{summer_start}", format="%Y%m%d")
            s_end = pd.to_datetime(f"{year}{summer_end}", format="%Y%m%d")

            if int(start) > int(summer_end):
                w_start1 = pd.to_datetime(f"{year - 1}{start}", format="%Y%m%d")
                w_start2 = pd.to_datetime(f"{year}{start}", format="%Y%m%d")
                if int(end) > int(summer_end):
                    w_end1 = pd.to_datetime(f"{year - 1}{end}", format="%Y%m%d")
                    w_end2 = pd.to_datetime(f"{year}{end}", format="%Y%m%d")
                else:
                    w_end1 = pd.to_datetime(f"{year}{end}", format="%Y%m%d")
                    w_end2 = pd.to_datetime(f"{year + 1}{end}", format="%Y%m%d")
            else:
                w_start1 = pd.to_datetime(f"{year}{start}", format="%Y%m%d")
                w_start2 = pd.to_datetime(f"{year + 1}{start}", format="%Y%m%d")

                w_end1 = pd.to_datetime(f"{year}{end}", format="%Y%m%d")
                w_end2 = pd.to_datetime(f"{year + 1}{end}", format="%Y%m%d")

            dt_winter1 = df_dates[w_start1:w_end1].to_list()
            dt_summer = df_dates[s_start:s_end].to_list()
            dt_winter2 = df_dates[w_start2:w_end2].to_list()

            # thawing process
            if len(dt_winter1) > 0 and len(dt_summer) > 0:
                for dt_w1 in dt_winter1:
                    for dt_s in dt_summer:
                        pair = (dt_w1, dt_s)
                        pairs.append(pair)
            # freezing process
            if len(dt_winter2) > 0 and len(dt_summer) > 0:
                for dt_w2 in dt_winter2:
                    for dt_s in dt_summer:
                        pair = (dt_s, dt_w2)
                        pairs.append(pair)

        return Pairs(pairs)


def normalize_pair_selection(
    value: Pair | Pairs | str | Iterable[Pair | str], *, unique: bool = False
) -> tuple[Pairs, bool]:
    """Normalize pair identities while retaining scalar selection shape.

    Parameters
    ----------
    value : Pair, Pairs, str, or iterable of Pair or str
        Typed or canonical literal pair labels.
    unique : bool, optional
        Reject repeated identities for a scientific graph.

    Returns
    -------
    tuple of Pairs and bool
        The ordered pair collection and whether input was scalar.

    Raises
    ------
    TypeError
        If a label has an unsupported type.
    ValueError
        If a literal is reversed or a unique graph contains repeated edges.

    """
    scalar = isinstance(value, Pair | str)
    if isinstance(value, Pairs):
        normalized = Pairs(value.values, sort=False)
        if unique and len(set(normalized.names)) != len(normalized):
            message = "pair graph requires unique pair edges"
            logger.error(message)
            raise ValueError(message)
        return normalized, False
    requested = [value] if scalar else list(value)
    names = []
    values = []
    for item in requested:
        if isinstance(item, Pair):
            parsed = Pair(item.values)
            name = parsed.name
        elif isinstance(item, str):
            parsed = Pair.from_name(item)
            name = parsed.name
            if name != item:
                message = f"pair label must be canonical: {item!r}"
                logger.error(message)
                raise ValueError(message)
        else:
            message = f"invalid pair label: {item!r}"
            logger.error(message)
            raise TypeError(message)
        names.append(name)
        values.append(parsed.values)
    if unique and len(set(names)) != len(names):
        message = "pair graph requires unique pair edges"
        logger.error(message)
        raise ValueError(message)
    return Pairs(values, sort=False), scalar
