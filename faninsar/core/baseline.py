"""Baseline values and conversions for SAR acquisition networks."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date as calendar_date
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal, TypeAlias

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.lines import Line2D

from faninsar.core.pair import Pair, Pairs, PositionSelector
from faninsar.logging import reject, setup_logger
from faninsar.plotting._canvas import new_figure, notebook_plot
from faninsar.plotting.utils import create_discrete_colormap

logger = setup_logger(__name__)

PairSelector: TypeAlias = (
    Pair | Pairs | str | Iterable[Pair | str] | slice | xr.DataArray
)
DateSelector: TypeAlias = (
    str
    | calendar_date
    | np.datetime64
    | Iterable[str | calendar_date | np.datetime64]
    | slice
    | xr.DataArray
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from matplotlib.axes import Axes
    from matplotlib.collections import Collection, LineCollection, PathCollection
    from matplotlib.figure import Figure, SubFigure
    from matplotlib.legend import Legend

    from faninsar.plotting.colorbar import HistColorbar


def _select_plot_edges(
    all_rows: np.ndarray,
    endpoints: np.ndarray,
    measured: np.ndarray,
    values: np.ndarray,
    *,
    custom: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Select first occurrences of measured retained and removed edges."""
    pair_count = len(values)
    _, first, inverse = np.unique(
        all_rows, axis=0, return_index=True, return_inverse=True
    )
    inverse = inverse.ravel()
    pair_ids = inverse[:pair_count]
    removed_ids = inverse[pair_count:]
    is_removed = np.isin(pair_ids, removed_ids)
    first_pair = first[pair_ids]
    if custom:
        first_values = values[first_pair]
        same = (values == first_values) | (np.isnan(values) & np.isnan(first_values))
        conflict = np.flatnonzero(~is_removed & ~same)
        if len(conflict):
            row = all_rows[conflict[0]]
            name = "_".join(str(date).replace("-", "") for date in row)
            reject(
                f"Conflicting values for pair {name}; "
                "deduplicate pairs and corresponding data together",
                ValueError,
                logger=logger,
            )
    pair_endpoints = endpoints[:pair_count]
    retained_mask = (
        ~is_removed
        & (np.arange(pair_count) == first_pair)
        & measured[pair_endpoints].all(axis=1)
    )
    removed_endpoints = endpoints[pair_count:]
    removed_mask = np.zeros(len(removed_ids), dtype=bool)
    if len(removed_ids):
        _, removed_first = np.unique(removed_ids, return_index=True)
        removed_mask[removed_first] = True
        removed_mask &= measured[removed_endpoints].all(axis=1)
    return retained_mask, removed_mask


class _ReadOnlyPairs(Pairs):
    """Detached immutable snapshot of a pair graph."""

    __slots__ = ("_label_index", "_locked")

    def __init__(self, pairs: Pairs) -> None:
        object.__setattr__(self, "_locked", False)
        if not isinstance(pairs, _ReadOnlyPairs):
            pairs = Pairs(pairs.values, sort=False)
        for name in ("_values", "_dates", "_edge_index", "_names"):
            value = getattr(pairs, name)
            object.__setattr__(
                self,
                name,
                np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape),
            )
        object.__setattr__(self, "_length", len(pairs))
        object.__setattr__(self, "_label_index", None)
        object.__setattr__(self, "_locked", True)

    def __reduce__(self) -> Any:
        """Rebuild the immutable snapshot after copying or serialization."""
        return type(self), (Pairs(self._values, sort=False),)

    def _pair_name_index(self) -> pd.Index:
        """Cache label lookup for this immutable graph."""
        index = self._label_index
        if index is None:
            index = pd.Index(self._names)
            object.__setattr__(self, "_label_index", index)
        return index

    def __setattr__(self, name: str, value: Any) -> None:
        if getattr(self, "_locked", False):
            reject("baseline pairs are read-only", TypeError, logger=logger)
        object.__setattr__(self, name, value)

    def sort(self, *args: Any, **kwargs: Any) -> Any:
        """Reject in-place sorting while allowing detached sorting."""
        if kwargs.get("inplace", args[2] if len(args) > 2 else True):
            reject("baseline pairs are read-only", TypeError, logger=logger)
        return Pairs(self.values, sort=False).sort(*args, **kwargs)


class Baselines:
    """Per-acquisition baseline values and their optional scientific metadata.

    Values retain their original reference datum when bound to a selected pair
    graph. The reference acquisition need not be present in the selected dates.
    """

    def __init__(
        self,
        dates: pd.DatetimeIndex | Sequence[datetime],
        values: np.ndarray,
        pairs: Pairs | None = None,
        *,
        kind: Literal["perpendicular", "temporal"] | None = None,
        units: str | None = None,
        reference_date: datetime | str | None = None,
    ) -> None:
        """Initialize the Baselines object.

        Parameters
        ----------
        dates : pd.DatetimeIndex | Sequence[datetime]
            The dates of the SAR acquisitions.
        values : np.ndarray
            Per-acquisition baseline values on their original reference datum.
        pairs : faninsar.Pairs
            Optional interferometric pair graph associated with the acquisition values.
        kind : {"perpendicular", "temporal"}, optional
            Physical baseline kind, when known.
        units : str, optional
            Units of the values, when known.
        reference_date : datetime or str, optional
            Acquisition defining the reference datum, even if not selected.

        """
        dates = pd.DatetimeIndex(pd.to_datetime(dates))
        values = np.asarray(values, dtype=np.float32).flatten()

        if len(dates) != len(values):
            reject(
                "The length of dates and values should be the same.",
                ValueError,
                logger=logger,
            )

        self._pairs = None if pairs is None else _ReadOnlyPairs(pairs)
        if dates.tz is None:
            date_values = dates.asi8
            frozen_dates = np.frombuffer(date_values.tobytes(), dtype=date_values.dtype)
            self._dates = pd.DatetimeIndex(
                frozen_dates.view(f"datetime64[{dates.unit}]"), copy=False
            )
        else:
            self._dates = dates.copy(deep=True)
        self._values = np.array(values, dtype=np.float32, copy=True)
        if kind not in (None, "perpendicular", "temporal"):
            reject("invalid baseline kind", ValueError, logger=logger)
        self._kind = kind
        self._units = units
        reference = None if reference_date is None else pd.Timestamp(reference_date)
        self._reference_date = None if pd.isna(reference) else reference
        self._display_dataset: xr.Dataset | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Exclude the reconstructible xarray projection from serialized state."""
        return {
            key: value
            for key, value in self.__dict__.items()
            if key != "_display_dataset"
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore immutable coordinate buffers after deserialization."""
        self.__dict__.update(state)
        if self._dates.tz is None:
            date_values = self._dates.asi8
            frozen_dates = np.frombuffer(date_values.tobytes(), dtype=date_values.dtype)
            self._dates = pd.DatetimeIndex(
                frozen_dates.view(f"datetime64[{self._dates.unit}]"), copy=False
            )
        self._display_dataset = None

    def __repr__(self) -> str:
        """Return the representation of the Baselines object."""
        from faninsar.plotting.render._baselines import baselines_text

        return baselines_text(self)

    def __str__(self) -> str:
        """Return the string representation of the Baselines object."""
        return self.__repr__()

    def _repr_html_(self) -> str:
        """Return the notebook representation of the baseline."""
        from faninsar.plotting.render._baselines import baselines_html

        return baselines_html(self)

    def __len__(self) -> int:
        """Return the number of the baselines."""
        return len(self._values)

    @property
    def series(self) -> pd.Series:
        """Return the Series of the baselines."""
        return pd.Series(self.values, index=self.dates)

    @property
    def values(self) -> np.ndarray:
        """Return the values of the baselines."""
        return self._values

    @property
    def dates(self) -> pd.DatetimeIndex:
        """Return the dates of the SAR acquisitions."""
        return self._dates.copy(deep=self._dates.tz is not None)

    @property
    def pairs(self) -> Pairs | None:
        """Return the pairs used in the baseline."""
        return self._pairs

    def _as_dataset(self) -> xr.Dataset:
        """Return the cached private scientific projection for rendering."""
        if self._display_dataset is not None:
            return self._display_dataset
        pair_coord = None if self._pairs is None else ("pairs", self._pairs.names)
        coordinates = {
            "dates": self.dates,
            "pairs": pair_coord,
            "reference_date": self.reference_date,
        }
        attrs = {
            key: value
            for key, value in (("kind", self.kind), ("units", self.units))
            if value is not None
        }
        self._display_dataset = xr.Dataset(
            {"baseline": xr.DataArray(self._values, dims=("dates",), attrs=attrs)},
            coords=coordinates,
            attrs=attrs,
        )
        return self._display_dataset

    @property
    def coords(self) -> xr.Coordinates:
        """Return detached scientific coordinates."""
        return self._as_dataset().copy(deep=True).coords

    @property
    def sizes(self) -> MappingProxyType[str, int]:
        """Return the sizes of the date and optional pair dimensions."""
        sizes = {"dates": len(self._dates)}
        if self._pairs is not None:
            sizes["pairs"] = len(self._pairs)
        return MappingProxyType(sizes)

    @property
    def dims(self) -> MappingProxyType[str, int]:
        """Return the sizes of the date and optional pair dimensions."""
        return self.sizes

    @property
    def kind(self) -> Literal["perpendicular", "temporal"] | None:
        """Return the physical kind, if known."""
        return self._kind

    @property
    def units(self) -> str | None:
        """Return the units of the values, if known."""
        return self._units

    @property
    def reference_date(self) -> pd.Timestamp | None:
        """Return the reference acquisition, if known."""
        return self._reference_date

    def _select_dates(self, selector: Any, *, positional: bool) -> np.ndarray:
        """Resolve a date selector against the current, possibly repeated axis."""
        from faninsar.core.pair import Pairs

        if positional:
            positions = Pairs._position_indexer(selector, len(self._dates))
            try:
                return np.atleast_1d(np.arange(len(self._dates))[positions])
            except IndexError:
                logger.error("Date position selector is out of bounds")  # noqa: TRY400
                raise
        if isinstance(selector, xr.DataArray):
            if selector.ndim > 1:
                reject(
                    "Date label selectors must be scalar or one-dimensional",
                    ValueError,
                    logger=logger,
                )
            if selector.ndim == 0:
                selector = selector.values.reshape(1)
            elif isinstance(selector.data, pd.arrays.DatetimeArray):
                selector = list(selector.data)
            else:
                selector = selector.values
        if isinstance(selector, slice):
            for bound in (selector.start, selector.stop):
                if bound is not None and not isinstance(
                    bound, (str, calendar_date, np.datetime64)
                ):
                    reject(
                        "Date slice bounds must be date-like", TypeError, logger=logger
                    )
            try:
                indexer = self._dates.slice_indexer(
                    selector.start, selector.stop, selector.step
                )
                return np.atleast_1d(np.arange(len(self._dates))[indexer])
            except (KeyError, TypeError, ValueError):
                logger.error("Invalid acquisition date slice: %r", selector)  # noqa: TRY400
                raise
        if isinstance(selector, Iterable) and not isinstance(
            selector, (np.ndarray, pd.Index, str, bytes)
        ):
            selector = list(selector)
        labels = np.asarray(selector)
        if labels.ndim == 0:
            labels = labels.reshape(1)
        if labels.ndim != 1 or (
            labels.dtype.kind != "M"
            and any(
                not isinstance(item, (str, calendar_date, np.datetime64))
                for item in labels
            )
        ):
            reject(
                "Date labels must be a one-dimensional date-like sequence",
                TypeError,
                logger=logger,
            )
        try:
            requested = pd.DatetimeIndex(pd.to_datetime(labels, format="mixed"))
            positions, missing = self._dates.get_indexer_non_unique(requested)
        except (TypeError, ValueError):
            logger.error("Invalid acquisition date labels: %r", selector)  # noqa: TRY400
            raise
        if len(missing):
            reject(
                f"Unknown date labels: {requested[missing].tolist()}",
                KeyError,
                logger=logger,
            )
        return positions

    def _select(self, pairs: Any, dates: Any, *, positional: bool) -> Baselines:
        """Select both axes and retain only edges supported by selected dates."""
        from faninsar.core.pair import Pairs

        graph = self._pairs
        supplied_graph = graph is None and isinstance(pairs, Pairs) and not positional
        if graph is None and pairs is not None and not supplied_graph:
            reject(
                "pair selection requires a bound pair graph", ValueError, logger=logger
            )
        if supplied_graph:
            graph = Pairs(pairs.values, sort=False)
        elif graph is not None and pairs is not None:
            graph = graph.isel(pairs=pairs) if positional else graph.sel(pairs=pairs)

        positions = (
            np.arange(len(self._dates))
            if dates is None
            else self._select_dates(dates, positional=positional)
        )
        selected_dates = self._dates[positions]
        selected_values = self._values[positions]
        if graph is not None and dates is not None:
            keep = (
                pd.DatetimeIndex(graph.values.ravel())
                .isin(selected_dates)
                .reshape(-1, 2)
                .all(axis=1)
            )
            graph = Pairs(graph.values[keep], sort=False)
        if pairs is not None and graph is not None:
            endpoints = pd.DatetimeIndex(graph.dates)
            keep_dates = selected_dates.isin(endpoints)
            selected_dates = selected_dates[keep_dates]
            selected_values = selected_values[keep_dates]
            if dates is None:
                missing = endpoints[~endpoints.isin(selected_dates)]
                selected_dates = selected_dates.append(missing)
                selected_values = np.concatenate(
                    (selected_values, np.full(len(missing), np.nan))
                )
        return Baselines(
            selected_dates,
            selected_values,
            graph,
            kind=self.kind,
            units=self.units,
            reference_date=self.reference_date,
        )

    def sel(
        self, *, pairs: PairSelector | None = None, dates: DateSelector | None = None
    ) -> Baselines:
        """Select pair and acquisition labels while retaining the reference datum.

        Parameters
        ----------
        pairs : Pair, Pairs, str, sequence, or slice, optional
            Pair labels. An unbound baseline accepts an explicit Pairs graph.
        dates : date-like, sequence, or slice, optional
            Acquisition labels. Both endpoints of retained edges must be selected.

        Returns
        -------
        Baselines
            Independent selected baseline values and graph.

        """
        return self._select(pairs, dates, positional=False)

    def isel(
        self,
        *,
        pairs: PositionSelector | None = None,
        dates: PositionSelector | None = None,
    ) -> Baselines:
        """Select pair and acquisition positions while retaining the reference datum.

        Parameters
        ----------
        pairs, dates : int, slice, or one-dimensional sequence, optional
            Integer positions or boolean masks on the corresponding axis.

        Returns
        -------
        Baselines
            Independent selected baseline values and graph.

        """
        return self._select(pairs, dates, positional=True)

    @classmethod
    def from_pair_wise(
        cls,
        pairs: Pairs,
        values: np.ndarray,
        *,
        kind: Literal["perpendicular", "temporal"] | None = None,
        units: str | None = None,
    ) -> Baselines:
        """Generate the Baselines object from the pair-wise baseline.

        Parameters
        ----------
        pairs : Pairs
            The pairs of baseline.
        values : np.ndarray
            The baseline differences for the given pairs.
        kind : {"perpendicular", "temporal"}, optional
            Physical baseline kind, when known.
        units : str, optional
            Units of the values, when known.

        Returns
        -------
        baselines : Baselines
            The Baselines object.

        """
        from faninsar.timeseries import LinearModel, NSBASSolver

        solver = NSBASSolver(
            values[:, None],
            pairs,
            LinearModel(pd.DatetimeIndex(pairs.dates.to_numpy())),
            device="cpu",
            verbose=False,
        )
        incs, *_ = solver.inverse()

        cum = np.cumsum(incs, axis=0)
        cum = np.insert(cum, 0, 0, axis=0)
        return cls(
            pairs.dates,
            cum.flatten(),
            pairs,
            kind=kind,
            units=units,
            reference_date=pairs.dates[0] if len(pairs.dates) else None,
        )

    def to_pair_wise(self, pairs: Pairs) -> pd.Series:
        """Generate the pair-wise baseline from the Baselines object.

        Parameters
        ----------
        pairs : Pairs
            The pairs of the interferograms.

        Returns
        -------
        values : np.ndarray
            The values of the baselines.

        """
        # ``Pairs.primary`` and ``Pairs.secondary`` intentionally repeat
        # acquisition dates when a network has more than one edge touching a
        # date.  Indexing a Series with those repeated labels is interpreted
        # as a reindex operation by newer pandas versions and can fail (or
        # produce an ambiguous index).  Resolve each endpoint explicitly and
        # compute in the Pair order instead.
        values_by_date = self.series
        primary_dates = pd.to_datetime(pairs.primary.to_numpy())
        secondary_dates = pd.to_datetime(pairs.secondary.to_numpy())
        primary_values = values_by_date.loc[primary_dates].to_numpy()
        secondary_values = values_by_date.loc[secondary_dates].to_numpy()
        baselines = secondary_values - primary_values
        bs = pd.Series(np.asarray(baselines), index=pairs.to_names())
        bs.index.name = "pairs"
        bs.name = "baseline"
        return bs

    def _create_pairs_collection(
        self,
        segments: np.ndarray,
        values: np.ndarray,
        label: str,
        cmap: str | None,
        ax: Axes,
        *,
        temporal: bool,
    ) -> tuple[LineCollection, HistColorbar | None]:
        """Create the retained edge collection and optional histogram colorbar."""
        from matplotlib.collections import LineCollection

        finite = np.isfinite(values)
        if cmap is None or not finite.any():
            color = "tab:blue" if cmap is None else "0.5"
            return ax.add_collection(LineCollection(segments, colors=color)), None

        from matplotlib.colors import Normalize

        unique = np.unique(values[finite])
        if temporal:
            edge_cmap, norm = create_discrete_colormap(unique, cmap)
        else:
            edge_cmap = plt.get_cmap(cmap).copy()
            norm = Normalize(vmin=unique[0], vmax=unique[-1])
        edge_cmap.set_bad("0.5")
        collection = LineCollection(segments, cmap=edge_cmap, norm=norm)
        collection.set_array(np.ma.masked_invalid(values))
        ax.add_collection(collection)
        from faninsar.plotting.colorbar import HistColorbar

        colorbar = HistColorbar(
            data=values[finite],
            mappable=collection,
            ax=ax,
            label=label,
            ticks=unique if temporal else None,
        )
        return collection, colorbar

    def _plot_gaps(
        self,
        dates: pd.DatetimeIndex,
        retained: np.ndarray,
        values: np.ndarray,
        ax: Axes,
    ) -> LineCollection | None:
        """Plot uncovered intervals on the complete selected date axis."""
        if len(dates) < 2:
            return None
        coverage_delta = np.zeros(len(dates), dtype=int)
        starts = retained[:, 0]
        ends = retained[:, 1]
        np.add.at(coverage_delta, starts, 1)
        np.add.at(coverage_delta, ends, -1)
        gaps = dates[1:][np.cumsum(coverage_delta[:-1]) == 0]
        values = values[np.isfinite(values)]
        if not len(gaps) or not len(values):
            return None
        margin = np.std(values) / 3
        return ax.vlines(
            gaps,
            ymin=values.min() - margin,
            ymax=values.max() + margin,
            color="k",
            ls="--",
            alpha=0.5,
        )

    def _create_legend(
        self,
        ax: Axes,
        pairs_collection: Collection | None,
        pairs_removed_lines: list,
        acq_collection: PathCollection,
        gaps_lines: LineCollection | None,
        cmap: str | None,
    ) -> tuple[Legend, list[str]]:
        """Create legend for the plot.

        Returns
        -------
        tuple[Legend, list[str]]
            A tuple of (legend, legend_order) where legend_order is a list
            of keys like ["pairs", "pairs_removed", "acquisitions", "gaps"].

        """
        from faninsar.plotting.utils import HandlerGradientLine

        handles = []
        labels = []
        legend_order = []
        handler_map = {}

        # Add acquisitions
        handles.append(acq_collection)
        labels.append("Acquisitions")
        legend_order.append("acquisitions")

        # Add pairs
        if pairs_collection is not None:
            if cmap:
                # Use a dummy handle and custom handler for gradient
                proxy = Line2D([], [], color="gray")  # dummy, not used directly
                handler_map[proxy] = HandlerGradientLine(
                    pairs_collection.get_cmap(), pairs_collection.norm
                )
            else:
                proxy = Line2D(
                    [],
                    [],
                    color=pairs_collection.get_colors()[0],
                    linestyle="-",
                )
            handles.append(proxy)
            pairs_valid = "Valid pairs" if pairs_removed_lines else "Pairs"
            labels.append(pairs_valid)
            legend_order.append("pairs")

        # Add removed pairs
        if len(pairs_removed_lines) > 0:
            handles.append(pairs_removed_lines[0])
            labels.append("Removed pairs")
            legend_order.append("pairs_removed")

        # Add gaps
        if gaps_lines is not None:
            handles.append(gaps_lines)
            labels.append("Gaps")
            legend_order.append("gaps")

        return ax.legend(handles, labels, handler_map=handler_map), legend_order

    @notebook_plot
    def plot(
        self,
        pairs: Pairs | None = None,
        data: Literal["temporal", "spatial"] | Iterable[float] | Pairs | None = None,
        ax: Axes | None = None,
        cmap: str | None = None,
        plot_gaps: bool = True,
        legend: bool = True,
        figsize: tuple[float, float] = (12, 4),
        *,
        pairs_removed: Pairs | None = None,
    ) -> BaselinePlotResult:
        """Plot the baselines of the interferograms.

        Parameters
        ----------
        pairs : Pairs
            All pairs used (temporal baseline).
        data : {"temporal", "spatial"} or array-like, optional
            Edge values in the original pair order. Defaults to temporal days.
            A Pairs value is accepted as the legacy removed-pairs argument.
        pairs_removed : Pairs, optional
            Removed pairs, passed by keyword.
        ax : Axes, optional
            The axes of the plot. If None, a new plot will be created.
        cmap : str, optional
            Colormap name to color-code retained pairs by their data values.
            If None, pairs are plotted with a single color.
        plot_gaps : bool
            Whether to plot the gaps between acquisitions. Default is True.
        legend : bool
            Whether to show the legend. Default is True.
        figsize : tuple[float, float], optional
            Figure size if a new figure is created. Default is (12, 4).

        Returns
        -------
        result : BaselinePlotResult
            Result object containing all plot elements. Use convenience
            methods to customize the plot after creation.

        Examples
        --------
        Basic usage:

        >>> result = baselines.plot(pairs)
        >>> result.set_xlabel("Date", fontsize=12)
        >>> result.set_ylabel("Baseline (m)", fontsize=12)

        With colormap:

        >>> result = baselines.plot(pairs, cmap="viridis")
        >>> result.set_colorbar_label("Days", fontsize=14)

        Advanced customization:

        >>> result = baselines.plot(pairs, cmap="plasma")
        >>> result.set_pairs_style(linewidths=2, alpha=0.8)
        >>> result.set_acq_style(markersize=10, color="red")
        >>> result.set_legend_labels(pairs="Valid", acquisitions="Acq")
        >>> result.savefig("baseline.png", dpi=300)

        Or using chain:

        >>> result = (
        ...     baselines.plot(pairs, cmap="plasma")
        ...     .set_pairs_style(linewidths=2, alpha=0.8)
        ...     .set_acq_style(markersize=10, color="red")
        ...     .set_legend_labels(pairs="Valid", acquisitions="Acq")
        ...     .savefig("baseline.png", dpi=300)
        ... )

        """
        from faninsar.core.pair import Pairs

        pairs = self._pairs if pairs is None else pairs
        if pairs is None:
            reject(
                "pairs are required unless baselines are bound",
                ValueError,
                logger=logger,
            )
        if isinstance(data, Pairs):
            if pairs_removed is not None:
                reject(
                    "removed pairs supplied both positionally and by keyword",
                    ValueError,
                    logger=logger,
                )
            pairs_removed, data = data, None
        if pairs_removed is not None and not isinstance(pairs_removed, Pairs):
            reject("pairs_removed must be a Pairs collection", TypeError, logger=logger)

        pair_rows = pairs.values
        removed_rows = (
            pairs_removed.values if pairs_removed is not None else pair_rows[:0]
        )
        all_rows = np.concatenate((pair_rows, removed_rows))
        date_values = np.unique(all_rows)
        dates = pd.DatetimeIndex(date_values)
        endpoints = np.sort(np.searchsorted(date_values, all_rows), axis=1)
        date_baselines = self.series.reindex(dates).to_numpy()
        custom = data is not None and not isinstance(data, str)
        if custom:
            attrs = getattr(data, "attrs", {})
            long_name = attrs.get("long_name") if hasattr(attrs, "get") else None
            name = getattr(data, "name", None)
            label = next(
                (
                    x.strip()
                    for x in (long_name, name)
                    if isinstance(x, str) and x.strip()
                ),
                "Pair value",
            )
            units = attrs.get("units") if hasattr(attrs, "get") else None
            if isinstance(units, str) and units.strip():
                suffix = f" ({units.strip()})"
                if not label.endswith(f"({units.strip()})"):
                    label += suffix
            try:
                source = (
                    list(data)
                    if isinstance(data, Iterable)
                    and not hasattr(data, "__array__")
                    and not hasattr(data, "__getitem__")
                    else data
                )
                values = np.asarray(source, dtype=float)
            except (TypeError, ValueError) as exc:
                reject(
                    "data must contain numeric pair values",
                    ValueError,
                    logger=logger,
                    cause=exc,
                )
            if values.ndim != 1 or len(values) != len(pairs):
                reject(
                    "data must be one-dimensional and match the original pairs length",
                    ValueError,
                    logger=logger,
                )
        elif data is None or data == "temporal":
            values = np.asarray(pairs.days.data, dtype=float)
            label = "Temporal baseline (days)"
        elif data == "spatial":
            pair_endpoints = endpoints[: len(pair_rows)]
            values = np.asarray(
                date_baselines[pair_endpoints[:, 1]]
                - date_baselines[pair_endpoints[:, 0]],
                dtype=float,
            )
            label = "Perpendicular baseline (m)"
        else:
            reject(
                "data must be 'temporal', 'spatial', or one-dimensional pair values",
                ValueError,
                logger=logger,
            )

        measured = np.isfinite(date_baselines)
        retain_mask, removed_mask = _select_plot_edges(
            all_rows, endpoints, measured, values, custom=custom
        )
        pair_endpoints = endpoints[: len(pair_rows)]
        retained = pair_endpoints[retain_mask]
        retained_values = values[retain_mask]
        removed_endpoints = endpoints[len(pair_rows) :]
        removed = removed_endpoints[removed_mask]
        if ax is None:
            ax = new_figure(figsize=figsize).subplots()

        pairs_collection = None
        colorbar = None
        if len(retained):
            from matplotlib.dates import date2num

            date_numbers = date2num(date_values)
            segments = np.stack(
                (date_numbers[retained], date_baselines[retained]), axis=-1
            )
            pairs_collection, colorbar = self._create_pairs_collection(
                segments,
                retained_values,
                label,
                cmap,
                ax,
                temporal=not custom and data != "spatial",
            )
        pairs_removed_lines = (
            ax.plot(
                dates.to_numpy(dtype=object)[removed].T,
                date_baselines[removed].T,
                c="r",
                ls="--",
            )
            if len(removed)
            else []
        )
        node_dates = dates[measured]
        acq_collection = ax.scatter(
            node_dates,
            date_baselines[measured],
            c="tab:blue",
            marker="o",
            ls="",
            alpha=0.5,
            zorder=2,
        )
        gaps_lines = None
        if plot_gaps:
            gaps_lines = self._plot_gaps(dates, retained, date_baselines, ax)

        # Set default labels, can be changed by returned BaselinePlotResult
        ax.set_xlabel("Acquisition date")
        ax.set_ylabel("Perpendicular baseline (m)")
        ax.autoscale()

        # Create legend
        legend_order = []
        if legend:
            _, legend_order = self._create_legend(
                ax,
                pairs_collection,
                pairs_removed_lines,
                acq_collection,
                gaps_lines,
                cmap if colorbar is not None else None,
            )

        return BaselinePlotResult(
            ax=ax,
            pairs_collection=pairs_collection,
            pairs_removed_lines=pairs_removed_lines,
            acq_collection=acq_collection,
            gaps_lines=gaps_lines,
            colorbar=colorbar,
            _legend_order=legend_order,
        )


@dataclass
class BaselinePlotResult:
    """Result object from Baselines.plot() containing all plot elements.

    This class encapsulates all the visual elements created by the
    Baselines.plot() method, allowing users to customize the plot after
    creation.

    Attributes
    ----------
    ax : Axes
        The matplotlib axes object.
    pairs_collection : LineCollection | None
        The LineCollection for valid pairs.
    pairs_removed_lines : list[Line2D]
        List of Line2D objects for removed pairs.
    acq_collection : PathCollection | None
        The PathCollection object for acquisition points.
    gaps_lines : LineCollection | None
        The LineCollection for gap vertical lines.
    colorbar : HistColorbar | None
        The colorbar object (if cmap was used).

    Examples
    --------
    Create a baseline plot and get the result object:

    >>> result = baselines.plot(pairs, cmap="viridis")

    Modify pairs style:

    >>> result.set_pairs_style(linewidths=2, alpha=0.8)

    Modify colorbar:

    >>> result.set_colorbar_label("Time Span (days)", fontsize=12)

    Modify acquisition points:

    >>> result.set_acq_style(markersize=10, color="red")

    Update the figure:

    >>> result.update_canvas()

    Save the figure:

    >>> result.savefig("baseline_plot.png", dpi=300)

    """

    ax: Axes
    pairs_collection: LineCollection | None = None
    pairs_removed_lines: list[Line2D] = field(default_factory=list)
    acq_collection: PathCollection | None = None
    gaps_lines: object | None = None
    colorbar: HistColorbar | None = None
    _legend_order: list[str] = field(default_factory=list)

    @property
    def fig(self) -> Figure:
        """Return the root figure containing the baseline axes."""
        return self.ax.get_figure(root=True)

    @property
    def ax_figure(self) -> Figure | SubFigure:
        """Return the parent figure containing the baseline axes."""
        return self.ax.get_figure(root=False)

    def savefig(self, *args, **kwargs) -> None:
        """Save the figure to a file.

        Parameters
        ----------
        *args, **kwargs
            Arguments passed to :meth:`matplotlib.figure.Figure.savefig`.

        Returns
        -------
        result
            The result from Figure.savefig().

        """
        return self.fig.savefig(*args, **kwargs)

    def set_pairs_style(self, **kwargs) -> BaselinePlotResult:
        """Set style for valid pairs LineCollection.

        Parameters
        ----------
        **kwargs
            Keyword arguments for LineCollection setters. Common options:
            linewidths, linestyles, colors, alpha, etc.

        Returns
        -------
        self : BaselinePlotResult
            Returns self for method chaining.

        Examples
        --------
        >>> result.set_pairs_style(linewidths=2, alpha=0.8)

        """
        if self.pairs_collection is not None:
            for key, value in kwargs.items():
                setter = getattr(self.pairs_collection, f"set_{key}", None)
                if setter:
                    setter(value)
        return self

    def set_acq_style(self, **kwargs) -> BaselinePlotResult:
        """Set style for acquisition points.

        Parameters
        ----------
        **kwargs
            Keyword arguments for Line2D setters. Common options:
            markersize, markerfacecolor, markeredgecolor, color, alpha, etc.

        Returns
        -------
        self : BaselinePlotResult
            Returns self for method chaining.

        Examples
        --------
        >>> result.set_acq_style(markersize=10, color="red")

        """
        if self.acq_collection is not None:
            for key, value in kwargs.items():
                setter = getattr(self.acq_collection, f"set_{key}", None)
                if setter:
                    setter(value)
        return self

    def set_colorbar_label(self, label: str, **kwargs) -> BaselinePlotResult:
        """Set colorbar label.

        Parameters
        ----------
        label : str
            The label text for the colorbar.
        **kwargs
            Additional keyword arguments passed to colorbar.set_label().

        Returns
        -------
        self : BaselinePlotResult
            Returns self for method chaining.

        Examples
        --------
        >>> result.set_colorbar_label("Days", fontsize=14)

        """
        if self.colorbar is not None:
            self.colorbar.set_label(label, **kwargs)
        return self

    def update_canvas(self) -> BaselinePlotResult:
        """Redraw the canvas to reflect changes.

        Returns
        -------
        self : BaselinePlotResult
            Returns self for method chaining.

        """
        if hasattr(self.fig.canvas, "draw_idle"):
            self.fig.canvas.draw_idle()
        return self

    def set_xlabel(self, label: str, **kwargs) -> BaselinePlotResult:
        """Set x-axis label.

        Parameters
        ----------
        label : str
            The label text for the x-axis.
        **kwargs
            Additional keyword arguments passed to ax.set_xlabel().

        Returns
        -------
        self : BaselinePlotResult
            Returns self for method chaining.

        """
        self.ax.set_xlabel(label, **kwargs)
        return self

    def set_ylabel(self, label: str, **kwargs) -> BaselinePlotResult:
        """Set y-axis label.

        Parameters
        ----------
        label : str
            The label text for the y-axis.
        **kwargs
            Additional keyword arguments passed to ax.set_ylabel().

        Returns
        -------
        self : BaselinePlotResult
            Returns self for method chaining.

        """
        self.ax.set_ylabel(label, **kwargs)
        return self

    def set_legend_labels(
        self,
        pairs: str | None = None,
        pairs_removed: str | None = None,
        acquisitions: str | None = None,
        gaps: str | None = None,
    ) -> BaselinePlotResult:
        """Update legend labels.

        Parameters
        ----------
        pairs : str, optional
            Label for valid pairs.
        pairs_removed : str, optional
            Label for removed pairs.
        acquisitions : str, optional
            Label for acquisition points.
        gaps : str, optional
            Label for gap lines.

        Returns
        -------
        self : BaselinePlotResult
            Returns self for method chaining.

        """
        legend = self.ax.get_legend()
        if legend is not None and self._legend_order:
            # Map legend keys to new labels
            label_map = {
                "pairs": pairs,
                "pairs_removed": pairs_removed,
                "acquisitions": acquisitions,
                "gaps": gaps,
            }
            texts = legend.get_texts()
            for i, key in enumerate(self._legend_order):
                if i < len(texts) and key in label_map and label_map[key] is not None:
                    texts[i].set_text(label_map[key])
        return self
