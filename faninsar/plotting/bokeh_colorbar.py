"""Optional Bokeh histogram and color strip for displayed raster values."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from bokeh.models import LinearColorMapper

logger = setup_logger(__name__)


class BokehHistColorbar:
    """A Bokeh histogram above an aligned color strip.

    Only supplied, supported finite values are counted. A provided mapper is
    shared with the caller, so changing its palette updates both glyphs without
    reading the input again. Bokeh is imported only when an instance is made.

    Parameters
    ----------
    values : array-like or None, optional
        Displayed values to count. An empty legend is created when omitted.
    mapper : bokeh.models.LinearColorMapper or None, optional
        Existing color mapper to share with a raster image.
    cmap : str, default "viridis"
        Matplotlib colormap name, or a qualified FanInSAR catalog name such as
        ``"SCM:batlow"``. Ignored when ``mapper`` is supplied.
    width, height : int, optional
        Figure dimensions in pixels.
    bins : int, default 50
        Number of numeric histogram bins.

    Attributes
    ----------
    figure : bokeh.plotting.figure
        Standalone Bokeh figure, suitable for ``bokeh.io.show``.
    mapper : bokeh.models.LinearColorMapper
        Color mapping shared by the histogram and strip.
    source : bokeh.models.ColumnDataSource
        Histogram bars and their literal labels.

    Examples
    --------
    >>> import numpy as np
    >>> from faninsar.plotting import BokehHistColorbar
    >>> legend = BokehHistColorbar(np.arange(10), cmap="viridis")
    >>> # bokeh.io.show(legend.figure)

    """

    def __init__(
        self,
        values: Any = None,
        *,
        mapper: LinearColorMapper | None = None,
        cmap: str = "viridis",
        width: int = 650,
        height: int = 150,
        bins: int = 50,
    ) -> None:
        """Create a histogram and its shared color strip."""
        try:
            from bokeh.models import (
                ColumnDataSource,
                HoverTool,
                LinearColorMapper,
                Range1d,
            )
            from bokeh.plotting import figure
            from bokeh.transform import transform
        except ImportError as error:
            msg = "BokehHistColorbar requires Bokeh; install FanInSAR[explore]."
            logger.exception("%s", msg)
            raise ImportError(msg) from error
        if not isinstance(bins, int) or bins < 1:
            msg = "bins must be a positive integer"
            logger.error("%s", msg)
            raise ValueError(msg)
        supplied_mapper = mapper is not None
        if mapper is None:
            from faninsar.plotting.colormaps.picker import sample_palette

            family, name = cmap.split(":", 1) if ":" in cmap else ("matplotlib", cmap)
            mapper = LinearColorMapper(
                palette=sample_palette(family, name), low=0, high=1
            )
        self.mapper = mapper
        self.bins = bins
        self.source = ColumnDataSource(
            {"left": [], "right": [], "top": [], "color": [], "label": []}
        )
        self.strip_source = ColumnDataSource({"left": [], "right": [], "color": []})
        self.figure = figure(
            width=width,
            height=height,
            tools="",
            toolbar_location=None,
            x_range=Range1d(0, 1),
            y_range=Range1d(-0.2, 1),
            min_border_left=60,
            min_border_right=20,
            title="Displayed supported pixels",
        )
        bars = self.figure.quad(
            left="left",
            right="right",
            bottom=0,
            top="top",
            source=self.source,
            fill_color=transform("color", mapper),
            line_color=None,
        )
        self._strip = self.figure.quad(
            left="left",
            right="right",
            bottom=-0.16,
            top=-0.03,
            source=self.strip_source,
            fill_color=transform("color", mapper),
            line_color=None,
        )
        self.figure.add_tools(
            HoverTool(
                renderers=[bars], tooltips=[("Value", "@label"), ("Count", "@top")]
            )
        )
        self.figure.yaxis.axis_label = "Count"
        if supplied_mapper and mapper.low is not None and mapper.high is not None:
            self.update(
                [] if values is None else values, low=mapper.low, high=mapper.high
            )
        else:
            self.update([] if values is None else values)

    def update(
        self,
        values: Any,
        *,
        valid_mask: Any = None,
        low: float | None = None,
        high: float | None = None,
        categorical: bool = False,
        binary: bool = False,
        label: str = "",
        clipped_low: bool = False,
        clipped_high: bool = False,
    ) -> None:
        """Update counts and limits from already displayed values.

        Parameters
        ----------
        values : array-like
            Numeric or integer category values; masked arrays are supported.
        valid_mask : array-like of bool or None, optional
            True for supported pixels. Combined with any masked-array mask.
        low, high : float or None, optional
            Numeric color limits. Omitted limits are inferred from finite data.
        categorical : bool, default False
            Count literal IDs separately, even when they share a color slot.
        binary : bool, default False
            Map false and true to opposite palette endpoints; implies
            ``categorical=True``.
        label : str, default ""
            Label for the value axis, typically the physical unit.
        clipped_low, clipped_high : bool, default False
            Mark color-scale endpoints when values are clipped.

        Raises
        ------
        ValueError
            If limits, masks or category values are invalid.

        """
        from bokeh.models import FixedTicker

        from faninsar.plotting.colormaps.picker import (
            category_indices,
            category_tick_labels,
        )

        array = np.ma.asarray(values)
        if np.iscomplexobj(array):
            msg = "Project complex values before constructing a histogram"
            logger.error("%s", msg)
            raise ValueError(msg)
        data = np.asarray(array.data)
        mask = ~np.ma.getmaskarray(array)
        if valid_mask is not None:
            valid = np.asarray(valid_mask, dtype=bool)
            if valid.shape != data.shape:
                msg = "valid_mask must have the same shape as values"
                logger.error("%s", msg)
                raise ValueError(msg)
            mask &= valid
        data = data[mask & np.isfinite(data)]
        if binary:
            categorical = True
        if categorical:
            if np.any(data != np.floor(data)) or (
                binary and np.any((data != 0) & (data != 1))
            ):
                msg = "Categories must be integer IDs; binary values must be 0 or 1"
                logger.error("%s", msg)
                raise ValueError(msg)
            low, high = -0.5, 255.5
            ids, counts = np.unique(data, return_counts=True)
            slots = category_indices(ids, binary=binary).astype(float)
            left, right = np.empty(len(ids)), np.empty(len(ids))
            for slot in np.unique(slots):
                members = np.flatnonzero(slots == slot)
                edges = np.linspace(slot - 0.45, slot + 0.45, len(members) + 1)
                left[members], right[members] = (
                    (edges[:-1] + 0.5) / 256,
                    (edges[1:] + 0.5) / 256,
                )
            labels = category_tick_labels(
                data, np.ones(data.shape, dtype=bool), binary=binary
            )
            if len(labels) > max(2, self.figure.width // 100):
                keys = list(labels)
                selected = np.linspace(
                    0, len(keys) - 1, max(2, self.figure.width // 100), dtype=int
                )
                labels = {keys[index]: labels[keys[index]] for index in selected}
            ticks = {(float(slot) + 0.5) / 256: text for slot, text in labels.items()}
            colors = slots
            bar_labels = [str(value) for value in ids]
            title = "Category ID counts (shared color slots shown side by side)"
        else:
            low = (
                float(np.min(data))
                if low is None and data.size
                else (0.0 if low is None else float(low))
            )
            high = (
                float(np.max(data))
                if high is None and data.size
                else (1.0 if high is None else float(high))
            )
            if low == high and np.isfinite(low):
                delta = max(abs(low) * 0.01, 0.5)
                low, high = (
                    max(-np.finfo(float).max, low - delta),
                    min(np.finfo(float).max, high + delta),
                )
            if not np.isfinite(low) or not np.isfinite(high) or low >= high:
                msg = "Color limits must be finite and increasing"
                logger.error("%s", msg)
                raise ValueError(msg)
            scale = max(abs(low), abs(high), 1.0)
            lo, hi = low / scale, high / scale
            span = hi - lo
            if span == 0:
                normalized = (np.clip(data.astype(float), low, high) - low) / (
                    high - low
                )
            else:
                normalized = (np.clip(data.astype(float) / scale, lo, hi) - lo) / span
            counts, edges = np.histogram(normalized, bins=self.bins, range=(0, 1))
            left, right = edges[:-1], edges[1:]
            colors = (lo + ((left + right) / 2) * (hi - lo)) * scale
            bar_labels = [f"{value:g}" for value in colors]
            positions = np.linspace(0, 1, 5 if self.figure.width >= 450 else 3)
            ticks = {
                float(position): f"{(lo + position * span) * scale:g}"
                for position in positions
            }
            ticks.update(
                {
                    0.0: f"{'≤ ' if clipped_low else ''}{low:g}",
                    1.0: f"{'≥ ' if clipped_high else ''}{high:g}",
                }
            )
            title = "Displayed supported pixels"
        self.mapper.low, self.mapper.high = low, high
        self.source.data = {
            "left": left,
            "right": right,
            "top": counts,
            "color": colors,
            "label": bar_labels,
        }
        edges = np.linspace(0, 1, 257)
        scale = max(abs(low), abs(high), 1.0)
        strip_colors = (
            low / scale + (edges[:-1] + edges[1:]) / 2 * (high / scale - low / scale)
        ) * scale
        self.strip_source.data = {
            "left": np.maximum(edges[:-1] - 0.001, 0),
            "right": np.minimum(edges[1:] + 0.001, 1),
            "color": strip_colors,
        }
        maximum = max(int(np.max(counts)) if len(counts) else 0, 1)
        self._strip.glyph.bottom, self._strip.glyph.top = (
            -0.16 * maximum,
            -0.03 * maximum,
        )
        self.figure.y_range.start, self.figure.y_range.end = (
            -0.2 * maximum,
            1.08 * maximum,
        )
        self.figure.yaxis.ticker = FixedTicker(ticks=[0, maximum])
        self.figure.xaxis.ticker = FixedTicker(ticks=list(ticks))
        self.figure.xaxis.major_label_overrides = ticks
        self.figure.xaxis.axis_label = label
        self.figure.title.text = title
