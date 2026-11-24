"""Private opt-in nearest overview capability for pinned scientific arrays.

A source owner must construct and bind the capability. Dataset attributes are
never interpreted as storage pointers or as evidence of overview provenance.
The owner is responsible for producing the nearest pyramid and changing its
revision whenever either the scientific data or its support changes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import ref

import dask.array as da
import numpy as np
from dask.base import tokenize

from faninsar.logging import setup_logger
from faninsar.processing.errors import InvalidProcessingStateError

if TYPE_CHECKING:
    from collections.abc import Callable

    import xarray as xr


logger = setup_logger(__name__)


@dataclass(frozen=True)
class Preview:
    """Raw nearest samples and their corresponding source support."""

    values: np.ndarray
    valid_mask: np.ndarray


def _overview_signature(values: xr.DataArray, support: xr.DataArray | None) -> str:
    """Fingerprint overview graphs, dimensions and coordinates."""
    return tokenize(
        values.dims,
        values.data,
        tuple((name, coord.data) for name, coord in sorted(values.coords.items())),
        None
        if support is None
        else (
            support.dims,
            support.data,
            tuple((name, coord.data) for name, coord in sorted(support.coords.items())),
        ),
    )


def _signature(dataset: xr.Dataset, variable: str) -> str:
    """Fingerprint lazy graphs, dimensions and coordinate values without raster I/O."""
    array = dataset[variable]
    coordinates = tuple(
        (name, tuple(coord.dims), coord.data)
        for name, coord in sorted(dataset.coords.items())
        if name != "valid_mask" and set(coord.dims).issubset(array.dims)
    )
    try:
        support = array.valid_mask
    except (AttributeError, ValueError, InvalidProcessingStateError):
        support = dataset.coords.get("valid_mask")
    return tokenize(
        array.dims, array.data, coordinates, None if support is None else support.data
    )


class NearestOverview:
    """A source-owner supplied, revision-pinned nearest pyramid.

    Parameters
    ----------
    full : xarray.Dataset
        Authoritative, full-grid dataset whose variable uses a lazy Dask array.
    variable : str
        Variable represented by the overview.
    values : xarray.DataArray
        Lazy overview on the same non-spatial coordinates as ``full``.
    support : xarray.DataArray or None
        Corresponding sampled boolean support, or None only when the source
        variable has no support mask.
    factor : int
        Integer sampling factor; overview cells map to full indices 0, factor,
        2 * factor, and so on in both spatial dimensions.
    revision : callable
        Source-owned immutable revision token provider. It must change on source or
        pyramid mutation and must identify the same immutable source family.

    Notes
    -----
    This is a private integration seam, not a general pyramid discovery API.
    Construction is a declaration by the producer that the values and support
    are nearest samples of this pinned source; arbitrary metadata is not trusted.

    """

    def __init__(
        self,
        full: xr.Dataset,
        variable: str,
        values: xr.DataArray,
        support: xr.DataArray | None,
        factor: int,
        revision: Callable[[], object],
    ) -> None:
        """Initialize a pinned nearest capability."""
        if not isinstance(factor, int) or factor < 2:
            msg = "overview factor must be an integer greater than one"
            logger.error("%s", msg)
            raise ValueError(msg)
        source = full[variable]
        if not isinstance(source.data, da.Array) or not isinstance(
            values.data, da.Array
        ):
            msg = "scientific and overview arrays must be lazy Dask arrays"
            logger.error("%s", msg)
            raise TypeError(msg)
        if tuple(values.dims) != tuple(source.dims) or values.dtype != source.dtype:
            msg = "overview dimensions and dtype must match the source"
            logger.error("%s", msg)
            raise ValueError(msg)
        if "y" not in source.dims or "x" not in source.dims:
            msg = "source must have y and x dimensions"
            logger.error("%s", msg)
            raise ValueError(msg)
        for dim in source.dims:
            expected = (
                source.sizes[dim]
                if dim not in ("y", "x")
                else (source.sizes[dim] + factor - 1) // factor
            )
            if values.sizes[dim] != expected:
                msg = "overview shape does not match its factor"
                logger.error("%s", msg)
                raise ValueError(msg)
            if dim in source.coords:
                indices = (
                    slice(None, None, factor) if dim in ("y", "x") else slice(None)
                )
                if dim not in values.coords or not np.array_equal(
                    source[dim].values[indices], values[dim].values
                ):
                    msg = "overview coordinates do not align with source"
                    logger.error("%s", msg)
                    raise ValueError(msg)
        try:
            source_support = source.valid_mask
        except (AttributeError, ValueError, InvalidProcessingStateError):
            source_support = full.coords.get("valid_mask")
        if (source_support is None) != (support is None):
            msg = "overview support must match source support availability"
            logger.error("%s", msg)
            raise ValueError(msg)
        if support is not None:
            if not isinstance(support.data, da.Array) or support.dtype != np.dtype(
                bool
            ):
                msg = "overview support must be a lazy boolean array"
                logger.error("%s", msg)
                raise ValueError(msg)
            if support.dims != values.dims or support.shape != values.shape:
                msg = "overview support must match overview geometry"
                logger.error("%s", msg)
                raise ValueError(msg)
            for dim in values.dims:
                if dim in values.coords and (
                    dim not in support.coords
                    or not np.array_equal(values[dim], support[dim])
                ):
                    msg = "overview support coordinates must match values"
                    logger.error("%s", msg)
                    raise ValueError(msg)
        self._full = ref(full)
        self.variable = variable
        self.values = values
        self.support = support
        self.factor = factor
        self.revision = revision
        self._revision = revision()
        self._signature = _signature(full, variable)
        self._overview_signature = _overview_signature(values, support)

    @property
    def full(self) -> xr.Dataset | None:
        """Return the pinned dataset while its owner retains it."""
        return self._full()

    def bind(self, view: xr.Dataset) -> None:
        """Bind one verified selection to this capability; no raster is read.

        The selected view must be exactly reproducible by indexing the pinned
        source, including variable and support graphs. Spatial indices may be
        strided, but only previews aligned with this pyramid are served.

        Parameters
        ----------
        view : xarray.Dataset
            A reproducible selection of the pinned source.

        Raises
        ------
        ValueError
            If the source changed or the selection cannot be verified.

        """
        if self.full is None:
            msg = "pinned source is no longer available"
            logger.error("%s", msg)
            raise ValueError(msg)
        if (
            self.revision() != self._revision
            or _signature(self.full, self.variable) != self._signature
        ):
            msg = "pinned source has changed"
            logger.error("%s", msg)
            raise ValueError(msg)
        source = self.full[self.variable]
        target = view[self.variable]
        if source.dims != target.dims or not isinstance(target.data, da.Array):
            msg = "view dimensions or lazy source do not match"
            logger.error("%s", msg)
            raise ValueError(msg)
        indexers = {}
        for dim in source.dims:
            if dim not in source.coords or dim not in target.coords:
                msg = "binding requires explicit dimension coordinates"
                logger.error("%s", msg)
                raise ValueError(msg)
            positions = source.get_index(dim).get_indexer(target.get_index(dim))
            if np.any(positions < 0) or len(np.unique(positions)) != len(positions):
                msg = "view coordinates are not a unique source selection"
                logger.error("%s", msg)
                raise ValueError(msg)
            if len(positions) == 0:
                msg = "empty selections cannot be bound"
                logger.error("%s", msg)
                raise ValueError(msg)
            if len(positions) == 1:
                indexers[dim] = slice(int(positions[0]), int(positions[0]) + 1)
            else:
                stride = int(positions[1] - positions[0])
                if stride <= 0 or not np.array_equal(
                    positions, positions[0] + stride * np.arange(len(positions))
                ):
                    msg = "view must be a regularly indexed source selection"
                    logger.error("%s", msg)
                    raise ValueError(msg)
                indexers[dim] = slice(int(positions[0]), int(positions[-1]) + 1, stride)
        expected = self.full.isel(indexers)
        if _signature(expected, self.variable) != _signature(view, self.variable):
            msg = "view data or support does not match its source selection"
            logger.error("%s", msg)
            raise ValueError(msg)
        key = (id(view), self.variable)
        _bindings[key] = (
            ref(view, lambda _: _bindings.pop(key, None)),
            self,
            _signature(view, self.variable),
            indexers,
        )


_bindings: dict[tuple[int, str], tuple] = {}


def read_qualified_preview(  # noqa: PLR0911
    dataset: xr.Dataset,
    variable: str,
    *,
    observation_axis: str | None,
    observation_index: int | None,
    burst: object,
    height: int,
    width: int,
    step: int,
    full_resolution: bool,
) -> Preview | None:
    """Read only a verified, exactly aligned nearest preview.

    Parameters
    ----------
    dataset : xarray.Dataset
        Bound selected view.
    variable : str
        Variable to read.
    observation_axis : str or None
        Observation dimension, if present.
    observation_index : int or None
        Position on the observation dimension.
    burst : object
        Selected burst label, or None.
    height, width : int
        Selected spatial shape.
    step : int
        Requested preview stride.
    full_resolution : bool
        Whether preview use is disabled.

    Returns
    -------
    Preview or None
        Verified aligned preview, or None if the capability cannot serve it.

    """
    binding = _bindings.get((id(dataset), variable))
    if binding is None or binding[0]() is not dataset or full_resolution or step <= 1:
        return None
    _, source, signature, indexers = binding
    if (
        variable != source.variable
        or source.full is None
        or variable not in source.full
        or variable not in dataset
        or source.revision() != source._revision
    ):
        return None
    if (
        _signature(source.full, variable) != source._signature
        or _signature(dataset, variable) != signature
        or _overview_signature(source.values, source.support)
        != source._overview_signature
    ):
        return None
    if height != dataset.sizes.get("y") or width != dataset.sizes.get("x"):
        return None
    if observation_axis is not None and observation_axis not in source.values.dims:
        return None
    if burst is not None and "bursts" not in source.values.dims:
        return None
    selections = {}
    for dim in source.values.dims:
        selection = indexers[dim]
        stride = selection.step or 1
        if dim in ("y", "x"):
            start = selection.start
            if start % source.factor or step * stride % source.factor:
                return None
            count = (dataset.sizes[dim] + step - 1) // step
            selections[dim] = slice(
                start // source.factor,
                start // source.factor + count * (step * stride // source.factor),
                step * stride // source.factor,
            )
        elif dim == observation_axis:
            if (
                observation_index is None
                or not 0 <= observation_index < dataset.sizes[dim]
            ):
                return None
            selections[dim] = selection.start + observation_index * stride
        elif dim == "bursts" and burst is not None:
            try:
                position = dataset.get_index(dim).get_loc(burst)
            except KeyError:
                return None
            if not isinstance(position, (int, np.integer)):
                return None
            selections[dim] = selection.start + int(position) * stride
        elif dataset.sizes[dim] == 1:
            selections[dim] = selection.start
        else:
            return None
    value_array = source.values.isel(selections).transpose("y", "x").data
    if source.support is None:
        values = np.asarray(value_array.compute(scheduler="synchronous"))
        support = np.ones(values.shape, dtype=bool)
    else:
        support_array = source.support.isel(selections).transpose("y", "x").data
        values, support = da.compute(
            value_array, support_array, scheduler="synchronous"
        )
        values, support = np.asarray(values), np.asarray(support, dtype=bool)
    # Discard a result assembled while the producer changed its pinned source.
    if source.revision() != source._revision:
        return None
    if source.full is None or variable not in source.full or variable not in dataset:
        return None
    if (
        _signature(source.full, variable) != source._signature
        or _signature(dataset, variable) != signature
        or _overview_signature(source.values, source.support)
        != source._overview_signature
    ):
        return None
    return Preview(values, support)
