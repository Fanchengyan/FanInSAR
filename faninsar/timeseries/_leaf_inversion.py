"""Lazy inversion of selected, supported unwrapped interferograms."""

from __future__ import annotations

import numpy as np
import pandas as pd
import xarray as xr

from faninsar.core.pair import Pairs
from faninsar.logging import reject, setup_logger

logger = setup_logger(__name__)


def normalize_inversion_model(model: object | None, dates: object) -> object | None:
    """Resolve a temporal model against the selected acquisition dates."""
    from faninsar.timeseries.models import TimeSeriesModels

    if model is None:
        return None
    if isinstance(model, type):
        if not issubclass(model, TimeSeriesModels):
            message = "model must be a TimeSeriesModels subclass or configured instance"
            logger.error(message, extra={"model_type": model.__name__})
            raise TypeError(message)
        try:
            return model(dates=dates)
        except TypeError as exc:
            message = (
                f"{model.__name__} could not be constructed from dates; "
                "pass a configured instance instead"
            )
            reject(message, TypeError, cause=exc, logger=logger)
    if not isinstance(model, TimeSeriesModels):
        message = "model must be a TimeSeriesModels subclass or configured instance"
        logger.error(message, extra={"model_type": type(model).__name__})
        raise TypeError(message)
    if not np.array_equal(np.asarray(model.dates), np.asarray(dates)):
        reject(
            "configured model dates must exactly match selected pairs dates",
            ValueError,
            logger=logger,
        )
    return model


def invert_leaf(
    array: xr.DataArray,
    *,
    device: str | None = "cpu",
    wavelength_m: float | None = None,
    model: object | None = None,
    gamma: float = 1e-4,
    rcond: float = 1e-10,
    coherence: xr.DataArray | None = None,
    coh_threshold: float | None = None,
    weight_func: str | None = None,
    n_looks: int | None = None,
) -> object:
    """Invert a selected pair axis in bounded spatial blocks.

    Phase must carry an explicit unwrapped-phase role, radians, and boolean
    support. Pair rows retain their measured sign and selected order.
    """
    from faninsar.core.variable_role import (
        VariableRole,
        normalize_variable_role,
        validate_variable_role,
    )
    from faninsar.timeseries.results import (
        SpatialMetadata,
        TimeSeries,
        _solve_connected_pixels,
    )
    from faninsar.timeseries.solver import NSBASSolver

    if (
        normalize_variable_role(array.attrs.get("faninsar:role"))
        != VariableRole.LINEAR_PHASE
    ):
        reject("inversion requires a linear_phase role", ValueError, logger=logger)
    validate_variable_role(array, VariableRole.LINEAR_PHASE)
    source = getattr(array, "_faninsar_source", None)
    original = array
    support = getattr(array, "_faninsar_support", None)
    if support is None or support.dtype.kind != "b" or support.dims != array.dims:
        reject("inversion requires aligned boolean support", ValueError, logger=logger)
    try:
        array, support = xr.align(array, support, join="exact")
    except ValueError as error:
        reject(
            "inversion support does not match the selected grid",
            ValueError,
            cause=error,
            logger=logger,
        )
    if "pairs" not in array.dims or "pairs" not in array.coords:
        reject("inversion requires a pair dimension", ValueError, logger=logger)
    labels = [str(value) for value in array.coords["pairs"].values]
    if len(set(labels)) != len(labels) or not labels:
        reject("inversion requires nonempty unique pairs", ValueError, logger=logger)
    pairs = Pairs.from_names(labels)
    matrix = np.asarray(pairs.sbas_matrix(), dtype=np.float64)
    if np.linalg.matrix_rank(matrix) != len(pairs.dates) - 1:
        reject(
            "pair network is disconnected or rank deficient", ValueError, logger=logger
        )
    if wavelength_m is not None and (
        not np.isfinite(wavelength_m) or wavelength_m <= 0
    ):
        reject("wavelength_m must be finite and positive", ValueError, logger=logger)

    from faninsar.timeseries._leaf_lineage import inversion_lineage

    lineage = inversion_lineage(original, source, labels, wavelength_m)
    coherence_support = None
    if coherence is not None:
        if coherence.attrs.get("faninsar:role") != VariableRole.COHERENCE:
            reject("coherence requires a coherence role", ValueError, logger=logger)
        validate_variable_role(coherence, VariableRole.COHERENCE)
        coherence_support = getattr(coherence, "_faninsar_support", None)
        if (
            coherence_support is None
            or coherence_support.dtype.kind != "b"
            or coherence_support.dims != array.dims
            or coherence.dims != array.dims
        ):
            reject(
                "coherence requires aligned boolean support", ValueError, logger=logger
            )
        try:
            array, coherence, coherence_support = xr.align(
                array, coherence, coherence_support, join="exact"
            )
        except ValueError as error:
            reject(
                "coherence must match the selected phase grid",
                ValueError,
                cause=error,
                logger=logger,
            )
    elif (
        weight_func not in (None, "no", "sbas", "uniform") or coh_threshold is not None
    ):
        reject(
            "coherence is required for weighting or thresholding",
            ValueError,
            logger=logger,
        )

    normalized_model = normalize_inversion_model(
        model, pd.DatetimeIndex(np.asarray(pairs.dates))
    )

    def solve(
        block: np.ndarray, *coherence_blocks: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        shape = block.shape[:-1]
        observations = np.asarray(block, dtype=np.float64).reshape(-1, len(labels)).T
        coh = None
        if coherence_blocks:
            coh = (
                np.asarray(coherence_blocks[0], dtype=np.float64)
                .reshape(-1, len(labels))
                .T
            )
            threshold = 0.4 if coh_threshold is None else coh_threshold
            observations = np.where(
                np.isfinite(coh) & (coh > threshold), observations, np.nan
            )
        increments, residual, valid = _solve_connected_pixels(
            observations, matrix, device=device
        )
        if (normalized_model is not None or coh is not None) and valid.any():
            solved = NSBASSolver(
                observations[:, valid],
                pairs,
                model=normalized_model,
                device=device,
                gamma=gamma,
                rcond=rcond,
                coh=None if coh is None else coh[:, valid],
                coh_threshold=coh_threshold,
                weight_func=weight_func,
                n_looks=n_looks,
                verbose=False,
            ).inverse()
            increments[:, valid] = solved.increments
            residual[:, valid] = solved.pair_residuals
        cumulative = np.concatenate(
            (np.zeros((1, observations.shape[1])), np.cumsum(increments, axis=0)),
            axis=0,
        )
        cumulative[:, ~valid] = np.nan
        return (
            cumulative.T.reshape(*shape, len(pairs.dates)).astype(np.float32),
            residual.T.reshape(*shape, len(labels)).astype(np.float32),
            np.isfinite(residual).T.reshape(*shape, len(labels)),
        )

    spatial_dims = [dim for dim in array.dims if dim != "pairs"]
    if spatial_dims != ["y", "x"]:
        reject(
            "inversion requires one selected two-dimensional grid",
            ValueError,
            logger=logger,
        )
    chunks = {
        "pairs": -1,
        "y": min(array.sizes["y"], 256),
        "x": min(array.sizes["x"], 256),
    }
    masked = array.chunk(chunks).where(support.chunk(chunks))
    inputs = [masked]
    if coherence is not None:
        inputs.append(coherence.chunk(chunks).where(coherence_support.chunk(chunks)))
    cumulative, residual, residual_support = xr.apply_ufunc(
        solve,
        *inputs,
        input_core_dims=[["pairs"] for _ in inputs],
        output_core_dims=[["dates"], ["pairs"], ["pairs"]],
        exclude_dims={"pairs"},
        dask="parallelized",
        output_dtypes=[np.float32, np.float32, bool],
        dask_gufunc_kwargs={
            "output_sizes": {"dates": len(pairs.dates), "pairs": len(labels)}
        },
    )
    spatial = None
    if source is not None and source._frame.grid_identity:
        frame = source._frame
        if frame.domain == "geo":
            from faninsar.interferograms.readers._indexed import (
                _geographic_array_metadata,
            )

            geo = _geographic_array_metadata(original, source)
            if geo is not None:
                spatial = SpatialMetadata(
                    domain="geo",
                    shape=(array.sizes["y"], array.sizes["x"]),
                    grid_identity=frame.grid_identity,
                    crs=frame.crs,
                    transform=tuple(geo.rio.transform())[:6],
                )
        elif frame.domain == "radar":
            spatial = SpatialMetadata(
                domain="radar",
                shape=(array.sizes["y"], array.sizes["x"]),
                grid_identity=frame.grid_identity,
                radar_coordinates={
                    dim: array.coords[dim].values.tolist()
                    for dim in ("y", "x")
                    if dim in array.coords
                },
            )
    if spatial is None and source is None:
        domain = original.attrs.get("domain")
        grid_identity = original.attrs.get("grid_identity")
        if (
            domain in {"geo", "radar"}
            and isinstance(grid_identity, str)
            and grid_identity
        ):
            if domain == "geo":
                crs = original.attrs.get("crs")
                transform = original.attrs.get("transform")
                if crs and transform is not None and len(transform) == 6:
                    a, b, c, d, e, f = (float(value) for value in transform)
                    if b == 0 and d == 0:
                        for dim, expected in (
                            ("x", c + (np.arange(array.sizes["x"]) + 0.5) * a),
                            ("y", f + (np.arange(array.sizes["y"]) + 0.5) * e),
                        ):
                            if dim not in array.coords or not np.allclose(
                                array.coords[dim].values, expected
                            ):
                                reject(
                                    "detached grid coordinates conflict with transform",
                                    ValueError,
                                    logger=logger,
                                )
                    spatial = SpatialMetadata(
                        domain="geo",
                        shape=(array.sizes["y"], array.sizes["x"]),
                        grid_identity=grid_identity,
                        crs=str(crs),
                        transform=tuple(transform),
                    )
            else:
                spatial = SpatialMetadata(
                    domain="radar",
                    shape=(array.sizes["y"], array.sizes["x"]),
                    grid_identity=grid_identity,
                    radar_coordinates={
                        dim: array.coords[dim].values.tolist()
                        for dim in ("y", "x")
                        if dim in array.coords
                    },
                )
    spatial_coordinates = {
        dim: array.coords[dim].values.tolist()
        for dim in ("y", "x")
        if dim in array.coords
    }
    cumulative = cumulative.transpose("dates", ...).data
    residual = residual.transpose("pairs", ...).data
    residual_support = residual_support.transpose("pairs", ...).data
    increments = cumulative[1:] - cumulative[:-1]
    factor = None if wavelength_m is None else -float(wavelength_m) / (4 * np.pi)
    return TimeSeries(
        pair_ids=tuple(labels),
        dates=tuple(date.strftime("%Y%m%d") for date in pairs.dates),
        phase_increments_rad=increments,
        residual_phase_pairs_rad=residual,
        phase_cumulative_rad=cumulative,
        displacement_increments_m=None if factor is None else increments * factor,
        displacement_cumulative_m=None if factor is None else cumulative * factor,
        spatial=spatial,
        valid_pixel_mask=np.isfinite(cumulative[0]),
        residual_valid_mask=residual_support,
        metadata={
            **lineage,
            "temporal_reference": str(pd.Timestamp(pairs.dates[0]).strftime("%Y%m%d")),
            "method": "nsbas" if model is not None else "sbas",
            "source_pairs": labels,
            "spatial_coordinates": spatial_coordinates,
            "wavelength_m": wavelength_m,
        },
    )
