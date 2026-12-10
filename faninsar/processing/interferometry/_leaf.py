"""Scientific operations on selected scene and interferogram leaves."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import xarray as xr

from faninsar.core.pair import Pair, Pairs
from faninsar.core.sar_tools import Look, Looks, coerce_looks
from faninsar.core.variable_role import (
    VariableRole,
    normalize_variable_role,
    validate_variable_role,
)
from faninsar.logging import reject, setup_logger

logger = setup_logger(__name__)


def _plain(array: xr.DataArray) -> xr.DataArray:
    result = xr.DataArray(
        array.variable,
        array._coords,
        name=array.name,
        indexes=array._indexes,
        fastpath=True,
    )
    if "valid_region" in result.coords:
        result = result.drop_vars("valid_region")
    if "pairs" in result.xindexes:
        result = result.drop_indexes("pairs")
        if "pairs" in result.dims:
            result = result.set_xindex("pairs")
    return result


def _supported(array: xr.DataArray, role: VariableRole) -> xr.DataArray:
    declared = array.attrs.get("faninsar:role")
    if normalize_variable_role(declared) != role:
        reject(f"operation requires {role} role", ValueError, logger=logger)
    validate_variable_role(array, role)
    support = getattr(array, "_faninsar_support", None)
    if support is None or support.dtype.kind != "b" or support.dims != array.dims:
        reject(
            "operation requires aligned boolean physical support",
            ValueError,
            logger=logger,
        )
    try:
        _, support = xr.align(_plain(array), _plain(support), join="exact")
    except ValueError as error:
        reject(
            "support does not match selected coordinates",
            ValueError,
            cause=error,
            logger=logger,
        )
    return support


def _look_inputs(value: Any) -> tuple[list[Look], bool]:
    scalar = isinstance(value, Look) or (
        isinstance(value, (tuple, list))
        and len(value) == 2
        and all(isinstance(x, int) and not isinstance(x, bool) for x in value)
    )
    looks = [coerce_looks(value)] if scalar else list(Looks(value))
    if not looks or len(set(looks)) != len(looks):
        reject("formation requires nonempty unique looks", ValueError, logger=logger)
    return looks, scalar


def _pairs(value: Any, dates: np.ndarray) -> list[str]:
    if value is None:
        if len(dates) != 2:
            reject(
                "detached formation with more than two dates requires pairs",
                ValueError,
                logger=logger,
            )
        labels = [Pair((dates[0], dates[1])).name]
    else:
        items = (
            [value]
            if isinstance(value, (str, Pair))
            else (value.names if isinstance(value, Pairs) else list(value))
        )
        labels = []
        for item in items:
            pair = item if isinstance(item, Pair) else Pair.from_name(item)
            if isinstance(item, str) and pair.name != item:
                reject("pair labels must be chronological", ValueError, logger=logger)
            if pair.primary == pair.secondary:
                reject("formation requires non-self pairs", ValueError, logger=logger)
            labels.append(pair.name)
    if not labels or len(set(labels)) != len(labels):
        reject("formation requires nonempty unique pairs", ValueError, logger=logger)
    return sorted(labels)


def _pinned_amplitude(array: xr.DataArray) -> xr.DataArray | None:
    """Find a sibling only in the selected array's immutable source graph."""
    from faninsar.interferograms.readers._indexed import (
        InSARDataArray,
        _array_support,
        _coordinate_selections,
        _indexed_arrays,
        _qualified_labels,
    )
    from faninsar.interferograms.readers._pinned_physical import PinnedCollection

    source = getattr(array, "_faninsar_source", None)
    if source is None:
        return None
    if isinstance(source, PinnedCollection) and _qualified_labels(array, source):
        original = source._pinned_dataset
        support = source._pinned_supports.get("amplitude")
        if "amplitude" in original and support is not None:
            siblings = xr.Dataset(
                {"amplitude": original["amplitude"], "support": support}
            )
            for selected in _coordinate_selections(siblings, array.to_dataset()):
                candidate = selected["amplitude"]
                if candidate.dims == array.dims and candidate.shape == array.shape:
                    return InSARDataArray.from_array(
                        candidate, source=source, support=selected["support"]
                    )
    for adapter in _indexed_arrays(array.data):
        owner = adapter._collection._owner
        if owner is None or "amplitude" not in owner._dataset:
            continue
        for selected in _coordinate_selections(owner._dataset, array.to_dataset()):
            candidate = selected["amplitude"]
            if candidate.dims != array.dims or candidate.shape != array.shape:
                continue
            support = _array_support(source, "amplitude", candidate)
            if support is not None:
                return InSARDataArray.from_array(
                    candidate, source=source, support=support
                )
    return None


def form_leaf(
    array: xr.DataArray,
    *,
    pairs: Any = None,
    multilook: Any = (1, 1),
    amplitude: xr.DataArray | None = None,
) -> Any:
    """Form supported, lazily multilooked interferograms from selected scenes."""
    from faninsar.interferograms.readers._indexed import InterferogramDataset

    role = normalize_variable_role(array.attrs.get("faninsar:role"))
    if role not in (VariableRole.COMPLEX, VariableRole.CIRCULAR_PHASE):
        reject("formation requires a complex or phase role", ValueError, logger=logger)
    support = _supported(array, VariableRole(role))
    scene_convention = array.attrs.get("faninsar:phase_convention")
    if scene_convention not in (None, "slc"):
        reject(
            "scene phase convention must describe an SLC, not a pair convention",
            ValueError,
            logger=logger,
        )
    raw = _plain(array)
    if role == VariableRole.CIRCULAR_PHASE:
        if amplitude is None:
            amplitude = _pinned_amplitude(array)
        if amplitude is None:
            reject(
                "phase formation requires matching amplitude", ValueError, logger=logger
            )
        amp_support = _supported(amplitude, VariableRole.AMPLITUDE)
        amp = _plain(amplitude)
        if raw.dims != amp.dims:
            reject(
                "phase and amplitude dimensions must match", ValueError, logger=logger
            )
        for key in (
            "domain",
            "grid_identity",
            "faninsar:source",
            "faninsar:lineage",
            "polarization",
            "channel",
        ):
            if raw.attrs.get(key) != amp.attrs.get(key):
                reject(
                    f"phase and amplitude {key} must match", ValueError, logger=logger
                )
        phase_source = getattr(array, "_faninsar_source", None)
        amp_source = getattr(amplitude, "_faninsar_source", None)
        if (phase_source is None) != (amp_source is None):
            reject(
                "phase and amplitude source lineage must match",
                ValueError,
                logger=logger,
            )
        if phase_source is not None:
            from faninsar.interferograms.readers._indexed import _compatible_arrays

            if not _compatible_arrays(array, amplitude):
                reject(
                    "phase and amplitude source lineage must match",
                    ValueError,
                    logger=logger,
                )
        try:
            raw, amp, support, amp_support = xr.align(
                raw, amp, support, amp_support, join="exact"
            )
        except ValueError as error:
            reject(
                "phase and amplitude coordinates must match",
                ValueError,
                cause=error,
                logger=logger,
            )
        support = support & amp_support & np.isfinite(amp) & (amp >= 0)
        raw = amp * np.exp(1j * raw)
    if "dates" not in raw.dims or not {"y", "x"}.issubset(raw.dims):
        reject("formation requires dates and y,x dimensions", ValueError, logger=logger)
    dates = np.asarray(raw.coords["dates"].values).astype("datetime64[ns]")
    if len(np.unique(dates)) != len(dates):
        reject("scene dates must be unique", ValueError, logger=logger)
    source = getattr(array, "_faninsar_source", None)
    provider = getattr(source, "_provider", None)
    stack = getattr(source, "_stack", None) or getattr(provider, "_stack", None)
    if pairs is None and stack is not None:
        available_dates = set(dates)
        plan = stack.pairs
        pairs = [
            name
            for name in plan.names
            if np.datetime64(Pair.from_name(name).primary, "ns") in available_dates
            and np.datetime64(Pair.from_name(name).secondary, "ns") in available_dates
        ]
    if pairs is None and stack is None and source is not None:
        from faninsar.interferograms.readers._indexed import _qualified_labels
        from faninsar.interferograms.readers._pinned_physical import PinnedCollection

        if isinstance(source, PinnedCollection) and _qualified_labels(array, source):
            pinned_pairs = getattr(source, "_pinned_pairs", None)
            if pinned_pairs is not None:
                available_dates = set(dates)
                pairs = [
                    name
                    for name in pinned_pairs
                    if np.datetime64(Pair.from_name(name).primary, "ns")
                    in available_dates
                    and np.datetime64(Pair.from_name(name).secondary, "ns")
                    in available_dates
                ]
    labels = _pairs(pairs, np.sort(dates))
    looks, scalar = _look_inputs(multilook)
    leaves = {}
    for look in looks:
        origin = (0, 0)
        if source is None and "faninsar:lineage" in array.attrs:
            recorded_origin = array.attrs.get("faninsar:spatial_origin")
            if (
                not isinstance(recorded_origin, (tuple, list))
                or len(recorded_origin) != 2
                or any(
                    not isinstance(value, int) or isinstance(value, bool) or value < 0
                    for value in recorded_origin
                )
            ):
                reject(
                    "persisted source lacks a valid physical origin",
                    ValueError,
                    logger=logger,
                )
            offsets = []
            for axis in ("y", "x"):
                values = np.asarray(raw.coords[axis].values)
                base = array.attrs.get(f"faninsar:base_{axis}")
                step = array.attrs.get(f"faninsar:step_{axis}")
                if base is None or step is None or step == 0 or len(values) == 0:
                    reject(
                        "persisted source lacks coordinate spacing evidence",
                        ValueError,
                        logger=logger,
                    )
                positions = (values - base) / step
                rounded = np.rint(positions)
                if (
                    not np.allclose(positions, rounded, rtol=0, atol=1e-6)
                    or np.any(np.diff(rounded) != 1)
                    or rounded[0] < 0
                ):
                    reject(
                        "formation requires a contiguous physical grid",
                        ValueError,
                        logger=logger,
                    )
                offsets.append(int(rounded[0]))
            origin = tuple(a + b for a, b in zip(recorded_origin, offsets, strict=True))
        if source is not None:
            frame_coords = source._frame.pixel_coords()
            positions = []
            for axis in ("y", "x"):
                index = pd.Index(frame_coords[axis]).get_indexer(
                    raw.coords[axis].values
                )
                if len(index) == 0 or np.any(index < 0) or np.any(np.diff(index) != 1):
                    reject(
                        "formation requires a contiguous physical grid",
                        ValueError,
                        logger=logger,
                    )
                positions.append(int(index[0]))
            origin = tuple(positions)
        if origin is not None and (origin[0] % look.azimuth or origin[1] % look.range):
            reject(
                "selected crop is not aligned to the requested look grid",
                ValueError,
                logger=logger,
            )
        if raw.sizes["y"] < look.azimuth or raw.sizes["x"] < look.range:
            reject("look factors exceed selected grid", ValueError, logger=logger)
        rows = []
        coherence_support_rows = []
        for label in labels:
            pair = Pair.from_name(label)
            try:
                primary = raw.sel(dates=np.datetime64(pair.primary))
                secondary = raw.sel(dates=np.datetime64(pair.secondary))
                valid = support.sel(dates=np.datetime64(pair.primary)) & support.sel(
                    dates=np.datetime64(pair.secondary)
                )
            except KeyError as error:
                reject(
                    f"pair {label} requires unavailable dates",
                    ValueError,
                    cause=error,
                    logger=logger,
                )
            valid = (
                valid
                & np.isfinite(primary)
                & np.isfinite(secondary)
                & (abs(primary) > 0)
                & (abs(secondary) > 0)
            )
            cross = (primary * np.conj(secondary)).where(valid)
            powers1 = (abs(primary) ** 2).where(valid)
            powers2 = (abs(secondary) ** 2).where(valid)
            kwargs = {"y": look.azimuth, "x": look.range}
            cross = cross.coarsen(kwargs, boundary="trim").mean(skipna=True)
            p1 = powers1.coarsen(kwargs, boundary="trim").mean(skipna=True)
            p2 = powers2.coarsen(kwargs, boundary="trim").mean(skipna=True)
            count = valid.coarsen(kwargs, boundary="trim").sum()
            ok = (count > 0) & np.isfinite(cross) & (p1 > 0) & (p2 > 0)
            coherence = (abs(cross) / np.sqrt(p1 * p2)).clip(0, 1)
            coherence_support = ok & (count >= 2) & np.isfinite(coherence)
            coh = coherence.where(coherence_support)
            row = xr.Dataset(
                {"complex": cross.where(ok), "coherence": coh, "_support": ok}
            )
            rows.append(row.expand_dims(pairs=[label]))
            coherence_support_rows.append(coherence_support.expand_dims(pairs=[label]))
        result = xr.concat(rows, dim="pairs")
        mask = result["_support"]
        result = result.drop_vars("_support")
        result = result.assign_coords(valid_region=mask.any("pairs"))
        coherence_support = xr.concat(coherence_support_rows, dim="pairs")
        result["wrapped_phase"] = xr.apply_ufunc(
            np.angle, result["complex"], dask="allowed"
        )
        result["amplitude"] = abs(result["complex"])
        common = {
            k: v for k, v in array.attrs.items() if k not in ("faninsar:role", "units")
        }
        common["faninsar:phase_convention"] = "primary_minus_secondary"
        if source is not None or "faninsar:lineage" in array.attrs:
            import hashlib

            frame = source._frame if source is not None else None
            domain = frame.domain if frame is not None else array.attrs.get("domain")
            grid_identity = (
                frame.grid_identity
                if frame is not None
                else array.attrs.get("grid_identity")
            )
            crs = frame.crs if frame is not None else array.attrs.get("crs")
            source_transform = (
                frame.transform if frame is not None else array.attrs.get("transform")
            )
            common["domain"] = domain
            common["faninsar:source_grid_identity"] = grid_identity
            common.pop("grid_identity", None)
            if grid_identity:
                grid_definition = (
                    grid_identity,
                    origin,
                    tuple(result.sizes[d] for d in ("y", "x")),
                    tuple(look),
                )
                common["grid_identity"] = hashlib.sha256(
                    repr(grid_definition).encode()
                ).hexdigest()
            if domain == "geo" and crs and source_transform:
                from affine import Affine

                transform = (
                    Affine(*source_transform[:6])
                    * Affine.translation(origin[1], origin[0])
                    * Affine.scale(look.range, look.azimuth)
                )
                common["crs"] = crs
                common["transform"] = tuple(transform)[:6]
        for name, role_name in (
            ("complex", "complex"),
            ("wrapped_phase", "circular_phase"),
            ("amplitude", "amplitude"),
            ("coherence", "coherence"),
        ):
            result[name].attrs = {**common, "faninsar:role": role_name}
        result["wrapped_phase"].attrs["units"] = "rad"
        result["coherence"].attrs["units"] = "1"
        supports = dict.fromkeys(result.data_vars, mask)
        supports["coherence"] = coherence_support
        leaf = InterferogramDataset.from_dataset(result, supports=supports)
        indexed_supports = {
            name: getattr(leaf[name], "_faninsar_support", None)
            for name in result.data_vars
        }
        leaf._faninsar_supports = indexed_supports
        leaves[look] = leaf
    if scalar:
        return leaves[looks[0]]
    from faninsar.interferograms.readers._indexed import build_look_inventory

    return build_look_inventory(leaves)


def unwrap_leaf(dataset: xr.Dataset, *, method: str = "snaphu", **kwargs: Any) -> Any:
    """Unwrap each selected pair using the existing whole-raster backend."""
    from faninsar.interferograms.readers._indexed import InterferogramDataset
    from faninsar.processing.unwrapping.api import unwrap

    array = dataset["complex"] if method == "snaphu" else dataset["wrapped_phase"]
    expected = (
        VariableRole.COMPLEX if method == "snaphu" else VariableRole.CIRCULAR_PHASE
    )
    support = _supported(array, expected)
    raw = _plain(array)
    if "pairs" not in raw.dims and "pairs" in raw.coords:
        raw = raw.expand_dims("pairs")
        support = support.expand_dims("pairs")
    if set(raw.dims) != {"pairs", "y", "x"}:
        reject(
            "unwrap requires a pair dimension and one y,x grid",
            ValueError,
            logger=logger,
        )
    coherence = dataset.get("coherence")
    if coherence is None or method == "irls":
        if coherence is None and method == "snaphu":
            reject("snaphu requires coherence", ValueError, logger=logger)
        coh = xr.ones_like(raw.real)
    else:
        coh_support = _supported(coherence, VariableRole.COHERENCE)
        if "pairs" not in coherence.dims and "pairs" in coherence.coords:
            coherence = _plain(coherence).expand_dims("pairs")
            coh_support = coh_support.expand_dims("pairs")
        try:
            raw, support, coh, coh_support = xr.align(
                raw, support, _plain(coherence), coh_support, join="exact"
            )
        except ValueError as error:
            reject("coherence grid must match", ValueError, cause=error, logger=logger)
        support = support & coh_support & np.isfinite(coh)
        coh = coh.where(support)

    phase_dtype = np.dtype(
        raw.real.dtype if np.issubdtype(raw.dtype, np.complexfloating) else raw.dtype
    )
    if phase_dtype.kind != "f":
        phase_dtype = np.dtype(np.float32)

    def run(
        phase: np.ndarray, weights: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return phase, zero-based component labels, and solver support."""
        data = np.where(mask, phase, np.nan)
        result = unwrap(data, np.array(weights, copy=True), method=method, **kwargs)
        unwrapped = result.phase.detach().cpu().numpy().astype(phase_dtype, copy=False)
        components = result.component_labels.detach().cpu().numpy()
        effective = mask & result.valid_mask.detach().cpu().numpy()
        effective &= np.isfinite(unwrapped)
        if np.any(components[effective] < 0):
            reject(
                "unwrap solver returned negative labels on supported samples",
                ValueError,
                logger=logger,
            )
        return (
            np.where(effective, unwrapped, np.nan).astype(phase_dtype, copy=False),
            np.where(effective, components, 0).astype(np.uint32, copy=False),
            effective,
        )

    phase, components, effective = xr.apply_ufunc(
        run,
        raw,
        coh,
        support,
        input_core_dims=[["y", "x"]] * 3,
        output_core_dims=[["y", "x"]] * 3,
        vectorize=True,
        dask="parallelized",
        output_dtypes=[phase_dtype, np.uint32, bool],
        dask_gufunc_kwargs={"allow_rechunk": True},
    )
    from faninsar.timeseries._leaf_lineage import unwrap_input_lineage

    source_lineage = unwrap_input_lineage(
        array, [str(value) for value in raw.coords["pairs"].values]
    )
    phase.attrs = {
        **raw.attrs,
        **source_lineage,
        "faninsar:role": "linear_phase",
        "units": "rad",
    }
    components.attrs = {"faninsar:role": "labels"}
    plain = xr.Dataset(
        {
            "unwrapped_phase": phase,
            "connected_components": components,
        },
        coords={"valid_region": effective.any("pairs")},
    )
    leaf = InterferogramDataset.from_dataset(
        plain, supports=dict.fromkeys(plain.data_vars, effective)
    )
    leaf._faninsar_supports = {
        name: getattr(leaf[name], "_faninsar_support", None) for name in plain.data_vars
    }
    return leaf
