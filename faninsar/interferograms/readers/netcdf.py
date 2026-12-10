"""Explicit reader for labeled, supported interferograms in NetCDF files."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

import numpy as np
import xarray as xr

from faninsar.logging import reject, setup_logger

logger = setup_logger(__name__)


class NetCDFInterferogramReader:
    """Read FanInSAR-labeled NetCDF, without probing or guessing a format.

    The file must contain a boolean ``valid_region`` coordinate with dimensions
    drawn from the phase grid, or a legacy boolean ``valid_mask`` on the same
    ``pairs``, ``y``, ``x`` grid. When both exist, ``valid_region`` is the
    shared support unless a variable explicitly references another coordinate.
    A legacy mask shared by all variables is exposed as the boolean spatial
    union ``valid_region``, while per-observation support remains exact.
    The phase variable must declare
    ``units='rad'`` and ``faninsar:role='linear_phase'`` (legacy
    ``'unwrapped_phase'`` is also accepted). Optional
    ``faninsar:phase_convention`` controls signed LOS conversion, and optional
    ``faninsar:source_version``, ``faninsar:source_uri`` and
    ``faninsar:spatial_reference`` attributes document external provenance.
    Data remains lazy until computed.
    """

    def read(self, path: str | Path) -> object:
        """Open one explicit labeled NetCDF interferogram dataset."""
        from faninsar.core.variable_role import (
            VariableRole,
            normalize_variable_role,
            validate_variable_role,
        )
        from faninsar.interferograms.readers._indexed import InterferogramDataset

        # Inspect headers before CF can promote large integer labels to float.
        with xr.open_dataset(
            path, engine="h5netcdf", decode_cf=False, create_default_indexes=False
        ) as header:
            labels = {
                name: dict(variable.attrs)
                for name, variable in header.variables.items()
                if variable.dtype.kind in "iu"
                and (
                    variable.attrs.get("faninsar:role") == "labels"
                    or name in {"connected_components", "connected_components_ion"}
                )
            }
        for name, attrs in labels.items():
            if "scale_factor" in attrs or "add_offset" in attrs:
                reject(
                    f"NetCDF categorical variable {name!r} cannot use CF scaling",
                    ValueError,
                    logger=logger,
                )
        dataset = xr.open_dataset(
            path,
            engine="h5netcdf",
            chunks={},
            mask_and_scale=dict.fromkeys(labels, False),
        )
        if "unwrapped_phase" not in dataset or not (
            {"valid_region", "valid_mask"} & set(dataset.variables)
        ):
            dataset.close()
            reject(
                "NetCDF requires unwrapped_phase and valid_region or valid_mask",
                ValueError,
                logger=logger,
            )
        phase = dataset["unwrapped_phase"]
        region = dataset.get("valid_region")
        legacy_mask = dataset.get("valid_mask")
        if (
            normalize_variable_role(phase.attrs.get("faninsar:role"))
            != VariableRole.LINEAR_PHASE
        ):
            dataset.close()
            reject(
                "NetCDF unwrapped_phase requires a linear_phase role",
                ValueError,
                logger=logger,
            )
        validate_variable_role(phase, VariableRole.LINEAR_PHASE)
        invalid_region = region is not None and (
            region.dtype.kind != "b" or not set(region.dims).issubset(phase.dims)
        )
        invalid_mask = legacy_mask is not None and (
            legacy_mask.dtype.kind != "b" or legacy_mask.dims != phase.dims
        )
        if phase.dims != ("pairs", "y", "x") or invalid_region or invalid_mask:
            dataset.close()
            reject(
                "NetCDF validity support must be boolean and align with the phase grid",
                ValueError,
                logger=logger,
            )
        if region is not None:
            dataset = dataset.set_coords("valid_region")
            if legacy_mask is not None:
                logger.info("NetCDF valid_region is shared; legacy support is consumed")
        reference = phase.attrs.get("faninsar:valid_mask")
        if reference:
            if not isinstance(reference, str) or reference not in dataset.coords:
                dataset.close()
                reject(
                    "NetCDF support reference must name a boolean coordinate",
                    ValueError,
                    logger=logger,
                )
            mask = dataset.coords[reference]
            if mask.dtype.kind != "b" or not set(mask.dims).issubset(phase.dims):
                dataset.close()
                reject(
                    "NetCDF support reference must align with the phase grid",
                    ValueError,
                    logger=logger,
                )
        elif reference is None:
            mask = region if region is not None else legacy_mask
        else:
            mask = None
        supports = {}
        if mask is not None:
            supports["unwrapped_phase"] = mask.broadcast_like(phase).transpose(
                *phase.dims
            )
        for name, attrs in labels.items():
            array = dataset[name]
            support = xr.ones_like(array, dtype=bool)
            for key in ("_FillValue", "missing_value"):
                if key in attrs:
                    for value in np.atleast_1d(attrs[key]):
                        support = support & (array != value)
            reference = attrs.get("faninsar:valid_mask")
            if reference:
                if not isinstance(reference, str) or reference not in dataset.coords:
                    dataset.close()
                    reject(
                        "NetCDF label support reference must name a coordinate",
                        ValueError,
                        logger=logger,
                    )
                candidate = dataset.coords[reference]
                if candidate.dtype.kind != "b" or not set(candidate.dims).issubset(
                    array.dims
                ):
                    dataset.close()
                    reject(
                        "NetCDF label support must align with the labels",
                        ValueError,
                        logger=logger,
                    )
                support = support & candidate
            if region is not None and set(region.dims).issubset(array.dims):
                support = support & region
            elif (
                region is None
                and reference is None
                and legacy_mask is not None
                and set(legacy_mask.dims).issubset(array.dims)
            ):
                support = support & legacy_mask
            dataset[name].attrs = {
                key: value
                for key, value in array.attrs.items()
                if key not in {"_FillValue", "missing_value"}
            }
            supports[name] = support
        if region is None and legacy_mask is not None:
            common = all(
                variable.attrs.get("faninsar:valid_mask") in (None, "valid_mask")
                and set(legacy_mask.dims).issubset(variable.dims)
                for name, variable in dataset.data_vars.items()
                if name != "valid_mask"
            )
            if common:
                from faninsar.core.xarray_support import spatial_valid_region

                spatial = spatial_valid_region(legacy_mask.variable)
                if spatial is not None:
                    dataset = dataset.assign_coords(valid_region=spatial)
        return InterferogramDataset.from_dataset(dataset, supports=supports)
