"""Explicit reader for labeled, supported interferograms in NetCDF files."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

import xarray as xr

from faninsar.logging import reject, setup_logger

logger = setup_logger(__name__)


class NetCDFInterferogramReader:
    """Read FanInSAR-labeled NetCDF, without probing or guessing a format.

    The file must contain a boolean ``valid_mask`` on the same ``pairs``,
    ``y``, ``x`` grid as ``unwrapped_phase``. The phase variable must declare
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

        dataset = xr.open_dataset(path, engine="h5netcdf", chunks={})
        if "unwrapped_phase" not in dataset or "valid_mask" not in dataset:
            dataset.close()
            reject(
                "NetCDF requires unwrapped_phase and valid_mask",
                ValueError,
                logger=logger,
            )
        phase = dataset["unwrapped_phase"]
        mask = dataset["valid_mask"]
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
        if (
            phase.dims != ("pairs", "y", "x")
            or mask.dims != phase.dims
            or mask.dtype.kind != "b"
        ):
            dataset.close()
            reject(
                "NetCDF valid_mask must be boolean and align with the phase grid",
                ValueError,
                logger=logger,
            )
        return InterferogramDataset.from_dataset(
            dataset, supports={"unwrapped_phase": mask, "valid_mask": mask}
        )
