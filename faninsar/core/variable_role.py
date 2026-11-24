"""Scientific roles and validation for labeled product variables."""

from __future__ import annotations

from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import xarray as xr

from faninsar.logging import setup_logger

logger = setup_logger(__name__)


class VariableRole(StrEnum):
    """Physical interpretation of a product variable."""

    COMPLEX = "complex"
    PHASE = "phase"
    UNWRAPPED_PHASE = "unwrapped_phase"
    AMPLITUDE = "amplitude"
    INTENSITY = "intensity"
    COHERENCE = "coherence"
    LABELS = "labels"
    MASK = "mask"
    FOOTPRINT = "footprint"
    CUMULATIVE_PHASE = "cumulative_phase"
    DISPLACEMENT = "displacement"
    RESIDUAL_PHASE = "residual_phase"


def validate_variable_role(
    array: xr.DataArray, role: VariableRole | str
) -> VariableRole:
    """Validate the dtype and declared units of a scientific variable.

    Parameters
    ----------
    array : xarray.DataArray
        Variable to validate without computing its samples.
    role : VariableRole or str
        Requested physical interpretation.

    Returns
    -------
    VariableRole
        Normalized role.

    Raises
    ------
    ValueError
        If the role, dtype or units are incompatible.

    """
    try:
        role = VariableRole(role)
    except ValueError:
        logger.exception("Unknown scientific variable role: %r", role)
        raise
    kind = array.dtype.kind
    kinds = {
        VariableRole.COMPLEX: "c",
        VariableRole.PHASE: "f",
        VariableRole.UNWRAPPED_PHASE: "f",
        VariableRole.AMPLITUDE: "f",
        VariableRole.INTENSITY: "f",
        VariableRole.COHERENCE: "f",
        VariableRole.LABELS: "iu",
        VariableRole.MASK: "b",
        VariableRole.FOOTPRINT: "O",
        VariableRole.CUMULATIVE_PHASE: "f",
        VariableRole.DISPLACEMENT: "f",
        VariableRole.RESIDUAL_PHASE: "f",
    }
    if kind not in kinds[role]:
        logger.error("Role %s is incompatible with dtype %s", role, array.dtype)
        message = f"role {role!s} is incompatible with dtype {array.dtype}"
        raise ValueError(message)
    units = array.attrs.get("units")
    phase_roles = {
        VariableRole.PHASE,
        VariableRole.UNWRAPPED_PHASE,
        VariableRole.CUMULATIVE_PHASE,
        VariableRole.RESIDUAL_PHASE,
    }
    if role in phase_roles and units not in {"rad", "radian", "radians"}:
        logger.error("Role %s requires radians, got %r", role, units)
        message = f"role {role!s} requires units of radians"
        raise ValueError(message)
    if role == VariableRole.DISPLACEMENT and units not in {"m", "mm"}:
        logger.error("Displacement requires length units, got %r", units)
        message = "displacement requires units of m or mm"
        raise ValueError(message)
    return role
