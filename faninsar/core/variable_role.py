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
    CIRCULAR_PHASE = "circular_phase"
    LINEAR_PHASE = "linear_phase"
    PHASE = CIRCULAR_PHASE
    UNWRAPPED_PHASE = LINEAR_PHASE
    AMPLITUDE = "amplitude"
    INTENSITY = "intensity"
    COHERENCE = "coherence"
    LABELS = "labels"
    MASK = "mask"
    FOOTPRINT = "footprint"
    CUMULATIVE_PHASE = "cumulative_phase"
    DISPLACEMENT = "displacement"
    RESIDUAL_PHASE = "residual_phase"

    @classmethod
    def _missing_(cls, value: object) -> VariableRole | None:
        """Interpret historical serialized role names."""
        if isinstance(value, str):
            return {
                "phase": cls.CIRCULAR_PHASE,
                "unwrapped_phase": cls.LINEAR_PHASE,
            }.get(value)
        return None


_ROLE_KINDS = {
    VariableRole.COMPLEX: "c",
    VariableRole.CIRCULAR_PHASE: "f",
    VariableRole.LINEAR_PHASE: "f",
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
_PHASE_ROLES = {
    VariableRole.CIRCULAR_PHASE,
    VariableRole.LINEAR_PHASE,
    VariableRole.CUMULATIVE_PHASE,
    VariableRole.RESIDUAL_PHASE,
}


def normalize_variable_role(role: object) -> VariableRole | None:
    """Normalize a role declaration, returning None for absent or unknown values."""
    try:
        return VariableRole(role)
    except (TypeError, ValueError):
        return None


def mean_role_attrs(
    source: xr.DataArray | xr.Variable,
    result: xr.DataArray | xr.Variable,
    keep_attrs: bool | None,
) -> dict[str, object]:
    """Return a compatible role declaration and required units for a mean."""
    role = normalize_variable_role(source.attrs.get("faninsar:role"))
    if role is None or keep_attrs is False:
        return {}
    if keep_attrs is None and role not in {
        VariableRole.LINEAR_PHASE,
        VariableRole.COHERENCE,
    }:
        return {}
    if (
        source.dtype.kind not in _ROLE_KINDS[role]
        or result.dtype.kind not in _ROLE_KINDS[role]
    ):
        return {}
    units = source.attrs.get("units")
    if role in _PHASE_ROLES and units not in {"rad", "radian", "radians"}:
        return {}
    if role == VariableRole.DISPLACEMENT and units not in {"m", "mm"}:
        return {}
    attrs: dict[str, object] = {"faninsar:role": source.attrs["faninsar:role"]}
    if units is not None:
        attrs["units"] = units
    return attrs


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
    if kind not in _ROLE_KINDS[role]:
        logger.error("Role %s is incompatible with dtype %s", role, array.dtype)
        message = f"role {role!s} is incompatible with dtype {array.dtype}"
        raise ValueError(message)
    units = array.attrs.get("units")
    if role in _PHASE_ROLES and units not in {"rad", "radian", "radians"}:
        logger.error("Role %s requires radians, got %r", role, units)
        message = f"role {role!s} requires units of radians"
        raise ValueError(message)
    if role == VariableRole.DISPLACEMENT and units not in {"m", "mm"}:
        logger.error("Displacement requires length units, got %r", units)
        message = "displacement requires units of m or mm"
        raise ValueError(message)
    return role
