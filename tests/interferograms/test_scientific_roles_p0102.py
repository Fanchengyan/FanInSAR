"""Scientific role and circular phase regressions for P0102."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from faninsar import VariableRole
from faninsar.core.variable_role import validate_variable_role
from faninsar.interferograms.readers._indexed import InSARDataArray


def test_role_validation_and_circular_mean() -> None:
    """Circular phase uses support and rejects an ambiguous resultant."""
    values = xr.DataArray(
        [np.pi - 0.1, -np.pi + 0.1, 0.0],
        dims="dates",
        attrs={"units": "rad", "faninsar:role": "phase"},
    )
    support = xr.DataArray([True, True, False], dims="dates")
    phase = InSARDataArray.from_array(values, support=support)
    assert phase.role == VariableRole.PHASE
    assert abs(float(phase.circular_mean("dates"))) == pytest.approx(np.pi)
    opposite = InSARDataArray.from_array(
        xr.DataArray([0.0, np.pi], dims="dates", attrs=values.attrs),
        support=xr.DataArray([True, True], dims="dates"),
    )
    assert np.isnan(float(opposite.circular_mean("dates")))
    assert (phase + 1).role is None
    with pytest.raises(ValueError):
        validate_variable_role(values.assign_attrs(units="m"), VariableRole.PHASE)
