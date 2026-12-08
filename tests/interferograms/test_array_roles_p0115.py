"""Format-independent scientific array role regressions."""

from __future__ import annotations

import dask.array as da
import numpy as np
import pytest
import xarray as xr

from faninsar import VariableRole
from faninsar.interferograms.readers._indexed import InSARDataArray


def test_explicit_role_is_lazy_and_does_not_mutate_input() -> None:
    """Explicit role validates metadata and keeps the original attrs intact."""
    values = xr.DataArray(
        da.from_array(np.array([np.pi - 0.1, -np.pi + 0.1]), chunks=1),
        dims="dates",
        attrs={"units": "rad"},
    )
    phase = InSARDataArray.from_array(values, role=VariableRole.PHASE)
    assert values.attrs == {"units": "rad"}
    assert isinstance(phase.data, da.Array)
    assert phase.role == VariableRole.PHASE
    assert abs(float(phase.circular_mean("dates").compute())) == pytest.approx(np.pi)
    with pytest.raises(ValueError, match="radians"):
        InSARDataArray.from_array(values.assign_attrs(units="m"), role="phase")
    with pytest.raises(ValueError, match="dtype"):
        InSARDataArray.from_array(values.astype(int), role="phase")
    assert "faninsar:role" not in values.attrs


def test_role_preservation_and_downgrade() -> None:
    """Selections and structural operations preserve role; calculations do not."""
    raw = xr.DataArray([1.0, 2.0], dims="x", attrs={"units": "rad"})
    phase = InSARDataArray.from_array(raw, role="phase")
    for result in (
        phase.isel(x=slice(0, 1)),
        phase.rename({"x": "y"}),
        phase.transpose(),
        phase.copy(),
        phase.chunk({"x": 1}),
        phase.compute(),
    ):
        assert result.role == VariableRole.PHASE
    for result in (
        phase + 1,
        phase.copy(data=np.array([3.0, 4.0])),
        -phase,
        abs(phase),
        phase.astype("int32"),
        phase.fillna(0),
        phase.where(phase > 1, other=3),
    ):
        assert result.role is None
        assert "faninsar:role" not in result.attrs
    assert "faninsar:role" not in np.sin(phase).attrs
    assert phase.role == VariableRole.PHASE


def test_complex_components_do_not_retain_complex_role() -> None:
    """Real-valued components cannot claim the complex scientific role."""
    values = xr.DataArray([1 + 2j, 3 + 4j], dims="x")
    complex_data = InSARDataArray.from_array(values, role=VariableRole.COMPLEX)
    assert complex_data.real.role is None
    assert complex_data.imag.role is None
    assert complex_data.role == VariableRole.COMPLEX


@pytest.mark.parametrize(
    ("legacy", "role"),
    [
        ("phase", VariableRole.CIRCULAR_PHASE),
        ("unwrapped_phase", VariableRole.LINEAR_PHASE),
    ],
)
def test_legacy_role_metadata_is_normalized(legacy: str, role: VariableRole) -> None:
    """Legacy declarations read normally and explicit writes use canonical names."""
    raw = xr.DataArray([1.0], dims="x", attrs={"units": "rad", "faninsar:role": legacy})
    assert InSARDataArray.from_array(raw).role is role
    assert (
        InSARDataArray.from_array(raw, role=legacy).attrs["faninsar:role"] == role.value
    )
    assert VariableRole(legacy) is role


def test_phase_product_variable_names_remain_unchanged() -> None:
    """Role terminology does not rename existing product variables."""
    from faninsar.interferograms.readers._indexed import (
        InterferogramDataset,
        SceneDataset,
    )

    attrs = {"units": "rad", "faninsar:role": "circular_phase"}
    scene = SceneDataset.from_dataset(xr.Dataset({"phase": ("x", [1.0], attrs)}))
    products = InterferogramDataset.from_dataset(
        xr.Dataset(
            {
                "wrapped_phase": ("x", [1.0], attrs),
                "unwrapped_phase": (
                    "x",
                    [2.0],
                    {"units": "rad", "faninsar:role": "linear_phase"},
                ),
            }
        )
    )
    assert scene.phase.role is VariableRole.CIRCULAR_PHASE
    assert products.wrapped_phase.role is VariableRole.CIRCULAR_PHASE
    assert products.unwrapped_phase.role is VariableRole.LINEAR_PHASE


@pytest.mark.parametrize(
    ("role", "default_role"),
    [
        (VariableRole.LINEAR_PHASE, VariableRole.LINEAR_PHASE),
        (VariableRole.COHERENCE, VariableRole.COHERENCE),
        (VariableRole.CIRCULAR_PHASE, None),
    ],
)
def test_mean_role_policy(
    role: VariableRole, default_role: VariableRole | None
) -> None:
    """Managed arithmetic means respect default and explicit role policies."""
    raw = xr.DataArray([1.0, 3.0], dims="dates", name="custom", attrs={"units": "rad"})
    array = InSARDataArray.from_array(raw, role=role)
    for kwargs, expected in (
        ({}, default_role),
        ({"keep_attrs": True}, role),
        ({"keep_attrs": False}, None),
    ):
        reduced = array.mean("dates", **kwargs)
        assert float(reduced) == pytest.approx(2.0)
        assert reduced.role == expected
        assert reduced.name == "custom"
        assert getattr(reduced, "_faninsar_source", None) is None
    assert array.role == role
    assert "faninsar:role" not in raw.attrs


def test_arithmetic_and_circular_phase_means() -> None:
    """Attribute retention never changes arithmetic to circular averaging."""
    raw = xr.DataArray(
        np.deg2rad([179.0, -179.0]),
        dims="dates",
        name="wrapped_phase",
        attrs={"units": "rad"},
    )
    phase = InSARDataArray.from_array(raw, role=VariableRole.CIRCULAR_PHASE)
    assert float(phase.mean("dates")) == pytest.approx(0.0)
    retained = phase.mean("dates", keep_attrs=True)
    assert float(retained) == pytest.approx(0.0)
    assert retained.role == VariableRole.CIRCULAR_PHASE
    circular = phase.circular_mean("dates")
    assert abs(float(circular)) == pytest.approx(np.pi)
    assert circular.role == VariableRole.CIRCULAR_PHASE
    native = phase.to_xarray()
    assert (
        native.mean("dates", keep_attrs=True).attrs["faninsar:role"] == "circular_phase"
    )
    assert "faninsar:role" not in native.mean("dates", keep_attrs=False).attrs
    assert float(native.mean("dates", keep_attrs=True)) == pytest.approx(0.0)


def test_mean_drops_incompatible_boolean_role() -> None:
    """A fractional mean cannot retain a boolean mask declaration."""
    raw = xr.DataArray([True, False], dims="dates", name="mask")
    mask = InSARDataArray.from_array(raw, role=VariableRole.MASK)
    result = mask.mean("dates", keep_attrs=True)
    assert float(result) == pytest.approx(0.5)
    assert result.role is None
    assert "faninsar:role" not in result.attrs
    assert mask.role == VariableRole.MASK
