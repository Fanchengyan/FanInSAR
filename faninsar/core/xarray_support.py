"""Portable, lazy support coordinates for native xarray conversions."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

    import xarray as xr

SUPPORT_REFERENCE = "faninsar:valid_mask"


def _same_support(left: xr.DataArray, right: xr.DataArray) -> bool:
    """Compare backing arrays without evaluating lazy support values."""
    a, b = left.variable._data, right.variable._data
    return (
        left.dims == right.dims
        and left.shape == right.shape
        and (
            a is b
            or (
                getattr(a, "name", None) is not None
                and a.name == getattr(b, "name", None)
                and callable(getattr(a, "__dask_graph__", None))
                and callable(getattr(b, "__dask_graph__", None))
                and a.__dask_graph__() is b.__dask_graph__()
            )
        )
    )


def _new_coord_name(occupied: set[str]) -> str:
    """Choose a coordinate name without shadowing existing variables."""
    name = "__faninsar_valid_mask"
    while name in occupied:
        name = "_" + name
    occupied.add(name)
    return name


def native_array_with_support(
    array: xr.DataArray, support: xr.DataArray | None
) -> xr.DataArray:
    """Attach explicit array support without mutating or loading the source."""
    if support is None:
        if "valid_mask" in array.coords:
            array.attrs = {**array.attrs, SUPPORT_REFERENCE: ""}
        return array
    result = array.assign_coords(valid_mask=support.variable.copy(deep=False))
    if SUPPORT_REFERENCE in result.attrs:
        result.attrs = {**result.attrs, SUPPORT_REFERENCE: "valid_mask"}
    return result


def native_dataset_with_supports(
    dataset: xr.Dataset, supports: Mapping[str, xr.DataArray | None]
) -> xr.Dataset:
    """Attach per-variable support references without loading data or masks."""
    if (
        not any(support is not None for support in supports.values())
        and "valid_mask" not in dataset.variables
    ):
        return dataset
    occupied = set(dataset.variables)
    entries: list[tuple[xr.DataArray, str]] = []
    result = dataset
    if (
        "valid_mask" in dataset.coords
        and dataset.variables["valid_mask"].dtype.kind == "b"
    ):
        entries.append((dataset["valid_mask"], "valid_mask"))
    values = list(supports.values())
    if (
        values
        and all(value is not None for value in values)
        and "valid_mask" not in occupied
    ):
        first = values[0]
        if first is not None and all(
            value is not None and _same_support(first, value) for value in values[1:]
        ):
            result = result.assign_coords(valid_mask=first.variable.copy(deep=False))
            occupied.add("valid_mask")
            entries.append((first, "valid_mask"))
    for name, support in supports.items():
        reference = ""
        if support is not None:
            reference = next(
                (
                    coord
                    for previous, coord in entries
                    if _same_support(previous, support)
                ),
                "",
            )
            if not reference:
                reference = _new_coord_name(occupied)
                result = result.assign_coords(
                    {reference: support.variable.copy(deep=False)}
                )
                entries.append((support, reference))
        variable = result._variables[name].copy(deep=False)
        variable.attrs = {**variable.attrs, SUPPORT_REFERENCE: reference}
        result._variables[name] = variable
    return result
