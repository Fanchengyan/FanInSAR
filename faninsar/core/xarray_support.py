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


def _new_coord_name(base: str, occupied: set[str]) -> str:
    """Choose a coordinate name without shadowing existing variables."""
    name = base
    suffix = 2
    while name in occupied:
        name = f"{base}_{suffix}"
        suffix += 1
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
    entries = [
        (dataset[name], str(name))
        for name in dataset.coords
        if dataset[name].dtype.kind == "b"
    ]
    groups: list[tuple[xr.DataArray, list[str]]] = []
    for name, support in supports.items():
        if support is None:
            continue
        group = next(
            (names for previous, names in groups if _same_support(previous, support)),
            None,
        )
        if group is None:
            groups.append((support, [name]))
        else:
            group.append(name)
    references: dict[str, str] = {}
    new_coords: dict[str, xr.Variable] = {}
    for support, names in groups:
        reference = next(
            (coord for previous, coord in entries if _same_support(previous, support)),
            "",
        )
        if not reference:
            if len(groups) == 1 and len(names) == len(supports):
                base = (
                    "valid_mask"
                    if "valid_mask" not in occupied
                    else "shared_valid_mask"
                )
            elif len(names) > 1:
                base = "shared_valid_mask"
            else:
                base = f"{names[0]}_valid_mask"
            reference = _new_coord_name(base, occupied)
            new_coords[reference] = support.variable.copy(deep=False)
        references.update(dict.fromkeys(names, reference))
    result = dataset.assign_coords(new_coords) if new_coords else dataset
    for name in supports:
        variable = result._variables[name].copy(deep=False)
        variable.attrs = {**variable.attrs, SUPPORT_REFERENCE: references.get(name, "")}
        result._variables[name] = variable
    return result
