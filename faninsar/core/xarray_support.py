"""Portable, lazy support for native xarray conversions."""

from __future__ import annotations

from typing import TYPE_CHECKING

import xarray as xr

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

SUPPORT_REFERENCE = "faninsar:valid_mask"


def spatial_valid_region(
    region: xr.Variable, *, keep_dims: Collection[str] | None = None
) -> xr.Variable | None:
    """Project a boolean region onto retained spatial dimensions lazily.

    Parameters
    ----------
    region : xarray.Variable
        Boolean validity evidence, potentially varying by observation.
    keep_dims : collection of str, optional
        Spatial dimensions surviving the operation. By default all supported
        spatial dimensions in the region are retained.

    Returns
    -------
    xarray.Variable or None
        The union over all other dimensions, or None when no spatial axis
        survives or the evidence is not boolean.

    """
    if region.dtype.kind != "b":
        return None
    spatial_dims = {"y", "x", "pixels"}
    if keep_dims is not None:
        spatial_dims.intersection_update(keep_dims)
    retained = spatial_dims.intersection(region.dims)
    if not retained:
        return None
    reduced = tuple(dim for dim in region.dims if dim not in retained)
    return region.any(dim=reduced) if reduced else region.copy(deep=False)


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


def _with_missing_values(array: xr.DataArray, support: xr.DataArray) -> xr.DataArray:
    """Encode validated support positionally while retaining laziness."""
    return array.where(xr.DataArray(support.variable))


def native_array_with_support(
    array: xr.DataArray,
    support: xr.DataArray | None,
    *,
    already_decoded: bool = False,
) -> xr.DataArray:
    """Encode floating support in values and retain exact integer support.

    Support dimensions and labels must have been validated by the caller.
    ``already_decoded`` asserts that the same support is already in values.
    """
    if array.dtype.kind in "fc":
        result = (
            _with_missing_values(array, support)
            if support is not None and not already_decoded
            else array.copy(deep=False)
        )
        attrs = dict(result.attrs)
        attrs.pop(SUPPORT_REFERENCE, None)
        region = result.coords.get("valid_region")
        if "valid_mask" in result.coords or (
            region is not None
            and (support is None or not _same_support(region, support))
        ):
            attrs[SUPPORT_REFERENCE] = ""
        result.attrs = attrs
        return result
    if support is None:
        result = array.copy(deep=False)
        if "valid_mask" in array.coords or "valid_region" in array.coords:
            result.attrs = {**array.attrs, SUPPORT_REFERENCE: ""}
        return result
    existing = next(
        (
            name
            for name in ("valid_region", "valid_mask")
            if name in array.coords and _same_support(array.coords[name], support)
        ),
        None,
    )
    if existing is None:
        existing = _new_coord_name(
            f"{array.name or 'value'}_valid_mask", set(array.coords)
        )
        array = array.assign_coords({existing: support.variable.copy(deep=False)})
    result = array.copy(deep=False)
    result.attrs = {**result.attrs, SUPPORT_REFERENCE: existing}
    return result


def native_dataset_with_supports(
    dataset: xr.Dataset,
    supports: Mapping[str, xr.DataArray | None],
    *,
    already_decoded: Collection[str] = (),
) -> xr.Dataset:
    """Preserve effective support in native values or exact integer coordinates.

    Callers validate support alignment and may identify variables whose values
    already encode their effective support using ``already_decoded``.
    """
    result = dataset.copy(deep=False)
    occupied = set(result.variables)
    entries = [
        (result[name], str(name))
        for name in result.coords
        if result[name].dtype.kind == "b"
    ]
    for name, support in supports.items():
        array = result[name]
        if array.dtype.kind in "fc":
            converted = native_array_with_support(
                array, support, already_decoded=name in already_decoded
            )
            if "valid_mask" in result:
                converted.attrs = {**converted.attrs, SUPPORT_REFERENCE: ""}
            result._variables[name] = converted.variable
            continue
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
                reference = _new_coord_name(f"{name}_valid_mask", occupied)
                result = result.assign_coords(
                    {reference: support.variable.copy(deep=False)}
                )
                entries.append((result[reference], reference))
        variable = result._variables[name].copy(deep=False)
        attrs = dict(variable.attrs)
        attrs.pop(SUPPORT_REFERENCE, None)
        if reference or "valid_mask" in result or "valid_region" in result:
            attrs[SUPPORT_REFERENCE] = reference
        variable.attrs = attrs
        result._variables[name] = variable
    return result
