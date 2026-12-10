"""Role-aware reductions and private mask evidence for managed datasets."""

from __future__ import annotations

from typing import Any

_DEFAULT_WHERE = object()


def retain_valid_region(source: Any, result: Any) -> Any:
    """Retain explicit validity evidence over surviving spatial dimensions."""
    from faninsar.core.xarray_support import _same_support, spatial_valid_region

    if "valid_region" not in source.coords:
        return result
    if "valid_region" in result.coords and _same_support(
        source.coords["valid_region"], result.coords["valid_region"]
    ):
        return result
    region = spatial_valid_region(
        source.coords["valid_region"].variable, keep_dims=result.dims
    )
    if region is None:
        return result
    return result.assign_coords(valid_region=region)


def _is_reduced_mask(dataset: Any, name: str) -> bool:
    """Identify the exact variable produced by a managed mask reduction."""
    return (
        getattr(dataset, "_faninsar_reduced_masks", {}).get(name)
        is dataset._variables.get(name)
        and name in dataset._variables
    )


def _carry_reduced_masks(source: Any, result: Any) -> None:
    """Carry reduced-mask evidence through a representation-only operation."""
    result._faninsar_reduced_masks = {
        name: result._variables[name]
        for name in ("valid_mask", "residual_valid_mask")
        if name in result._variables and _is_reduced_mask(source, name)
    }


class DatasetReductionMixin:
    """Preserve compatible role declarations on ordinary managed means."""

    __slots__ = ()

    def copy(self, *args: Any, **kwargs: Any) -> Any:
        """Copy a Dataset and carry evidence only for unchanged mask data."""
        result = super().copy(*args, **kwargs)
        data = kwargs.get("data", args[1] if len(args) > 1 else None)
        if data is None:
            _carry_reduced_masks(self, result)
        return result

    def mean(
        self,
        dim: Any = None,
        *,
        skipna: bool | None = None,
        keep_attrs: bool | None = None,
        **kwargs: Any,
    ) -> Any:
        """Compute arithmetic means, retaining compatible declared roles.

        Linear-phase and coherence roles are retained by default. Explicit
        ``keep_attrs=True`` retains any compatible declared role; ``False``
        drops it from reduced variables. Unchanged variables follow xarray.
        """
        from faninsar.core.variable_role import mean_role_attrs

        if dim is None or dim is Ellipsis:
            dimensions = set(self.dims)
        elif isinstance(dim, str):
            dimensions = {dim}
        else:
            dim = tuple(dim)
            dimensions = set(dim)
        result = super().mean(dim=dim, skipna=skipna, keep_attrs=keep_attrs, **kwargs)
        result = retain_valid_region(self, result)
        _carry_reduced_masks(self, result)
        reduced_masks = result._faninsar_reduced_masks
        for name in ("valid_mask", "residual_valid_mask"):
            if (
                name in result.data_vars
                and name in self.data_vars
                and self._variables[name].dtype.kind == "b"
                and dimensions.intersection(self._variables[name].dims)
            ):
                reduced_masks[name] = result._variables[name]
        for name in result.data_vars:
            if name not in self.data_vars or not dimensions.intersection(
                self._variables[name].dims
            ):
                continue
            variable = result._variables[name]
            role_attrs = mean_role_attrs(self._variables[name], variable, keep_attrs)
            if role_attrs:
                replacement = variable.copy(deep=False)
                replacement.attrs = {**replacement.attrs, **role_attrs}
                result._variables[name] = replacement
        return result

    @staticmethod
    def _drop_derived_roles(result: Any, names: set[str] | None = None) -> Any:
        """Remove role declarations from variables changed by a computation."""
        import xarray as xr

        if not isinstance(result, xr.Dataset):
            return result
        for name in result.data_vars:
            if names is not None and name not in names:
                continue
            variable = result._variables[name]
            if "faninsar:role" in variable.attrs:
                replacement = variable.copy(deep=False)
                replacement.attrs = {
                    key: value
                    for key, value in variable.attrs.items()
                    if key != "faninsar:role"
                }
                result._variables[name] = replacement
        return result

    def reduce(self, *args: Any, **kwargs: Any) -> Any:
        """Drop roles on variables affected by a Dataset reduction."""
        dim = args[1] if len(args) > 1 else kwargs.get("dim")
        if dim is None or dim is Ellipsis:
            dimensions = set(self.dims)
        elif isinstance(dim, str):
            dimensions = {dim}
        else:
            dimensions = set(dim)
        changed = {
            name
            for name in self.data_vars
            if dimensions.intersection(self._variables[name].dims)
        }
        return self._drop_derived_roles(super().reduce(*args, **kwargs), changed)

    def _binary_op(self, *args: Any, **kwargs: Any) -> Any:
        """Drop role declarations after Dataset arithmetic."""
        return self._drop_derived_roles(super()._binary_op(*args, **kwargs))

    def _unary_op(self, *args: Any, **kwargs: Any) -> Any:
        """Drop role declarations after unary Dataset operations."""
        return self._drop_derived_roles(super()._unary_op(*args, **kwargs))

    def __array_ufunc__(
        self, ufunc: Any, method: str, *inputs: Any, **kwargs: Any
    ) -> Any:
        """Drop role declarations after arbitrary NumPy ufuncs."""
        result = super().__array_ufunc__(ufunc, method, *inputs, **kwargs)
        if isinstance(result, tuple):
            return tuple(self._drop_derived_roles(item) for item in result)
        return self._drop_derived_roles(result)

    def where(self, cond: Any, other: Any = _DEFAULT_WHERE, drop: bool = False) -> Any:
        """Drop role declarations when replacement values change the data."""
        import xarray as xr

        # A distinct sentinel is needed to preserve xarray's default fill value.
        replacement = xr.core.dtypes.NA if other is _DEFAULT_WHERE else other
        result = super().where(cond, other=replacement, drop=drop)
        if replacement is not xr.core.dtypes.NA:
            return self._drop_derived_roles(result)
        return result
