"""Named, immutable product groups belonging to a Stack workspace."""

from __future__ import annotations

import hashlib
import shutil
from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path


import numpy as np
import xarray as xr

from faninsar.core.variable_role import VariableRole, normalize_variable_role
from faninsar.io.storage.named_products import (
    NamedProductStore,
    ProductSnapshot,
    ProductWriter,
)
from faninsar.logging import setup_logger

logger = setup_logger(__name__)


def _fail(message: str, error: type[Exception] = ValueError) -> None:
    logger.error(message)
    raise error(message)


def _store(root: Path) -> NamedProductStore:
    """Construct the local product store at the persistence boundary."""
    if root.name == "interferograms":
        from faninsar.interferograms.readers._product_indexes import (
            decode_product_indexes,
            encode_product_indexes,
        )

        return NamedProductStore(
            root, encode=encode_product_indexes, decode=decode_product_indexes
        )
    return NamedProductStore(root)


_SUPPORT_PREFIX = "__faninsar_support_"


def _source_attributes(array: xr.DataArray) -> dict[str, Any]:
    """Extract immutable physical identity from a qualified source view."""
    source = getattr(array, "_faninsar_source", None)
    if source is None:
        return {}
    frame = source._frame
    evidence = (
        frame,
        source._obs_keys,
        source._provenance_records,
        source._layout_generation,
    )
    identity = (
        getattr(source, "_pinned_lineage", None)
        or hashlib.sha256(repr(evidence).encode("utf-8")).hexdigest()
    )
    evidence = {
        "domain": frame.domain,
        "grid_identity": frame.grid_identity,
        "faninsar:lineage": identity,
        "faninsar:spatial_origin": list(source._spatial_origin),
        "crs": frame.crs,
        "transform": frame.transform,
    }
    pixel_coords = frame.pixel_coords()
    spatial_origin = []
    for axis in ("y", "x"):
        if axis in array.coords and axis in array.dims and array.sizes[axis]:
            from faninsar.interferograms.readers._indexed import _first_index

            spatial_origin.append(
                _first_index(pixel_coords[axis], array.coords[axis].values[0])
            )
    if len(spatial_origin) == 2:
        evidence["faninsar:spatial_origin"] = spatial_origin
    for axis in ("y", "x"):
        if axis in array.coords and axis in array.dims:
            values = array.coords[axis].values
            physical = pixel_coords[axis]
            if len(values) and len(physical) > 1:
                evidence[f"faninsar:base_{axis}"] = float(values[0])
                evidence[f"faninsar:step_{axis}"] = float(physical[1] - physical[0])
    stack = getattr(source, "_stack", None) or getattr(
        getattr(source, "_provider", None), "_stack", None
    )
    if hasattr(source, "_pinned_pairs"):
        evidence["faninsar:source_pairs"] = source._pinned_pairs
    elif stack is not None:
        evidence["faninsar:source_pairs"] = stack.pairs.names.tolist()
    return {key: value for key, value in evidence.items() if value is not None}


def _shares_physical_support(  # noqa: PLR0911
    left: xr.DataArray, right: xr.DataArray
) -> bool:
    """Return whether two canonical arrays select the same support layers."""
    left_support = getattr(left, "_faninsar_support", None)
    right_support = getattr(right, "_faninsar_support", None)
    if (
        left_support is None
        or right_support is None
        or left_support.dtype.kind != "b"
        or right_support.dtype.kind != "b"
        or left.dims != right.dims
    ):
        return False
    try:
        xr.align(left, left_support, right, right_support, join="exact")
    except ValueError:
        return False
    left_source = getattr(left, "_faninsar_source", None)
    right_source = getattr(right, "_faninsar_source", None)
    if left_source is None or right_source is None:
        return False
    left_sources = getattr(left_source, "_sources", None)
    right_sources = getattr(right_source, "_sources", None)
    left_observations = (
        left_sources.get(left.name) if isinstance(left_sources, dict) else None
    )
    right_observations = (
        right_sources.get(right.name) if isinstance(right_sources, dict) else None
    )
    if not isinstance(left_observations, dict) or not isinstance(
        right_observations, dict
    ):
        return False
    if left_observations.keys() != right_observations.keys() or not left_observations:
        return False
    if not all(
        getattr(left_observations[key], "support_layer", None) is not None
        and getattr(left_observations[key], "support_layer", None)
        is getattr(right_observations[key], "support_layer", None)
        for key in left_observations
    ):
        return False
    return left_support.variable.identical(right_support.variable)


def _with_supports(dataset: xr.Dataset) -> tuple[xr.Dataset, dict[str, str]]:
    """Capture proven support and bindings between arrays that share it.

    Returns
    -------
    tuple[xarray.Dataset, dict[str, str]]
        Immutable storage assets and bindings from dependent variable names to
        their one shared support asset.

    """
    from faninsar.core.xarray_support import _same_support
    from faninsar.timeseries.dataset import TimeSeriesDataset

    result = xr.Dataset(dataset, attrs=dict(dataset.attrs))
    native_mask = dataset.get("valid_mask")
    candidates = [
        name
        for name in dataset.data_vars
        if not name.startswith("__faninsar_")
        and getattr(dataset[name], "_faninsar_support", None) is not None
    ]
    aliases: dict[str, str] = {}
    remaining = set(candidates)
    while remaining:
        name = remaining.pop()
        group = [name]
        for other in tuple(remaining):
            if _shares_physical_support(dataset[name], dataset[other]):
                remaining.remove(other)
                group.append(other)
        if len(group) > 1:
            anchor = "valid_mask" if "valid_mask" in group else min(group)
            support_asset = (
                anchor if anchor == "valid_mask" else _SUPPORT_PREFIX + anchor
            )
            aliases.update(
                {variable: support_asset for variable in group if variable != anchor}
            )
    for name in dataset.data_vars:
        if name.startswith("__faninsar_"):
            _fail("Reserved internal asset name")
        array = dataset[name]
        evidence = _source_attributes(array)
        if evidence:
            result[name].attrs = {**array.attrs, **evidence}
        support = getattr(array, "_faninsar_support", None)
        if support is None or name == "valid_mask" or name in aliases:
            continue
        region = result.coords.get("valid_region")
        if (
            isinstance(dataset, TimeSeriesDataset)
            and region is not None
            and _same_support(support, region)
            and set(support.dims).issubset(array.dims)
        ):
            continue
        reference = array.attrs.get("faninsar:valid_mask")
        if (
            isinstance(dataset, TimeSeriesDataset)
            and isinstance(reference, str)
            and reference in result.coords
            and support.dtype.kind == "b"
            and _same_support(support, result.coords[reference])
            and set(support.dims).issubset(array.dims)
        ):
            # The native coordinate already carries this variable's support.
            continue
        if (
            native_mask is not None
            and support.dtype.kind == "b"
            and support.variable is native_mask.variable
            and (
                (
                    support.dims == array.dims
                    and normalize_variable_role(array.attrs.get("faninsar:role"))
                    in {VariableRole.LINEAR_PHASE, VariableRole.LABELS}
                )
                or (
                    isinstance(dataset, TimeSeriesDataset)
                    and set(support.dims).issubset(array.dims)
                )
            )
        ):
            # The native coordinate already stores this exact shared support.
            continue
        if support.dtype.kind != "b" or support.dims != array.dims:
            _fail(f"Invalid physical support for {name}")
        try:
            _, aligned = xr.align(array, support, join="exact")
        except ValueError:
            _fail(f"Physical support coordinates do not match {name}")
        result[_SUPPORT_PREFIX + name] = aligned
    return result, aliases


def _unpack_supports(
    dataset: xr.Dataset, aliases: dict[str, str] | None = None
) -> tuple[xr.Dataset, dict[str, xr.DataArray]]:
    """Separate validated stored support assets from public variables."""
    names = [name for name in dataset.data_vars if name.startswith(_SUPPORT_PREFIX)]
    supports = {}
    for key in names:
        name = key[len(_SUPPORT_PREFIX) :]
        if name not in dataset.data_vars:
            _fail(f"Orphan physical support asset for {name}")
        support = dataset[key]
        value = dataset[name]
        if (
            support.dtype.kind != "b"
            or support.dims != value.dims
            or support.shape != value.shape
        ):
            _fail(f"Invalid stored physical support for {name}")
        supports[name] = support
    visible = dataset.drop_vars(names)
    for name, support_key in (aliases or {}).items():
        if not isinstance(name, str) or not isinstance(support_key, str):
            _fail("Invalid physical support binding")
        if name not in visible.data_vars:
            _fail(f"Physical support binding has no dependent variable: {name}")
        support = (
            visible.get(support_key)
            if support_key == "valid_mask"
            else dataset.get(support_key)
        )
        if support is None:
            _fail(f"Physical support binding target is missing: {support_key}")
        value = visible[name]
        if (
            support.dtype.kind != "b"
            or support.dims != value.dims
            or support.shape != value.shape
        ):
            _fail(f"Invalid physical support binding for {name}")
        try:
            _, support = xr.align(value, support, join="exact")
        except ValueError:
            _fail(f"Physical support coordinates do not match {name}")
        supports[name] = support
    native_mask = visible.get("valid_mask")
    if native_mask is not None and native_mask.dtype.kind == "b":
        for name, value in visible.data_vars.items():
            role = normalize_variable_role(value.attrs.get("faninsar:role"))
            if (
                name != "valid_mask"
                and role in {VariableRole.LINEAR_PHASE, VariableRole.LABELS}
                and value.dims == native_mask.dims
                and value.shape == native_mask.shape
            ):
                supports.setdefault(name, native_mask)
    return visible, supports


def _manual_restore(
    dataset: xr.Dataset, supports: dict[str, xr.DataArray], metadata: dict[str, Any]
) -> tuple[xr.Dataset, dict[str, xr.DataArray]]:
    """Restore declared derived views and bind the caller-written support."""
    refs = metadata.get("manual_support_refs", {})
    derived = metadata.get("manual_derived", {})
    if not isinstance(refs, dict) or not isinstance(derived, dict):
        _fail("Invalid manual support metadata")
    for name, spec in derived.items():
        if (
            name in dataset
            or not isinstance(spec, dict)
            or spec.get("base") not in {"slc", "complex"}
            or spec.get("base") not in dataset
        ):
            _fail("Invalid manual derived variable metadata")
        base = dataset[spec["base"]]
        if name == "amplitude":
            value = abs(base)
        elif name == "intensity":
            value = abs(base) ** 2
        elif name in {"phase", "wrapped_phase"}:
            value = xr.apply_ufunc(np.angle, base, dask="allowed")
        else:
            _fail("Unknown manual derived variable")
        value.attrs = dict(spec["attrs"])
        dataset[name] = value
    for name, mask_name in refs.items():
        if name not in dataset or mask_name not in dataset:
            _fail("Missing declared manual support")
        mask = dataset[mask_name]
        value = dataset[name]
        if (
            mask.dtype.kind != "b"
            or mask.dims != value.dims
            or mask.shape != value.shape
        ):
            _fail(f"Manual support does not match {name}")
        supports[name] = mask
    if "valid_mask" in refs and "valid_region" not in dataset.coords:
        from faninsar.core.xarray_support import spatial_valid_region

        region = spatial_valid_region(dataset[refs["valid_mask"]].variable)
        if region is not None:
            dataset = dataset.assign_coords(valid_region=region)
    for name, support in supports.items():
        if name in dataset.data_vars and dataset[name].dtype.kind in "fc":
            value = dataset[name]
            masked = value.where(xr.DataArray(support.variable))
            masked.attrs = dict(value.attrs)
            dataset[name] = masked
    if refs.get("valid_mask") == "valid_mask":
        dataset = dataset.drop_vars("valid_mask")
        supports.pop("valid_mask", None)
    return dataset, supports


class _ManualProductWriter:
    """Publish user values and masks with separately captured geometry."""

    def __init__(
        self,
        writer: ProductWriter,
        assets: dict[str, xr.DataArray],
        optional: set[str],
        support_keys: dict[str, str],
    ) -> None:
        self.writer = writer
        self.assets = assets
        self.optional = optional
        self.support_keys = support_keys

    def __enter__(self) -> Self:
        self.writer.__enter__()
        try:
            for name, array in self.assets.items():
                for region in self.writer[name].regions():
                    self.writer[name][region] = array.data[region]
        except BaseException as error:
            self.writer.__exit__(type(error), error, error.__traceback__)
            raise
        return self

    def __getitem__(self, name: str) -> Any:
        """Return a writer for a public variable."""
        if name.startswith("__faninsar_"):
            _fail("Internal assets are not public", KeyError)
        return self.writer[name]

    def support(self, name: str) -> Any:
        """Return the explicit boolean support writer for an independent variable."""
        if name not in self.support_keys:
            _fail(f"No independent support is declared for {name}", KeyError)
        return self.writer[self.support_keys[name]]

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> bool:
        try:
            if exc_type is None:
                metadata = self.writer.manifest["metadata"]
                for name in self.optional:
                    support_key = self.support_keys[name]
                    if not self.writer.coverage[name]:
                        if self.writer.coverage[support_key]:
                            _fail(
                                f"Support written for absent optional variable: {name}"
                            )
                        for key in (name, support_key):
                            self.writer.specs.pop(key)
                            self.writer.arrays.pop(key)
                            self.writer.coverage.pop(key)
                            self.writer.manifest["variables"].pop(key)
                            shutil.rmtree(self.writer.stage / key)
                        metadata["manual_support_refs"][name] = "valid_mask"
                    else:
                        metadata["manual_derived"].pop(name)
                self.writer.metadata = metadata
        except BaseException as error:
            self.writer.__exit__(type(error), error, error.__traceback__)
            raise
        return self.writer.__exit__(exc_type, exc, traceback)


def _proven_derived_names(template: xr.Dataset) -> set[str]:
    """Identify unchanged views proven derived from a complex source asset."""
    from faninsar.interferograms.readers._indexed import _source_view

    base = "slc" if "slc" in template else "complex" if "complex" in template else None
    if base is None or not {"valid_mask", "valid_region"} & set(template.variables):
        return set()
    candidates = (
        {"phase", "amplitude", "intensity"}
        if base == "slc"
        else {"wrapped_phase", "amplitude"}
    )
    source = _source_view(template)
    known = getattr(source, "_specs", {})
    if source is not None and all(name in known for name in (*candidates, base)):
        return candidates & set(template.data_vars)
    binding = getattr(template, "_faninsar_binding", None)
    if binding is None or binding[0] is None:
        return set()
    if set(template._variables) != set(binding[2]) or any(
        template._variables[key] is not value for key, value in binding[2].items()
    ):
        return set()
    metadata = binding[0].metadata
    proven = set(metadata.get("derived_proof", [])) | set(
        metadata.get("manual_derived", {})
    )
    return candidates & proven & set(template.data_vars)


def _manual_product(
    store: NamedProductStore,
    name: str,
    family: str,
    template: xr.Dataset,
    *,
    capture_source: bool,
) -> _ManualProductWriter:
    """Prepare one manual product without inheriting source sample support."""
    from faninsar.core.variable_role import validate_variable_role
    from faninsar.interferograms.readers._pinned_physical import capture

    assets, physical = capture(template) if capture_source else ({}, None)
    output = xr.Dataset(template, attrs=dict(template.attrs)).copy(deep=False)
    if "valid_region" in output.coords and "valid_mask" not in output.variables:
        primary = (
            "slc"
            if family == "scenes"
            else "complex"
            if family == "interferograms"
            else None
        )
        science = list(output.data_vars)
        if primary not in output and "unwrapped_phase" in output:
            primary = "unwrapped_phase"
        primary = (
            primary
            if primary in output
            else (science[0] if len(science) == 1 else None)
        )
        output = output.drop_vars("valid_region")
        if primary is not None:
            output["valid_mask"] = xr.zeros_like(output[primary], dtype=bool)
    for variable_name in template.data_vars:
        array = template[variable_name]
        role = array.attrs.get("faninsar:role")
        if role is not None:
            validate_variable_role(array, role)
        evidence = _source_attributes(array) if capture_source else {}
        if evidence:
            output[variable_name].attrs = {**array.attrs, **evidence}
    metadata: dict[str, Any] = {
        "family": family,
        "physical": physical,
        "manual_support_refs": {},
        "manual_derived": {},
    }
    if physical is not None:
        physical["availability"] = {
            str(variable_name): [[list(key), True] for key in physical["obs_keys"]]
            for variable_name in template.data_vars
        }
    optional: set[str] = set()
    proven = (
        _proven_derived_names(template)
        if capture_source and family in {"scenes", "interferograms"}
        else set()
    )
    base_name = (
        "slc"
        if family == "scenes"
        else "complex"
        if family == "interferograms"
        else None
    )
    if (
        base_name in output
        and output[base_name].dtype.kind == "c"
        and "valid_mask" in output
        and output.valid_mask.dtype.kind == "b"
        and output.valid_mask.dims == output[base_name].dims
    ):
        for variable_name in proven:
            if output[variable_name].dims == output[base_name].dims:
                optional.add(variable_name)
                metadata["manual_derived"][variable_name] = {
                    "base": base_name,
                    "attrs": dict(output[variable_name].attrs),
                }
    mask = output.get("valid_mask")
    science = [key for key in output.data_vars if key != "valid_mask"]
    primary = (
        "slc"
        if family == "scenes" and "slc" in science
        else "complex"
        if family == "interferograms" and "complex" in science
        else (science[0] if len(science) == 1 else None)
    )
    if mask is not None and mask.dtype.kind != "b":
        _fail("valid_mask must be boolean")
    support_keys = {}
    unwrap = output.get("unwrapped_phase")
    for variable_name in science:
        value = output[variable_name]
        if mask is None:
            if value.attrs.get("faninsar:role") is not None:
                key = _SUPPORT_PREFIX + variable_name
                output[key] = xr.zeros_like(value, dtype=bool)
                support_keys[variable_name] = key
            continue
        shared_unwrap_domain = (
            normalize_variable_role(value.attrs.get("faninsar:role"))
            in {VariableRole.LINEAR_PHASE, VariableRole.LABELS}
            and unwrap is not None
            and normalize_variable_role(unwrap.attrs.get("faninsar:role"))
            == VariableRole.LINEAR_PHASE
            and value.dims == unwrap.dims
            and value.shape == unwrap.shape
        )
        if (
            (variable_name == primary or shared_unwrap_domain)
            and value.dims == mask.dims
            and value.shape == mask.shape
        ):
            metadata["manual_support_refs"][variable_name] = "valid_mask"
        else:
            key = _SUPPORT_PREFIX + variable_name
            output[key] = xr.zeros_like(value, dtype=bool)
            support_keys[variable_name] = key
    if mask is not None:
        metadata["manual_support_refs"]["valid_mask"] = "valid_mask"
    output = output.assign(assets)
    writer = store.create(name, like=output, metadata=metadata)
    return _ManualProductWriter(writer, assets, optional, support_keys)


def _pack_inventory(
    data: xr.Dataset,
) -> tuple[xr.Dataset, list[dict[str, Any]], dict[str, str]]:
    """Pack selected independent grids into one atomic product version."""
    from faninsar.interferograms.readers._indexed import selected_look_leaves
    from faninsar.interferograms.readers._product_indexes import encode_product_indexes

    pieces = []
    specs = []
    aliases = {}
    for index, (look, leaf) in enumerate(selected_look_leaves(data).items()):
        from faninsar.interferograms.readers._pinned_physical import capture

        assets, physical = capture(leaf)
        persisted, leaf_aliases = _with_supports(leaf)
        persisted = persisted.assign(assets)
        encoded = encode_product_indexes(persisted)
        prefix = f"grid{index}_"
        names = set(encoded.variables) | set(encoded.dims)
        mapping = {name: prefix + name for name in names}
        renamed = encoded.rename(mapping)
        pieces.append(renamed)
        aliases.update(
            {mapping[name]: mapping[support] for name, support in leaf_aliases.items()}
        )
        specs.append(
            {
                "range": look.range,
                "azimuth": look.azimuth,
                "prefix": prefix,
                "names": sorted(names),
                "attrs": dict(encoded.attrs),
                "physical": physical,
                "support_aliases": leaf_aliases,
            }
        )
    return (
        xr.merge(pieces, compat="no_conflicts") if pieces else xr.Dataset(),
        specs,
        aliases,
    )


def _unpack_inventory(dataset: xr.Dataset, specs: list[dict[str, Any]]) -> xr.Dataset:
    """Restore each independent grid and its support from one snapshot."""
    from faninsar.core.sar_tools import Look
    from faninsar.interferograms.readers._indexed import (
        InterferogramDataset,
        build_look_inventory,
    )
    from faninsar.interferograms.readers._product_indexes import decode_product_indexes

    leaves = {}
    for spec in specs:
        prefix = spec["prefix"]
        names = spec["names"]
        mapping = {prefix + name: name for name in names}
        variables = [
            prefix + name for name in names if prefix + name in dataset.data_vars
        ]
        coords = [prefix + name for name in names if prefix + name in dataset.coords]
        subset = dataset[variables].assign_coords(
            {key: dataset.coords[key] for key in coords}
        )
        decoded = decode_product_indexes(
            subset.rename(mapping).assign_attrs(spec["attrs"])
        )
        from faninsar.interferograms.readers._pinned_geocode import (
            DEM,
            DEM_VALIDITY,
            GRID_VALIDITY,
        )
        from faninsar.interferograms.readers._pinned_physical import (
            OWNER,
            SUPPORT,
            restore,
        )

        visible, supports = _unpack_supports(decoded, spec.get("support_aliases"))
        visible = visible.drop_vars(
            [
                key
                for key in (OWNER, SUPPORT, DEM, DEM_VALIDITY, GRID_VALIDITY)
                if key in visible
            ]
        )
        source = restore(visible, decoded, spec.get("physical"))
        if source is not None and source._family != "interferogram":
            _fail("Stored physical evidence has the wrong product family")
        look = Look(spec["range"], spec["azimuth"])
        if look in leaves:
            _fail("Duplicate look in stored inventory")
        leaves[look] = InterferogramDataset.from_dataset(
            visible, source=source, supports=supports
        )
    return build_look_inventory(leaves)


def _typed(snapshot: ProductSnapshot, family: str) -> xr.Dataset:
    """Bind a pinned snapshot to its family-specific xarray facade."""
    if snapshot.metadata.get("family") != family:
        _fail("Stored product family does not match its group")
    inventory = snapshot.metadata.get("look_inventory")
    if inventory is not None:
        if family != "interferograms" or not isinstance(inventory, list):
            _fail("Invalid stored look inventory")
        leaf = _unpack_inventory(snapshot.dataset, inventory)
        scalar_pair = snapshot.metadata.get("look_inventory_scalar_pair")
        if scalar_pair is not None:
            leaf = leaf.sel(pairs=scalar_pair)
        leaf._faninsar_binding = (snapshot, family, dict(leaf._variables))
        return leaf
    from faninsar.interferograms.readers._pinned_geocode import (
        DEM,
        DEM_VALIDITY,
        GRID_VALIDITY,
    )
    from faninsar.interferograms.readers._pinned_physical import OWNER, SUPPORT, restore

    raw = snapshot.dataset
    aliases = snapshot.metadata.get("support_aliases", {})
    if not isinstance(aliases, dict):
        _fail("Invalid physical support bindings")
    dataset, supports = _unpack_supports(raw, aliases)
    dataset, supports = _manual_restore(dataset, supports, snapshot.metadata)
    dataset = dataset.drop_vars(
        [
            key
            for key in (OWNER, SUPPORT, DEM, DEM_VALIDITY, GRID_VALIDITY)
            if key in dataset
        ]
    )
    source = restore(dataset, raw, snapshot.metadata.get("physical"))
    if source is not None and source._family != {
        "scenes": "scene",
        "interferograms": "interferogram",
    }.get(family):
        _fail("Stored physical evidence has the wrong product family")
    if family == "scenes":
        from faninsar.interferograms.readers._indexed import SceneDataset

        leaf = SceneDataset.from_dataset(dataset, source=source, supports=supports)
    elif family == "interferograms":
        from faninsar.interferograms.readers._indexed import InterferogramDataset

        leaf = InterferogramDataset.from_dataset(
            dataset, source=source, supports=supports
        )
    else:
        from faninsar.timeseries.dataset import TimeSeriesDataset

        leaf = TimeSeriesDataset(dataset, attrs=dict(dataset.attrs))
    leaf._faninsar_binding = (snapshot, family, dict(leaf._variables))
    return leaf


def _is_bound_default(leaf: xr.Dataset) -> bool:
    """Return whether a leaf is the complete bound default snapshot."""
    binding = getattr(leaf, "_faninsar_binding", None)
    if binding is None:
        return False
    snapshot, _, variables = binding[:3]
    return (
        (snapshot is None or snapshot.name == "default")
        and len(leaf._variables) == len(variables)
        and all(leaf._variables.get(name) is value for name, value in variables.items())
    )


def add_variable(
    leaf: xr.Dataset,
    name: str,
    data: xr.DataArray | None = None,
    *,
    like: xr.DataArray | None = None,
    schema: xr.DataArray | None = None,
    role: Any = None,
) -> Any:
    """Publish a variable on a complete, unchanged bound product leaf."""
    binding = getattr(leaf, "_faninsar_binding", None)
    if binding is None:
        _fail("add_variable requires a complete bound product leaf")
    snapshot, family, variables, *origin = binding
    if set(leaf._variables) != set(variables) or any(
        leaf._variables[key] is not value for key, value in variables.items()
    ):
        _fail("add_variable requires an unchanged full product leaf")
    template = data if data is not None else like if like is not None else schema
    if (
        family == "timeseries"
        and name == "los_displacement"
        and template is not None
        and template.attrs.get("units") != "mm"
    ):
        _fail("los_displacement requires explicit mm units")
    original_support = getattr(template, "_faninsar_support", None)
    evidence = _source_attributes(template) if template is not None else {}
    existing_lineages = {
        variable.attrs.get("faninsar:lineage")
        for variable in leaf.data_vars.values()
        if variable.attrs.get("faninsar:lineage") is not None
    }
    if (
        evidence
        and existing_lineages
        and evidence["faninsar:lineage"] not in existing_lineages
    ):
        _fail("Variable source lineage does not match the product")
    if role is not None and template is not None:
        from faninsar.core.variable_role import validate_variable_role

        role = validate_variable_role(template, role)
        template = template.copy(deep=False)
        template.attrs = {**template.attrs, **evidence, "faninsar:role": str(role)}
        if data is not None:
            data = template
        elif like is not None:
            like = template
        else:
            schema = template
    store = _store(snapshot.root if snapshot is not None else origin[0])
    if template is None or sum(item is not None for item in (data, like, schema)) != 1:
        _fail("Exactly one of data, like or schema is required")
    if name in leaf.variables or name.startswith("__faninsar_"):
        _fail(f"Variable already exists or is reserved: {name}")
    for dim, size in template.sizes.items():
        if dim not in leaf.sizes or leaf.sizes[dim] != size:
            _fail(f"Variable dimension does not match product: {dim}")
    for coord_name, coord in template.coords.items():
        if coord_name not in leaf.coords or not coord.identical(
            leaf.coords[coord_name]
        ):
            _fail(f"Variable coordinate does not match product: {coord_name}")
    additions, _ = _with_supports(xr.Dataset({name: template}))
    # xr.Dataset construction drops the typed array's private support slot.
    support = original_support
    if support is not None:
        if support.dtype.kind != "b" or support.dims != template.dims:
            _fail("Variable support is not aligned")
        try:
            _, support = xr.align(template, support, join="exact")
        except ValueError:
            _fail("Variable support coordinates do not match")
        additions[_SUPPORT_PREFIX + name] = support
    if snapshot is None:
        if getattr(leaf, "_faninsar_look_leaves", None) is not None:
            _fail("Select one physical grid before adding a variable")
        from faninsar.interferograms.readers._pinned_physical import capture

        assets, physical = capture(leaf)
        combined, aliases = _with_supports(leaf)
        combined = combined.assign(assets)
        metadata = {"family": family, "physical": physical}
        if aliases:
            metadata["support_aliases"] = aliases
        if family in {"scenes", "interferograms"}:
            metadata["derived_proof"] = sorted(_proven_derived_names(leaf))
        combined[name] = template
        if support is not None:
            combined[_SUPPORT_PREFIX + name] = support
        if data is not None:
            return _typed(store.add("default", combined, metadata=metadata), family)
        writer = store.create("default", like=combined, metadata=metadata)
        return _BootstrapWriter(writer, combined, name)
    encoded = store.encode(additions)
    asset_names = [name] + ([_SUPPORT_PREFIX + name] if support is not None else [])
    writer = ProductWriter(
        store,
        snapshot.name,
        encoded[asset_names],
        source=snapshot,
        expected=snapshot.version,
    )
    if data is None:
        # The physical support is known, so cover it before yielding the writer.
        return _VariableWriter(writer, additions, name, support is not None)
    with writer:
        writer.write_dataset(additions)
    return _typed(store.open(snapshot.name, version=writer.version), family)


class _VariableWriter:
    """Context adapter that writes supplied immutable support automatically."""

    def __init__(
        self, writer: ProductWriter, additions: xr.Dataset, name: str, supported: bool
    ) -> None:
        self.writer, self.additions, self.name, self.supported = (
            writer,
            additions,
            name,
            supported,
        )

    def __enter__(self) -> Any:
        writer = self.writer.__enter__()
        if self.supported:
            key = _SUPPORT_PREFIX + self.name
            for region in writer[key].regions():
                writer[key][region] = self.additions[key].data[region]
        return writer[self.name]

    def __exit__(self, *args: object) -> bool:
        return self.writer.__exit__(*args)


class _BootstrapWriter:
    """Stage an existing default and a new manual variable atomically."""

    def __init__(self, writer: ProductWriter, template: xr.Dataset, name: str) -> None:
        self.writer, self.template, self.name = writer, template, name

    def __enter__(self) -> Any:
        writer = self.writer.__enter__()
        encoded = writer.store.encode(self.template)
        for key in writer.specs:
            if key == self.name or writer.coverage[key]:
                continue
            for region in writer[key].regions():
                writer[key][region] = encoded[key].data[region]
        return writer[self.name]

    def __exit__(self, *args: object) -> bool:
        return self.writer.__exit__(*args)


class ProductGroup:
    """Expose explicitly named snapshots for one Stack product family."""

    def __init__(
        self,
        root: Path,
        family: str,
        default: Callable[[], xr.Dataset | None],
        stack: Any = None,
    ) -> None:
        """Initialize the group without accessing its storage."""
        self._root = root
        self._family = family
        self._default = default
        self._stack = stack

    def _names(self) -> list[str]:
        if not (self._root / "heads").is_dir():
            return []
        return _store(self._root).names()

    def __iter__(self) -> Iterator[str]:
        """Iterate committed product names."""
        return iter(name for name in self._names() if name != "default")

    def __getitem__(self, name: str) -> xr.Dataset:
        """Open a named product or the default leaf."""
        if name == "default":
            return self.default
        if name not in self._names():
            _fail(f"No {self._family} product named {name!r}", KeyError)
        leaf = _typed(_store(self._root).open(name), self._family)
        return self._bind_view(leaf)

    def _bind_view(self, leaf: xr.Dataset) -> xr.Dataset:
        """Attach the owning Stack and preserve full-view evidence."""
        leaf._faninsar_session = self._stack
        from faninsar.plotting.viewer.accessor import remember_view

        remember_view(leaf, leaf)
        return leaf

    def __getattr__(self, name: str) -> xr.Dataset:
        """Open noncolliding product names by attribute."""
        if name.startswith("_") or name not in self._names():
            raise AttributeError(name)
        return self[name]

    @property
    def default(self) -> xr.Dataset:
        """Return the current built-in default product when available."""
        result = self._default_leaf()
        if result is None:
            _fail(f"No default {self._family} product", KeyError)
        return result

    def _default_leaf(self, names: list[str] | None = None) -> xr.Dataset | None:
        """Open and bind the default leaf, or return None if unavailable."""
        if "default" in (self._names() if names is None else names):
            result = _typed(_store(self._root).open("default"), self._family)
            return self._bind_view(result)
        result = self._default()
        if result is None:
            return None
        self._bind_view(result)
        result._faninsar_binding = (
            None,
            self._family,
            dict(result._variables),
            self._root,
        )
        return result

    def _public_view(self) -> xr.Dataset | ProductGroup:
        """Return the default leaf only when there are no named products."""
        names = self._names()
        if any(name != "default" for name in names):
            return self
        leaf = self._default_leaf(names)
        return leaf if leaf is not None else self

    def sel(self, *args: Any, **kwargs: Any) -> xr.Dataset:
        """Select labels from the default leaf."""
        return self.default.sel(*args, **kwargs)

    def isel(self, *args: Any, **kwargs: Any) -> xr.Dataset:
        """Select positions from the default leaf."""
        return self.default.isel(*args, **kwargs)

    def add(
        self,
        name: str,
        data: xr.Dataset | None = None,
        *,
        like: xr.Dataset | None = None,
        schema: xr.Dataset | None = None,
    ) -> Any:
        """Publish data or start a whole-product region transaction.

        Manual writes must cover each independent variable and its boolean
        support. A matching ``valid_mask`` supplies support for the primary
        variable; use ``writer.support(name)`` for other independent masks.
        Proven SLC-derived amplitude, intensity and phase may be omitted and
        are reconstructed lazily from the written SLC.
        """
        if (
            not isinstance(name, str)
            or not name.isidentifier()
            or name.startswith("_")
            or hasattr(type(self), name)
        ):
            _fail(f"Unsafe or colliding product name: {name!r}")
        if sum(value is not None for value in (data, like, schema)) != 1:
            _fail("Exactly one of data, like or schema is required")
        if self._family == "timeseries":
            template = (
                data if data is not None else like if like is not None else schema
            )
            if (
                "los_displacement" in template
                and template["los_displacement"].attrs.get("units") != "mm"
            ):
                _fail("los_displacement requires explicit mm units")
        from faninsar.interferograms.readers._indexed import (
            InterferogramDataset,
            SceneDataset,
        )
        from faninsar.timeseries.dataset import TimeSeriesDataset

        template = data if data is not None else like if like is not None else schema
        family_types = {
            "scenes": SceneDataset,
            "interferograms": InterferogramDataset,
            "timeseries": TimeSeriesDataset,
        }
        for family, cls in family_types.items():
            if isinstance(template, cls) and family != self._family:
                _fail(f"{family} product cannot be inserted in {self._family}")
        if any(str(key).startswith("__faninsar_") for key in template.variables):
            _fail("Reserved internal asset name")
        store = _store(self._root)
        metadata = {"family": self._family}
        if data is None:
            return _manual_product(
                store, name, self._family, template, capture_source=like is not None
            )
        binding = getattr(data, "_faninsar_binding", None)
        unchanged = (
            binding is not None
            and binding[1] == self._family
            and binding[0] is not None
            and binding[0].root == store.root
            and all(data._variables.get(k) is v for k, v in binding[2].items())
            and len(data._variables) == len(binding[2])
        )
        if unchanged:
            return _typed(
                store.add(name, binding[0], metadata=binding[0].metadata), self._family
            )
        if (
            self._family == "interferograms"
            and getattr(data, "_faninsar_look_leaves", None) is not None
        ):
            packed, specs, aliases = _pack_inventory(data)
            metadata["look_inventory"] = specs
            if aliases:
                metadata["support_aliases"] = aliases
            if "pairs" in data.coords and "pairs" not in data.dims:
                metadata["look_inventory_scalar_pair"] = str(
                    data.coords["pairs"].item()
                )
            return _typed(store.add(name, packed, metadata=metadata), self._family)
        from faninsar.interferograms.readers._pinned_physical import capture

        assets, physical = capture(data)
        metadata["physical"] = physical
        if self._family in {"scenes", "interferograms"}:
            metadata["derived_proof"] = sorted(_proven_derived_names(data))
        persisted, aliases = _with_supports(data)
        if aliases:
            metadata["support_aliases"] = aliases
        return _typed(
            store.add(name, persisted.assign(assets), metadata=metadata), self._family
        )
