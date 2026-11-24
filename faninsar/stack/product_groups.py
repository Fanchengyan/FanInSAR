"""Named, immutable product groups belonging to a Stack workspace."""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path


import xarray as xr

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
        from faninsar.network.readers._product_indexes import (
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
            from faninsar.network.readers._indexed import _first_index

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
    if stack is not None:
        evidence["faninsar:source_pairs"] = stack.pairs.names.tolist()
    elif getattr(source, "_pinned_pairs", None) is not None:
        evidence["faninsar:source_pairs"] = source._pinned_pairs
    return {key: value for key, value in evidence.items() if value is not None}


def _with_supports(dataset: xr.Dataset) -> xr.Dataset:
    """Capture proven per-variable support as independent immutable assets."""
    result = xr.Dataset(dataset, attrs=dict(dataset.attrs))
    for name in dataset.data_vars:
        if name.startswith("__faninsar_"):
            _fail("Reserved internal asset name")
        array = dataset[name]
        evidence = _source_attributes(array)
        if evidence:
            result[name].attrs = {**array.attrs, **evidence}
        support = getattr(array, "_faninsar_support", None)
        if support is None:
            continue
        if support.dtype.kind != "b" or support.dims != array.dims:
            _fail(f"Invalid physical support for {name}")
        try:
            _, aligned = xr.align(array, support, join="exact")
        except ValueError:
            _fail(f"Physical support coordinates do not match {name}")
        result[_SUPPORT_PREFIX + name] = aligned
    return result


def _unpack_supports(dataset: xr.Dataset) -> tuple[xr.Dataset, dict[str, xr.DataArray]]:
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
    return dataset.drop_vars(names), supports


def _pack_inventory(data: xr.Dataset) -> tuple[xr.Dataset, list[dict[str, Any]]]:
    """Pack selected independent grids into one atomic product version."""
    from faninsar.network.readers._indexed import selected_look_leaves
    from faninsar.network.readers._product_indexes import encode_product_indexes

    pieces = []
    specs = []
    for index, (look, leaf) in enumerate(selected_look_leaves(data).items()):
        from faninsar.network.readers._pinned_physical import capture

        assets, physical = capture(leaf)
        persisted = _with_supports(leaf).assign(assets)
        encoded = encode_product_indexes(persisted)
        prefix = f"grid{index}_"
        names = set(encoded.variables) | set(encoded.dims)
        mapping = {name: prefix + name for name in names}
        renamed = encoded.rename(mapping)
        pieces.append(renamed)
        specs.append(
            {
                "range": look.range,
                "azimuth": look.azimuth,
                "prefix": prefix,
                "names": sorted(names),
                "attrs": dict(encoded.attrs),
                "physical": physical,
            }
        )
    return xr.merge(pieces, compat="no_conflicts") if pieces else xr.Dataset(), specs


def _unpack_inventory(dataset: xr.Dataset, specs: list[dict[str, Any]]) -> xr.Dataset:
    """Restore each independent grid and its support from one snapshot."""
    from faninsar.core.sar_tools import Look
    from faninsar.network.readers._indexed import (
        InterferogramDataset,
        build_look_inventory,
    )
    from faninsar.network.readers._product_indexes import decode_product_indexes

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
        from faninsar.network.readers._pinned_geocode import (
            DEM,
            DEM_VALIDITY,
            GRID_VALIDITY,
        )
        from faninsar.network.readers._pinned_physical import OWNER, SUPPORT, restore

        visible, supports = _unpack_supports(decoded)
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
    from faninsar.network.readers._pinned_geocode import (
        DEM,
        DEM_VALIDITY,
        GRID_VALIDITY,
    )
    from faninsar.network.readers._pinned_physical import OWNER, SUPPORT, restore

    raw = snapshot.dataset
    dataset, supports = _unpack_supports(raw)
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
        from faninsar.network.readers._indexed import SceneDataset

        leaf = SceneDataset.from_dataset(dataset, source=source, supports=supports)
    elif family == "interferograms":
        from faninsar.network.readers._indexed import InterferogramDataset

        leaf = InterferogramDataset.from_dataset(
            dataset, source=source, supports=supports
        )
    else:
        from faninsar.timeseries.dataset import TimeSeriesDataset

        leaf = TimeSeriesDataset(dataset)
    leaf._faninsar_binding = (snapshot, family, dict(leaf._variables))
    return leaf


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

        validate_variable_role(template, role)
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
    additions = _with_supports(xr.Dataset({name: template}))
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
        from faninsar.network.readers._pinned_physical import capture

        assets, physical = capture(leaf)
        combined = _with_supports(leaf).assign(assets)
        metadata = {"family": family, "physical": physical}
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
        self, root: Path, family: str, default: Callable[[], xr.Dataset | None]
    ) -> None:
        """Initialize the group without accessing its storage."""
        self._root = root
        self._family = family
        self._default = default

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
        return _typed(_store(self._root).open(name), self._family)

    def __getattr__(self, name: str) -> xr.Dataset:
        """Open noncolliding product names by attribute."""
        if name.startswith("_") or name not in self._names():
            raise AttributeError(name)
        return self[name]

    @property
    def default(self) -> xr.Dataset:
        """Return the current built-in default product when available."""
        if "default" in self._names():
            return _typed(_store(self._root).open("default"), self._family)
        result = self._default()
        if result is None:
            _fail(f"No default {self._family} product", KeyError)
        result._faninsar_binding = (
            None,
            self._family,
            dict(result._variables),
            self._root,
        )
        return result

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
        """Publish data or start a whole-product region transaction."""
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
        from faninsar.network.readers._indexed import InterferogramDataset, SceneDataset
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
            return store.create(name, like=like, schema=schema, metadata=metadata)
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
            packed, specs = _pack_inventory(data)
            metadata["look_inventory"] = specs
            if "pairs" in data.coords and "pairs" not in data.dims:
                metadata["look_inventory_scalar_pair"] = str(
                    data.coords["pairs"].item()
                )
            return _typed(store.add(name, packed, metadata=metadata), self._family)
        from faninsar.network.readers._pinned_physical import capture

        assets, physical = capture(data)
        metadata["physical"] = physical
        return _typed(
            store.add(name, _with_supports(data).assign(assets), metadata=metadata),
            self._family,
        )
