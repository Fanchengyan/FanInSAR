"""Named, immutable product groups belonging to a Stack workspace."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path

    import xarray as xr

from faninsar.io.storage.named_products import NamedProductStore, ProductSnapshot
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


def _typed(snapshot: ProductSnapshot, family: str) -> xr.Dataset:
    """Bind a pinned snapshot to its family-specific xarray facade."""
    if snapshot.metadata.get("family") != family:
        _fail("Stored product family does not match its group")
    if family == "scenes":
        from faninsar.network.readers._indexed import SceneDataset

        leaf = SceneDataset.from_dataset(snapshot.dataset)
    elif family == "interferograms":
        from faninsar.network.readers._indexed import InterferogramDataset

        leaf = InterferogramDataset.from_dataset(snapshot.dataset)
    else:
        from faninsar.timeseries.dataset import TimeSeriesDataset

        leaf = TimeSeriesDataset(snapshot.dataset)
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
    snapshot, family, variables = binding
    if set(leaf._variables) != set(variables) or any(
        leaf._variables[key] is not value for key, value in variables.items()
    ):
        _fail("add_variable requires an unchanged full product leaf")
    template = data if data is not None else like if like is not None else schema
    if role is not None and template is not None:
        from faninsar.core.variable_role import validate_variable_role

        validate_variable_role(template, role)
        template = template.copy(deep=False)
        template.attrs = {**template.attrs, "faninsar:role": str(role)}
        if data is not None:
            data = template
        elif like is not None:
            like = template
        else:
            schema = template
    result = _store(snapshot.root).add_variable(
        snapshot.name, snapshot.version, name, data, like=like, schema=schema
    )
    return _typed(result, family) if isinstance(result, ProductSnapshot) else result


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
        return iter(self._names())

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
        result = self._default()
        if result is None:
            _fail(f"No default {self._family} product", KeyError)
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
        store = _store(self._root)
        metadata = {"family": self._family}
        if data is None:
            return store.create(name, like=like, schema=schema, metadata=metadata)
        binding = getattr(data, "_faninsar_binding", None)
        value = (
            binding[0]
            if binding is not None
            and binding[1] == self._family
            and binding[0].root == store.root
            and all(data._variables.get(k) is v for k, v in binding[2].items())
            and len(data._variables) == len(binding[2])
            else data
        )
        return _typed(store.add(name, value, metadata=metadata), self._family)
