"""Local immutable named xarray product transactions."""

from __future__ import annotations

import fcntl
import itertools
import json
import math
import shutil
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np
import xarray as xr
import zarr
from xarray.core.indexes import PandasIndex

from faninsar.core.variable_role import normalize_variable_role
from faninsar.io.storage._contained_zarr import (
    MAX_CHUNK_BYTES,
    METADATA_KEYS,
    ContainedLocalStore,
)
from faninsar.logging import setup_logger

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Mapping
    from types import TracebackType

logger = setup_logger(__name__)


def _fail(message: str, exception: type[Exception] = ValueError) -> None:
    logger.error(message)
    raise exception(message)


def _name(value: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value.startswith(".")
        or value in {".", "..", "manifest.json"}
        or "/" in value
        or "\\" in value
        or "\x00" in value
    ):
        _fail(f"Unsafe product or variable name: {value!r}")
    return value


def _json(value: Any) -> Any:
    """Validate metadata without using unsafe object deserialization."""
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        _fail(f"Metadata must be JSON serializable: {error}")


def _default_encode(dataset: xr.Dataset) -> xr.Dataset:
    """Reject custom indexes unless a domain codec is supplied."""
    for index in dataset.xindexes.values():
        if type(index) is not PandasIndex:
            _fail("A codec is required to persist a custom xarray index")
    return dataset


def _safe(root: Path, relative: str) -> Path:
    parts = Path(relative).parts
    if (
        not parts
        or Path(relative).is_absolute()
        or any(p in {".", ".."} for p in parts)
    ):
        _fail(f"Unsafe asset reference: {relative!r}")
    path = root
    for part in parts:
        path = path / part
        if path.is_symlink():
            _fail(f"Symlink in product store: {path}")
    if not path.resolve().is_relative_to(root.resolve()):
        _fail(f"Asset escapes product store: {relative!r}")
    return path


@dataclass(frozen=True)
class ProductSnapshot:
    """A pinned version of a named product.

    Attributes
    ----------
    version : str
        Immutable version identity.
    dataset : xarray.Dataset
        Lazy dataset backed by immutable assets.
    name : str
        Named product identity.
    root : pathlib.Path
        Originating product group root.
    metadata : dict
        Snapshot-specific scientific metadata and lineage.

    """

    version: str
    dataset: xr.Dataset
    name: str
    root: Path
    metadata: dict[str, Any]


class NamedProductStore:
    """Publish and reopen immutable named local products.

    Parameters
    ----------
    root : pathlib.Path
        Directory for one product family.
    encode, decode : callable, optional
        Explicit dataset codecs for custom indexes and scientific metadata.

    """

    def __init__(
        self,
        root: Path,
        *,
        encode: Callable[[xr.Dataset], xr.Dataset] | None = None,
        decode: Callable[[xr.Dataset], xr.Dataset] | None = None,
    ) -> None:
        """Initialize the local store and its codecs."""
        self.root = Path(root).absolute()
        self.encode = encode or _default_encode
        self.decode = decode or (lambda value: value)
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.is_symlink():
            _fail("Product store root cannot be a symlink")
        for directory in ("versions", "heads", "staging"):
            _safe(self.root, directory).mkdir(exist_ok=True)
        self.recover_staging()

    def recover_staging(self) -> None:
        """Remove abandoned staging directories while preserving active writers."""
        lock_path = _safe(self.root, ".lock")
        with lock_path.open("a+b") as management:
            fcntl.flock(management, fcntl.LOCK_EX)
            try:
                for stage in (self.root / "staging").iterdir():
                    if (
                        stage.is_symlink()
                        or not stage.is_dir()
                        or len(stage.name) != 32
                        or any(c not in "0123456789abcdef" for c in stage.name)
                    ):
                        _fail(f"Unsafe staging entry: {stage}")
                    lease_path = stage / ".lease"
                    if lease_path.is_symlink():
                        _fail(f"Unsafe staging lease: {lease_path}")
                    with lease_path.open("a+b") as lease:
                        try:
                            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            continue
                        try:
                            shutil.rmtree(stage)
                        finally:
                            fcntl.flock(lease, fcntl.LOCK_UN)
            finally:
                fcntl.flock(management, fcntl.LOCK_UN)

    def names(self) -> list[str]:
        """Return committed product names in deterministic order."""
        return sorted(
            p.name
            for p in (self.root / "heads").iterdir()
            if p.is_file() and not p.is_symlink() and not p.name.startswith(".")
        )

    def _head(self, name: str) -> str | None:
        path = _safe(self.root, f"heads/{_name(name)}")
        if not path.exists():
            return None
        version = path.read_text(encoding="utf-8").strip()
        if len(version) != 32 or any(c not in "0123456789abcdef" for c in version):
            _fail("Invalid product version pointer")
        return version

    def _manifest(self, version: str) -> dict[str, Any]:
        if len(version) != 32 or any(c not in "0123456789abcdef" for c in version):
            _fail("Invalid version identity")
        path = _safe(self.root, f"versions/{version}/manifest.json")
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            _fail(f"Cannot read product manifest: {error}")
        if (
            not isinstance(value, dict)
            or value.get("format") != 1
            or not isinstance(value.get("variables"), dict)
            or not isinstance(value.get("metadata", {}), dict)
        ):
            _fail("Invalid product manifest")
        return value

    def open(self, name: str, *, version: str | None = None) -> ProductSnapshot:
        """Open a product as a lazy, pinned immutable snapshot."""
        name = _name(name)
        version = version or self._head(name)
        if version is None:
            _fail(f"No named product: {name}", KeyError)
        manifest = self._manifest(version)
        if manifest.get("name") != name:
            _fail("Version does not belong to named product")
        import dask.array as da

        variables = {}
        if (
            not isinstance(manifest.get("coords"), list)
            or not isinstance(manifest.get("attrs"), dict)
            or any(coord not in manifest["variables"] for coord in manifest["coords"])
        ):
            _fail("Invalid product coordinates or attributes")
        for key, spec in manifest["variables"].items():
            _name(key)
            if not isinstance(spec, dict):
                _fail(f"Invalid asset specification: {key}")
            asset = spec.get("asset")
            parts = Path(asset).parts if isinstance(asset, str) else ()
            if (
                len(parts) != 3
                or parts[0] != "versions"
                or len(parts[1]) != 32
                or any(c not in "0123456789abcdef" for c in parts[1])
                or parts[2] != key
                or not isinstance(spec.get("shape"), list)
                or not isinstance(spec.get("dims"), list)
                or not isinstance(spec.get("attrs"), dict)
                or not isinstance(spec.get("chunks"), list)
                or not isinstance(spec.get("dtype"), str)
                or len(spec["dims"]) != len(spec["shape"])
                or len(spec["chunks"]) != len(spec["shape"])
                or any(not isinstance(d, str) for d in spec["dims"])
                or any(type(n) is not int or n < 0 for n in spec["shape"])
                or any(type(n) is not int or n <= 0 for n in spec["chunks"])
            ):
                _fail(f"Invalid asset specification: {key}")
            path = _safe(self.root, asset)
            try:
                array = zarr.open_array(ContainedLocalStore(path), mode="r")
            except (OSError, ValueError, TypeError, KeyError) as error:
                _fail(f"Cannot open product asset {key}: {error}")
            if (
                list(array.shape) != spec["shape"]
                or list(array.chunks) != spec["chunks"]
                or str(array.dtype) != spec["dtype"]
                or array.dtype.hasobject
            ):
                _fail(f"Asset metadata mismatch: {key}")
            attrs = dict(spec["attrs"])
            fill_spec = spec.get("fill")
            if fill_spec is not None:
                if (
                    not isinstance(fill_spec, dict)
                    or not isinstance(fill_spec.get("bytes"), str)
                    or type(fill_spec.get("in_attrs")) is not bool
                    or type(fill_spec.get("in_encoding")) is not bool
                ):
                    _fail(f"Invalid fill metadata: {key}")
                try:
                    raw_fill = bytes.fromhex(fill_spec["bytes"])
                except ValueError:
                    _fail(f"Invalid fill metadata: {key}")
                if len(raw_fill) != array.dtype.itemsize:
                    _fail(f"Invalid fill metadata: {key}")
                fill = np.frombuffer(raw_fill, dtype=array.dtype)[0]
                if fill_spec["in_attrs"]:
                    attrs["_FillValue"] = fill
            variables[key] = xr.Variable(
                tuple(spec["dims"]), da.from_zarr(array), attrs=attrs
            )
            if fill_spec is not None and fill_spec["in_encoding"]:
                variables[key].encoding["_FillValue"] = fill
        dataset = xr.Dataset(variables, attrs=manifest["attrs"]).set_coords(
            manifest["coords"]
        )
        return ProductSnapshot(
            version, self.decode(dataset), name, self.root, manifest.get("metadata", {})
        )

    def create(
        self,
        name: str,
        *,
        like: xr.Dataset | None = None,
        schema: xr.Dataset | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> ProductWriter:
        """Start a whole-product transaction using a template dataset."""
        if (like is None) == (schema is None):
            _fail("Exactly one of like or schema is required")
        template = self.encode(like if like is not None else schema)
        return ProductWriter(self, _name(name), template, metadata=metadata)

    def add(
        self,
        name: str,
        data: xr.Dataset | ProductSnapshot,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> ProductSnapshot:
        """Stream data or fork a bound snapshot into a new named product."""
        if isinstance(data, ProductSnapshot) and data.root == self.root:
            writer = ProductWriter(
                self, _name(name), None, metadata=metadata, source=data
            )
            with writer:
                pass
        else:
            dataset = data.dataset if isinstance(data, ProductSnapshot) else data
            writer = self.create(name, like=dataset, metadata=metadata)
            with writer:
                writer.write_dataset(dataset)
        return self.open(name, version=writer.version)

    def add_variable(
        self,
        name: str,
        base_version: str,
        variable: str,
        data: xr.DataArray | None = None,
        *,
        like: xr.DataArray | None = None,
        schema: xr.DataArray | None = None,
    ) -> ProductSnapshot | ProductWriter:
        """Fork a pinned product and add one variable directly or by regions."""
        base = self.open(name, version=base_version)
        variable = _name(variable)
        if variable in base.dataset.variables:
            _fail(f"Variable already exists: {variable}")
        template = data if data is not None else (like if like is not None else schema)
        if (
            template is None
            or sum(item is not None for item in (data, like, schema)) != 1
        ):
            _fail("Exactly one of data, like or schema is required")
        for dim, size in template.sizes.items():
            if dim not in base.dataset.sizes or base.dataset.sizes[dim] != size:
                _fail(f"Variable dimension does not match product: {dim}")
            if (
                dim in template.coords
                and dim in base.dataset.coords
                and not template.coords[dim].identical(base.dataset.coords[dim])
            ):
                _fail(f"Variable coordinate does not match product: {dim}")
        for coord_name, coord in template.coords.items():
            if coord_name not in base.dataset.coords or not coord.identical(
                base.dataset.coords[coord_name]
            ):
                _fail(f"Variable coordinate does not match product: {coord_name}")
        # Coordinates are already represented in the immutable source manifest.
        encoded = self.encode(xr.Dataset({variable: template}))
        writer = ProductWriter(
            self, name, encoded[[variable]], source=base, expected=base_version
        )
        if data is None:
            return writer
        with writer:
            writer.write_dataset(xr.Dataset({variable: data}))
        return self.open(name, version=writer.version)


class ArrayWriter:
    """Write non-overlapping regions of one transaction-owned array."""

    def __init__(self, parent: ProductWriter, name: str) -> None:
        """Bind this view to a transaction-owned array."""
        self.parent = parent
        self.name = name

    def regions(self) -> Iterator[tuple[slice, ...]]:
        """Yield bounded half-open slices in the declared chunk grid."""
        spec = self.parent.specs[self.name]
        ranges = [
            range(0, size, chunk)
            for size, chunk in zip(spec["shape"], spec["chunks"], strict=True)
        ]
        for origin in itertools.product(*ranges):
            yield tuple(
                slice(start, min(start + chunk, size))
                for start, chunk, size in zip(
                    origin, spec["chunks"], spec["shape"], strict=True
                )
            )

    def __setitem__(self, region: tuple[slice, ...], value: Any) -> None:
        """Write a validated region once."""
        with self.parent.lock:
            self._write(region, value)

    def _write(self, region: tuple[slice, ...], value: Any) -> None:
        spec = self.parent.specs[self.name]
        if not isinstance(region, tuple):
            region = (region,)
        if len(region) != len(spec["shape"]):
            _fail("Region dimensionality differs from array")
        bounds = []
        for item, size in zip(region, spec["shape"], strict=True):
            if (
                not isinstance(item, slice)
                or item.step not in (None, 1)
                or not isinstance(item.start, int)
                or not isinstance(item.stop, int)
                or not 0 <= item.start < item.stop <= size
            ):
                _fail("Region must use nonempty in-bounds unit slices")
            bounds.append((item.start, item.stop))
        for old in self.parent.coverage[self.name]:
            if all(a < d and c < b for (a, b), (c, d) in zip(bounds, old, strict=True)):
                _fail(f"Overlapping region for {self.name}")
        materialized = np.asarray(value)
        shape = tuple(stop - start for start, stop in bounds)
        if materialized.shape != shape or not np.can_cast(
            materialized.dtype, np.dtype(spec["dtype"]), casting="safe"
        ):
            _fail(f"Region shape or dtype mismatch for {self.name}")
        self.parent.arrays[self.name][region] = materialized
        self.parent.coverage[self.name].append(bounds)


class ProductWriter:
    """Stage arrays and atomically publish only a complete product version."""

    def __init__(
        self,
        store: NamedProductStore,
        name: str,
        template: xr.Dataset | None,
        *,
        metadata: Mapping[str, Any] | None = None,
        source: ProductSnapshot | None = None,
        expected: str | None = None,
    ) -> None:
        """Initialize a staged transaction."""
        self.store, self.name, self.expected = store, name, expected
        self.version = uuid.uuid4().hex
        self.stage = _safe(store.root, f"staging/{self.version}")
        self.source = source
        self.template = template
        self.metadata = _json(dict(metadata or {}))
        self.lock = threading.Lock()
        self._lease: Any = None
        self.specs: dict[str, Any] = {}
        self.arrays: dict[str, Any] = {}
        self.coverage: dict[str, list[Any]] = {}
        self.manifest = {"format": 1, "variables": {}, "coords": [], "attrs": {}}

    def __enter__(self) -> Self:
        """Create staging arrays for this transaction."""
        management_path = _safe(self.store.root, ".lock")
        with management_path.open("a+b") as management:
            fcntl.flock(management, fcntl.LOCK_EX)
            try:
                self.stage.mkdir()
                self._lease = (self.stage / ".lease").open("a+b")
                fcntl.flock(self._lease, fcntl.LOCK_EX)
            finally:
                fcntl.flock(management, fcntl.LOCK_UN)
        try:
            if self.source is not None:
                self.manifest = self.store._manifest(self.source.version)
            if self.template is not None:
                if self.source is None:
                    self.manifest["attrs"] = _json(dict(self.template.attrs))
                    self.manifest["coords"] = list(self.template.coords)
                for name, variable in self.template.variables.items():
                    if name in self.manifest["variables"]:
                        continue
                    _name(name)
                    if variable.dtype.hasobject:
                        _fail(f"Object dtype cannot be persisted: {name}")
                    shape = list(variable.shape)
                    if variable.dtype.itemsize > 8 * 1024 * 1024:
                        _fail(f"Element exceeds output buffer limit: {name}")
                    chunks = [max(1, min(int(size), 256)) for size in shape]
                    declared_chunks = variable.encoding.get("chunks")
                    if declared_chunks is not None:
                        if (
                            not isinstance(declared_chunks, (tuple, list))
                            or len(declared_chunks) != len(shape)
                            or any(
                                not isinstance(c, int) or isinstance(c, bool) or c <= 0
                                for c in declared_chunks
                            )
                        ):
                            _fail(f"Invalid declared chunks for {name}")
                        chunks = list(declared_chunks)
                    elif getattr(variable.data, "chunks", None):
                        chunks = [
                            max(1, min(int(parts[0]), int(size), 256))
                            for parts, size in zip(
                                variable.data.chunks, shape, strict=True
                            )
                        ]
                    while (
                        math.prod(chunks) * max(1, variable.dtype.itemsize)
                        > 8 * 1024 * 1024
                    ):
                        if declared_chunks is not None:
                            _fail(f"Declared chunks exceed buffer limit: {name}")
                        largest = max(range(len(chunks)), key=chunks.__getitem__)
                        chunks[largest] = max(1, (chunks[largest] + 1) // 2)
                    attrs = dict(variable.attrs)
                    attr_has_fill = "_FillValue" in attrs
                    attr_fill = attrs.pop("_FillValue", None)
                    if attr_has_fill and attr_fill is None:
                        attrs["_FillValue"] = None
                    encoding_fill = variable.encoding.get("_FillValue")
                    if attr_fill is not None and encoding_fill is not None:
                        left = np.asarray(attr_fill, dtype=variable.dtype)
                        right = np.asarray(encoding_fill, dtype=variable.dtype)
                        equal_nan = np.issubdtype(variable.dtype, np.inexact)
                        if not np.array_equal(left, right, equal_nan=equal_nan):
                            _fail(f"Conflicting fill values for {name}")
                    fill = encoding_fill if encoding_fill is not None else attr_fill
                    fill_spec = None
                    if fill is not None:
                        try:
                            fill_array = np.asarray(fill, dtype=variable.dtype)
                            if fill_array.shape != ():
                                _fail(f"Fill value must be scalar for {name}")
                            fill = fill_array[()]
                            fill_spec = {
                                "bytes": fill_array.tobytes().hex(),
                                "in_attrs": attr_fill is not None,
                                "in_encoding": encoding_fill is not None,
                            }
                        except (TypeError, ValueError, OverflowError) as error:
                            _fail(f"Invalid fill value for {name}: {error}")
                    asset = f"versions/{self.version}/{name}"
                    spec = {
                        "dims": list(variable.dims),
                        "shape": shape,
                        "dtype": str(variable.dtype),
                        "attrs": _json(attrs),
                        "fill": fill_spec,
                        "chunks": chunks,
                        "asset": asset,
                    }
                    self.specs[name] = spec
                    self.coverage[name] = []
                    self.arrays[name] = zarr.open_array(
                        str(self.stage / name),
                        mode="w",
                        shape=tuple(shape),
                        chunks=tuple(chunks),
                        dtype=variable.dtype,
                        fill_value=fill,
                        zarr_format=2,
                    )
                    self.manifest["variables"][name] = spec
            self.manifest["name"] = self.name
            if self.metadata:
                self.manifest["metadata"] = self.metadata
            if self.template is not None and self.source is None:
                for name in self.template.coords:
                    if name in self.specs:
                        for region in self[name].regions():
                            self[name][region] = self.template[name].data[region]
        except BaseException:
            shutil.rmtree(self.stage, ignore_errors=True)
            self._release_lease()
            raise
        return self

    def _release_lease(self) -> None:
        if self._lease is not None:
            fcntl.flock(self._lease, fcntl.LOCK_UN)
            self._lease.close()
            self._lease = None

    def __getitem__(self, name: str) -> ArrayWriter:
        """Return the writer for one array."""
        if name not in self.specs:
            _fail(f"Array is not transaction-owned: {name}", KeyError)
        return ArrayWriter(self, name)

    def regions(self) -> Iterator[tuple[slice, ...]]:
        """Yield regions when the transaction owns exactly one array."""
        if len(self.specs) != 1:
            _fail("Use writer[name].regions() for a multi-array transaction")
        return self[next(iter(self.specs))].regions()

    def __setitem__(self, region: tuple[slice, ...], value: Any) -> None:
        """Write a region for a single-array transaction."""
        if len(self.specs) != 1:
            _fail("Use writer[name][region] for a multi-array transaction")
        self[next(iter(self.specs))][region] = value

    def write_dataset(self, dataset: xr.Dataset) -> None:
        """Stream independent arrays a region at a time."""
        dataset = self.store.encode(dataset)
        for name in self.specs:
            if self.coverage[name]:
                continue
            array = dataset[name]
            for region in self[name].regions():
                self[name][region] = array.data[region]

    def _validate_scientific_payloads(self) -> None:
        """Canonicalize bounded scientific payload chunks against support.

        Generic named arrays retain their caller dtype and bytes.  Arrays with
        a declared FanInSAR scientific role are different: their explicit
        support is authoritative, so unsupported samples are deterministically
        zero-filled and contradictory supported samples are rejected before
        publication.  The check reads one declared chunk at a time.
        """
        native_mask = self.specs.get("valid_mask")
        aliases = self.metadata.get("support_aliases", {})
        if not isinstance(aliases, dict):
            _fail("Invalid physical support bindings")
        if any(
            not isinstance(name, str) or not isinstance(target, str)
            for name, target in aliases.items()
        ):
            _fail("Invalid physical support binding")
        if self.metadata.get("family") == "interferograms":
            scientific_roles = {
                "complex",
                "circular_phase",
                "amplitude",
                "intensity",
                "coherence",
                "linear_phase",
                "labels",
            }
        else:
            scientific_roles = {"linear_phase", "labels"}
        support_refs: dict[str, str] = {}
        for name, spec in self.specs.items():
            role = normalize_variable_role(spec["attrs"].get("faninsar:role"))
            if role not in scientific_roles:
                continue
            internal = f"__faninsar_support_{name}"
            alias = aliases.get(name)
            if alias is not None:
                if alias not in self.specs:
                    _fail(f"Physical support binding target is missing: {alias}")
                support_refs[name] = alias
            elif internal in self.specs:
                support_refs[name] = internal
            elif (
                role in {"linear_phase", "labels"}
                and native_mask is not None
                and spec["dims"] == native_mask["dims"]
                and spec["shape"] == native_mask["shape"]
            ):
                support_refs[name] = "valid_mask"
        for name, support_name in support_refs.items():
            support_spec = self.specs[support_name]
            if np.dtype(support_spec["dtype"]).kind != "b":
                _fail(f"Scientific support must be boolean: {support_name}")
            values = self.arrays[name]
            support = self.arrays[support_name]
            for region in self[name].regions():
                mask = np.asarray(support[region])
                payload = np.asarray(values[region])
                if mask.dtype != np.bool_ or mask.shape != payload.shape:
                    _fail(f"Scientific support does not match {name}")
                role = self.specs[name]["attrs"].get("faninsar:role")
                if payload.dtype.kind in "fc" and np.any(mask & ~np.isfinite(payload)):
                    _fail(f"Supported floating samples must be finite: {name}")
                if (
                    role == "labels"
                    and payload.dtype.kind in "iu"
                    and payload.dtype.kind != "b"
                    and np.any(mask & (payload < 0))
                ):
                    _fail(f"Supported labels must be non-negative: {name}")
                if np.any(payload[~mask] != 0):
                    payload = payload.copy()
                    payload[~mask] = 0
                    values[region] = payload

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        """Validate coverage and publish, or discard staging on failure."""
        try:
            if exc_type is not None:
                return False
            for name, spec in self.specs.items():
                written = sum(
                    math.prod(stop - start for start, stop in region)
                    for region in self.coverage[name]
                )
                if written != math.prod(spec["shape"]):
                    _fail(f"Incomplete coverage for {name}")
            self._validate_scientific_payloads()
            for name in self.specs:
                for path in (self.stage / name).rglob("*"):
                    if path.is_symlink():
                        _fail(f"Unsafe staged Zarr path: {path}")
                    if (
                        path.is_file()
                        and path.name not in METADATA_KEYS
                        and path.stat().st_size > MAX_CHUNK_BYTES
                    ):
                        _fail(f"Staged chunk exceeds the read buffer limit: {path}")
            (self.stage / "manifest.json").write_text(
                json.dumps(self.manifest, allow_nan=False, sort_keys=True),
                encoding="utf-8",
            )
            lock_path = _safe(self.store.root, ".lock")
            with lock_path.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                try:
                    current = self.store._head(self.name)
                    if current != self.expected:
                        _fail(
                            f"Concurrent version conflict for {self.name}", RuntimeError
                        )
                    target = _safe(self.store.root, f"versions/{self.version}")
                    (self.stage / ".lease").unlink()
                    self.stage.rename(target)
                    temporary = _safe(self.store.root, f"heads/.{self.version}")
                    published = False
                    try:
                        temporary.write_text(self.version + "\n", encoding="utf-8")
                        temporary.replace(_safe(self.store.root, f"heads/{self.name}"))
                        published = True
                    finally:
                        temporary.unlink(missing_ok=True)
                        if not published:
                            shutil.rmtree(target, ignore_errors=True)
                finally:
                    fcntl.flock(lock, fcntl.LOCK_UN)
            return False
        finally:
            shutil.rmtree(self.stage, ignore_errors=True)
            self._release_lease()
