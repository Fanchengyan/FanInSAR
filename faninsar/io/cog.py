"""COG export seam: committed layers to Cloud Optimized GeoTIFF files.

Export is format conversion only. It never geocodes, resamples, or reprojects:
a caller who needs a different grid or a geographic frame uses
:meth:`faninsar.stack.session.Stack.geocode` instead.

A destination is a file, not an identity. ``overwrite=False`` skips an existing
regular-file destination before any raster or support plane is read; ``True``
stages and replaces it atomically through :func:`faninsar.io.raster.write_cog`.
Nothing hashes the samples, so a skipped file is neither certified valid nor
proven to match the current selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

from faninsar.io.naming import cog_filename, date_token, raster_stem
from faninsar.io.raster import write_cog
from faninsar.logging import reject, setup_logger

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

logger = setup_logger(__name__)

__all__ = [
    "CogExportItem",
    "CogExportReport",
    "ExportRequest",
    "export_label",
    "preflight_destinations",
]

_DOMAIN_BY_KIND: dict[str, str] = {
    "scene": "radar",
    "ifg": "radar",
    "unwrap": "radar",
    "complex_ion": "radar",
    "unwrap_ion": "radar",
}

_ION_ASSETS: frozenset[str] = frozenset({"complex_ion", "unwrap_ion", "ion_corrected"})


@dataclass(frozen=True, slots=True)
class ExportRequest:
    """One export destination label resolved from a layer handle.

    Attributes
    ----------
    label : str
        Human-facing layer label written into the filename.
    asset_key : str
        Committed asset key the export reads.
    domain : {"radar", "geo"}
        Coordinate domain.
    looks : tuple of int
        Range-first look factors.
    date_token : str
        ``YYYYMMDD`` for a scene, or ``<reference>-<secondary>`` for a pair.
    unit : str, optional
        Per-unit token for a burst product, omitted for merged products.
    default_root : str
        Product root used when no destination is supplied; the generated COG
        sits beside the canonical Zarr payloads.

    """

    label: str
    asset_key: str
    domain: str
    looks: tuple[int, int]
    date_token: str
    unit: str | None = None
    default_root: str = "."

    @property
    def stem(self) -> str:
        """Return the filename stem without the ``.cog.tif`` suffix."""
        return raster_stem(
            label=self.label,
            token=self.date_token,
            domain=self.domain,
            looks=self.looks,
            unit=self.unit,
        )

    @property
    def filename(self) -> str:
        """Return the export filename."""
        return cog_filename(
            label=self.label,
            token=self.date_token,
            domain=self.domain,
            looks=self.looks,
            unit=self.unit,
        )

    @property
    def group_id(self) -> str:
        """Return the destination subdirectory for an explicit export root."""
        return self.date_token.replace("-", "_")


@dataclass(frozen=True, slots=True)
class CogExportItem:
    """One COG target and its outcome.

    Attributes
    ----------
    target : str
        Stable label of the request that produced this target.
    path : pathlib.Path or None
        Written or skipped file, or ``None`` when the export failed.
    status : {"written", "skipped", "failed"}
        Outcome.
    reason : str
        Failure detail, empty otherwise.

    """

    target: str
    path: Path | None
    status: Literal["written", "skipped", "failed"]
    reason: str = ""


@dataclass(frozen=True, slots=True)
class CogExportReport:
    """Requested and resolved exports for one call.

    Attributes
    ----------
    requested : tuple of str
        Targets the caller asked for, in request order.
    items : tuple of CogExportItem
        One entry per target.
    root : pathlib.Path or None
        Export root, when the call named one.

    """

    requested: tuple[str, ...]
    items: tuple[CogExportItem, ...] = ()
    root: Path | None = None

    @property
    def paths(self) -> tuple[Path, ...]:
        """Return written and skipped files, excluding failed targets."""
        return tuple(
            item.path
            for item in self.items
            if item.status in {"written", "skipped"} and item.path is not None
        )

    @property
    def ready(self) -> tuple[str, ...]:
        """Return targets with a written or skipped path.

        A skipped path only proves an existing regular file; it is not
        certified valid or matched to the current selection.
        """
        return tuple(
            item.target for item in self.items if item.status in {"written", "skipped"}
        )

    @property
    def failed(self) -> tuple[CogExportItem, ...]:
        """Return the items that failed operationally."""
        return tuple(item for item in self.items if item.status == "failed")

    @property
    def outcome(self) -> Literal["complete", "partial", "failed"]:
        """Return completeness independently of usable subset readiness."""
        if not self.ready:
            return "failed"
        return "partial" if self.failed else "complete"

    @property
    def complete(self) -> bool:
        """Return whether every requested target produced a file."""
        return self.outcome == "complete"


def export_label(asset_key: str, *, product_kind: str) -> str:
    """Return the export label for one committed asset.

    The label distinguishes the ion-corrected branch from the ordinary one
    while keeping the committed asset key untouched: a ``complex_ion`` product
    stores its payload under ``complex``, and renaming that key would break
    every reader that resolves it against the committed item.

    Parameters
    ----------
    asset_key : str
        Committed asset key.
    product_kind : str
        Kind of the product that owns the asset.

    Returns
    -------
    str
        Export label, safe as one filename component.

    """
    if product_kind in _ION_ASSETS and not asset_key.endswith("_ion"):
        return f"{asset_key}_ion"
    return asset_key


def _filesystem_key(path: Path) -> tuple[str, int] | tuple[str, str]:
    """Return a key that is equal for two paths naming one filesystem object."""
    try:
        stat = path.stat()
    except OSError:
        return ("absent", str(path.resolve()).casefold())
    return ("present", int(stat.st_dev), int(stat.st_ino))


def preflight_destinations(root: Path, destinations: Sequence[Path]) -> None:
    """Reject unsafe, colliding, or directory destinations before any write.

    Every condition is checked in one pass because each must hold before the
    first payload is written:

    - every destination stays inside ``root`` once resolved;
    - no destination path component is a symlink;
    - no destination names an existing directory;
    - no two destinations name one filesystem object, including case-variant
      names and hardlinks.

    Parameters
    ----------
    root : pathlib.Path
        Export root the destinations must stay under.
    destinations : sequence of pathlib.Path
        Every path the request will write.

    Raises
    ------
    ValueError
        If a destination escapes the root, a component is a symlink, the
        target is a directory, or two destinations alias.

    """
    resolved_root = root.resolve()
    seen: dict[object, Path] = {}
    for destination in destinations:
        for parent in [*destination.parents, destination]:
            if parent.is_symlink():
                reject(
                    f"destination path component is a symlink: {parent}",
                    ValueError,
                )
        if destination.is_dir():
            reject(
                f"destination is a directory, not a replaceable file: {destination}",
                ValueError,
            )
        resolved = destination.resolve()
        if resolved != resolved_root and resolved_root not in resolved.parents:
            reject(
                f"destination escapes the export root: {destination}",
                ValueError,
            )
        key = _filesystem_key(destination)
        if key in seen:
            reject(
                "two export targets name one filesystem object: "
                f"{seen[key]} and {destination}",
                ValueError,
            )
        seen[key] = destination


def _tags_for(request: ExportRequest) -> dict[str, object]:
    """Return the allowlisted descriptive dataset tags for one export."""
    tags: dict[str, object] = {
        "ASSET": request.asset_key,
        "DOMAIN": request.domain,
    }
    if "-" in request.date_token:
        tags["PAIR"] = request.date_token
    else:
        tags["DATE"] = request.date_token
    if request.looks != (1, 1):
        tags["RANGE_LOOKS"] = request.looks[0]
        tags["AZIMUTH_LOOKS"] = request.looks[1]
    return tags


def resolve_export_target(
    request: ExportRequest,
    path: str | Path | None,
    *,
    group_by_product: bool = True,
) -> tuple[Path, Path]:
    """Return ``(root, target)`` for one export request.

    Parameters
    ----------
    request : ExportRequest
        Resolved destination label.
    path : str or pathlib.Path, optional
        Exact ``.tif``/``.tiff`` file, explicit export root, or ``None`` for
        the owning product's default root.
    group_by_product : bool, optional
        When an explicit directory is given and this is true, group the file
        under ``<root>/<date-or-pair>/``. Collection callers resolve that
        directory themselves and pass ``False`` so grouping happens once.

    Returns
    -------
    tuple of (pathlib.Path, pathlib.Path)
        Export root and complete destination file.

    """
    if path is None:
        root = Path(request.default_root)
        return root, root / request.filename
    supplied = Path(path)
    if supplied.suffix.lower() in {".tif", ".tiff"}:
        return supplied.parent, supplied
    if not group_by_product:
        return supplied.parent, supplied / request.filename
    return supplied, supplied / request.group_id / request.filename


def _source_aliases(source: object) -> tuple[Path, ...]:
    """Return existing raster paths owned by the source view and its inputs."""
    products: list[object] = [
        owner
        for owner in (
            getattr(source, "source", None),
            getattr(source, "_product", None),
            getattr(source, "_layout_product", None),
        )
        if owner is not None
    ]
    products.extend(getattr(source, "_upstream", ()) or ())
    products.extend(getattr(source, "_burst_products", ()) or ())

    aliases: list[Path] = []
    for product in products:
        assets = dict(getattr(product, "assets", {}) or {})
        product_path = getattr(product, "path", None)
        if product_path is None:
            continue
        for asset in assets.values():
            href = asset.get("href") if isinstance(asset, dict) else None
            if not isinstance(href, str):
                continue
            candidate = Path(product_path) / href
            if candidate.suffix.lower() in {".tif", ".tiff"}:
                aliases.append(candidate)
    return tuple(aliases)


def _preflight_one(root: Path, target: Path, source: object) -> None:
    """Reject one unsafe target and source-file overwrite before reading."""
    preflight_destinations(root, [target])
    target_key = _filesystem_key(target)
    for alias in _source_aliases(source):
        if alias.resolve() == target.resolve() or _filesystem_key(alias) == target_key:
            reject(
                f"export destination would overwrite a source raster: {target}",
                ValueError,
            )


def _finite_support(values: np.ndarray) -> np.ndarray:
    """Return the finiteness fallback support of one sample array."""
    if np.iscomplexobj(values):
        return np.asarray(np.isfinite(values.real) & np.isfinite(values.imag))
    return np.asarray(np.isfinite(values))


def validate_mask_parameter(mask: np.ndarray | None, shape: tuple[int, int]) -> None:
    """Reject a non-boolean, scalar, or shape-incompatible custom mask.

    Parameters
    ----------
    mask : numpy.ndarray or None
        Additional boolean exclusion, or ``None`` for automatic support.
    shape : tuple of int
        Final 2-D raster shape the mask must match.

    Raises
    ------
    TypeError
        If *mask* is not ``None`` or a numpy array.
    ValueError
        If the array is not boolean, not 2-D, or has the wrong shape.

    """
    if mask is None:
        return
    if not isinstance(mask, np.ndarray):
        message = (
            "mask must be None or a 2-D boolean numpy.ndarray additional "
            f"exclusion; got {type(mask).__name__}"
        )
        raise TypeError(message)
    if mask.dtype != np.bool_ or mask.ndim != 2:
        message = (
            "mask must be a 2-D boolean numpy.ndarray additional exclusion; "
            f"got dtype={mask.dtype}, shape={mask.shape}"
        )
        raise ValueError(message)
    if tuple(mask.shape) != tuple(shape):
        message = (
            f"mask shape {mask.shape} does not match the exported raster "
            f"shape {tuple(shape)}"
        )
        raise ValueError(message)


def grid_key(
    *,
    shape: tuple[int, int],
    origin: tuple[int, int],
    domain: object,
    grid_identity: object,
    crs: object,
    transform: object,
) -> tuple[object, ...]:
    """Return the full final-grid identity needed to share one custom mask."""
    transform_key = (
        None if transform is None else tuple(float(value) for value in transform)  # type: ignore[union-attr]
    )
    return (
        tuple(int(value) for value in shape),
        tuple(int(value) for value in origin),
        str(domain) if domain is not None else None,
        str(grid_identity) if grid_identity is not None else None,
        str(crs) if crs is not None else None,
        transform_key,
    )


def finalize_report(
    requested: Sequence[str],
    outcomes: Mapping[str, CogExportItem],
    root: Path | None,
) -> CogExportReport:
    """Return one report in request order and log a failure summary."""
    items = tuple(outcomes[label] for label in requested if label in outcomes)
    report = CogExportReport(
        requested=tuple(requested),
        items=items,
        root=root,
    )
    if report.failed:
        logger.warning(
            "COG export: %d of %d targets failed",
            len(report.failed),
            len(items),
        )
    return report


def _combined_support(
    values: np.ndarray,
    support: np.ndarray | None,
    custom: np.ndarray | None,
) -> np.ndarray:
    """Return the mask written into the COG.

    ``support`` is the authoritative persisted plane when the product has one;
    finiteness is only a fallback. A custom mask is an additional exclusion,
    never a replacement, and is rejected if it is not a boolean plane matching
    the final raster.
    """
    validate_mask_parameter(custom, values.shape)
    if support is not None:
        resolved = np.asarray(support)
        if resolved.shape != values.shape or resolved.dtype != np.bool_:
            reject(
                "source support plane does not match the exported raster",
                ValueError,
            )
    else:
        resolved = _finite_support(values)
    if custom is None:
        return resolved
    return np.asarray(resolved & custom)


def export_layer(
    layer: object,
    request: ExportRequest,
    *,
    root: Path,
    target: Path,
    mask: np.ndarray | None = None,
    grid: object | None = None,
    overwrite: bool = False,
) -> CogExportItem:
    """Export one already-resolved layer to an already-preflighted target.

    This is the shared implementation behind ProductLayer, scene, IFG, and
    collection exports. The caller resolves and preflights targets so a batch
    can reject an unsafe plan before writing anything.

    Parameters
    ----------
    layer : object
        Layer handle exposing ``read()`` and ``valid_mask``.
    request : ExportRequest
        Destination label and descriptive tags.
    root : pathlib.Path
        Already-resolved export root used for preflight.
    target : pathlib.Path
        Complete destination file.
    mask : numpy.ndarray, optional
        Additional boolean exclusion intersected with the source support.
    grid : object, optional
        Destination grid; ``None`` writes an unreferenced COG.
    overwrite : bool, optional
        Replace an existing regular file unconditionally.

    Returns
    -------
    CogExportItem
        Outcome of this target.

    """
    label = request.stem
    # Preflight and mask-parameter validation are caller errors. They happen
    # before existence skip so an invalid mask is never hidden by a skip.
    _preflight_one(root, target, layer)
    validate_mask_parameter(mask, tuple(layer.shape))  # type: ignore[attr-defined]
    if target.exists() and not overwrite:
        if target.is_file() and not target.is_symlink():
            return CogExportItem(
                target=label,
                path=target,
                status="skipped",
            )
        return CogExportItem(
            target=label,
            path=None,
            status="failed",
            reason=f"destination is not a replaceable regular file: {target}",
        )
    try:
        values = np.asarray(layer.read())  # type: ignore[attr-defined]
        support = layer.valid_mask  # type: ignore[attr-defined]
        final_mask = _combined_support(values, support, mask)
        written, _profile = write_cog(
            values,
            target,
            grid,  # type: ignore[arg-type]
            nodata=None,
            mask=final_mask,
            band_descriptions=[request.label],
            tags=_tags_for(request),
            overwrite=True,
        )
    except Exception as error:
        # Source decode, dtype/shape read, support, and write failures are
        # operational for this one target, not a malformed batch request.
        logger.warning("COG export failed for %s: %s", label, error)
        return CogExportItem(
            target=label,
            path=None,
            status="failed",
            reason=str(error),
        )
    return CogExportItem(target=label, path=written, status="written")


_VIRTUAL_DERIVATIONS: dict[str, tuple[str, ...]] = {
    "wrapped_phase": ("complex", "complex_ion"),
    "amplitude": ("complex", "complex_ion"),
    "wrapped": ("complex", "complex_ion"),
    "intensity": ("complex", "complex_ion"),
    "phase": ("complex", "complex_ion"),
}


def _is_virtual_for(kind: str, asset_key: str, assets: Mapping[str, object]) -> bool:
    """Return whether a layer is derived from a committed asset this product has."""
    sources = _VIRTUAL_DERIVATIONS.get(asset_key, ())
    if any(source in assets for source in sources):
        return True
    if kind == "scene":
        return asset_key in {"slc", "amplitude", "intensity", "phase"} and any(
            not str(name).endswith(".valid") for name in assets
        )
    return False


def request_from_product(
    *,
    product: object,
    asset_key: str,
    label: str | None = None,
    looks: tuple[int, int] = (1, 1),
) -> ExportRequest:
    """Build an export request from a committed product and one asset key.

    Parameters
    ----------
    product : faninsar.io.storage.product.Product
        Committed product that owns the bytes.
    asset_key : str
        Asset key to export.
    label : str, optional
        Export label; defaults to the branch-aware label for this product kind.
    looks : tuple of int, optional
        Range-first look factors.

    Returns
    -------
    ExportRequest
        Destination label.

    Raises
    ------
    ValueError
        If the product records no date, pair, or domain, or the asset is absent.

    """
    properties = dict(getattr(product, "properties", {}) or {})
    kind = str(properties.get("faninsar:kind", ""))
    assets = dict(getattr(product, "assets", {}) or {})
    if asset_key not in assets and not _is_virtual_for(kind, asset_key, assets):
        reject(
            f"product {getattr(product, 'path', '?')} has no asset "
            f"{asset_key!r}; available: {sorted(assets)}",
            ValueError,
        )

    domain = properties.get("faninsar:domain")
    if domain not in {"radar", "geo"}:
        domain = _DOMAIN_BY_KIND.get(kind)
    if domain not in {"radar", "geo"}:
        reject(f"product kind {kind!r} records no radar/geo domain", ValueError)

    raw_date = properties.get("faninsar:date")
    raw_pair = properties.get("faninsar:pair")
    if isinstance(raw_pair, (list, tuple)) and len(raw_pair) == 2:
        token = date_token(pair=(str(raw_pair[0]), str(raw_pair[1])))
    elif isinstance(raw_date, str) and raw_date:
        token = date_token(date=raw_date)
    else:
        reject(f"product kind {kind!r} records no date or pair", ValueError)

    product_path = getattr(product, "path", None)
    default_root = str(Path(product_path)) if product_path else "."
    unit = None
    if properties.get("faninsar:representation") == "burst":
        raw_unit = properties.get("faninsar:burst_id")
        if isinstance(raw_unit, str) and raw_unit:
            unit = raw_unit
    return ExportRequest(
        label=label or export_label(asset_key, product_kind=kind),
        asset_key=asset_key,
        domain=domain,
        looks=tuple(int(value) for value in looks),
        date_token=token,
        unit=unit,
        default_root=default_root,
    )


def validate_layer_names(
    layers: str | Sequence[str],
    *,
    available: Sequence[str],
    constructible: Sequence[str],
) -> tuple[str, ...]:
    """Return requested layer names in order, deduplicated.

    Parameters
    ----------
    layers : str or sequence of str
        One name or a sequence of names.
    available : sequence of str
        Names accepted by this product family. An unknown name is a caller
        error.
    constructible : sequence of str
        Names that no longer raise for an absent optional payload; names that
        are known but not constructible fail per target.

    Returns
    -------
    tuple of str
        Requested names, order preserved.

    Raises
    ------
    TypeError
        If *layers* is not a string or a sequence of strings.
    ValueError
        If the request is empty or names an unknown layer.

    """
    if isinstance(layers, str):
        requested = (layers,)
    elif isinstance(layers, (list, tuple)):
        requested = tuple(layers)
        if any(not isinstance(name, str) for name in requested):
            message = "layers must contain only strings"
            raise TypeError(message)
    else:
        message = (
            f"layers must be a str or a list/tuple of str; got {type(layers).__name__}"
        )
        raise TypeError(message)
    if not requested:
        message = "to_cog requires at least one layer name"
        raise ValueError(message)
    known = set(available) | set(constructible)
    unknown = [name for name in requested if name not in known]
    if unknown:
        message = f"unknown layers {unknown!r}; available: {sorted(known)}"
        raise ValueError(message)
    ordered: list[str] = []
    for name in requested:
        if name not in ordered:
            ordered.append(name)
    return tuple(ordered)
