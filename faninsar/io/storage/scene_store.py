"""Reference-aligned SLC scene products for Stack formation (PROPOSAL-0059)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from html import escape
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from faninsar.core.sar_tools import Look, coerce_looks
from faninsar.io.naming import date_token, zarr_name
from faninsar.io.storage._validity import (
    STORAGE_PROFILE,
    STORAGE_PROFILE_KEY,
    prepare_raster,
)
from faninsar.io.storage._zarr_stac import (
    require_basename,
    validate_spatial_metadata,
    write_zarr_array,
)
from faninsar.io.storage.product import ProductWriter, open_product
from faninsar.processing.errors import reject_invalid_state
from faninsar.processing.interferometry.pair import (
    InterferogramProduct,
    form_interferogram,
    form_interferogram_from_fields,
    goldstein_filter,
    mask_invalid_looks,
)
from faninsar.processing.mosaicking import (
    BurstWindow,
    LayoutSourceWindow,
    MergedWindow,
    MergeLayoutWindow,
    MergeScope,
    MergeSeam,
    build_merge_layout,
    merge_bursts,
)
from faninsar.processing.mosaicking.windows import intersect_windows, window_slices

SCENE_KIND = "scene"
MERGED_SCENE_UNIT_TAG = "merged"
SCENE_FOOTPRINT_ASSET = "footprint"
SCENE_FOOTPRINT_HREF = "footprint.geojson"

#: Raster layers public scene exports understand. Committed geometry assets
#: are materialized lazily by their accessor; listing them here only says the
#: name is a recognized layer, not that a payload currently exists.
_SCENE_GEOMETRY_LAYER_NAMES = (
    "latitude",
    "longitude",
    "height",
    "incidence",
    "azimuth",
    "geom_flags",
)
_SCENE_LOS_LAYER_NAMES = ("los_east", "los_north", "los_up")
_SCENE_EXPORTABLE_LAYERS = (
    "slc",
    "amplitude",
    "intensity",
    "phase",
    *_SCENE_GEOMETRY_LAYER_NAMES,
    *_SCENE_LOS_LAYER_NAMES,
)


def _scene_export_grid(layer: object) -> object | None:
    """Return a scene layer's own destination grid, or ``None`` for radar."""
    crs = getattr(layer, "crs", None)
    if crs is None:
        return None
    return layer._export_grid(layer.shape)  # type: ignore[attr-defined]


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import geopandas as gpd
    import torch

    from faninsar.interferograms.layers import ProductLayer
    from faninsar.interferograms.products import AssetKind
    from faninsar.io.cog import CogExportReport
    from faninsar.io.storage.product import Product
    from faninsar.processing.geocoding.product import GeocodeSession
    from faninsar.processing.interferometry.phase_filter import (
        PhaseFilter,
        PhaseFilterResult,
    )


def _apply_phase_filter_contract(
    phase_filter: PhaseFilter,
    interferogram: torch.Tensor,
    valid_mask: torch.Tensor,
) -> PhaseFilterResult:
    """Apply a runtime filter and enforce the formation-result contract.

    Parameters
    ----------
    phase_filter : PhaseFilter
        Trusted runtime strategy selected at the public Stack formation
        boundary.
    interferogram : torch.Tensor
        Two-dimensional complex IFG on the selected Stack device.
    valid_mask : torch.Tensor
        Boolean finite support mask on the same device as ``interferogram``.

    Returns
    -------
    PhaseFilterResult
        Contract-conforming filtered tensor and support mask.

    Raises
    ------
    InvalidProcessingStateError
        If a strategy returns a result with incompatible shape, dtype, device,
        support, or finite-value semantics.

    Notes
    -----
    Custom filters are trusted Python execution objects, but their output is
    still validated here because this is the one boundary that converts their
    result into a durable Stack artifact. No implicit cast, device transfer,
    or mask widening is permitted.

    """
    import torch

    from faninsar.processing.interferometry.phase_filter import PhaseFilterResult

    result = phase_filter.apply(interferogram, valid_mask=valid_mask)
    if not isinstance(result, PhaseFilterResult):
        reject_invalid_state("phase filter must return a PhaseFilterResult")
    output = result.interferogram
    output_mask = result.valid_mask
    if not isinstance(output, torch.Tensor):
        reject_invalid_state("phase filter interferogram result must be a Tensor")
    if output.shape != interferogram.shape:
        reject_invalid_state("phase filter result shape must match its input")
    if not output.is_complex() or output.dtype != interferogram.dtype:
        reject_invalid_state(
            "phase filter result must preserve the input complex dtype"
        )
    if output.device != interferogram.device:
        reject_invalid_state("phase filter result must remain on the input device")
    if not isinstance(output_mask, torch.Tensor):
        reject_invalid_state("phase filter valid_mask result must be a Tensor")
    if output_mask.shape != valid_mask.shape:
        reject_invalid_state("phase filter valid_mask shape must match its input")
    if output_mask.dtype != torch.bool:
        reject_invalid_state("phase filter valid_mask result must have bool dtype")
    if output_mask.device != valid_mask.device:
        reject_invalid_state("phase filter valid_mask must remain on the input device")
    if bool(torch.any(output_mask & ~valid_mask)):
        reject_invalid_state("phase filter valid_mask cannot expand input support")
    valid_values = output[output_mask]
    if not bool(
        torch.all(torch.isfinite(valid_values.real) & torch.isfinite(valid_values.imag))
    ):
        reject_invalid_state("phase filter valid output samples must be finite")
    return result


def scene_grid_identity(
    domain: str,
    grid_shape: tuple[int, int],
    metadata: Mapping[str, object] | None = None,
) -> str:
    """Return a canonical identity for one scene coordinate grid.

    Parameters
    ----------
    domain : str
        Coordinate domain name.
    grid_shape : tuple[int, int]
        Global row and column dimensions.
    metadata : mapping, optional
        Domain-specific coordinate metadata such as CRS and affine transform.

    Returns
    -------
    str
        Lowercase SHA-256 identity.

    """
    payload = {
        "domain": domain,
        "shape": [int(grid_shape[0]), int(grid_shape[1])],
        "metadata": dict(metadata or {}),
    }
    try:
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    except (TypeError, ValueError) as error:
        reject_invalid_state(f"scene grid metadata is not canonical JSON: {error}")
    return hashlib.sha256(encoded).hexdigest()


def _scene_role(date_id: str, reference_id: str) -> str:
    """Return the persisted role of one acquisition product."""
    return "reference" if date_id == reference_id else "secondary"


def _require_basename(value: object, field: str) -> str:
    """Validate a generated filename component before joining it to a root."""
    return require_basename(value, f"scene {field}")


def _coerce_absolute_burst_id(value: object) -> int | None:
    """Return a persisted official burst ID, or None when the field is absent."""
    if value is None:
        return None
    if isinstance(value, bool):
        reject_invalid_state("faninsar:absolute_burst_id must be an integer")
    try:
        return int(value)
    except (TypeError, ValueError):
        reject_invalid_state("faninsar:absolute_burst_id must be an integer")


@dataclass(frozen=True, slots=True)
class SceneUnit:
    """One Reference-grid aligned SLC unit (burst or tile) of one acquisition."""

    tag: str
    payload_path: Path
    shape: tuple[int, int]
    row_origin: int
    col_origin: int
    scientific_lineage: tuple[dict[str, str], ...] = ()
    phase_state: dict[str, object] | None = None
    phase_screen_path: Path | None = None
    burst_id: str | None = None
    valid_mask_path: Path | None = None
    absolute_burst_id: int | None = None

    def __post_init__(self) -> None:
        """Validate the unit's bounded shape."""
        if (
            not self.tag
            or len(self.shape) != 2
            or any(size <= 0 for size in self.shape)
        ):
            reject_invalid_state("scene unit has an invalid tag or shape")


@dataclass(frozen=True, slots=True)
class CoregisteredSceneStore:
    """One committed scene product: an acquisition on the Reference grid.

    The Stack Reference is one product (``faninsar:role == "reference"``);
    every other acquisition is one secondary product that binds the
    Reference ``write_id`` it was aligned against.
    """

    root: Path
    date_id: str
    reference_id: str
    domain: str
    units: tuple[SceneUnit, ...]
    write_id: str
    grid_shape: tuple[int, int]
    wavelength_m: float | None
    grid_identity: str
    crs: str | None = None
    transform: tuple[float, ...] | None = None
    flatten_stage: str = "coregistration"
    representation: str = "burst"
    layout_id: str = ""
    inputs: dict[str, str] = field(default_factory=dict)
    properties: dict[str, object] = field(default_factory=dict, repr=False)
    _session: GeocodeSession | None = field(default=None, repr=False, compare=False)
    _upstream: tuple[Product, ...] = field(default=(), repr=False, compare=False)

    @property
    def layers(self) -> SceneLayers:
        """Return the lazy raster-layer view over this scene's units.

        The view is bound to the Stack session when the store was obtained
        through :attr:`Stack.scenes`; a store opened directly has
        ``_session=None`` and its ``.geocode()`` reports the standard
        "not bound to a Stack session" error.
        """
        return SceneLayers(
            self,
            _session=self._session,
            _upstream=self._upstream,
        )

    def to_cog(
        self,
        path: str | Path | None = None,
        *,
        layers: str | Sequence[str] = "slc",
        mask: np.ndarray | None = None,
        overwrite: bool = False,
    ) -> CogExportReport:
        """Export layers of this scene product through its read view.

        This is a delegate only: selection and export semantics live on
        :class:`SceneLayers`, so a store and its view cannot drift apart.

        Parameters
        ----------
        path : str or pathlib.Path, optional
            Exact file for one layer, export root directory, or ``None``.
        layers : str or sequence of str, optional
            Layer name(s) to export.
        mask : numpy.ndarray, optional
            Additional boolean exclusion.
        overwrite : bool, optional
            Replace existing regular-file targets.

        Returns
        -------
        faninsar.io.cog.CogExportReport
            Report from the bound read view.

        """
        return self.layers.to_cog(
            path=path,
            layers=layers,
            mask=mask,
            overwrite=overwrite,
        )

    def union_origin(self) -> tuple[int, int]:
        """Return the ``(row, col)`` offset of this inventory's union box."""
        if not self.units:
            return (0, 0)
        row = min(unit.row_origin for unit in self.units)
        col = min(unit.col_origin for unit in self.units)
        return (row, col)

    def union_extent(self) -> tuple[int, int]:
        """Return the ``(rows, cols)`` of this inventory's union box."""
        if not self.units:
            return self.grid_shape
        row0, col0 = self.union_origin()
        row1 = max(unit.row_origin + unit.shape[0] for unit in self.units)
        col1 = max(unit.col_origin + unit.shape[1] for unit in self.units)
        return (row1 - row0, col1 - col0)

    def mosaic_slc(self, *, full: bool = False) -> np.ndarray:
        """Mosaic the committed units' SLC payloads onto one frame.

        Units composite in ``SceneUnit`` order: a later unit overwrites an
        earlier one only on samples where the earlier is invalid
        (``not valid_samples``), so a valid edge sample keeps the first
        committed value. ``full=True`` writes onto the common grid; the
        default ``False`` writes onto the inventory's union bounding box.

        The store is the complete committed acquisition, so this always
        composites every unit the product declares. A narrower frame is a
        read view concern: narrow :attr:`layers` instead.
        """
        shape = self.grid_shape if full else self.union_extent()
        origin = (0, 0) if full else self.union_origin()
        out = np.full(shape, np.nan + 1j * np.nan, dtype=np.complex64)
        for unit in self.units:
            payload, _ = self.read(unit.tag)
            r0 = unit.row_origin - origin[0]
            c0 = unit.col_origin - origin[1]
            win = out[r0 : r0 + unit.shape[0], c0 : c0 + unit.shape[1]]
            invalid = ~valid_samples(win)
            win[invalid] = payload[invalid]
        return out

    @property
    def manifest_digest(self) -> str:
        """Return the commit identity used by downstream lineage records."""
        return self.write_id

    @classmethod
    def open(cls, root: str | Path) -> CoregisteredSceneStore:
        """Open one committed scene product.

        Parameters
        ----------
        root : path-like
            Scene product directory containing ``item.json``.

        Returns
        -------
        CoregisteredSceneStore
            Read-only view of the product metadata.

        Raises
        ------
        InvalidProcessingStateError
            If the directory is not a committed scene product or its metadata
            is inconsistent.

        """
        product = open_product(root, kind=SCENE_KIND)
        properties = dict(product.properties)
        if properties.get(STORAGE_PROFILE_KEY) != STORAGE_PROFILE:
            reject_invalid_state(
                "scene product lacks the explicit-mask-v1 storage profile; "
                "recoregister with overwrite=True to regenerate authoritative support"
            )
        date_id = str(properties["faninsar:date"])
        reference_id = str(properties["faninsar:reference"])
        role = properties.get("faninsar:role")
        if role != _scene_role(date_id, reference_id):
            reject_invalid_state("scene product role does not match its date")
        domain = properties.get("faninsar:domain")
        if domain not in {"radar", "geo"}:
            reject_invalid_state("scene product domain is invalid")
        raw_shape = properties.get("faninsar:shape")
        if not isinstance(raw_shape, list) or len(raw_shape) != 2:
            reject_invalid_state("scene product grid shape is invalid")
        grid_shape = (int(raw_shape[0]), int(raw_shape[1]))
        units: list[SceneUnit] = []
        for name, asset in sorted(product.assets.items()):
            if asset.get("faninsar:role") != "slc":
                continue
            phase_name = asset.get("faninsar:phase_screen")
            raw_burst_id = asset.get("faninsar:burst_id")
            burst_id = (
                require_basename(raw_burst_id, "scene burst_id")
                if raw_burst_id is not None
                else None
            )
            absolute_burst_id = _coerce_absolute_burst_id(
                asset.get("faninsar:absolute_burst_id")
            )
            valid_name = f"{name}.valid"
            valid_asset = product.assets.get(valid_name)
            if (
                not isinstance(valid_asset, dict)
                or valid_asset.get("faninsar:role") != "valid_mask"
            ):
                reject_invalid_state(
                    f"scene unit {name!r} lacks authoritative valid_mask; "
                    "recoregister with overwrite=True"
                )
            unit = SceneUnit(
                tag=str(name),
                payload_path=product.asset_path(name),
                shape=(int(asset["faninsar:rows"]), int(asset["faninsar:cols"])),
                row_origin=int(asset["faninsar:row_origin"]),
                col_origin=int(asset["faninsar:col_origin"]),
                scientific_lineage=tuple(
                    item
                    for item in asset.get("faninsar:lineage", [])
                    if isinstance(item, dict)
                ),
                phase_state=(
                    dict(asset["faninsar:phase_state"])
                    if isinstance(asset.get("faninsar:phase_state"), dict)
                    else None
                ),
                phase_screen_path=(
                    product.asset_path(str(phase_name)) if phase_name else None
                ),
                burst_id=burst_id,
                valid_mask_path=product.asset_path(valid_name),
                absolute_burst_id=absolute_burst_id,
            )
            if (
                unit.row_origin < 0
                or unit.col_origin < 0
                or unit.row_origin + unit.shape[0] > grid_shape[0]
                or unit.col_origin + unit.shape[1] > grid_shape[1]
            ):
                reject_invalid_state("scene unit lies outside the declared common grid")
            units.append(unit)
        if not units:
            reject_invalid_state("scene product has no units")
        flatten_stage = str(properties.get("faninsar:flatten_stage", "coregistration"))
        if flatten_stage not in {"coregistration", "interferogram"}:
            reject_invalid_state("scene product flatten_stage is unsupported")
        representation = str(properties.get("faninsar:representation", "burst"))
        if representation not in {"burst", "merged"}:
            reject_invalid_state("scene representation must be burst or merged")
        layout_id = str(
            properties.get("faninsar:layout_id") or product.inputs.get("layout") or ""
        )
        raw_wavelength = properties.get("faninsar:wavelength_m")
        wavelength_m = None if raw_wavelength is None else float(raw_wavelength)
        _, _, grid_identity, crs, transform = validate_spatial_metadata(
            domain,
            grid_shape,
            str(properties.get("faninsar:grid_identity")),
            crs=properties.get("proj:code"),
            transform=properties.get("proj:transform"),
        )
        return cls(
            root=Path(root),
            date_id=date_id,
            reference_id=reference_id,
            domain=domain,
            units=tuple(units),
            write_id=product.write_id,
            grid_shape=grid_shape,
            wavelength_m=wavelength_m,
            grid_identity=grid_identity,
            crs=crs,
            transform=transform,
            flatten_stage=flatten_stage,
            representation=representation,
            layout_id=layout_id,
            inputs=product.inputs,
            properties=properties,
        )

    @property
    def role(self) -> str:
        """Return ``"reference"`` for the Reference product, else ``"secondary"``."""
        return _scene_role(self.date_id, self.reference_id)

    @property
    def is_reference(self) -> bool:
        """Return whether this product holds the Stack Reference acquisition."""
        return self.date_id == self.reference_id

    @property
    def baseline(self) -> dict[str, float]:
        """Return the scene's baseline relative to the Stack Reference.

        Reads the persisted ``faninsar:baseline_parallel_m`` and
        ``faninsar:baseline_perpendicular_m`` product properties written at
        coregistration (signed perpendicular, metres). The Reference is its
        own baseline origin, so a product with ``is_reference`` and absent
        fields reads ``0.0``; a secondary committed before the fields existed
        reads ``NaN``. Only real ``int``/``float`` values are accepted —
        ``bool``, strings, and other types read as ``NaN``/``0.0`` under the
        same absent-field rules.

        Returns
        -------
        dict
            ``{"parallel_m": float, "perpendicular_m": float}``.

        """
        fallback = 0.0 if self.is_reference else float("nan")
        parallel = self.properties.get("faninsar:baseline_parallel_m")
        perpendicular = self.properties.get("faninsar:baseline_perpendicular_m")
        return {
            "parallel_m": (
                float(parallel)
                if isinstance(parallel, int | float) and not isinstance(parallel, bool)
                else fallback
            ),
            "perpendicular_m": (
                float(perpendicular)
                if isinstance(perpendicular, int | float)
                and not isinstance(perpendicular, bool)
                else fallback
            ),
        }

    @property
    def footprint(self) -> gpd.GeoDataFrame:
        """Load the scene's burst-footprint GeoJSON as a GeoDataFrame.

        The Reference scene persists one ``footprint.geojson`` asset (EPSG:4326
        polygons with ``tag``, ``burst_id``, and ``absolute_burst_id``).
        Secondary scenes, and a Reference without the asset, return an empty
        frame with those columns.
        """
        import geopandas as gpd

        columns = ["tag", "burst_id", "absolute_burst_id", "geometry"]
        empty = gpd.GeoDataFrame(columns=columns, geometry="geometry", crs="EPSG:4326")
        product = open_product(self.root, kind=SCENE_KIND)
        if SCENE_FOOTPRINT_ASSET not in product.assets:
            return empty
        gdf = gpd.read_file(product.asset_path(SCENE_FOOTPRINT_ASSET))
        if gdf.empty:
            return empty
        if gdf.crs is None:
            gdf = gdf.set_crs("EPSG:4326")
        return gdf

    def __repr__(self) -> str:
        """Return a concise one-line scene-product summary."""
        return (
            f"CoregisteredSceneStore(date={self.date_id!r}, role={self.role!r}, "
            f"units={len(self.units)}, shape={self.grid_shape}, "
            f"domain={self.domain!r})"
        )

    @property
    def radar_geometry(self) -> dict[str, object] | None:
        """Return the persisted Reference frame geometry record, if any."""
        value = self.properties.get("faninsar:radar_geometry")
        return dict(value) if isinstance(value, dict) else None

    def stale_inputs(self, current: Mapping[str, object]) -> list[str]:
        """Return the bound upstream names whose ``write_id`` changed.

        Parameters
        ----------
        current : mapping
            Current upstream products or write ids by binding name.

        """
        stale = []
        for name, write_id in sorted(self.inputs.items()):
            upstream = current.get(name)
            upstream_id = getattr(upstream, "write_id", upstream)
            if upstream_id != write_id:
                stale.append(name)
        return stale

    def read_phase_screen(
        self, tag: str, window: tuple[int, int, int, int] | None = None
    ) -> np.ndarray | None:
        """Read one persisted range-offset phase screen, if present.

        ``window`` is local to the unit payload, matching :meth:`read`.
        """
        unit = self.unit_map().get(tag)
        if unit is None:
            reject_invalid_state(f"scene unit {tag!r} is not in the product")
        if unit.phase_screen_path is None:
            return None
        product = self._current_product()
        phase_name = f"{tag}.phase"
        screen = product.read(phase_name, window=window)
        expected = _payload_window_shape(unit.shape, window)
        if screen.shape != expected or screen.dtype != np.float32:
            reject_invalid_state(f"scene phase screen shape mismatch for {tag!r}")
        return np.asarray(screen, dtype=np.float32)

    def read_valid_mask(
        self, tag: str, window: tuple[int, int, int, int] | None = None
    ) -> np.ndarray | None:
        """Read one unit's explicit boolean support, if persisted.

        Native scene products always carry this profile-owned support plane.
        """
        unit = self.unit_map().get(tag)
        if unit is None:
            reject_invalid_state(f"scene unit {tag!r} is not in the product")
        if unit.valid_mask_path is None:
            reject_invalid_state(
                f"scene unit {tag!r} lacks authoritative valid_mask; "
                "recoregister with overwrite=True"
            )
        mask = self._current_product().read(f"{tag}.valid", window=window)
        expected = _payload_window_shape(unit.shape, window)
        if mask.shape != expected or mask.dtype != np.bool_:
            reject_invalid_state(f"scene valid_mask shape mismatch for {tag!r}")
        return np.asarray(mask, dtype=bool)

    def unit_map(self) -> dict[str, SceneUnit]:
        """Return units keyed by their stable burst tag."""
        return {unit.tag: unit for unit in self.units}

    def read(
        self, tag: str, window: tuple[int, int, int, int] | None = None
    ) -> tuple[np.ndarray, SceneUnit]:
        """Read one unit payload and validate its shape and dtype.

        Parameters
        ----------
        tag : str
            Stable unit identifier within the product.
        window : tuple of int, optional
            Local half-open ``(r0, r1, c0, c1)`` in the unit payload. Placement
            on the parent grid remains on the returned :class:`SceneUnit`.

        Returns
        -------
        tuple[numpy.ndarray, SceneUnit]
            The complex64 SLC payload of this acquisition and its unit record.

        Raises
        ------
        InvalidProcessingStateError
            If the unit is unknown or its shape or dtype differs from the item.

        """
        unit = self.unit_map().get(tag)
        if unit is None:
            reject_invalid_state(f"scene unit {tag!r} is not in the product")
        payload = self._current_product().read(tag, window=window)
        expected = _payload_window_shape(unit.shape, window)
        if payload.shape != expected:
            reject_invalid_state(f"scene unit {tag!r} shape mismatch")
        if payload.dtype != np.complex64:
            reject_invalid_state(f"scene unit {tag!r} dtype mismatch")
        return payload, unit

    def _current_product(self) -> Product:
        """Open this store's still-current product before reading an asset."""
        product = open_product(self.root, kind=SCENE_KIND)
        if product.write_id != self.write_id:
            reject_invalid_state(
                "scene product was replaced while reading; reopen it before reading "
                "assets"
            )
        return product


@dataclass(slots=True)
class _PendingUnit:
    """One staged unit awaiting product commit."""

    tag: str
    rows: int
    cols: int
    row_origin: int
    col_origin: int
    lineage: list[dict[str, str]]
    phase_state: dict[str, object] | None
    phase_screen: bool
    slc_href: str
    phase_href: str
    valid_href: str
    burst_id: str | None = None
    valid_mask: bool = False
    absolute_burst_id: int | None = None


class SceneWriter:
    """Stage the units of one scene product and commit it once.

    Every unit of an acquisition is written into one staging directory; the
    product (one ``item.json``) is published by :meth:`commit`. A crash
    before commit leaves no scene product, so a partially coregistered date
    is never mistaken for a complete one.

    Parameters
    ----------
    root : path-like
        Final scene product directory, ``<work_dir>/coreg/<date>``.
    date_id, reference_id : str
        Acquisition and Stack Reference identifiers.
    domain : {"radar", "geo"}
        Coordinate domain.
    grid_shape : tuple[int, int]
        Common scene grid dimensions.
    wavelength_m : float, optional
        Radar wavelength in metres.
    grid_identity : str, optional
        Canonical grid SHA-256; required for geo, derived for radar.
    crs, transform : optional
        Geographic CRS and affine transform (geo only).
    mission : str, optional
        Mission registry key supplied by the mission-owned producer. Persisted
        so a reopened scene keeps its unit vocabulary without guessing it from
        tag spelling. Legacy products may omit it.
    overwrite : bool, optional
        Replace an existing product on commit.

    """

    def __init__(
        self,
        root: str | Path,
        *,
        date_id: str,
        reference_id: str,
        domain: str,
        grid_shape: tuple[int, int],
        wavelength_m: float | None = None,
        grid_identity: str | None = None,
        crs: object = None,
        transform: object = None,
        mission: str | None = None,
        overwrite: bool = False,
    ) -> None:
        """Validate the product header and open its staging directory."""
        if domain not in {"radar", "geo"}:
            reject_invalid_state("scene domain must be radar or geo")
        if domain == "geo" and grid_identity is None:
            reject_invalid_state(
                "Geo scene publication requires an explicit grid_identity"
            )
        if wavelength_m is not None and (
            not np.isfinite(wavelength_m) or wavelength_m <= 0.0
        ):
            reject_invalid_state("scene wavelength_m must be finite and positive")
        shape = (int(grid_shape[0]), int(grid_shape[1]))
        if any(size <= 0 for size in shape):
            reject_invalid_state("scene grid shape must be positive")
        identity = grid_identity or scene_grid_identity(domain, shape)
        _, _, identity, resolved_crs, resolved_transform = validate_spatial_metadata(
            domain, shape, identity, crs=crs, transform=transform
        )
        self.date_id = str(date_id)
        self.reference_id = str(reference_id)
        self.domain = domain
        self.grid_shape = shape
        self.wavelength_m = None if wavelength_m is None else float(wavelength_m)
        self.grid_identity = identity
        self.crs = resolved_crs
        self.transform = resolved_transform
        if mission is not None and (not isinstance(mission, str) or not mission):
            reject_invalid_state("scene mission must be a non-empty string")
        self.mission = mission
        self._writer = ProductWriter(root, kind=SCENE_KIND, overwrite=overwrite)
        self._units: dict[str, _PendingUnit] = {}

    @property
    def staging(self) -> Path:
        """Return the staging directory (for scratch files owned by the unit)."""
        return self._writer.staging

    def _unit_hrefs(self, tag: str) -> tuple[str, str, str]:
        """Return the canonical SLC, phase-screen, and support names of a unit."""
        token = date_token(date=self.date_id)
        return (
            zarr_name(
                label="slc",
                token=token,
                domain=self.domain,
                unit=tag,
            ),
            zarr_name(
                label="phase_screen",
                token=token,
                domain=self.domain,
                unit=tag,
            ),
            zarr_name(
                label="valid",
                token=token,
                domain=self.domain,
                unit=tag,
            ),
        )

    def add_unit(
        self,
        *,
        tag: str,
        payload: np.ndarray,
        row_origin: int,
        col_origin: int,
        scientific_lineage: Sequence[Mapping[str, str]] | None = None,
        phase_state: Mapping[str, object] | None = None,
        phase_screen: np.ndarray | None = None,
        valid_mask: np.ndarray | None = None,
        burst_id: str | None = None,
        absolute_burst_id: int | None = None,
    ) -> None:
        """Stage one aligned unit payload."""
        _require_basename(tag, "tag")
        if tag in self._units:
            reject_invalid_state(f"scene unit {tag!r} staged twice")
        if (
            payload.ndim != 2
            or any(size <= 0 for size in payload.shape)
            or payload.dtype != np.complex64
        ):
            reject_invalid_state("aligned scene payload must be a 2-D complex64 array")
        if (
            row_origin < 0
            or col_origin < 0
            or row_origin + payload.shape[0] > self.grid_shape[0]
            or col_origin + payload.shape[1] > self.grid_shape[1]
        ):
            reject_invalid_state("scene unit lies outside the declared common grid")
        if phase_screen is not None and (
            phase_screen.ndim != 2
            or phase_screen.shape != payload.shape
            or phase_screen.dtype != np.float32
            or not np.all(np.isfinite(phase_screen))
        ):
            reject_invalid_state("phase screen must be finite matching float32 array")
        _, support = prepare_raster(payload, valid_mask, name=f"scene unit {tag!r}")
        resolved_burst_id = (
            require_basename(burst_id, "scene burst_id")
            if burst_id is not None
            else None
        )
        resolved_absolute_burst_id = _coerce_absolute_burst_id(absolute_burst_id)
        slc_href, phase_href, valid_href = self._unit_hrefs(tag)
        if phase_screen is not None:
            write_zarr_array(self.staging / phase_href, phase_screen)
        # P0078 keeps unsupported SLC samples as complex NaN until its full
        # reader chain is independently qualified.  ``prepare_raster`` above
        # validates the support but its zero-filled payload is intentionally
        # not used for this role.
        prepared_payload = np.array(payload, copy=True)
        prepared_payload[~support] = np.complex64(np.nan + 1j * np.nan)
        write_zarr_array(self.staging / slc_href, prepared_payload)
        write_zarr_array(self.staging / valid_href, support)
        self._units[tag] = _PendingUnit(
            tag=tag,
            rows=int(payload.shape[0]),
            cols=int(payload.shape[1]),
            row_origin=int(row_origin),
            col_origin=int(col_origin),
            lineage=[dict(item) for item in (scientific_lineage or ())],
            phase_state=dict(phase_state) if phase_state is not None else None,
            phase_screen=phase_screen is not None,
            slc_href=slc_href,
            phase_href=phase_href,
            valid_href=valid_href,
            burst_id=resolved_burst_id,
            valid_mask=True,
            absolute_burst_id=resolved_absolute_burst_id,
        )

    def add_footprint(self, gdf: gpd.GeoDataFrame) -> None:
        """Stage one burst-footprint GeoJSON asset on this scene product.

        The Reference scene is the only writer today. An empty frame is a
        no-op so a Reference without XML footprints still commits.

        Parameters
        ----------
        gdf : geopandas.GeoDataFrame
            EPSG:4326 polygons with ``tag``, ``burst_id``, and
            ``absolute_burst_id`` columns.

        """
        if gdf.empty:
            return
        path = self.staging / SCENE_FOOTPRINT_HREF
        path.write_text(gdf.to_json())
        self._writer.add_asset(
            SCENE_FOOTPRINT_ASSET,
            SCENE_FOOTPRINT_HREF,
            **{"faninsar:role": "footprint"},
        )

    def commit(
        self,
        *,
        inputs: Mapping[str, object] | None = None,
        properties: Mapping[str, object] | None = None,
    ) -> CoregisteredSceneStore:
        """Publish the scene product and return it.

        Parameters
        ----------
        inputs : mapping, optional
            Upstream products or write ids (secondaries bind ``reference``
            and, when NESD constants were applied, ``misreg``).
        properties : mapping, optional
            Extra ``faninsar:`` properties (radar geometry, coregistration
            record).

        """
        if not self._units:
            self._writer.abort()
            reject_invalid_state("scene product has no units")
        stages = {
            str((unit.phase_state or {}).get("flatten_stage", "coregistration"))
            for unit in self._units.values()
        }
        if len(stages) != 1:
            self._writer.abort()
            reject_invalid_state("scene units mix flattening stages")
        flatten_stage = next(iter(stages))
        if flatten_stage not in {"coregistration", "interferogram"}:
            self._writer.abort()
            reject_invalid_state("scene flatten_stage is unsupported")
        extra_properties = dict(properties or {})
        representation = extra_properties.get("faninsar:representation", "burst")
        if representation not in {"burst", "merged"}:
            self._writer.abort()
            reject_invalid_state("scene representation must be burst or merged")
        for tag, unit in sorted(self._units.items()):
            fields: dict[str, object] = {
                "faninsar:role": "slc",
                "faninsar:rows": unit.rows,
                "faninsar:cols": unit.cols,
                "faninsar:row_origin": unit.row_origin,
                "faninsar:col_origin": unit.col_origin,
                "faninsar:lineage": unit.lineage,
                "faninsar:phase_state": unit.phase_state,
            }
            if unit.burst_id is not None:
                fields["faninsar:burst_id"] = unit.burst_id
            if unit.absolute_burst_id is not None:
                fields["faninsar:absolute_burst_id"] = int(unit.absolute_burst_id)
            if unit.phase_screen:
                fields["faninsar:phase_screen"] = f"{tag}.phase"
                self._writer.add_asset(
                    f"{tag}.phase",
                    unit.phase_href,
                    **{"faninsar:role": "phase"},
                )
            if unit.valid_mask:
                self._writer.add_asset(
                    f"{tag}.valid",
                    unit.valid_href,
                    **{"faninsar:role": "valid_mask"},
                )
            self._writer.add_asset(tag, unit.slc_href, **fields)
        header: dict[str, object] = {
            STORAGE_PROFILE_KEY: STORAGE_PROFILE,
            "faninsar:date": self.date_id,
            "faninsar:reference": self.reference_id,
            "faninsar:role": _scene_role(self.date_id, self.reference_id),
            "faninsar:domain": self.domain,
            "faninsar:shape": list(self.grid_shape),
            "faninsar:wavelength_m": self.wavelength_m,
            "faninsar:grid_identity": self.grid_identity,
            "faninsar:flatten_stage": flatten_stage,
            **extra_properties,
        }
        if self.mission is not None:
            header.setdefault("faninsar:mission", self.mission)
        if self.crs is not None:
            header["proj:code"] = self.crs
            header["proj:transform"] = list(self.transform or ())
        product = self._writer.commit(header, inputs=inputs)  # type: ignore[arg-type]
        return CoregisteredSceneStore.open(product.path)

    def abort(self) -> None:
        """Discard the staged product."""
        self._writer.abort()

    def __enter__(self) -> Self:
        """Return the writer."""
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        """Abort an uncommitted product when the block raised."""
        self._writer.__exit__(exc_type, exc, traceback)


def write_scene(
    root: str | Path,
    *,
    date_id: str,
    reference_id: str,
    domain: str,
    units: Sequence[Mapping[str, object]],
    grid_shape: tuple[int, int] | None = None,
    wavelength_m: float | None = None,
    grid_identity: str | None = None,
    crs: object = None,
    transform: object = None,
    mission: str | None = None,
    inputs: Mapping[str, object] | None = None,
    properties: Mapping[str, object] | None = None,
    overwrite: bool = False,
) -> CoregisteredSceneStore:
    """Write a complete scene product from in-memory units in one call.

    Parameters
    ----------
    root : path-like
        Final scene product directory.
    date_id, reference_id : str
        Acquisition and Stack Reference identifiers.
    domain : {"radar", "geo"}
        Coordinate domain.
    units : sequence of mapping
        Each mapping holds the :meth:`SceneWriter.add_unit` keyword arguments
        (``tag``, ``payload``, ``row_origin``, ``col_origin`` and optional
        lineage, phase state, and phase screen).
    grid_shape : tuple[int, int], optional
        Common grid; defaults to the union extent of the units.
    wavelength_m : float, optional
        Radar wavelength in metres.
    grid_identity : str, optional
        Canonical grid SHA-256 (required for geo).
    crs, transform : optional
        Geographic CRS and affine transform (geo only).
    mission : str, optional
        Mission registry key persisted with the new product.
    inputs : mapping, optional
        Upstream products or write ids.
    properties : mapping, optional
        Extra item properties.
    overwrite : bool, optional
        Replace an existing product.

    Returns
    -------
    CoregisteredSceneStore
        The committed scene product.

    """
    if grid_shape is None:
        grid_shape = (
            max(int(u["row_origin"]) + int(u["payload"].shape[0]) for u in units),  # type: ignore[union-attr]
            max(int(u["col_origin"]) + int(u["payload"].shape[1]) for u in units),  # type: ignore[union-attr]
        )
    with SceneWriter(
        root,
        date_id=date_id,
        reference_id=reference_id,
        domain=domain,
        grid_shape=grid_shape,
        wavelength_m=wavelength_m,
        grid_identity=grid_identity,
        crs=crs,
        transform=transform,
        mission=mission,
        overwrite=overwrite,
    ) as writer:
        for unit in units:
            writer.add_unit(**unit)  # type: ignore[arg-type]
        return writer.commit(inputs=inputs, properties=properties)


def validate_reference_binding(
    reference_store: CoregisteredSceneStore,
    secondary_store: CoregisteredSceneStore,
) -> None:
    """Validate that a secondary product was aligned against this Reference.

    Raises
    ------
    InvalidProcessingStateError
        If the products disagree on Reference, grid, domain, or unit
        placement, or the secondary binds another Reference ``write_id``.

    """
    if not reference_store.is_reference:
        reject_invalid_state("scene Reference binding requires a Reference product")
    if secondary_store.is_reference:
        reject_invalid_state("scene Reference binding requires a secondary product")
    _validate_store_compatibility(reference_store, secondary_store)
    if secondary_store.inputs.get("reference") != reference_store.write_id:
        reject_invalid_state(
            f"scene {secondary_store.date_id} was aligned against another "
            "Reference; recoregister it with overwrite=True"
        )
    reference_units = reference_store.unit_map()
    for tag, unit in secondary_store.unit_map().items():
        reference_unit = reference_units.get(tag)
        if reference_unit is None:
            reject_invalid_state(f"secondary scene unit {tag!r} has no Reference unit")
        if (
            unit.shape != reference_unit.shape
            or unit.row_origin != reference_unit.row_origin
            or unit.col_origin != reference_unit.col_origin
        ):
            reject_invalid_state(
                f"scene unit {tag!r} grid placement differs from the Reference"
            )


def _validate_store_compatibility(
    first: CoregisteredSceneStore,
    second: CoregisteredSceneStore,
) -> None:
    """Reject scene products that do not share one Reference grid."""
    if first.domain != second.domain:
        reject_invalid_state("scene artifact domains do not match")
    if first.reference_id != second.reference_id:
        reject_invalid_state("scene artifacts use different References")
    if first.grid_shape != second.grid_shape:
        reject_invalid_state("scene artifact common grid shapes do not match")
    if first.wavelength_m != second.wavelength_m:
        reject_invalid_state("scene artifact radar wavelengths do not match")
    if first.grid_identity != second.grid_identity:
        reject_invalid_state("scene artifact coordinate grids do not match")


def _payload_window_shape(
    shape: tuple[int, int],
    window: tuple[int, int, int, int] | None,
) -> tuple[int, int]:
    """Return the 2-D shape of a local payload window."""
    if window is None:
        return shape
    return (window[1] - window[0], window[3] - window[2])


def _tag_swath(tag: str) -> str:
    """Extract the stable swath component from a production burst tag."""
    parts = tag.split("_")
    if len(parts) == 2 and parts[1].startswith("b"):
        return parts[0]
    if len(parts) != 3 or not parts[0].startswith("f") or not parts[2].startswith("b"):
        reject_invalid_state(f"scene unit tag has no stable swath identity: {tag!r}")
    return parts[1]


NISAR_GEO_COVERAGE_POLICY = "reference_first_valid_row_major_v1"


def valid_samples(values: np.ndarray) -> np.ndarray:
    """Return the finite, non-zero support mask of one complex payload."""
    return np.isfinite(values.real) & np.isfinite(values.imag) & (np.abs(values) > 0)


def _pair_unit_support(
    primary_store: CoregisteredSceneStore,
    secondary_store: CoregisteredSceneStore,
    tag: str,
    shape: tuple[int, int],
) -> np.ndarray | None:
    """Return joint explicit support, or ``None`` when both units omit a mask."""
    primary_mask = primary_store.read_valid_mask(tag)
    secondary_mask = secondary_store.read_valid_mask(tag)
    if primary_mask is None and secondary_mask is None:
        return None
    support = np.ones(shape, dtype=bool)
    if primary_mask is not None:
        support &= primary_mask
    if secondary_mask is not None:
        support &= secondary_mask
    return support


def _requires_nisar_geo_ownership(store: CoregisteredSceneStore) -> bool:
    """Return whether a store carries tiled NISAR Geo ownership metadata."""
    if store.domain != "geo" or not any(
        unit.tag.startswith("NISAR_b") for unit in store.units
    ):
        return False
    policies = {(unit.phase_state or {}).get("coverage_policy") for unit in store.units}
    if policies == {None}:
        # Bounded single-window NISAR generations have no tiled ownership.
        return False
    if policies != {NISAR_GEO_COVERAGE_POLICY}:
        reject_invalid_state("NISAR Geo scene mixes ownership contracts")
    return True


def _validate_nisar_geo_ownership(
    store: CoregisteredSceneStore,
    payloads: Mapping[str, np.ndarray],
) -> None:
    """Validate deterministic, non-overlapping NISAR Geo tile ownership.

    Ownership is decided by the Reference alone: each Reference sample is
    owned by the first tile (in tag order) that covers it with valid data, and
    a secondary tile only carries samples its Reference tile owns. Both
    therefore satisfy the same non-overlap and declared-count invariants.
    """
    owned = np.zeros(store.grid_shape, dtype=bool)
    for unit in sorted(store.units, key=lambda item: item.tag):
        valid = valid_samples(payloads[unit.tag])
        declared_count = (unit.phase_state or {}).get("valid_pixels")
        if declared_count != int(np.sum(valid)):
            reject_invalid_state(
                f"NISAR Geo scene unit {unit.tag!r} coverage count differs"
            )
        row_slice = slice(unit.row_origin, unit.row_origin + unit.shape[0])
        col_slice = slice(unit.col_origin, unit.col_origin + unit.shape[1])
        if np.any(owned[row_slice, col_slice] & valid):
            reject_invalid_state("NISAR Geo scene tiles have overlapping ownership")
        owned[row_slice, col_slice] |= valid


def _validate_pair_binding(
    primary_store: CoregisteredSceneStore,
    secondary_store: CoregisteredSceneStore,
) -> list[str]:
    """Validate that two acquisition products share one Reference.

    Returns
    -------
    list[str]
        Sorted unit tags present in both products. A unit one date does not
        cover is left blank in the interferogram.

    """
    _validate_store_compatibility(primary_store, secondary_store)
    primary_units = primary_store.unit_map()
    secondary_units = secondary_store.unit_map()
    common = sorted(set(primary_units) & set(secondary_units))
    if not common:
        reject_invalid_state("scene products share no unit")
    for tag in common:
        primary_unit = primary_units[tag]
        secondary_unit = secondary_units[tag]
        if (
            primary_unit.shape != secondary_unit.shape
            or primary_unit.row_origin != secondary_unit.row_origin
            or primary_unit.col_origin != secondary_unit.col_origin
        ):
            reject_invalid_state(
                f"scene unit {tag!r} grid placement differs across dates"
            )
    bound = {
        store.write_id if store.is_reference else store.inputs.get("reference")
        for store in (primary_store, secondary_store)
    }
    if len(bound) != 1:
        reject_invalid_state(
            "scene products were aligned against different Reference products"
        )
    return common


def _phase_screen(
    store: CoregisteredSceneStore,
    tag: str,
    window: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Return one unit's range-offset phase screen, zero for the Reference."""
    unit = store.unit_map()[tag]
    screen = None if store.is_reference else store.read_phase_screen(tag, window=window)
    if screen is None:
        return np.zeros(_payload_window_shape(unit.shape, window), dtype=np.float32)
    return screen


def _unit_burst_id(unit: SceneUnit) -> str:
    """Return the physical burst identity, falling back to the unit tag."""
    return unit.burst_id or unit.tag


def _unit_parent_window(unit: SceneUnit) -> tuple[int, int, int, int]:
    """Return the unit's half-open window on the parent scene grid."""
    return (
        int(unit.row_origin),
        int(unit.row_origin + unit.shape[0]),
        int(unit.col_origin),
        int(unit.col_origin + unit.shape[1]),
    )


def _scene_merge_scope(store: CoregisteredSceneStore) -> MergeScope:
    """Build the merge identity from persisted scene metadata."""
    properties = store.properties
    track = properties.get("faninsar:track_id")
    channel = properties.get("faninsar:channel")
    polygon = properties.get("faninsar:polygon_identity")
    return MergeScope(
        domain=store.domain,  # type: ignore[arg-type]
        track_id=track if isinstance(track, str) and track else "stack",
        channel=channel if isinstance(channel, str) and channel else "slc",
        reference_id=store.reference_id,
        grid_identity=store.grid_identity,
        polygon_identity=(polygon if isinstance(polygon, str) and polygon else "none"),
    )


def _scene_units_overlap(units: Sequence[SceneUnit]) -> bool:
    """Return whether any two scene units share a parent-grid window."""
    ordered = tuple(units)
    for index, left in enumerate(ordered):
        left_window = _unit_parent_window(left)
        for right in ordered[index + 1 :]:
            if intersect_windows(left_window, _unit_parent_window(right)) is not None:
                return True
    return False


def scene_units_overlap(store: CoregisteredSceneStore) -> bool:
    """Return whether any two units share qualified valid parent-grid samples.

    Rectangular unit windows may overlap while their qualified valid support
    remains disjoint, as with NISAR Geo tile extents. Only actual valid-sample
    overlap requires a committed physical merge_layout.

    Parameters
    ----------
    store : CoregisteredSceneStore
        Scene product to inspect.

    Returns
    -------
    bool
        ``True`` when any pair of units has overlapping qualified support.

    """
    if not _scene_units_overlap(store.units):
        return False
    ordered = tuple(store.units)
    for index, left in enumerate(ordered):
        left_window = _unit_parent_window(left)
        for right in ordered[index + 1 :]:
            overlap = intersect_windows(left_window, _unit_parent_window(right))
            if overlap is None:
                continue
            if _units_share_valid_support(store, left, right, overlap):
                return True
    return False


def _crop_merge_layout(
    layout: MergeLayoutWindow, window: tuple[int, int, int, int]
) -> MergeLayoutWindow | None:
    """Return ``layout`` restricted to ``window``, or ``None`` if empty."""
    overlap = intersect_windows(layout.window, _as_merge_window(window))
    if overlap is None:
        return None
    rows, cols = window_slices(layout.window, overlap)
    support = np.asarray(layout.scientific_support[rows, cols], dtype=bool)
    if not np.any(support):
        return None
    return MergeLayoutWindow(
        scope=layout.scope,
        window=overlap,
        source_ids=layout.source_ids,
        owner=np.asarray(layout.owner[rows, cols]),
        scientific_support=support,
        seams=layout.seams,
        source_windows=layout.source_windows,
    )


def _complete_look_indices(
    native_window: tuple[int, int, int, int],
    multilook: Look | tuple[int, int],
) -> tuple[int, int, int, int]:
    """Return ``(first_i, last_i, first_j, last_j)`` complete global looks."""
    rg_looks, az_looks = coerce_looks(multilook)
    row0, row1, col0, col1 = native_window
    return (
        (row0 + az_looks - 1) // az_looks,
        row1 // az_looks,
        (col0 + rg_looks - 1) // rg_looks,
        col1 // rg_looks,
    )


def _local_read_window(
    unit: SceneUnit, parent_window: tuple[int, int, int, int]
) -> tuple[int, int, int, int] | None:
    """Return the unit-local window covering ``parent_window``, if any."""
    overlap = intersect_windows(_unit_parent_window(unit), parent_window)
    if overlap is None:
        return None
    return (
        overlap[0] - unit.row_origin,
        overlap[1] - unit.row_origin,
        overlap[2] - unit.col_origin,
        overlap[3] - unit.col_origin,
    )


def _scene_parent_window(
    store: CoregisteredSceneStore,
) -> tuple[int, int, int, int]:
    """Return the full parent-grid window of one scene product."""
    return (
        0,
        int(store.grid_shape[0]),
        0,
        int(store.grid_shape[1]),
    )


def _as_merge_window(
    window: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Return ``window`` as Python ints for the merge-window contract."""
    return (int(window[0]), int(window[1]), int(window[2]), int(window[3]))


def _store_unit_support(
    store: CoregisteredSceneStore,
    tag: str,
    payload: np.ndarray,
    local_window: tuple[int, int, int, int] | None,
) -> np.ndarray:
    """Return explicit or inferred native support for one unit window."""
    mask = store.read_valid_mask(tag, window=local_window)
    finite = np.isfinite(payload.real) & np.isfinite(payload.imag)
    if mask is None:
        return np.asarray(valid_samples(payload) & finite, dtype=bool)
    return np.asarray(mask & finite, dtype=bool)


def _units_share_valid_support(
    store: CoregisteredSceneStore,
    left: SceneUnit,
    right: SceneUnit,
    overlap: tuple[int, int, int, int],
) -> bool:
    """Return whether two units both claim qualified support on ``overlap``."""
    left_local = _local_read_window(left, overlap)
    right_local = _local_read_window(right, overlap)
    if left_local is None or right_local is None:
        return False
    left_payload, _ = store.read(left.tag, window=left_local)
    right_payload, _ = store.read(right.tag, window=right_local)
    left_support = _store_unit_support(store, left.tag, left_payload, left_local)
    right_support = _store_unit_support(store, right.tag, right_payload, right_local)
    return bool(np.any(left_support & right_support))


def _read_unit_on_layout(
    store: CoregisteredSceneStore,
    unit: SceneUnit,
    layout_window: tuple[int, int, int, int],
) -> tuple[tuple[int, int, int, int], np.ndarray, np.ndarray] | None:
    """Read one unit's layout overlap as a window-local payload and mask."""
    local_window = _local_read_window(unit, layout_window)
    if local_window is None:
        return None
    overlap = intersect_windows(_unit_parent_window(unit), layout_window)
    if overlap is None:
        return None
    read_window = (
        None
        if local_window == (0, int(unit.shape[0]), 0, int(unit.shape[1]))
        else local_window
    )
    payload, _ = store.read(unit.tag, window=read_window)
    support = _store_unit_support(store, unit.tag, payload, read_window)
    return _as_merge_window(overlap), payload, support


def _expand_native_window(
    window: tuple[int, int, int, int],
    *,
    halo: tuple[int, int],
    clip: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Expand ``window`` by ``halo`` and clip it to ``clip``."""
    row0, row1, col0, col1 = window
    halo_az, halo_rg = halo
    expanded = (
        int(row0) - int(halo_az),
        int(row1) + int(halo_az),
        int(col0) - int(halo_rg),
        int(col1) + int(halo_rg),
    )
    overlap = intersect_windows(_as_merge_window(expanded), _as_merge_window(clip))
    if overlap is None:
        reject_invalid_state("native tile does not intersect the merge layout window")
    return overlap


def _validate_consumed_layout(
    layout: MergeLayoutWindow,
    store: CoregisteredSceneStore,
) -> None:
    """Reject a layout that does not belong to this scene grid."""
    if not isinstance(layout, MergeLayoutWindow):
        reject_invalid_state(
            "form_merged_scene_interferogram requires a MergeLayoutWindow"
        )
    if layout.scope.domain != store.domain:
        reject_invalid_state(
            "committed merge_layout domain does not match the scene product"
        )
    if layout.scope.grid_identity != store.grid_identity:
        reject_invalid_state(
            "committed merge_layout grid_identity does not match the scene product"
        )
    if layout.scope.reference_id != store.reference_id:
        reject_invalid_state(
            "committed merge_layout reference_id does not match the scene product"
        )


def _pair_burst_windows(
    primary_store: CoregisteredSceneStore,
    secondary_store: CoregisteredSceneStore,
    tags: Sequence[str],
    *,
    layout: MergeLayoutWindow,
    flatten_stage: str,
) -> list[BurstWindow]:
    """Read unit-local pair fields that intersect ``layout.window``."""
    source_ids = set(layout.source_ids)
    primary_units = primary_store.unit_map()
    products: list[BurstWindow] = []
    for tag in tags:
        unit = primary_units[tag]
        burst_id = _unit_burst_id(unit)
        if burst_id not in source_ids:
            continue
        local_window = _local_read_window(unit, layout.window)
        if local_window is None:
            continue
        read_window = (
            None
            if local_window == (0, int(unit.shape[0]), 0, int(unit.shape[1]))
            else local_window
        )
        primary, _ = primary_store.read(tag, window=read_window)
        secondary, _ = secondary_store.read(tag, window=read_window)
        if flatten_stage == "interferogram":
            screen = _phase_screen(
                secondary_store, tag, window=read_window
            ) - _phase_screen(primary_store, tag, window=read_window)
            secondary = secondary * np.exp(1j * screen)
        support = _unit_scientific_support(
            primary_store,
            secondary_store,
            tag,
            primary,
            secondary,
            read_window,
        )
        overlap = intersect_windows(_unit_parent_window(unit), layout.window)
        if overlap is None:
            continue
        products.append(
            BurstWindow(
                scope=layout.scope,
                burst_id=burst_id,
                acquisitions=(primary_store.date_id, secondary_store.date_id),
                write_ids=(primary_store.write_id, secondary_store.write_id),
                phase_convention="wrapped_primary_conj_secondary",
                window=_as_merge_window(overlap),
                complex=np.asarray(
                    primary * np.conjugate(secondary), dtype=np.complex64
                ),
                valid_mask=support,
                primary_power=np.asarray(
                    primary.real**2 + primary.imag**2, dtype=np.float32
                ),
                secondary_power=np.asarray(
                    secondary.real**2 + secondary.imag**2, dtype=np.float32
                ),
            )
        )
    return products


def build_scene_merge_layout(
    store: CoregisteredSceneStore,
    *,
    window: tuple[int, int, int, int] | None = None,
    seams: Sequence[MergeSeam] = (),
    owner: np.ndarray | None = None,
) -> MergeLayoutWindow:
    """Assemble a merge layout from scene support without inventing cuts.

    Overlapping qualified valid support requires caller-supplied physical
    ``seams`` or a finished ``owner`` raster. Overlapping unit windows with
    disjoint support remain unique coverage. This helper never infers
    midpoints from ROI-cropped ``row_origin``/``shape``.
    ``scope.reference_id`` is the acquisition key and is not a product write
    id.

    Parameters
    ----------
    store : CoregisteredSceneStore
        Typically the Stack Reference scene.
    window : tuple of int, optional
        Layout window. Default is the full parent scene grid.
    seams : sequence of MergeSeam, optional
        Physical cuts from mission parent geometry. Required when units'
        qualified valid support overlaps and ``owner`` is omitted.
    owner : numpy.ndarray, optional
        Finished preferred-owner labels on ``window``.

    Returns
    -------
    MergeLayoutWindow
        Owner map for :func:`~faninsar.processing.mosaicking.merge_bursts`.

    Raises
    ------
    InvalidProcessingStateError
        If no unit intersects the window, or overlapping qualified valid
        support is supplied without physical seams or an owner raster.

    """
    layout_window = (
        _as_merge_window(window) if window is not None else _scene_parent_window(store)
    )
    if scene_units_overlap(store) and not seams and owner is None:
        reject_invalid_state(
            "overlapping scene units require a committed physical merge_layout; "
            "do not infer seams from ROI-cropped origins"
        )
    sources: list[LayoutSourceWindow] = []
    for unit in store.units:
        loaded = _read_unit_on_layout(store, unit, layout_window)
        if loaded is None:
            continue
        overlap, _, support = loaded
        sources.append(
            LayoutSourceWindow(
                burst_id=_unit_burst_id(unit),
                window=overlap,
                scientific_support=support,
                swath=_tag_swath(unit.tag),
            )
        )
    if not sources:
        reject_invalid_state("scene product has no unit inside the merge window")
    return build_merge_layout(
        sources,
        scope=_scene_merge_scope(store),
        seams=seams,
        owner=owner,
        window=layout_window,
    )


def merge_scene_slc(
    store: CoregisteredSceneStore,
    *,
    layout: MergeLayoutWindow,
) -> MergedWindow:
    """Select one scene's burst SLCs onto ``layout`` with the midpoint kernel.

    Parameters
    ----------
    store : CoregisteredSceneStore
        Burst scene product to select from. Inputs remain unmodified.
    layout : MergeLayoutWindow
        Preferred-owner map, typically from the Reference scene.

    Returns
    -------
    MergedWindow
        Layout-window SLC samples and explicit support.

    Raises
    ------
    InvalidProcessingStateError
        If the scene has no burst that intersects the layout.

    """
    source_ids = set(layout.source_ids)
    products: list[BurstWindow] = []
    for unit in store.units:
        burst_id = _unit_burst_id(unit)
        if burst_id not in source_ids:
            continue
        loaded = _read_unit_on_layout(store, unit, layout.window)
        if loaded is None:
            continue
        overlap, payload, support = loaded
        products.append(
            BurstWindow(
                scope=layout.scope,
                burst_id=burst_id,
                acquisitions=(store.date_id,),
                write_ids=(store.write_id,),
                phase_convention="slc",
                window=overlap,
                complex=np.asarray(payload, dtype=np.complex64),
                valid_mask=support,
            )
        )
    if not products:
        reject_invalid_state("scene product has no burst window on the merge layout")
    return merge_bursts(products, layout=layout)


def _unit_scientific_support(
    primary_store: CoregisteredSceneStore,
    secondary_store: CoregisteredSceneStore,
    tag: str,
    primary: np.ndarray,
    secondary: np.ndarray,
    local_window: tuple[int, int, int, int] | None,
) -> np.ndarray:
    """Return explicit or inferred native support for one unit window."""
    primary_mask = primary_store.read_valid_mask(tag, window=local_window)
    secondary_mask = secondary_store.read_valid_mask(tag, window=local_window)
    if primary_mask is None and secondary_mask is None:
        support = valid_samples(primary) & valid_samples(secondary)
    else:
        support = np.ones(primary.shape, dtype=bool)
        if primary_mask is not None:
            support &= primary_mask
        if secondary_mask is not None:
            support &= secondary_mask
    finite = (
        np.isfinite(primary.real)
        & np.isfinite(primary.imag)
        & np.isfinite(secondary.real)
        & np.isfinite(secondary.imag)
    )
    return np.asarray(support & finite, dtype=bool)


def _finish_looked_interferogram(
    product: InterferogramProduct,
    *,
    goldstein_alpha: float,
    device: str,
    dask_client: object | None,
    phase_filter: PhaseFilter | None,
) -> InterferogramProduct:
    """Apply the runtime filter to an already-looked selected-field product."""
    if phase_filter is not None:
        import torch

        filter_device = device
        if filter_device in {"", "auto"}:
            filter_device = "cuda" if torch.cuda.is_available() else "cpu"
        tensor = torch.as_tensor(product.complex, device=filter_device)
        filter_support = torch.as_tensor(
            product.valid_mask, dtype=torch.bool, device=filter_device
        )
        filtered = _apply_phase_filter_contract(phase_filter, tensor, filter_support)
        result_ifg = filtered.interferogram.detach().cpu().numpy()
        result_mask = filtered.valid_mask.detach().cpu().numpy()
        result_ifg[~result_mask] = np.nan + 1j * np.nan
        coherence = np.asarray(product.coherence, dtype=np.float32)
        coherence[~result_mask] = np.nan
        wrapped = np.angle(result_ifg).astype(np.float32)
        wrapped[~result_mask] = np.nan
        return InterferogramProduct(
            complex=result_ifg,
            coherence=coherence,
            wrapped_phase=wrapped,
            amplitude=np.abs(result_ifg).astype(np.float32),
            valid_mask=result_mask,
        )
    if goldstein_alpha <= 0.0:
        return product
    from faninsar.processing.runtime.dask_gpu import should_accelerate

    if (dask_client is not None or device.lower() == "cuda") and should_accelerate(
        device, dask_client, kernel="goldstein_filter"
    ):
        from faninsar.processing.runtime.dask_gpu import run_goldstein_filter

        filtered = run_goldstein_filter(
            product.complex,
            alpha=goldstein_alpha,
            window=32,
            device=device,
            client=dask_client,
        )
    else:
        filtered = goldstein_filter(product.complex, alpha=goldstein_alpha)
    support = np.asarray(product.valid_mask, dtype=bool)
    filtered = np.asarray(filtered)
    filtered[~support] = np.nan + 1j * np.nan
    coherence = np.asarray(product.coherence, dtype=np.float32)
    wrapped = np.angle(filtered).astype(np.float32)
    wrapped[~support] = np.nan
    return InterferogramProduct(
        complex=filtered,
        coherence=coherence,
        wrapped_phase=wrapped,
        amplitude=np.abs(filtered).astype(np.float32),
        valid_mask=support,
    )


def validate_scene_ownership(store: CoregisteredSceneStore) -> None:
    """Validate tiled NISAR Geo ownership of one store, if it declares any.

    Parameters
    ----------
    store : CoregisteredSceneStore
        Acquisition store to validate.

    Raises
    ------
    InvalidProcessingStateError
        If tiles overlap or their declared coverage counts differ.

    """
    if _requires_nisar_geo_ownership(store):
        _validate_nisar_geo_ownership(
            store,
            {tag: store.read(tag)[0] for tag in sorted(store.unit_map())},
        )


def _form_unit_pair_interferogram(
    primary: np.ndarray,
    secondary: np.ndarray,
    *,
    support: np.ndarray | None,
    flatten_screen: np.ndarray | None,
    multilook: Look | tuple[int, int],
    goldstein_alpha: float,
    device: str,
    dask_client: object | None,
    coherence_window: tuple[int, int] | None,
    phase_filter: PhaseFilter | None,
) -> InterferogramProduct:
    """Form one unit-local interferogram through the Pair kernel."""
    multilook = coerce_looks(multilook)
    if support is not None:
        primary = primary.copy()
        secondary = secondary.copy()
        invalid = ~support
        primary[invalid] = np.nan + 1j * np.nan
        secondary[invalid] = np.nan + 1j * np.nan
    if flatten_screen is not None:
        # Multiplying the secondary by exp(+j screen) makes the resulting
        # native IFG carry the required exp(-j screen) before multilooking.
        secondary = secondary * np.exp(1j * flatten_screen)
    product = form_interferogram(
        primary,
        secondary,
        multilook=multilook,
        coherence_window=coherence_window,
    )
    if phase_filter is not None:
        import torch

        filter_device = device
        if filter_device in {"", "auto"}:
            filter_device = "cuda" if torch.cuda.is_available() else "cpu"
        tensor = torch.as_tensor(product.complex, device=filter_device)
        filter_support = torch.as_tensor(
            product.valid_mask, dtype=torch.bool, device=filter_device
        )
        filtered = _apply_phase_filter_contract(phase_filter, tensor, filter_support)
        result_ifg = filtered.interferogram.detach().cpu().numpy()
        result_mask = filtered.valid_mask.detach().cpu().numpy()
        result_ifg[~result_mask] = np.nan + 1j * np.nan
        _, result_coh, result_phase = mask_invalid_looks(result_ifg, product.coherence)
        assert result_coh is not None
        return InterferogramProduct(
            complex=result_ifg,
            coherence=result_coh,
            wrapped_phase=result_phase,
            amplitude=np.abs(result_ifg).astype(np.float32),
            valid_mask=result_mask,
        )
    if goldstein_alpha <= 0.0:
        return product
    from faninsar.processing.runtime.dask_gpu import should_accelerate

    if (dask_client is not None or device.lower() == "cuda") and should_accelerate(
        device, dask_client, kernel="goldstein_filter"
    ):
        from faninsar.processing.runtime.dask_gpu import run_goldstein_filter

        filtered = run_goldstein_filter(
            product.complex,
            alpha=goldstein_alpha,
            window=32,
            device=device,
            client=dask_client,
        )
    else:
        filtered = goldstein_filter(product.complex, alpha=goldstein_alpha)
    filtered, coherence, wrapped = mask_invalid_looks(filtered, product.coherence)
    assert coherence is not None
    return InterferogramProduct(
        complex=filtered,
        coherence=coherence,
        wrapped_phase=wrapped,
        amplitude=np.abs(filtered).astype(np.float32),
    )


def form_merged_scene_interferogram(
    primary_store: CoregisteredSceneStore,
    secondary_store: CoregisteredSceneStore,
    *,
    multilook: Look | tuple[int, int] = (1, 1),
    goldstein_alpha: float = 0.0,
    device: str = "auto",
    dask_client: object | None = None,
    flatten_stage: str = "coregistration",
    coherence_window: tuple[int, int] | None = None,
    phase_filter: PhaseFilter | None = None,
    layout: MergeLayoutWindow | None = None,
    native_tile: int = 512,
) -> InterferogramProduct:
    """Form one looked IFG from selected native pair fields.

    Native per-burst cross-products and endpoint powers are selected with
    :func:`~faninsar.processing.mosaicking.merge_bursts` on the committed
    Reference :class:`~faninsar.processing.mosaicking.windows.MergeLayoutWindow`,
    then looked by
    :func:`~faninsar.processing.interferometry.pair.form_interferogram_from_fields`.
    Overlapping coverage requires that layout (or explicit seams when building
    a generic non-production helper). This function never infers physical cuts
    from ROI-cropped ``row_origin``/``shape``. Bounded native tiles cover
    complete looks plus the coherence halo; the returned object is the assembled
    looked interferogram. Explicit ``valid_mask`` assets keep supported
    zero-amplitude samples, including two-sample cancellation looks.

    Parameters
    ----------
    primary_store, secondary_store : CoregisteredSceneStore
        Persisted acquisition stores of the pair's primary and secondary
        dates. Either may be the single Stack Reference store; both must be
        bound to the same Reference payloads.
    multilook : Look or tuple of int, optional
        Range and azimuth boxcar look factors aligned to global origins.
    goldstein_alpha : float, optional
        Goldstein filter exponent. Zero disables filtering.
    flatten_stage : {"coregistration", "interferogram"}, optional
        Stage at which the NISAR range-offset phase screen is applied.
    device : str, optional
        Numerical device policy for the qualified Goldstein stage.
    dask_client : object, optional
        Explicitly trusted Dask client for qualified remote Goldstein work.
    coherence_window : tuple[int, int] or None, optional
        Coherence MLE support passed to the pair kernel. ``None`` computes
        direct MLE in each multilook block.
    phase_filter : PhaseFilter or None, optional
        Runtime filter applied after the assembled looked interferogram.
        ``None`` leaves the multilooked complex interferogram unchanged.
    layout : MergeLayoutWindow, optional
        Committed Reference owner map. ``None`` is allowed only for
        non-overlapping unique coverage (generic NISAR).
    native_tile : int, optional
        Maximum native pixel extent of one formation tile before the
        coherence halo. Default ``512``.

    Returns
    -------
    InterferogramProduct
        Looked interferogram covering the complete looks in ``layout.window``.

    """
    common = _validate_pair_binding(primary_store, secondary_store)
    if flatten_stage not in {"coregistration", "interferogram"}:
        reject_invalid_state("unsupported interferogram flattening stage")
    if (
        primary_store.flatten_stage != flatten_stage
        or secondary_store.flatten_stage != flatten_stage
    ):
        reject_invalid_state("scene artifacts mix flattening stages")
    validate_scene_ownership(primary_store)
    validate_scene_ownership(secondary_store)
    rg_looks, az_looks = coerce_looks(multilook)
    if (
        type(az_looks) is not int
        or type(rg_looks) is not int
        or az_looks < 1
        or rg_looks < 1
    ):
        reject_invalid_state("multilook factors must be >= 1")
    if type(native_tile) is not int or native_tile < 1:
        reject_invalid_state("native_tile must be a positive int")
    if layout is None:
        layout = build_scene_merge_layout(primary_store)
    else:
        _validate_consumed_layout(layout, primary_store)
    first_i, last_i, first_j, last_j = _complete_look_indices(layout.window, multilook)
    n_i = last_i - first_i
    n_j = last_j - first_j
    if n_i < 1 or n_j < 1:
        reject_invalid_state("multilook factors exceed the merge layout window")
    halo = (0, 0)
    if coherence_window is not None:
        halo = (int(coherence_window[0]) // 2, int(coherence_window[1]) // 2)
    look_tile_az = max(1, native_tile // az_looks)
    look_tile_rg = max(1, native_tile // rg_looks)
    assembled_complex = np.full((n_i, n_j), np.nan + 1j * np.nan, dtype=np.complex64)
    assembled_coh = np.full((n_i, n_j), np.nan, dtype=np.float32)
    assembled_mask = np.zeros((n_i, n_j), dtype=bool)
    for i0 in range(first_i, last_i, look_tile_az):
        i1 = min(i0 + look_tile_az, last_i)
        for j0 in range(first_j, last_j, look_tile_rg):
            j1 = min(j0 + look_tile_rg, last_j)
            out_native = (
                int(i0 * az_looks),
                int(i1 * az_looks),
                int(j0 * rg_looks),
                int(j1 * rg_looks),
            )
            read_native = _expand_native_window(
                out_native, halo=halo, clip=layout.window
            )
            cropped = _crop_merge_layout(layout, read_native)
            if cropped is None:
                continue
            products = _pair_burst_windows(
                primary_store,
                secondary_store,
                common,
                layout=cropped,
                flatten_stage=flatten_stage,
            )
            if not products:
                continue
            selected = merge_bursts(products, layout=cropped)
            if selected.primary_power is None or selected.secondary_power is None:
                reject_invalid_state("selected merge window is missing endpoint powers")
            piece = form_interferogram_from_fields(
                selected.complex,
                selected.primary_power,
                selected.secondary_power,
                selected.valid_mask,
                native_origin=(int(cropped.window[0]), int(cropped.window[2])),
                output_window=_as_merge_window(out_native),
                multilook=multilook,
                coherence_window=coherence_window,
            )
            dest = (
                slice(i0 - first_i, i1 - first_i),
                slice(j0 - first_j, j1 - first_j),
            )
            assembled_complex[dest] = piece.complex
            assembled_coh[dest] = piece.coherence
            if piece.valid_mask is not None:
                assembled_mask[dest] = piece.valid_mask
    wrapped = np.angle(assembled_complex).astype(np.float32)
    amplitude = np.abs(assembled_complex).astype(np.float32)
    wrapped[~assembled_mask] = np.nan
    amplitude[~assembled_mask] = np.nan
    assembled_coh[~assembled_mask] = np.nan
    product = InterferogramProduct(
        complex=assembled_complex,
        coherence=assembled_coh,
        wrapped_phase=wrapped,
        amplitude=amplitude,
        valid_mask=assembled_mask,
    )
    return _finish_looked_interferogram(
        product,
        goldstein_alpha=goldstein_alpha,
        device=device,
        dask_client=dask_client,
        phase_filter=phase_filter,
    )


def form_burst_scene_interferogram(
    primary_store: CoregisteredSceneStore,
    secondary_store: CoregisteredSceneStore,
    tag: str,
    *,
    multilook: Look | tuple[int, int] = (1, 1),
    goldstein_alpha: float = 0.0,
    device: str = "auto",
    dask_client: object | None = None,
    flatten_stage: str = "coregistration",
    coherence_window: tuple[int, int] | None = None,
    phase_filter: PhaseFilter | None = None,
) -> InterferogramProduct:
    """Form one burst-local 2-D interferogram from a shared scene unit.

    Unlike :func:`form_merged_scene_interferogram`, the result stays on the
    unit payload after looks; parent-grid placement is the caller's metadata.

    Parameters
    ----------
    primary_store, secondary_store : CoregisteredSceneStore
        Persisted acquisition stores bound to the same Reference payloads.
    tag : str
        Shared unit identifier.
    multilook : Look or tuple of int, optional
        Range and azimuth boxcar look factors on the unit payload.
    goldstein_alpha : float, optional
        Goldstein filter exponent. Zero disables filtering.
    device : str, optional
        Numerical device policy for the qualified Goldstein stage.
    dask_client : object, optional
        Explicitly trusted Dask client for qualified remote Goldstein work.
    flatten_stage : {"coregistration", "interferogram"}, optional
        Stage at which the NISAR range-offset phase screen is applied.
    coherence_window : tuple[int, int] or None, optional
        Coherence MLE support passed to the pair kernel.
    phase_filter : PhaseFilter or None, optional
        Runtime filter applied after multilooking.

    Returns
    -------
    InterferogramProduct
        Unit-local interferogram and quality layers.

    """
    common = _validate_pair_binding(primary_store, secondary_store)
    if tag not in common:
        reject_invalid_state(f"scene unit {tag!r} is not shared by both dates")
    if flatten_stage not in {"coregistration", "interferogram"}:
        reject_invalid_state("unsupported interferogram flattening stage")
    if (
        primary_store.flatten_stage != flatten_stage
        or secondary_store.flatten_stage != flatten_stage
    ):
        reject_invalid_state("scene artifacts mix flattening stages")
    rg_looks, az_looks = coerce_looks(multilook)
    if az_looks < 1 or rg_looks < 1:
        reject_invalid_state("multilook factors must be >= 1")
    primary, primary_unit = primary_store.read(tag)
    secondary, _ = secondary_store.read(tag)
    if primary_unit.shape[0] // az_looks < 1 or primary_unit.shape[1] // rg_looks < 1:
        reject_invalid_state("multilook factors exceed the burst unit")
    flatten_screen = None
    if flatten_stage == "interferogram":
        flatten_screen = _phase_screen(secondary_store, tag) - _phase_screen(
            primary_store, tag
        )
    return _form_unit_pair_interferogram(
        primary,
        secondary,
        support=_pair_unit_support(primary_store, secondary_store, tag, primary.shape),
        flatten_screen=flatten_screen,
        multilook=multilook,
        goldstein_alpha=goldstein_alpha,
        device=device,
        dask_client=dask_client,
        coherence_window=coherence_window,
        phase_filter=phase_filter,
    )


def form_scene_interferograms(
    primary_store: CoregisteredSceneStore,
    secondary_store: CoregisteredSceneStore,
    *,
    multilook: Look | tuple[int, int] = (1, 1),
    goldstein_alpha: float = 0.0,
    device: str = "auto",
    dask_client: object | None = None,
) -> dict[str, np.ndarray]:
    """Form derived IFGs from aligned scene payloads only.

    Parameters
    ----------
    primary_store, secondary_store : CoregisteredSceneStore
        Persisted acquisition stores bound to the same Reference payloads.
    multilook : Look or tuple of int, optional
        Range and azimuth looks applied through the Pair interferogram kernel.
    goldstein_alpha : float, optional
        Goldstein filter exponent. Zero disables filtering.
    device : str, optional
        Numerical device policy for the qualified Goldstein stage.
    dask_client : object, optional
        Explicitly trusted Dask client for qualified remote Goldstein work.

    Returns
    -------
    dict[str, numpy.ndarray]
        Multilooked and optionally filtered complex interferograms by burst tag.

    """
    multilook = coerce_looks(multilook)
    outputs: dict[str, np.ndarray] = {}
    for tag in _validate_pair_binding(primary_store, secondary_store):
        primary, _ = primary_store.read(tag)
        secondary, _ = secondary_store.read(tag)
        complex_ifg = form_interferogram(
            primary,
            secondary,
            multilook=multilook,
        ).complex
        if goldstein_alpha > 0.0:
            from faninsar.processing.runtime.dask_gpu import should_accelerate

            if (
                dask_client is not None or device.lower() == "cuda"
            ) and should_accelerate(device, dask_client, kernel="goldstein_filter"):
                from faninsar.processing.runtime.dask_gpu import run_goldstein_filter

                complex_ifg = run_goldstein_filter(
                    complex_ifg,
                    alpha=goldstein_alpha,
                    window=32,
                    device=device,
                    client=dask_client,
                )
            else:
                complex_ifg = goldstein_filter(complex_ifg, alpha=goldstein_alpha)
        outputs[tag] = np.asarray(complex_ifg, dtype=np.complex64)
    return outputs


@dataclass(frozen=True, slots=True)
class SceneLayers:
    """Lazy raster-layer view over one coregistered scene product.

    Holds the owning :class:`CoregisteredSceneStore`, the current unit
    selection, and the optional Stack session/upstream binding injected by
    :attr:`Stack.scenes`. Build a narrowed view with :meth:`sel`; the
    default view covers every unit (union bounding box for ``slc`` reads,
    common grid for :meth:`full`).

    Attributes
    ----------
    _store : CoregisteredSceneStore
        Committed scene product backing this view.
    _selection : frozenset[str] | None
        Selected unit tags; ``None`` selects all units.
    _session : GeocodeSession | None
        Stack session injected when the store was obtained through
        :attr:`Stack.scenes`; ``None`` on a directly opened store.
    _upstream : tuple[Product, ...]
        Upstream products (Reference) bound for ``validate_reference``.

    """

    _store: CoregisteredSceneStore
    _selection: frozenset[str] | None = None
    _full: bool = False
    _session: GeocodeSession | None = field(default=None, repr=False, compare=False)
    _upstream: tuple[Product, ...] = field(default=(), repr=False, compare=False)
    _merge_on_read: bool = field(default=False, repr=False, compare=False)
    _merge_layout: MergeLayoutWindow | None = field(
        default=None, repr=False, compare=False
    )
    _layout_product: Product | None = field(default=None, repr=False, compare=False)
    _burst_products: tuple[Product, ...] = field(default=(), repr=False, compare=False)

    # ---- unit vocabulary ------------------------------------------------

    @property
    def unit_tags(self) -> tuple[str, ...]:
        """Return this view's selected unit tags, in committed product order.

        The product's :attr:`CoregisteredSceneStore.units` holds placement
        records; this holds tags. They are deliberately different names so a
        caller can tell which it has.
        """
        return tuple(unit.tag for unit in self._active_units)

    @property
    def mission(self) -> str | None:
        """Return the mission that owns this inventory, when known.

        A committed product property wins. Otherwise a Stack-bound view asks
        the Stack for its registered sensor key. Shared storage never infers a
        mission from unit tag spelling.
        """
        raw = self._store.properties.get("faninsar:mission")
        if isinstance(raw, str) and raw:
            return raw
        session = self._session
        key = getattr(session, "_sensor_registry_key", None)
        return key if isinstance(key, str) and key else None

    def _sensor(self) -> type[Any] | None:
        """Return the registered mission adapter, or ``None`` for unknowns."""
        name = self.mission
        if name is None:
            return None
        from faninsar.missions.base import get_mission

        try:
            return get_mission(name)
        except KeyError:
            return None

    def _unit_metadata(self) -> dict[str, tuple[object, ...]]:
        """Return mission-owned auxiliary labels aligned with active units."""
        sensor = self._sensor()
        hook = None if sensor is None else getattr(sensor, "scene_unit_metadata", None)
        if not callable(hook):
            return {}
        units = self._active_units
        metadata = dict(hook(units))
        resolved: dict[str, tuple[object, ...]] = {}
        for name, values in metadata.items():
            labels = tuple(values)
            if len(labels) != len(units):
                reject_invalid_state(
                    f"mission scene coordinate {name!r} does not align with units"
                )
            resolved[str(name)] = labels
        return resolved

    @property
    def unit_kind(self) -> str:
        """Return the mission-declared unit vocabulary.

        ``"burst"``/``"tile"`` come from the registered mission adapter. An
        unknown or unbound mission is always the neutral ``"unit"``; a tag
        that merely looks like a Sentinel-1 burst must not be classified here.
        """
        sensor = self._sensor()
        kind = None if sensor is None else getattr(sensor, "scene_unit_kind", None)
        return kind if kind in {"burst", "tile"} else "unit"

    @property
    def bursts(self) -> tuple[str, ...]:
        """Return unit tags when the mission declares a burst inventory."""
        if self.unit_kind != "burst":
            reject_invalid_state(
                f"scene product units are {self.unit_kind}s, not bursts; use `units`"
            )
        return self.unit_tags

    @property
    def swaths(self) -> tuple[str, ...]:
        """Return mission-provided swath labels, when the mission exposes one."""
        labels = self._unit_metadata().get("swath", ())
        return tuple(sorted({str(label) for label in labels}))

    # ---- inspection metadata -------------------------------------------

    @property
    def layers(self) -> list[str]:
        """List raster layer names available on this view.

        Committed Reference geometry assets appear only after they are
        committed; listing never runs the geometry solve. Virtual LOS names
        appear when their committed ``incidence``/``azimuth`` inputs exist.
        """
        names = {"slc", "amplitude", "intensity", "phase"}
        if self._store.is_reference:
            from faninsar.io.storage.product import open_product
            from faninsar.io.storage.scene_geometry import (
                SCENE_GEOMETRY_ASSETS,
                VIRTUAL_LOS_LAYERS,
            )

            assets = set(open_product(self._store.root, kind=SCENE_KIND).assets)
            names.update(name for name in SCENE_GEOMETRY_ASSETS if name in assets)
            if {"incidence", "azimuth"} <= assets:
                names.update(VIRTUAL_LOS_LAYERS)
        return sorted(names)

    def _frame_shape(self) -> tuple[int, int]:
        """Return the default SLC/raster read frame for this view."""
        if self._full or self._merge_on_read:
            return self._store.grid_shape
        return self.active_extent()

    @property
    def dims(self) -> Mapping[str, int]:
        """Return immutable ``unit``/``y``/``x`` dimension sizes.

        ``unit`` is the selected inventory axis. ``y`` and ``x`` describe this
        view's default SLC frame (selected bounding box, or the full common
        grid after :meth:`full`), not the inventory's union of every unit.
        """
        from types import MappingProxyType

        height, width = self._frame_shape()
        return MappingProxyType(
            {"unit": len(self._active_units), "y": height, "x": width}
        )

    @property
    def sizes(self) -> Mapping[str, int]:
        """Return the same immutable dimension sizes as :attr:`dims`."""
        return self.dims

    @property
    def coords(self) -> Any:
        """Return detached genuine xarray coordinates for this view.

        The ``unit`` coordinate is the only inventory index. Mission metadata
        such as Sentinel-1 ``swath`` is attached as an auxiliary coordinate on
        that dimension, so it never masquerades as a unique index. No pixel
        vectors or dummy raster arrays are constructed.
        """
        import xarray as xr

        labels = self.unit_tags
        data: dict[str, object] = {
            "unit": ("unit", list(labels)),
            "date": self._store.date_id,
            "reference": self._store.reference_id,
        }
        mission = self.mission
        if mission is not None:
            data["mission"] = mission
        for name, values in self._unit_metadata().items():
            if name == "unit":
                reject_invalid_state("mission scene coordinate may not be 'unit'")
            data[name] = ("unit", list(values))
        return xr.Coordinates(data)

    @property
    def indexes(self) -> Any:
        """Return genuine pandas indexes; normally ``unit`` only."""
        return self.coords.indexes

    @property
    def attrs(self) -> dict[str, object]:
        """Return detached descriptive metadata for this view."""
        height, width = self._frame_shape()
        full = self._full or self._merge_on_read
        sensor = self._sensor()
        aliases = tuple(
            sorted(
                getattr(sensor, "scene_selection_aliases", {})
                if sensor is not None
                else {}
            )
        )
        return {
            "mission": self.mission,
            "domain": self._store.domain,
            "crs": self._store.crs,
            "date": self._store.date_id,
            "reference": self._store.reference_id,
            "source_write_id": self._store.write_id,
            "common_grid_shape": tuple(self._store.grid_shape),
            "shape": (height, width),
            "origin": (0, 0) if full else self.active_origin(),
            "frame": "full" if full else "bbox",
            "aliases": aliases,
            "layers": tuple(self.layers),
        }

    def _layer_shape(self, name: str) -> tuple[int, int]:
        """Return one layer's declared frame shape without reading samples."""
        if name in {
            "latitude",
            "longitude",
            "height",
            "incidence",
            "azimuth",
            "geom_flags",
        } or name in {
            "los_east",
            "los_north",
            "los_up",
        }:
            return self._store.grid_shape
        return self._frame_shape()

    # ---- selection ------------------------------------------------------

    @staticmethod
    def _selector_values(value: object, name: str) -> tuple[str, ...]:
        """Normalize one selector to labels without iterating a scalar string."""
        if isinstance(value, str):
            return (value,)
        try:
            values = tuple(value)  # type: ignore[arg-type]
        except TypeError as error:
            message = f"selector {name}= must be a string or sequence of strings"
            raise TypeError(message) from error
        if any(not isinstance(item, str) for item in values):
            message = f"selector {name}= must contain only strings"
            raise TypeError(message)
        return values

    def sel(
        self,
        *,
        units: tuple[str, ...] | list[str] | None = None,
        unit: str | tuple[str, ...] | list[str] | None = None,
        **selectors: object,
    ) -> SceneLayers:
        """Return a view narrowed to a unit subset and mission filters.

        Parameters
        ----------
        units : str or sequence of str, optional
            Neutral unit labels. Retained for compatibility with the previous
            view vocabulary.
        unit : str or sequence of str, optional
            Canonical coordinate name shown by :attr:`indexes`; accepted for
            xarray-aligned selection. A scalar string selects one label and is
            never iterated character by character.
        **selectors : object
            Mission-owned aliases. Sentinel-1 accepts ``bursts=`` (unit alias)
            and ``swaths=`` (an auxiliary-coordinate filter that intersects any
            unit selection). Unknown aliases fail with the available names.

        Returns
        -------
        SceneLayers
            A view that keeps the owning product and the same merge-on-read
            binding; only its unit selection changes.

        """
        if units is not None and unit is not None:
            reject_invalid_state("sel() accepts units= or unit=, not both")
        sensor = self._sensor()
        aliases = (
            dict(getattr(sensor, "scene_selection_aliases", {}))
            if sensor is not None
            else {}
        )
        available = ("unit", "units", *sorted(aliases))
        selected_label = units if units is not None else unit
        requested: set[str] | None = (
            None
            if selected_label is None
            else set(self._selector_values(selected_label, "unit"))
        )
        metadata_filters: dict[str, set[str]] = {}
        for name, value in selectors.items():
            target = aliases.get(name)
            if target is None:
                reject_invalid_state(
                    f"unknown scene selector {name}=; available selectors: "
                    f"{list(available)}"
                )
            values = set(self._selector_values(value, name))
            if target == "units":
                if requested is not None:
                    reject_invalid_state(
                        "sel() accepts one unit selector; unit/units and "
                        f"{name}= cannot be combined"
                    )
                requested = values
            else:
                metadata_filters.setdefault(target, set()).update(values)
        if requested is None and not metadata_filters:
            reject_invalid_state("sel() requires at least one selector")

        universe = set(self.unit_tags)
        tags = universe if requested is None else requested
        unknown = sorted(tags - universe)
        if unknown:
            reject_invalid_state(
                f"scene units not in this view: {unknown!r}; "
                f"available: {sorted(universe)}"
            )
        metadata = self._unit_metadata()
        for coordinate, values in metadata_filters.items():
            if coordinate not in metadata:
                reject_invalid_state(
                    f"scene selector coordinate {coordinate!r} is not provided "
                    f"by mission {self.mission!r}"
                )
            aligned = {
                unit.tag
                for unit, label in zip(
                    self._active_units, metadata[coordinate], strict=True
                )
                if str(label) in values
            }
            tags &= aligned
        if not tags:
            reject_invalid_state("sel() produced an empty unit selection")
        from dataclasses import replace

        return replace(self, _selection=frozenset(tags))

    def full(self) -> SceneLayers:
        """Return a view pinned to the full common grid.

        The returned view reads the selected units onto the common-grid
        frame (``extent=None``) instead of their union bounding box.
        """
        from dataclasses import replace

        return replace(self, _full=True)

    @property
    def _active_units(self) -> tuple[SceneUnit, ...]:
        """Return the selected unit records, in committed product order.

        The view never manufactures a narrowed store: a store names a complete
        committed acquisition, and handing back one with fewer units would let
        a reduced inventory answer to the whole product's identity. Selection
        lives here, where it is visible as a read plan.
        """
        if self._selection is None:
            return self._store.units
        return tuple(unit for unit in self._store.units if unit.tag in self._selection)

    def selected_units(self) -> tuple[SceneUnit, ...]:
        """Return this view's selected unit records, in product order."""
        return self._active_units

    def active_origin(self) -> tuple[int, int]:
        """Return the ``(row, col)`` offset of the selected units' union box."""
        units = self._active_units
        if not units:
            return (0, 0)
        return (
            min(unit.row_origin for unit in units),
            min(unit.col_origin for unit in units),
        )

    def active_extent(self) -> tuple[int, int]:
        """Return the ``(rows, cols)`` of the selected units' union box."""
        units = self._active_units
        if not units:
            return self._store.grid_shape
        row0, col0 = self.active_origin()
        row1 = max(unit.row_origin + unit.shape[0] for unit in units)
        col1 = max(unit.col_origin + unit.shape[1] for unit in units)
        return (row1 - row0, col1 - col0)

    # ---- product metadata, identical to the store ----------------------
    #
    # ---- owning product --------------------------------------------------
    #
    # One direction only. Identity belongs to the product; selection belongs
    # to this view. Reaching through ``.store`` is one explicit hop and keeps
    # both contracts readable, instead of mirroring fifty-odd members so that
    # a caller cannot tell which object owns what.

    @property
    def root(self) -> Path:
        """Return the product root that owns this view's payloads."""
        return self._store.root

    @property
    def date_id(self) -> str:
        """Return the acquisition date id of the owning scene product."""
        return self._store.date_id

    @property
    def domain(self) -> str:
        """Return the owning product's coordinate domain."""
        return self._store.domain

    @property
    def crs(self) -> str | None:
        """Return the owning product's map CRS, or ``None`` for radar."""
        return self._store.crs

    @property
    def store(self) -> CoregisteredSceneStore:
        """Return the complete committed product this view reads from."""
        return self._store

    def unit_map(self) -> dict[str, SceneUnit]:
        """Return the selected unit records, keyed by tag."""
        return {unit.tag: unit for unit in self._active_units}

    def read(
        self, tag: str, window: tuple[int, int, int, int] | None = None
    ) -> tuple[np.ndarray, SceneUnit]:
        """Read one selected unit's payload and its placement record."""
        if self._selection is not None and tag not in self._selection:
            reject_invalid_state(
                f"scene unit {tag!r} is not in this view's selection; "
                f"selected: {sorted(self._selection)}"
            )
        return self._store.read(tag, window)

    def read_valid_mask(
        self, tag: str, window: tuple[int, int, int, int] | None = None
    ) -> np.ndarray | None:
        """Read one selected unit's persisted support, when present."""
        return self._store.read_valid_mask(tag, window)

    def read_phase_screen(
        self, tag: str, window: tuple[int, int, int, int] | None = None
    ) -> np.ndarray | None:
        """Read one selected unit's phase screen, when present."""
        return self._store.read_phase_screen(tag, window)

    def mosaic_slc(self, *, full: bool = False) -> np.ndarray:
        """Mosaic only this view's selected units onto one frame."""
        units = self._active_units
        shape = self._store.grid_shape if full else self.active_extent()
        origin = (0, 0) if full else self.active_origin()
        from faninsar.io.storage.scene_store import valid_samples

        out = np.full(shape, np.nan + 1j * np.nan, dtype=np.complex64)
        for unit in units:
            payload, _ = self._store.read(unit.tag)
            row0 = unit.row_origin - origin[0]
            col0 = unit.col_origin - origin[1]
            window = out[row0 : row0 + unit.shape[0], col0 : col0 + unit.shape[1]]
            invalid = ~valid_samples(window)
            window[invalid] = payload[invalid]
        return out

    def _layer(
        self,
        name: str,
        asset_kind: AssetKind,
        *,
        _store: CoregisteredSceneStore | None = None,
        _full_grid: bool = False,
    ) -> ProductLayer:
        """Build one lazy :class:`ProductLayer` bound to this view."""
        from faninsar.interferograms.layers import ProductLayer
        from faninsar.io.storage.product import open_product

        store = _store if _store is not None else self._store
        full = self._full or _full_grid or self._merge_on_read
        extent = None if full else self.active_extent()
        origin = (0, 0) if full else self.active_origin()
        layout = self._merge_layout
        if self._merge_on_read and layout is not None and self._selection is not None:
            from faninsar.interferograms.layers import _crop_committed_layout

            selected_origin = self.active_origin()
            selected_extent = self.active_extent()
            layout = _crop_committed_layout(
                layout,
                (
                    selected_origin[0],
                    selected_origin[0] + selected_extent[0],
                    selected_origin[1],
                    selected_origin[1] + selected_extent[1],
                ),
            )
        product = open_product(store.root, kind=SCENE_KIND)
        return ProductLayer(
            product,
            name,
            asset_kind,
            store.grid_shape,
            multilook=(1, 1),
            origin=origin,
            crs=store.crs,
            extent=extent,
            _scene_selection=self._selection,
            _upstream=self._upstream,
            _session=self._session,
            _merge_on_read=self._merge_on_read,
            _merge_layout=layout,
            _layout_product=self._layout_product,
            _burst_products=self._burst_products,
        )

    # ---- raster layers ---------------------------------------------------

    @property
    def slc(self) -> ProductLayer:
        """Return the virtual mosaic of the selected units' SLC payloads."""
        from faninsar.interferograms.products import AssetKind

        return self._layer("slc", AssetKind.SLC)

    @property
    def amplitude(self) -> ProductLayer:
        """Return ``|slc|`` — the magnitude of the complex mosaic."""
        from faninsar.interferograms.products import AssetKind

        return self._layer("amplitude", AssetKind.AMPLITUDE)

    @property
    def intensity(self) -> ProductLayer:
        """Return ``|slc|²`` — the squared magnitude of the complex mosaic."""
        from faninsar.interferograms.products import AssetKind

        return self._layer("intensity", AssetKind.AMPLITUDE)

    @property
    def phase(self) -> ProductLayer:
        """Return ``angle(slc)`` — the raw SLC phase in ``[-pi, pi]``."""
        from faninsar.interferograms.products import AssetKind

        return self._layer("phase", AssetKind.WRAPPED_PHASE)

    # ---- Reference-bound geometry layers (PROPOSAL-0066) -----------------

    def _geometry_layer(self, name: str) -> ProductLayer:
        """Return one committed Reference geometry layer, materializing lazily.

        The six radar-domain geometry fields are committed on the Reference
        scene product, so they are only available on the Stack Reference.
        The first access runs the rdr2geo solve once and commits all six
        payloads; later reads open the persisted zarr directly.
        """
        from faninsar.interferograms.products import AssetKind
        from faninsar.io.storage.scene_geometry import (
            SCENE_GEOMETRY_ASSETS,
            commit_scene_geometry,
        )

        if name not in SCENE_GEOMETRY_ASSETS:
            reject_invalid_state(f"unknown scene geometry layer {name!r}")
        if not self._store.is_reference:
            reject_invalid_state(
                f"geometry layer {name!r} is bound to the Stack Reference; "
                f"scene {self._store.date_id!r} is a secondary"
            )
        store = self._store
        if name not in open_product(store.root, kind=SCENE_KIND).assets:
            if store._session is None:
                reject_invalid_state(
                    f"geometry layer {name!r} is not committed and this scene "
                    "is not bound to a Stack session; obtain it via "
                    "stack.scenes to materialize the geometry assets"
                )
            store = commit_scene_geometry(store)
        asset_kind = AssetKind.LABEL if name == "geom_flags" else AssetKind.DISPLACEMENT
        return self._layer(name, asset_kind, _store=store, _full_grid=True)

    def _los_layer(self, name: str) -> ProductLayer:
        """Return one virtual LOS unit-vector layer derived at read time."""
        from faninsar.interferograms.products import AssetKind
        from faninsar.io.storage.scene_geometry import VIRTUAL_LOS_LAYERS

        if name not in VIRTUAL_LOS_LAYERS:
            reject_invalid_state(f"unknown LOS layer {name!r}")
        if not self._store.is_reference:
            reject_invalid_state(
                f"LOS layer {name!r} is bound to the Stack Reference; "
                f"scene {self._store.date_id!r} is a secondary"
            )
        return self._layer(name, AssetKind.DISPLACEMENT, _full_grid=True)

    @property
    def latitude(self) -> ProductLayer:
        """Return the committed Reference geodetic latitude field (degrees)."""
        return self._geometry_layer("latitude")

    @property
    def longitude(self) -> ProductLayer:
        """Return the committed Reference geodetic longitude field (degrees)."""
        return self._geometry_layer("longitude")

    @property
    def height(self) -> ProductLayer:
        """Return the committed Reference ellipsoidal height field (metres)."""
        return self._geometry_layer("height")

    @property
    def incidence(self) -> ProductLayer:
        """Return the committed Reference incidence-angle field (degrees)."""
        return self._geometry_layer("incidence")

    @property
    def azimuth(self) -> ProductLayer:
        """Return the committed Reference look-azimuth field (degrees)."""
        return self._geometry_layer("azimuth")

    @property
    def geom_flags(self) -> ProductLayer:
        """Return the committed layover/shadow bitmask (bit0 layover, bit1 shadow)."""
        return self._geometry_layer("geom_flags")

    @property
    def los_east(self) -> ProductLayer:
        """Return the virtual east LOS unit-vector component (ground to sat)."""
        return self._los_layer("los_east")

    @property
    def los_north(self) -> ProductLayer:
        """Return the virtual north LOS unit-vector component (ground to sat)."""
        return self._los_layer("los_north")

    @property
    def los_up(self) -> ProductLayer:
        """Return the virtual up LOS unit-vector component (ground to sat)."""
        return self._los_layer("los_up")

    def to_cog(
        self,
        path: str | Path | None = None,
        *,
        layers: str | Sequence[str] = "slc",
        mask: np.ndarray | None = None,
        overwrite: bool = False,
    ) -> CogExportReport:
        """Export selected raster layers of this scene view as COGs.

        One existing target is skipped before any raster or support plane is
        read. A missing committed optional layer becomes a failed item; a
        malformed request (unknown name, empty selection, exact file for more
        than one layer, incompatible custom mask) is a caller error raised
        before any write.

        Parameters
        ----------
        path : str or pathlib.Path, optional
            Exact ``.tif``/``.tiff`` for one layer, an export root directory,
            or ``None`` for the product root beside its Zarr payloads. A
            directory receives ``<root>/<date>/<generated>.cog.tif``.
        layers : str or sequence of str, optional
            Layer name(s), order-preserving and deduplicated.
        mask : numpy.ndarray, optional
            Additional boolean exclusion intersected with persisted support.
        overwrite : bool, optional
            Replace an existing regular file unconditionally.

        Returns
        -------
        faninsar.io.cog.CogExportReport
            One item per requested layer.

        """
        from faninsar.io.cog import (
            CogExportItem,
            ExportRequest,
            _preflight_one,
            export_layer,
            finalize_report,
            grid_key,
            preflight_destinations,
            validate_layer_names,
            validate_mask_parameter,
        )

        known = _SCENE_EXPORTABLE_LAYERS
        requested = validate_layer_names(
            layers,
            available=tuple(self.layers),
            constructible=known,
        )
        supplied = None if path is None else Path(path)
        if (
            supplied is not None
            and supplied.suffix.lower() in {".tif", ".tiff"}
            and len(requested) != 1
        ):
            message = (
                "an exact .tif destination is only valid for one layer; "
                f"use a directory for {list(requested)!r}"
            )
            raise ValueError(message)
        planned: list[tuple[str, ExportRequest, Path, Path, tuple[object, ...]]] = []
        for name in requested:
            full = name in _SCENE_GEOMETRY_LAYER_NAMES or name in _SCENE_LOS_LAYER_NAMES
            shape = self._store.grid_shape if full else self._frame_shape()
            origin = (
                (0, 0)
                if full or self._full or self._merge_on_read
                else self.active_origin()
            )
            validate_mask_parameter(mask, shape)
            key = grid_key(
                shape=shape,
                origin=origin,
                domain=self._store.domain,
                grid_identity=self._store.grid_identity,
                crs=self._store.crs,
                transform=self._store.transform,
            )
            request = ExportRequest(
                label=name,
                asset_key=name,
                domain=self._store.domain,
                looks=(1, 1),
                date_token=self._store.date_id,
                default_root=str(self._store.root),
            )
            if supplied is None:
                root = Path(request.default_root)
                target = root / request.filename
            elif supplied.suffix.lower() in {".tif", ".tiff"}:
                root, target = supplied.parent, supplied
            else:
                root = supplied
                target = supplied / request.group_id / request.filename
            planned.append((name, request, root, target, key))
        if mask is not None:
            keys = {key for *_, key in planned}
            if len(keys) > 1:
                message = (
                    "one custom mask cannot be shared by layers with different "
                    f"final grids; export them separately: {sorted(keys, key=repr)!r}"
                )
                raise ValueError(message)

        # Destination safety is one batch decision, before any raster, support
        # plane, or lazy geometry materialization is touched. Grouping by root
        # also catches aliases between different layers/dates in one root.
        targets_by_root: dict[Path, list[Path]] = {}
        for _name, _request, root, target, _key in planned:
            targets_by_root.setdefault(root, []).append(target)
        for root, targets in targets_by_root.items():
            preflight_destinations(root, targets)
        for _name, _request, root, target, _key in planned:
            _preflight_one(root, target, self)

        outcomes: dict[str, CogExportItem] = {}
        resolved: list[tuple[str, ExportRequest, Path, Path, object]] = []
        for name, request, root, target, _key in planned:
            label = f"{self._store.date_id}/{name}"
            if (
                target.exists()
                and not overwrite
                and target.is_file()
                and not target.is_symlink()
            ):
                outcomes[label] = CogExportItem(
                    target=label, path=target, status="skipped"
                )
                continue
            try:
                layer = getattr(self, name)
            except Exception as error:
                outcomes[label] = CogExportItem(
                    target=label,
                    path=None,
                    status="failed",
                    reason=str(error),
                )
                continue
            validate_mask_parameter(mask, layer.shape)
            resolved.append((name, request, root, target, layer))
        for name, request, root, target, layer in resolved:
            label = f"{self._store.date_id}/{name}"
            try:
                grid = _scene_export_grid(layer)
            except Exception as error:
                outcomes[label] = CogExportItem(
                    target=label,
                    path=None,
                    status="failed",
                    reason=str(error),
                )
                continue
            item = export_layer(
                layer,
                request,
                root=root,
                target=target,
                mask=mask,
                grid=grid,
                overwrite=overwrite,
            )
            outcomes[label] = CogExportItem(
                target=label,
                path=item.path,
                status=item.status,
                reason=item.reason,
            )
        requested_labels = tuple(f"{self._store.date_id}/{name}" for name in requested)
        report_root = (
            None
            if supplied is None
            else (
                supplied.parent
                if supplied.suffix.lower() in {".tif", ".tiff"}
                else supplied
            )
        )
        return finalize_report(requested_labels, outcomes, report_root)

    def __repr__(self) -> str:
        """Return a bounded xarray-like text summary of this view."""
        selected = (
            len(self._selection)
            if self._selection is not None
            else len(self._store.units)
        )
        frame = "full" if self._full or self._merge_on_read else "bbox"
        dims = ", ".join(f"{name}={size}" for name, size in self.dims.items())
        coords = ["unit", "date", "reference"]
        if self.mission is not None:
            coords.append("mission")
        coords.extend(self._unit_metadata())
        return "\n".join(
            (
                (
                    f"{type(self).__name__}(date={self._store.date_id!r}, "
                    f"kind={self.unit_kind!r}, "
                    f"units={selected}/{len(self._store.units)}, frame={frame!r})"
                ),
                f"Dimensions: {dims}",
                f"Coordinates: {', '.join(coords)}",
                f"Indexes: {', '.join(self.indexes)}",
                "Raster layers: " + ", ".join(self.layers),
                (
                    f"Attributes: mission={self.mission!r}, "
                    f"domain={self._store.domain!r}, "
                    f"reference={self._store.reference_id!r}, "
                    f"source_write_id={self._store.write_id!r}"
                ),
            )
        )

    def _repr_html_(self) -> str:
        """Return an xarray-style HTML summary without reading rasters."""
        from faninsar.plotting.render import formatting_html

        dims = dict(self.dims)
        dims_html = formatting_html.format_dims(
            dims, {"unit": self.indexes.get("unit")}
        )
        dims_html += "<div>Dimensions without coordinates: y, x</div>"
        title = escape(formatting_html.owner_title(self))
        header = [
            f"<div class='xr-obj-type'>{title}</div>",
            f"<div class='xr-array-name'>{escape(repr(self._store.date_id))}</div>",
            dims_html,
        ]
        raster_entries = [
            {
                "name": name,
                "shape": self._layer_shape(name),
                "frame": (
                    "full"
                    if name in _SCENE_GEOMETRY_LAYER_NAMES
                    or name in _SCENE_LOS_LAYER_NAMES
                    else ("full" if self._full or self._merge_on_read else "bbox")
                ),
                "available": name in self.layers,
            }
            for name in self.layers
        ]
        sections = [
            formatting_html.collapsible_section(
                "Dimensions",
                inline_details=dims_html,
                enabled=False,
                collapsed=True,
            ),
            formatting_html.coord_section(self.coords),
            formatting_html.raster_layer_section(raster_entries),
            formatting_html.index_section(dict(self.indexes)),
            formatting_html.attr_section(self.attrs),
        ]
        return formatting_html._obj_repr(
            self, header, sections, fallback=SceneLayers.__repr__(self)
        )


__all__ = [
    "MERGED_SCENE_UNIT_TAG",
    "NISAR_GEO_COVERAGE_POLICY",
    "SCENE_KIND",
    "CoregisteredSceneStore",
    "SceneLayers",
    "SceneUnit",
    "SceneWriter",
    "build_scene_merge_layout",
    "form_burst_scene_interferogram",
    "form_merged_scene_interferogram",
    "form_scene_interferograms",
    "merge_scene_slc",
    "scene_grid_identity",
    "scene_units_overlap",
    "valid_samples",
    "validate_reference_binding",
    "validate_scene_ownership",
    "write_scene",
]
