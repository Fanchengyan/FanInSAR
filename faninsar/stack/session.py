"""Mission-neutral Stack session (PROPOSAL-0017).

Orchestrates Reference-relative coregistration and pair products. Co-registration
and interferogram formation are separate stages: coreg caches per-date SLCs;
``form_interferograms`` only reads those products.
"""

# The Stack session preserves established runtime exception messages while
# the public mask-plan seam performs strict validation at its boundary.
# ruff: noqa: EM101, TRY003

from __future__ import annotations

import gc
import hashlib
import json
import os
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass, replace
from datetime import UTC, datetime
from functools import wraps
from itertools import chain
from pathlib import Path
from threading import RLock, local
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Literal,
    NoReturn,
    ParamSpec,
    Self,
    TypeVar,
)

import numpy as np
import xarray as xr

from faninsar.core.sar_tools import Look, Looks, coerce_looks, normalize_look_selection
from faninsar.interferograms.products import (
    ASSET_KIND_GEOCODE_KERNELS,
    AcquisitionKey,
    AssetKind,
    AssetTransform,
    InterferogramProduct,
    InterferogramProductIndex,
    InterferogramProductKey,
    PhaseConvention,
    _require_text,
)
from faninsar.io.storage.ifg_store import (
    BURST_REPRESENTATION,
    MERGED_REPRESENTATION,
    UNWRAP_KIND,
    ifg_artifact_dir,
)
from faninsar.io.storage.product import open_product
from faninsar.io.storage.scene_store import (
    MERGED_SCENE_UNIT_TAG,
    CoregisteredSceneStore,
    _validate_pair_binding,
    form_burst_scene_interferogram,
    form_merged_scene_interferogram,
    merge_scene_slc,
    scene_units_overlap,
    validate_reference_binding,
    write_scene,
)
from faninsar.logging import reject, setup_logger
from faninsar.plotting.render._xarray_display import FanInSARDisplayMixin
from faninsar.processing.coregistration.misreg_network import (
    DateMisreg,
    MisregArc,
    invert_optional_pair_misregistration,
)
from faninsar.processing.errors import (
    InvalidProcessingStateError,
    reject_invalid_state,
)
from faninsar.processing.geometry import RasterDEM, SourceDEM
from faninsar.processing.interferometry.pair import validate_coherence_window
from faninsar.processing.interferometry.phase_filter import (
    FilterProvenance,
    GoldsteinWerner,
    PhaseFilter,
)
from faninsar.processing.unwrapping.errors import UnwrapFailedError
from faninsar.processing.unwrapping.irls import SpatialIRLS
from faninsar.processing.unwrapping.snaphu_backend import Snaphu
from faninsar.stack.config import (
    CoregMode,
    FlattenStage,
    StackConfig,
)
from faninsar.stack.mask_plan import MaskPlan, StageName
from faninsar.stack.preparation import (
    PreparationContext,
    PreparationFailure,
    PreparationReport,
    PreparedInputs,
    PreparedStackData,
    freeze,
    prepare_stack_data,
)
from faninsar.stack.provider import SourceHandle
from faninsar.stack.search import (
    MissionPreparedInputs,
    MissionSearchProfile,
    SelectionRequest,
    merge_profile_filters,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

    from faninsar.core.acquisition import Acquisition
    from faninsar.core.pair import Pair, Pairs
    from faninsar.data.query import BoundingBox, Points, Polygons
    from faninsar.interferograms.layers import ProductLayer
    from faninsar.interferograms.readers._indexed import (
        IndexedInterferogramCollection,
        IndexedSceneCollection,
        InterferogramDataset,
        SceneDataset,
    )
    from faninsar.interferograms.readers.stack import (
        StackInterferogramCollection,
        StackSceneCollection,
    )
    from faninsar.io.storage.ifg_store import InterferogramArtifactStore
    from faninsar.io.storage.product import Product
    from faninsar.missions.protocols import BurstSelection, CoregistrationGrid
    from faninsar.plotting.render._metadata import DisplayModel, DisplaySettings
    from faninsar.processing.geocoding import GeocodeableProduct
    from faninsar.processing.geocoding.geo_resample import GeocodeKind
    from faninsar.processing.geocoding.geocoder import GeocodedRaster
    from faninsar.processing.geometry import DEM, GridSpec
    from faninsar.processing.mosaicking.grid import GeoGridSpec
    from faninsar.processing.mosaicking.windows import MergeLayoutWindow
    from faninsar.processing.runtime.device import GpuMemoryReclaim
    from faninsar.processing.runtime.resources import ResourceBudget
    from faninsar.processing.unwrapping.common import SpatialUnwrapper
    from faninsar.remote.records import CatalogItem, RemoteResourceBudget
    from faninsar.stack._stac_service import StackStacService
    from faninsar.stack.catalog import SceneCatalog
    from faninsar.stack.masks import StackMasks
    from faninsar.stack.misreg import MisregRecord
    from faninsar.stack.product_groups import ProductGroup
    from faninsar.stack.provider import StackSceneProvider
    from faninsar.stack.selection import AcquisitionFacts
    from faninsar.timeseries.dataset import TimeSeriesDataset
    from faninsar.timeseries.results import TimeSeries

logger = setup_logger(__name__)
_product_node_lock = RLock()
_displaying_stack = local()

GEOCODED_KIND = "geocoded"


def _scene_array_shape(scene: object) -> tuple[int, ...] | None:
    """Return the raster shape exposed by a production scene.

    Production Sentinel-1 scenes wrap the NumPy samples in ``BurstArray``;
    lightweight providers may expose an array-like object directly.  Keeping
    this normalization at the Stack boundary prevents resume metadata from
    depending on one provider's representation.
    """
    array = getattr(scene, "array", None)
    shape = getattr(array, "shape", None)
    if shape is None:
        shape = getattr(getattr(array, "samples", None), "shape", None)
    if shape is None:
        return None
    try:
        return tuple(int(value) for value in shape)
    except (TypeError, ValueError):
        return None


_DEFAULT_PHASE_FILTER = GoldsteinWerner(alpha=0.5, patch_size=32)
_DEFAULT_MULTILOOK = Look(10, 2)


def _phase_filter_metadata(  # noqa: PLR0911
    phase_filter: PhaseFilter | None,
) -> tuple[str, dict[str, int | float | bool | str | None]]:
    """Return bounded inert provenance for a runtime phase filter.

    A custom filter is trusted for execution but its description is never
    required for persistence.  Missing, raising, or malformed descriptions
    therefore degrade to the stable ``custom``/empty metadata pair.
    """
    if phase_filter is None:
        return "none", {}
    try:
        description = phase_filter.describe()
    except Exception as error:  # pragma: no cover - defensive custom boundary
        logger.warning(
            "phase filter description failed; using custom metadata: %s", error
        )
        return "custom", {}
    if not isinstance(description, FilterProvenance):
        logger.warning("phase filter description is malformed; using custom metadata")
        return "custom", {}
    name = description.name
    parameters = description.parameters
    if (
        not isinstance(name, str)
        or not name
        or len(name) > 64
        or not name.isascii()
        or any(not (character.isalnum() or character in "-_.") for character in name)
        or not isinstance(parameters, dict)
        or len(parameters) > 32
    ):
        logger.warning(
            "phase filter description is out of bounds; using custom metadata"
        )
        return "custom", {}
    for key, value in parameters.items():
        if not isinstance(key, str) or len(key) > 64 or not key.isascii():
            logger.warning(
                "phase filter parameter key is invalid; using custom metadata"
            )
            return "custom", {}
        if isinstance(value, float) and not np.isfinite(value):
            logger.warning(
                "phase filter parameter is non-finite; using custom metadata"
            )
            return "custom", {}
        if not isinstance(value, (str, int, float, bool)) and value is not None:
            logger.warning(
                "phase filter parameter is not a JSON scalar; using custom metadata"
            )
            return "custom", {}
        if isinstance(value, str) and len(value) > 256:
            logger.warning(
                "phase filter parameter string is too long; using custom metadata"
            )
            return "custom", {}
    return name, dict(parameters)


def _raise_unwrap_failed(
    message: str,
    result: Any | None = None,
) -> NoReturn:
    """Raise the typed Stack boundary error after logging its cause."""
    logger.error(message)
    raise UnwrapFailedError(message, result)


# ---------------------------------------------------------------------------
# PROPOSAL-0040 canonical mask-plan integration
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _EffectiveRoi:
    """Mask-aware effective-ROI resolution for one Stack run.

    Attributes
    ----------
    roi
        ROI feeding the existing burst-selection path: the original ROI when
        the mask is inactive or unresolvable, a :class:`~faninsar.data.query.\
Polygons` wrapping the subtracted geometry when reshaped, or ``None``
        when no ROI was configured.
    geometry
        EPSG:4326 shapely geometry of the effective ROI (canonical coreg
        identity input), or ``None`` when the ROI was not reshaped.
    parts
        Ordered polygonal parts of the effective ROI, in EPSG:4326.  Always
        non-empty when ``roi`` is set; ``len(parts) == 1`` for
        :class:`Points`, :class:`BoundingBox`, and single-polygon
        ``Polygons``, and ``> 1`` only for a multi-polygon ``Polygons``.
        ``parts[0]`` equals ``geometry`` for the single-polygon case.
    lineage
        Run-manifest record: ``{}`` for unmasked runs, ``{"mask": "absent",
        "reason": ...}`` after a degraded resolution, and ``{"mask":
        "present", ...}`` with provenance after a resolved mask.

    """

    roi: object | None
    geometry: object | None
    parts: tuple[object, ...] = ()
    lineage: dict[str, object] = field(default_factory=dict)

    @property
    def is_multi_polygon(self) -> bool:
        """True when the effective ROI decomposes to more than one polygon."""
        return len(self.parts) > 1


def _roi_to_geometry(roi: object) -> Any:
    """Convert a Stack ROI into one EPSG:4326 shapely geometry.

    Mirrors ``faninsar.missions.s1.processing._roi_geometry`` so the
    mask subtraction operates on exactly the geometry the burst-selection
    path consumes.
    """
    from shapely.geometry import box

    from faninsar.data.query import BoundingBox

    if isinstance(roi, BoundingBox):
        return box(roi.left, roi.bottom, roi.right, roi.top)
    series = roi.geometry  # Polygons
    union = series.union_all() if hasattr(series, "union_all") else series.unary_union
    crs = getattr(roi, "crs", None)
    if crs is not None and str(crs) != "EPSG:4326":
        import geopandas as gpd

        return gpd.GeoSeries([union], crs=crs).to_crs("EPSG:4326").iloc[0]
    return union


def _polygonal_parts(geometry: Any) -> list[Any]:
    """Return the non-empty polygonal parts of a difference result.

    ``Polygon`` returns ``[geometry]``; ``MultiPolygon`` explodes into its
    member polygons; a ``GeometryCollection`` keeps only the polygonal
    members.  The order follows the geometry's member order so parts are
    stable across calls on the same input.
    """
    from shapely.geometry import MultiPolygon, Polygon

    if geometry is None or geometry.is_empty:
        return []
    if isinstance(geometry, Polygon):
        return [geometry]
    if isinstance(geometry, MultiPolygon):
        return [part for part in geometry.geoms if not part.is_empty]
    parts: list[Any] = []
    for part in getattr(geometry, "geoms", ()):
        if part.is_empty:
            continue
        if isinstance(part, Polygon):
            parts.append(part)
        elif isinstance(part, MultiPolygon):
            parts.extend(sub for sub in part.geoms if not sub.is_empty)
    return parts


def _effective_roi_polygons(parts: list[Any]) -> object:
    """Wrap polygonal effective-ROI parts into a Polygons object."""
    import geopandas as gpd

    from faninsar.data.query import Polygons

    return Polygons(
        gpd.GeoDataFrame(geometry=parts, crs="EPSG:4326"),
        types="desired",
        crs="EPSG:4326",
    )


def _mask_vector_for_roi(plan: MaskPlan, roi: object) -> object | None:
    """Materialize the explicit ROI stage and return excluded geometry only."""
    refs = plan.references("roi")
    if not refs:
        return None
    from faninsar.processing.masking.mask import Mask, VectorMask

    bounds = _roi_to_geometry(roi)
    parts: list[VectorMask] = []
    for definition in plan.for_stage("roi"):
        if definition.kind == "raster":
            # Raster ROI masks require a target grid and therefore cannot be
            # used for geometric subtraction at this seam.
            raise ValueError("ROI stage raster masks require an explicit grid")
        if definition.kind == "vector":
            import geopandas as gpd
            import pyproj
            import shapely.ops

            frame = gpd.read_file(definition.path)
            vector = Mask.from_vector(frame).to_vector()
            transformer = pyproj.Transformer.from_crs(
                vector.crs, "EPSG:4326", always_xy=True
            )
            projected = [
                shapely.ops.transform(transformer.transform, geometry)
                for geometry in vector.geometry
            ]
            clipped = [geometry.intersection(bounds) for geometry in projected]
            parts.append(
                VectorMask(
                    clipped,
                    crs="EPSG:4326",
                    roles=vector.roles,
                    categories=vector.categories,
                    provenance=vector.provenance,
                )
            )
        else:
            recipe = Mask.from_water(
                bounds=tuple(float(value) for value in bounds.bounds),
                provider=definition.provider or "auto",
            )
            parts.append(recipe.to_vector(bounds))
    geometries = [
        geometry
        for vector in parts
        for geometry, role in zip(vector.geometry, vector.roles, strict=True)
        if role == "excluded"
    ]
    if not geometries:
        return None
    return Mask.from_vector(geometries, crs=parts[0].crs).to_vector()


def _resolve_effective_roi(
    roi: BoundingBox | Polygons | None,
    *,
    mask_plan: MaskPlan,
) -> _EffectiveRoi:
    """Subtract only explicitly excluded ROI-stage geometry from the ROI."""
    if roi is None:
        return _EffectiveRoi(roi=None, geometry=None, parts=(), lineage={})
    roi_geometry = _roi_to_geometry(roi)
    if not mask_plan.references("roi"):
        parts = tuple(_polygonal_parts(roi_geometry)) or (roi_geometry,)
        return _EffectiveRoi(
            roi=roi,
            geometry=roi_geometry,
            parts=parts,
            lineage={},
        )
    import shapely

    excluded = _mask_vector_for_roi(mask_plan, roi)
    if excluded is None or not excluded.geometry:
        parts = tuple(_polygonal_parts(roi_geometry)) or (roi_geometry,)
        return _EffectiveRoi(
            roi=roi,
            geometry=roi_geometry,
            parts=parts,
            lineage={},
        )
    geometries = [
        geometry
        for geometry, role in zip(excluded.geometry, excluded.roles, strict=True)
        if role == "excluded"
    ]
    difference = roi_geometry.difference(shapely.union_all(geometries))
    parts = _polygonal_parts(difference)
    if not parts:
        reject_invalid_state("ROI is empty after applying excluded mask geometry")
    return _EffectiveRoi(
        roi=_effective_roi_polygons(parts),
        geometry=parts[0] if len(parts) == 1 else shapely.union_all(parts),
        parts=tuple(parts),
        lineage={"mask_plan": mask_plan.identity},
    )


# ---------------------------------------------------------------------------
# PROPOSAL-0039 product-level mask application (Stack integration, Slice D2)
# ---------------------------------------------------------------------------


def _grid_crs_epsg(grid: Any) -> int | None:
    """Return the EPSG code of a GeoGridSpec CRS.

    ``None`` when the CRS is unresolvable.
    """
    try:
        from pyproj import CRS

        return CRS.from_user_input(grid.crs).to_epsg()
    except Exception as error:  # pragma: no cover - defensive CRS boundary
        logger.debug("geo grid CRS %r is unresolvable: %s", grid.crs, error)
        return None


def _mask_removed_plane(
    mask: object,
    *,
    transform: Any,
    shape: tuple[int, int],
) -> np.ndarray:
    """Return a nearest-neighbour canonical plane on one geographic grid."""
    from faninsar.processing.masking.mask import GridSpec

    target = GridSpec("EPSG:4326", transform, shape=shape)
    result = mask.to_raster(target)
    return np.asarray(result.data, dtype=np.uint8)


def _apply_mask_to_valid_mask(
    valid_mask: np.ndarray | None,
    mask_plane: np.ndarray | None,
) -> np.ndarray | None:
    """Intersect a support mask with the inverted mask (``valid &= ~mask``).

    The mask is a *support* input (PROPOSAL-0038): only plane value ``1``
    (water/removed) removes support and the intersection never touches the
    complex/phase numerics — in particular the mask is never routed through a
    :class:`~faninsar.processing.interferometry.phase_filter.PhaseFilter`.
    ``mask_plane=None`` (mask absent) returns ``valid_mask`` unchanged.
    """
    if mask_plane is None:
        return valid_mask
    removed = np.asarray(mask_plane) != 0
    if valid_mask is None:
        return ~removed
    intersected = np.asarray(valid_mask, dtype=bool).copy()
    intersected &= ~removed
    return intersected


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _software_fingerprint(stack: Stack) -> str:
    """Return a deterministic digest of the producing software stack.

    The fingerprint binds the package version, the mission, and the
    numerical library versions so a product records which software wrote it.
    It is intentionally environment-free: it does not depend on the host,
    CUDA devices, or provider instances, so reopening an unchanged product
    under the same versions stays valid.
    """
    payload = {
        "faninsar": _faninsar_version(),
        "mission": type(stack).__name__,
        "numpy": np.__version__,
    }
    try:
        import torch

        payload["torch"] = str(torch.__version__)
    except ImportError:
        payload["torch"] = None
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _faninsar_version() -> str:
    """Return the installed FanInSAR version, or ``unknown``."""
    try:
        import importlib.metadata

        return str(importlib.metadata.version("FanInSAR"))
    except Exception:
        try:
            from faninsar import __version__

            return str(__version__)
        except Exception:
            return "unknown"


def _dem_sampler_identity(dem: object | None) -> object:
    """Return a JSON-serializable identity for a DEM sampler.

    ``RasterDEM`` exposes a stable content ``identity`` covering array and
    file-backed rasters.  Nested samplers (for example a geoid-adjusted DEM)
    are decomposed through their dataclass fields.  Recipe-style DEMs
    (``SourceDEM``, ``ConstantDEM``, file-backed ``RasterDEM``) fall back to
    the strict science encoder.
    """
    if dem is None:
        return None
    identity = getattr(dem, "identity", None)
    if isinstance(identity, str) and identity:
        return {"type": type(dem).__qualname__, "identity": identity}
    if is_dataclass(dem) and not isinstance(dem, type):
        return {
            "type": f"{type(dem).__module__}.{type(dem).__qualname__}",
            "fields": {
                item.name: _dem_sampler_identity(getattr(dem, item.name))
                for item in fields(dem)
                if not item.name.startswith("_")
            },
        }
    from faninsar.stack.identity import encode_value

    return encode_value(dem)


def _phase_screen_lineage(
    primary_store: CoregisteredSceneStore,
    secondary_store: CoregisteredSceneStore,
    flatten_stage: str,
) -> tuple[str | None, dict[str, dict[str, str]]]:
    """Derive explicit phase-screen lineage from persisted scene units.

    Parameters
    ----------
    primary_store, secondary_store : CoregisteredSceneStore
        Source scene generations for the IFG pair.
    flatten_stage : str
        Validated flattening stage shared by both source generations.

    Returns
    -------
    tuple[str or None, dict[str, dict[str, str]]]
        Phase-screen model and role/unit payload digests.  Coregistration
        artifacts deliberately report no model or screen digest.

    """
    if flatten_stage == "coregistration":
        return None, {}

    stores = (("primary", primary_store), ("secondary", secondary_store))
    models: set[str] = set()
    digests: dict[str, dict[str, str]] = {}
    for role, store in stores:
        # The IFG binds each scene by write id, so a screen is identified by
        # its scene product and unit; the write id stands in for its digest.
        role_digests = {
            unit.tag: store.write_id
            for unit in store.units
            if unit.phase_screen_path is not None
        }
        if role_digests:
            digests[role] = dict(sorted(role_digests.items()))
        for unit in store.units:
            state = unit.phase_state or {}
            model = state.get("range_offset_flatten", state.get("phase_screen_model"))
            if model is not None:
                models.add(str(model))
    if len(models) > 1:
        reject_invalid_state("scene units mix phase-screen models")
    model = next(iter(models), None)
    if model is None and digests:
        reject_invalid_state("phase-screen digests have no declared model")
    return model, digests


def _reclaim_after_stage(
    method: Callable[_P, _R],
) -> Callable[_P, _R]:
    """Run reclaim_checkpoint(kind=stage) when a public Stack method returns."""

    @wraps(method)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        self = args[0]
        try:
            return method(*args, **kwargs)
        finally:
            self._reclaim_accelerator("stage")

    return wrapped


def _writer_stage(
    method: Callable[_P, _R],
) -> Callable[_P, _R]:
    """Hold the one workspace writer lock across one public stage method."""

    @wraps(method)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        self = args[0]
        with self._writer_locked(stage=method.__name__):
            return method(*args, **kwargs)

    return wrapped


def _atomic_write_array(path: Path, array: np.ndarray) -> None:
    """Publish one binary array only after its bytes are durable."""
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("wb") as stream:
            np.asarray(array).tofile(stream)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_write_text(path: Path, text: str) -> None:
    """Publish one text manifest through a same-directory durable rename."""
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _date_to_yyyymmdd(value: object) -> str:
    """Normalize timestamps / strings to ``YYYYMMDD``."""
    if hasattr(value, "strftime"):
        return value.strftime("%Y%m%d")  # type: ignore[union-attr]
    text = str(value).replace("-", "")[:8]
    if len(text) != 8 or not text.isdigit():
        reject_invalid_state(f"cannot parse date id from {value!r}")
    return text


def _pairs_from_factory(
    dates: Sequence[str],
    *,
    max_interval: int = 3,
    max_days: int = 72,
) -> Pairs:
    """Build short-baseline pairs from date ids."""
    from faninsar.core.pair import Pairs, PairsFactory

    if len(dates) < 2:
        return Pairs.from_names([])
    factory = PairsFactory(list(dates))
    return factory.from_interval(max_interval=max_interval, max_days=max_days)


_GEOCODE_ROWS_PER_CHUNK = 256


def _geocode_product_name(product: object) -> str:
    """Return the validated layer name recorded in geocode metadata."""
    name = getattr(product, "name", None)
    if (
        not isinstance(name, str)
        or not name
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
    ):
        message = (
            "geocode product must expose a 'name' that is one safe path "
            f"component; got {name!r}"
        )
        reject(message, ValueError, logger=logger)
    return name


def _geocode_int_pair(product: object, attribute: str) -> tuple[int, int]:
    """Return a validated two-integer product attribute."""
    value = getattr(product, attribute, None)
    if (
        not isinstance(value, tuple)
        or len(value) != 2
        or any(isinstance(entry, bool) or not isinstance(entry, int) for entry in value)
    ):
        message = (
            f"geocode product attribute {attribute!r} must be a two-integer "
            f"tuple; got {value!r}"
        )
        reject(message, ValueError, logger=logger)
    return int(value[0]), int(value[1])


def _geocode_resolve_kind(product: object) -> tuple[GeocodeKind, str | None]:
    """Resolve the kernel from the product's declared physical type.

    The product is the only source of truth.  A raw array carries its type in
    ``RadarDomainProduct.asset_kind``; a committed layer carries it in
    ``ProductLayer.asset_kind``.  There is no per-call override, so the kernel
    can never disagree with the declared physical meaning.
    """
    raw = getattr(product, "asset_kind", None)
    asset_tag = None if raw is None else str(raw)
    if raw is None:
        message = (
            "geocode product must declare asset_kind; construct a "
            "RadarDomainProduct with AssetKind.LABEL for label masks"
        )
        reject(message, ValueError, logger=logger)
    resolved_kind: GeocodeKind | None
    try:
        resolved_kind = ASSET_KIND_GEOCODE_KERNELS.get(AssetKind(raw))
    except (TypeError, ValueError):
        resolved_kind = None
    if resolved_kind is None:
        message = (
            f"geocode could not infer a resampling kernel from asset_kind "
            f"{raw!r}; use a member of faninsar.interferograms.products.AssetKind"
        )
        reject(message, ValueError, logger=logger)
    return resolved_kind, asset_tag


def _geocode_product_identity(
    *,
    name: str,
    kind: str,
    asset_tag: str | None,
    grid: GridSpec,
    full_radar_shape: tuple[int, int],
    looks: Look,
    origin: tuple[int, int],
    extent: tuple[int, int] | None = None,
    selection: frozenset[str] | None = None,
) -> dict[str, object]:
    """Describe the geocode request without hashing input-array values."""
    payload: dict[str, object] = {
        "name": name,
        "kind": kind,
        "asset_kind": asset_tag,
        "grid": {
            "crs": str(grid.crs),
            "transform": [float(value) for value in grid.transform],
            "shape": [int(grid.height), int(grid.width)],
        },
        "full_radar_shape": [int(full_radar_shape[0]), int(full_radar_shape[1])],
        "multilook": [int(looks.range), int(looks.azimuth)],
        "origin": [int(origin[0]), int(origin[1])],
    }
    if extent is not None:
        payload["extent"] = [int(extent[0]), int(extent[1])]
    if selection:
        payload["selection"] = sorted(selection)
    return payload


def _validate_geocode_output(
    target: Path, work_dir: Path, layer: ProductLayer | None
) -> None:
    """Reject destinations that would replace a source or contain products."""
    resolved = target.resolve()
    protected = [work_dir.resolve()]
    if layer is not None:
        protected.append(layer.source.path.resolve())
    if any(resolved == source or resolved in source.parents for source in protected):
        message = f"geocode output cannot replace a source or its ancestor: {target}"
        reject(message, ValueError, logger=logger)
    for parent in resolved.parents:
        item_path = parent / "item.json"
        if item_path.is_file():
            owner = open_product(parent)
            source_path = None if layer is None else layer.source.path.resolve()
            allowed = (
                source_path is not None
                and resolved == source_path / "geocoded" / layer.name
                and (parent == source_path or source_path.is_relative_to(parent))
            )
            if not allowed:
                message = f"geocode output would alter source product {owner.path}"
                reject(message, ValueError, logger=logger)
    if target.exists():
        if not target.is_dir() or target.is_symlink():
            message = f"geocode path must name a product directory: {target}"
            reject(message, ValueError, logger=logger)
        item_path = target / "item.json"
        if item_path.is_file():
            try:
                kind = json.loads(item_path.read_text(encoding="utf-8"))["properties"][
                    "faninsar:kind"
                ]
            except (OSError, ValueError, KeyError, TypeError):
                kind = None
            if kind is not None and kind != GEOCODED_KIND:
                message = f"geocode output cannot replace source product {target}"
                reject(message, ValueError, logger=logger)
        elif any(target.iterdir()):
            message = f"geocode output contains unrelated files: {target}"
            reject(message, ValueError, logger=logger)


def _load_geocoded_product(
    target_dir: Path,
    name: str,
    identity: Mapping[str, object],
    grid: GridSpec,
    *,
    inputs: Mapping[str, str] | None = None,
) -> GeocodedRaster | None:
    """Return the committed geocoded child when its identity matches.

    A present child with a mismatched identity or a stale source binding
    fails with an actionable error; only a matching one is reused. A
    missing child returns ``None``.
    """
    from faninsar.io.storage.product import open_product

    item_path = target_dir / "item.json"
    if not item_path.is_file():
        return None
    product = open_product(target_dir, kind=GEOCODED_KIND)
    if product.properties.get("faninsar:geocode") != identity:
        message = (
            f"persisted geocode product {name!r} exists with a different "
            "identity (grid, kernel, or source content changed); pass "
            "overwrite=True to replace it"
        )
        reject(message, ValueError, logger=logger)
    if inputs is not None and product.inputs != inputs:
        stale = [
            key
            for key, write_id in inputs.items()
            if product.inputs.get(key) != write_id
        ]
        message = (
            f"persisted geocode product {name!r} is bound to a replaced "
            f"source ({', '.join(sorted(stale))}); pass overwrite=True to "
            "regenerate it"
        )
        reject(message, ValueError, logger=logger)
    import rasterio

    from faninsar.processing.geocoding.geocoder import GeocodedRaster

    with rasterio.open(product.asset_path("values")) as source:
        values = source.read(1)
        # A current product embeds validity as the file's internal mask; an
        # older product declared it as a separate ``valid`` asset. Both layouts
        # must read, because a workspace predating the merge is still valid
        # input. Reading the mask is lossless: it reproduces the exact plane the
        # writer encoded.
        embedded = source.read_masks(1).astype(bool) if source.count else None
    if "valid" in product.assets:
        with rasterio.open(product.asset_path("valid")) as source:
            valid = source.read(1).astype(bool)
    elif embedded is not None:
        valid = embedded
    else:
        valid = np.ones(values.shape, dtype=bool)
    return GeocodedRaster(values=values, valid=valid, grid=grid)


def _commit_geocoded_product(
    target_dir: Path,
    name: str,
    identity: Mapping[str, object],
    raster: GeocodedRaster,
    *,
    inputs: Mapping[str, str] | None,
    overwrite: bool,
) -> None:
    """Commit one geocoded child product (COG payloads and ``item.json``).

    Payloads are written into the kernel's staging directory and the Item
    last, so an interrupted commit leaves the previous product intact.
    """
    from affine import Affine

    from faninsar.io.raster import write_cog
    from faninsar.io.storage.product import publish_product
    from faninsar.processing.geometry.grids import GeoGrid

    values = np.asarray(raster.values)
    if values.dtype == np.bool_:
        values = values.astype(np.uint8)
    # All integer codes, including zero, may occur inside the embedded mask.
    nodata = float("nan") if np.issubdtype(values.dtype, np.floating) else None
    geogrid = GeoGrid(
        Affine(*raster.grid.transform),
        raster.grid.shape,
        raster.grid.crs,
    )

    def write_payloads(staging: Path) -> dict[str, dict[str, str]]:
        # One payload carries both the samples and the support plane: the mask
        # is an internal GeoTIFF mask, so a reader sees a single self-contained
        # file. A separate ``valid.tif`` would duplicate what the mask already
        # says, at no saving (an embedded mask measured smaller than a plain
        # raster because masked samples compress better).
        values_name = "values.tif"
        write_cog(
            values,
            staging / values_name,
            geogrid,
            nodata=nodata,
            dtype=str(values.dtype),
            mask=np.asarray(raster.valid, dtype=bool),
            overwrite=True,
        )
        return {
            "values": {
                "href": values_name,
                "type": "image/tiff; application=geotiff; profile=cloud-optimized",
            },
        }

    publish_product(
        target_dir,
        kind=GEOCODED_KIND,
        properties={
            "faninsar:name": name,
            "faninsar:geocode": dict(identity),
            "faninsar:grid": {
                "crs": str(raster.grid.crs),
                "transform": [float(v) for v in raster.grid.transform],
                "shape": [int(raster.grid.height), int(raster.grid.width)],
            },
        },
        write_payloads=write_payloads,
        inputs=dict(inputs or {}),
        overwrite=overwrite,
    )


@dataclass(init=False, repr=False, eq=False)
class Stack(FanInSARDisplayMixin, xr.DataTree, ABC):
    """Multi-scene InSAR session with Reference-relative coregistration.

    Parameters
    ----------
    catalog : SceneCatalog
        Date → product paths.
    config : StackConfig
        Session defaults (work_dir, coreg_mode, multilook, …).
    pairs : Pairs, optional
        Interferogram network. Default: short-baseline auto.
    misreg_pairs : Pairs, optional
        Misregistration measurement network. Default: shorter auto subset.
    reference : str, optional
        Reference date id. Default: earliest catalog date.
    acquisitions : Acquisition, optional
        Optional domain Acquisition index (informational).

    Notes
    -----
    The tree presents committed products. Copying or transforming it with
    xarray returns a data snapshot without a live Stack workspace.
    Editing tree nodes changes the in-memory view only. A new product
    generation replaces the corresponding view.

    ``grid`` is the authoritative shared output grid for DEMs, masks, and
    geographic products. An explicit ``StackConfig.grid`` always wins. With
    ``grid="utm_ups"``, ROI precedence is an explicit ``resolve_grid(roi=...)``
    override, then ``StackConfig.roi``, then the deterministic union of
    selected acquisition/swath/burst footprints. The centre chooses UTM or
    UPS. Cross-zone, UTM/UPS-boundary, antimeridian, and large projected
    extents warn and continue; an explicit seam-crossing ROI fails before
    provider planning or allocation. Resource limits still fail closed.

    """

    _sensor_registry_key: ClassVar[str | None] = None
    _default_nlooks_divisor: ClassVar[float] = 1.0
    _selection_facts_cache: tuple[AcquisitionFacts, ...] | None = field(
        default=None, init=False, repr=False
    )

    config: StackConfig
    _inputs_state: PreparedStackData | None = field(default=None, repr=False)
    preparation_report: PreparationReport | None = field(default=None, repr=False)
    dask_client: Any | None = field(default=None, repr=False)
    scene_provider: StackSceneProvider | None = field(default=None, repr=False)
    arcs: list[MisregArc] = field(default_factory=list)
    date_misreg: DateMisreg | None = None
    _nesd_skipped_no_windows: bool = False
    _misreg_solution: Any | None = field(default=None, repr=False)
    _misreg_solution_key: str | None = field(default=None, repr=False)
    _misreg_quality: Any | None = field(default=None, repr=False)
    _misreg_measure_failures: dict[str, str] = field(default_factory=dict, repr=False)
    _misreg_strict: bool = field(default=False, repr=False)
    _writer_lock_depth: int = field(default=0, repr=False)
    _interrupted_reports: tuple[str, ...] = field(default=(), repr=False)
    pair_states: dict[str, Any] = field(default_factory=dict)
    ifg_dirs: list[Path] = field(default_factory=list)
    _prepared: bool = False
    intent_revision: int = 0
    verification: Literal["fast", "strict"] = field(default="fast", repr=False)
    _verified_source_identities: dict[str, str] = field(
        default_factory=dict, repr=False
    )
    _mission_prepared: MissionPreparedInputs | None = field(default=None, repr=False)
    _product_snapshot: tuple[str, InterferogramProductIndex] | None = field(
        default=None, repr=False
    )
    _effective_roi_resolution: _EffectiveRoi | None = field(default=None, repr=False)
    _materialized_masks: dict[tuple[tuple[str, ...], str], object] = field(
        default_factory=dict, repr=False
    )
    _committed_mask_products: dict[tuple[str, str], str] = field(
        default_factory=dict, repr=False
    )
    _persisted_mask_products: dict[tuple[str, str], Product] = field(
        default_factory=dict, repr=False
    )
    _radar_projected_masks: dict[str, np.ndarray] = field(
        default_factory=dict, repr=False
    )
    _radar_mask_identities: dict[tuple[str, tuple[int, int], tuple[int, int]], str] = (
        field(default_factory=dict, repr=False)
    )
    _dem_source: SourceDEM | None = field(default=None, repr=False)
    _missing_recorded_dem: bool = field(default=False, repr=False)
    _dem_wgs84: RasterDEM | None = field(default=None, repr=False)
    repair_report: Any | None = field(default=None, repr=False)

    def __init__(
        self,
        *,
        config: StackConfig,
        catalog: SceneCatalog | None = None,
        pairs: Pairs | None = None,
        misreg_pairs: Pairs | None = None,
        reference: str | None = None,
        acquisitions: Acquisition | None = None,
        **runtime: Any,
    ) -> None:
        """Initialize configured state, optionally with locally restored inputs."""
        xr.DataTree.__init__(self)
        self._product_node_stamps: dict[str, tuple[Any, ...]] = {}
        self._refreshing_product_nodes = False
        for item in fields(self):
            if item.default_factory is not MISSING:
                setattr(self, item.name, item.default_factory())
            elif item.default is not MISSING:
                setattr(self, item.name, deepcopy(item.default))
        if config.nlooks_divisor is None:
            config = replace(
                config,
                nlooks_divisor=float(type(self)._default_nlooks_divisor),
            )
        self.config = config
        self._request_config = replace(config, extra=dict(config.extra))
        self.request = freeze({})
        if catalog is not None:
            dates = catalog.dates
            self._inputs_state = PreparedStackData(
                catalog,
                pairs
                if pairs is not None
                else _pairs_from_factory(dates, max_interval=3, max_days=72),
                misreg_pairs
                if misreg_pairs is not None
                else _pairs_from_factory(dates, max_interval=2, max_days=36),
                reference or dates[0],
                acquisitions,
            )
        for name, value in runtime.items():
            if name not in {item.name for item in fields(self)}:
                message = f"unknown Stack runtime field {name}"
                reject(message, TypeError, logger=logger)
            setattr(self, name, value)
        self.__post_init__()

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any] | None = None,
        coords: Mapping[str, Any] | None = None,
        *,
        name: str | None = None,
        nested: bool = False,
    ) -> xr.DataTree:
        """Build a data-only tree using the native xarray constructor."""
        return xr.DataTree.from_dict(data, coords, name=name, nested=nested)

    def _copy_node(
        self, inherit: bool, deep: bool = False, memo: dict[int, Any] | None = None
    ) -> xr.DataTree:
        """Copy the tree data without cloning the Stack workspace handle."""
        dataset = self.to_dataset(inherit=inherit)
        data = dataset._copy(deep=deep, memo=memo)
        return xr.DataTree(data, name=self.name)

    def _preparation_candidate(self) -> Self:
        """Clone the session state for unpublished input preparation."""
        candidate = type(self).__new__(type(self))
        xr.DataTree.__init__(candidate, name=self.name)
        candidate.__dict__.update(self.__dict__)
        candidate._product_node_stamps = {}
        candidate._refreshing_product_nodes = False
        return candidate

    @property
    def children(self) -> Mapping[str, xr.DataTree]:
        """Return this tree's child nodes at the current product generation."""
        if getattr(_displaying_stack, "value", None) is self:
            return super().children
        return self._refresh_product_nodes(
            "scenes", "interferograms", allow_unavailable=True
        )

    @children.setter
    def children(self, value: Mapping[str, xr.DataTree]) -> None:
        self._set_tree_children(value)

    @children.deleter
    def children(self) -> None:
        self._set_tree_children(None)

    def _set_tree_children(self, value: Mapping[str, xr.DataTree] | None) -> None:
        """Suspend automatic refresh while xarray attaches or detaches nodes."""
        with _product_node_lock:
            was_refreshing = self._refreshing_product_nodes
            self._refreshing_product_nodes = True
            try:
                if value is None:
                    xr.DataTree.children.fdel(self)
                else:
                    xr.DataTree.children.fset(self, value)
            finally:
                self._refreshing_product_nodes = was_refreshing

    def __getattr__(self, name: str) -> Any:
        """Avoid refreshing live products for absent rich-display probes."""
        if name.startswith(("_ipython_", "_repr_")):
            message = f"{type(self).__name__!r} object has no attribute {name!r}"
            raise AttributeError(message)
        return super().__getattr__(name)

    @contextmanager
    def _display_current_products(self) -> Iterator[None]:
        """Refresh once and keep one coherent product view while rendering."""
        if getattr(_displaying_stack, "value", None) is self:
            yield
            return
        with _product_node_lock:
            previous = getattr(_displaying_stack, "value", None)
            _displaying_stack.value = self
            try:
                self._refresh_product_nodes(
                    "scenes", "interferograms", allow_unavailable=True
                )
                yield
            finally:
                _displaying_stack.value = previous

    _faninsar_display_context = _display_current_products

    def _faninsar_display_model(self) -> tuple[DisplayModel, DisplaySettings]:
        """Project default-only product families as their public dataset views."""
        model, settings = super()._faninsar_display_model()
        family_types = {
            "scenes": "SceneDataset",
            "interferograms": "InterferogramDataset",
            "timeseries": "TimeSeriesDataset",
        }
        children = []
        for family in model.node.children:
            if family.name not in family_types:
                children.append(family)
                continue
            dataset_type = family_types[family.name]
            if (
                len(family.children) == 1
                and family.children[0].name == "default"
                and not (
                    family.sizes
                    or any(not coord.inherited for coord in family.coordinates)
                    or family.data_vars
                    or family.attrs
                )
            ):
                children.append(
                    replace(
                        family.children[0],
                        name=family.name,
                        path=family.path,
                        type_label=dataset_type,
                    )
                )
            else:
                children.append(
                    replace(
                        family,
                        type_label="Group",
                        children=tuple(
                            replace(child, type_label=dataset_type)
                            for child in family.children
                        ),
                    )
                )
        return replace(
            model, node=replace(model.node, children=tuple(children))
        ), settings

    def __str__(self) -> str:
        """Return the current text representation."""
        return repr(self)

    def __iter__(self) -> Iterator[str]:
        """Iterate over the variables and child names at the root."""
        return chain(self.data_vars, self.children)

    def __bool__(self) -> bool:
        """Return whether the root has data variables or child nodes."""
        return bool(len(self))

    def _product_node_stamp(self, name: str) -> tuple[Any, ...]:
        """Fingerprint published Item metadata without inspecting raster assets."""
        root = self.config.work_dir
        patterns = ["coreg/*/item.json"]
        inputs = self._inputs_state
        topology: tuple[Any, ...] = (id(inputs),)
        if inputs is not None:
            patterns.append(f"layout/{inputs.reference}/item.json")
        if name == "interferograms" and inputs is not None:
            looks = coerce_looks(self.config.multilook)
            view = f"ml_{looks.range}x{looks.azimuth}"
            patterns.append("ifg/bursts/ml_*/*/*/item.json")
            topology += (view, tuple(inputs.pairs.to_names()))
        records = []
        for pattern in patterns:
            for path in sorted(root.glob(pattern)):
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    # A writer can replace the committed directory between
                    # traversal and stat. The second stamp checks admission.
                    continue
                records.append((path, stat.st_ino, stat.st_mtime_ns, stat.st_size))
        if name == "interferograms" and inputs is not None:
            merged_records = []
            for merged_root in sorted((root / "ifg").glob("ml_*")):
                try:
                    entries = os.scandir(merged_root)
                except (FileNotFoundError, NotADirectoryError):
                    continue
                with entries:
                    for entry in entries:
                        try:
                            is_directory = entry.is_dir()
                        except FileNotFoundError:
                            continue
                        if not is_directory:
                            continue
                        for branch in ("", "unwrap", "complex_ion", "unwrap_ion"):
                            path = Path(entry.path, branch, "item.json")
                            try:
                                stat = path.stat()
                            except (FileNotFoundError, NotADirectoryError):
                                continue
                            merged_records.append(
                                (path, stat.st_ino, stat.st_mtime_ns, stat.st_size)
                            )
            records.extend(sorted(merged_records))
        named = self.config.work_dir / "named_products" / name / "heads"
        if named.is_dir():
            for path in sorted(named.iterdir()):
                if path.is_file() and not path.name.startswith("."):
                    stat = path.stat()
                    records.append((path, stat.st_ino, stat.st_mtime_ns, stat.st_size))
        return (*topology, tuple(records))

    def _refresh_product_nodes(
        self, *names: str, allow_unavailable: bool = False
    ) -> Mapping[str, xr.DataTree]:
        """Replace product nodes only when their committed metadata changes."""
        # DataTree attaches through its public children descriptor. Reentry
        # sees the nodes being attached, while other readers wait. The lock
        # lives outside Stack so lazy reads can serialize the session state.
        with _product_node_lock:
            if self._refreshing_product_nodes:
                return super().children
            self._refreshing_product_nodes = True
            try:
                children = dict(super().children)
                stamps = {}
                for name in names:
                    stamp = self._product_node_stamp(name)
                    if (
                        self._product_node_stamps.get(name) == stamp
                        and name in children
                        and (allow_unavailable or "default" in children[name].children)
                    ):
                        continue
                    try:
                        group = self._product_group(name)
                        if name == "interferograms":
                            dataset = group._default_leaf()
                        else:
                            dataset = self._scene_collection().as_dataset()
                            if "default" in group._names() or (
                                dataset.data_vars and all(dataset.sizes.values())
                            ):
                                dataset = group.default
                        if self._product_node_stamp(name) != stamp:
                            reject_invalid_state(
                                f"{name} changed during inspection; retry the read"
                            )
                    except InvalidProcessingStateError as error:
                        if not allow_unavailable:
                            raise
                        dataset = xr.Dataset(
                            attrs={
                                "representation": "unavailable",
                                "reason": str(error),
                            }
                        )
                    stamps[name] = stamp
                    group_children = {}
                    if (
                        dataset is not None
                        and dataset.attrs.get("representation") != "unavailable"
                        and (
                            name == "interferograms"
                            or (dataset.data_vars and all(dataset.sizes.values()))
                        )
                    ):
                        group_children["default"] = xr.DataTree(dataset)
                    for product_name in group:
                        group_children[product_name] = xr.DataTree(group[product_name])
                    group_data = (
                        dataset
                        if dataset is not None
                        and dataset.attrs.get("representation") == "unavailable"
                        else None
                    )
                    children[name] = xr.DataTree(group_data, children=group_children)
                timeseries_children = {}
                timeseries_group = self._product_group("timeseries")
                current_timeseries = (
                    timeseries_group.default
                    if "default" in timeseries_group._names()
                    else self._default_timeseries()
                )
                if current_timeseries is not None:
                    timeseries_children["default"] = xr.DataTree(current_timeseries)
                for product_name in timeseries_group:
                    timeseries_children[product_name] = xr.DataTree(
                        timeseries_group[product_name]
                    )
                children["timeseries"] = xr.DataTree(children=timeseries_children)
                self.children = children
                self._product_node_stamps.update(stamps)
                return super().children
            finally:
                self._refreshing_product_nodes = False

    @classmethod
    def configure(cls, *, config: StackConfig, request: Mapping[str, Any]) -> Self:
        """Capture a source request without reading or publishing inputs."""
        stack = cls(config=config)
        stack.request = freeze(request)
        return stack

    def _resolved_inputs(self) -> PreparedStackData:
        if self._inputs_state is None:
            reject_invalid_state("Stack inputs are not prepared; call prepare_data()")
        return self._inputs_state

    @property
    def catalog(self) -> SceneCatalog:
        """Return the installed local acquisition catalog."""
        return self._resolved_inputs().catalog

    def _active_plan(self) -> tuple[tuple[str, ...], Pairs]:
        """Read one atomically published plan, or the prepared defaults."""
        from faninsar.core.pair import Pairs

        inputs = self._resolved_inputs()
        path = self.config.work_dir / "plan.json"
        if not path.is_file():
            return tuple(inputs.catalog.dates), inputs.pairs
        with path.open(encoding="utf-8") as stream:
            document = json.load(stream)
        return tuple(document["dates"]), Pairs.from_names(document["pairs"])

    @property
    def dates(self) -> tuple[str, ...]:
        """Return the dates in the active processing plan."""
        return self._active_plan()[0]

    @property
    def pairs(self) -> Pairs:
        """Return the interferogram graph in the active processing plan."""
        return self._active_plan()[1]

    def set_plan(
        self,
        *,
        dates: Sequence[str] | None = None,
        pairs: Pair | Pairs | str | Iterable[Pair | str] | None = None,
    ) -> Self:
        """Atomically replace the default dates and interferogram graph.

        Parameters
        ----------
        dates : sequence of str, optional
            Unique available dates. Omission retains the current dates.
        pairs : Pair, Pairs, str, or iterable of Pair or str, optional
            Unique non-self edges within the resulting dates. Omission retains
            existing edges whose endpoints remain in the selected dates.

        Returns
        -------
        Stack
            This Stack with the new durable plan.

        Raises
        ------
        ValueError
            If dates or edges are invalid or unavailable.

        """
        from faninsar.core.pair import normalize_pair_selection
        from faninsar.stack.identity import _write_stack_document
        from faninsar.stack.preparation import reentrant_writer_guard

        with reentrant_writer_guard(self.config.work_dir):
            current_dates, current_pairs = self._active_plan()
            selected = list(current_dates if dates is None else dates)
            if any(not isinstance(date, str) for date in selected):
                reject("plan dates must be date strings", ValueError, logger=logger)
            if len(set(selected)) != len(selected):
                reject("plan dates must be unique", ValueError, logger=logger)
            unavailable = set(selected) - set(self.catalog.dates)
            if unavailable:
                reject(
                    f"plan dates are unavailable: {sorted(unavailable)}",
                    ValueError,
                    logger=logger,
                )
            selected = sorted(selected)
            if pairs is None:
                edges = [
                    edge
                    for edge in _iter_pair_dates(current_pairs)
                    if set(edge) <= set(selected)
                ]
            else:
                graph, _ = normalize_pair_selection(pairs, unique=True)
                edges = _iter_pair_dates(graph)
            if any(first == second for first, second in edges):
                reject("plan pairs must not be self edges", ValueError, logger=logger)
            if len(set(edges)) != len(edges):
                reject("plan pairs must be unique", ValueError, logger=logger)
            if any(
                first not in selected or second not in selected
                for first, second in edges
            ):
                reject(
                    "plan pair endpoints must belong to plan dates",
                    ValueError,
                    logger=logger,
                )
            plan_changed = (
                tuple(selected),
                tuple(sorted(edges)),
            ) != (
                tuple(sorted(current_dates)),
                tuple(sorted(_iter_pair_dates(current_pairs))),
            )
            _write_stack_document(
                self.config.work_dir / "plan.json",
                {"dates": selected, "pairs": [f"{a}_{b}" for a, b in sorted(edges)]},
            )
            if plan_changed:
                self._clear_products()
                self._refresh_products()
        return self

    @property
    def misreg_pairs(self) -> Pairs:
        """Return the resolved misregistration network."""
        return self._resolved_inputs().misreg_pairs

    @property
    def reference(self) -> str:
        """Return the configured explicit or resolved default reference."""
        return self._resolved_inputs().reference

    @property
    def acquisitions(self) -> Acquisition | None:
        """Return the installed acquisition index."""
        return self._resolved_inputs().acquisitions

    @property
    def data_ready(self) -> bool:
        """Whether a nonempty qualified ready set is installed."""
        from faninsar.stack.preparation import unavailable_local_inputs

        return (
            self._prepared
            and self._inputs_state is not None
            and not unavailable_local_inputs(self)
        )

    @abstractmethod
    def _prepare_inputs(self, context: PreparationContext) -> PreparedInputs:
        """Qualify mission inputs and return results for common finalization."""

    def prepare_data(
        self,
        *,
        on_error: Literal["warn", "raise"] = "warn",
        offline: bool = False,
        budget: RemoteResourceBudget | None = None,
    ) -> PreparationReport:
        """Explicitly prepare inputs, retaining independent ready targets.

        Parameters
        ----------
        on_error : {"warn", "raise"}, default="warn"
            Report expected target failures or raise with the partial report.
        offline : bool, default=False
            Require local dependencies without remote acquisition.
        budget : RemoteResourceBudget, optional
            Remote execution policy, independent of catalog item selection.

        Returns
        -------
        PreparationReport
            Original requested, ready and failed target membership.

        """
        return prepare_stack_data(
            self, on_error=on_error, offline=offline, budget=budget
        )

    def _establish_workspace(self) -> None:
        """Publish the fully enriched configured intent before factory return.

        Mission factories call this once, after their own request enrichment,
        so the returned Stack is immediately reopenable. No transfer, catalog
        query or scientific stage runs here.
        """
        from faninsar.stack.workspace import publish_intent

        state = publish_intent(self, on_error="raise")
        self.intent_revision = state.revision
        if state.conflicts:
            self._prepared = False

    @contextmanager
    def _writer_locked(self, *, stage: str) -> Iterator[None]:
        """Hold one OS-owned workspace writer lock for one stage call.

        The lock is re-entrant within one Stack object so a public stage may
        call another stage without opening a second OS lock on the same file.
        Only the outermost acquisition reconciles a durable report left
        unfinished by a previous process, because OS lock ownership is the
        only evidence that no writer is still alive.

        Parameters
        ----------
        stage : str
            Stage name used for diagnostics.

        Yields
        ------
        None
            While this Stack owns the workspace writer lock.

        """
        if self._writer_lock_depth:
            self._writer_lock_depth += 1
            try:
                yield
            finally:
                self._writer_lock_depth -= 1
            return
        from faninsar.stack.preparation import reentrant_writer_guard

        with reentrant_writer_guard(Path(self.config.work_dir)):
            self._writer_lock_depth = 1
            try:
                self._reconcile_interrupted_report(stage=stage)
                yield
            finally:
                self._writer_lock_depth = 0

    def _reconcile_interrupted_report(self, *, stage: str) -> None:
        """Mark an unfinished prior attempt interrupted while holding the lock."""
        from faninsar.stack.reporting import ReportWriter

        try:
            report = ReportWriter.load_latest(
                self.config.work_dir, reconcile_interrupted=True
            )
        except Exception as error:  # pragma: no cover - local report I/O failure
            logger.warning("Coregistration report could not be inspected: %s", error)
            return
        if report is None or not report.interrupted:
            return
        logger.warning(
            "Coregistration attempt %s did not finish; %s reconciles it as interrupted",
            report.attempt_id,
            stage,
        )
        self._interrupted_reports = (*self._interrupted_reports, report.attempt_id)

    def _reconciliation_scope(self) -> dict[str, object] | None:
        """Return the durable evidence of attempts reconciled by this process."""
        if not self._interrupted_reports:
            return None
        return {
            "reconciled_interrupted_attempts": list(self._interrupted_reports),
        }

    def extend(
        self,
        *,
        search: Any = None,
        paths: Sequence[str | Path] | None = None,
        roi: object | None = None,
        bursts: object | None = None,
        swaths: Sequence[str] | None = None,
        on_error: Literal["warn", "raise"] = "warn",
    ) -> Any:
        """Add targets to the existing workspace intent by union.

        Source additions accept either a mission search result (Sentinel-1)
        or additional local paths, never both. ``roi`` is a union with the
        existing region, not a replacement. Reference, grid/CRS/resolution,
        alignment and scientific method stay fixed.

        Parameters
        ----------
        search : Any, optional
            Mission search result to union.
        paths : sequence of path-like, optional
            Additional local source paths.
        roi : spatial, optional
            Additional region of interest.
        bursts : BurstSelection, optional
            Additional burst selection.
        swaths : sequence of str, optional
            Additional sub-swaths.
        on_error : {"warn", "raise"}, default="warn"
            Legacy adoption policy.

        Returns
        -------
        ExtensionReport
            Accepted additions and the resulting intent revision.

        """
        from faninsar.stack.workspace import extend_intent

        return extend_intent(
            self,
            search=search,
            paths=paths,
            roi=roi,
            bursts=bursts,
            swaths=swaths,
            on_error=on_error,
        )

    def _extend_request(
        self,
        request: Mapping[str, Any],
        *,
        search: Any = None,
        paths: Sequence[str | Path] | None = None,
    ) -> dict[str, Any]:
        """Return one mission source request extended by additive selectors.

        The base implementation supports local path unions for local source
        modes. Remote search extension belongs to the mission adapter.
        """
        if search is not None:
            message = f"{type(self).__name__} does not support search extension"
            reject(message, ValueError, logger=logger)
        if paths is not None:
            kind = request.get("kind")
            if kind not in ("safes", "rslc"):
                message = (
                    f"{type(self).__name__} cannot add local paths to a "
                    f"{kind!r} workspace; start a new work_dir"
                )
                reject(message, ValueError, logger=logger)
            current = tuple(str(path) for path in request.get("paths") or ())
            additions = tuple(str(Path(path).absolute()) for path in paths)
            return {**dict(request), "paths": [*current, *additions]}
        return dict(request)

    @property
    def coregistration_report(self) -> Any:
        """Return the newest persisted coregistration diagnostic view.

        The report is a diagnostic snapshot, never completion authority. A
        missing or unreadable attempt returns ``None``.
        """
        from faninsar.stack.reporting import ReportWriter

        return ReportWriter.load_latest(self.config.work_dir)

    def _new_report_writer(self) -> Any:
        """Create one durable attempt writer, tolerating report I/O failure."""
        from faninsar.stack.reporting import ReportWriter

        grid = self.config.grid
        grid_text = grid if isinstance(grid, str) else str(getattr(grid, "crs", grid))
        reference = None if self._inputs_state is None else self._inputs_state.reference
        try:
            writer = ReportWriter(
                self.config.work_dir,
                intent_revision=self.intent_revision,
                mode=self.config.coreg_mode,
                grid=grid_text,
                reference=reference,
                verification=self.verification,
                scope=self._reconciliation_scope(),
            )
        except Exception as error:  # pragma: no cover - local report I/O failure
            logger.warning("Coregistration report could not be created: %s", error)
            return None
        self._coregistration_report = writer.report
        return writer

    def _finish_report_failed(
        self,
        writer: Any,
        error: BaseException,
        *,
        unit_id: str,
        stage: str = "coregistration",
        finalize: bool = True,
    ) -> None:
        """Persist one failed unit without ever masking ``error``.

        ``finalize=False`` records the unit failure but leaves the attempt
        open, so a nested stage that shares the parent's writer never closes
        the combined attempt. The outer owner finalizes it exactly once. A
        report write or finalization failure is logged and swallowed: the
        original exception stays the caller's failure.
        """
        if writer is None:
            return
        if writer.report.finished_at is not None:
            logger.debug(
                "Coregistration report is already finalized; not recording %s",
                type(error).__name__,
            )
            return
        try:
            writer.record(
                stage=stage,
                unit_id=unit_id,
                status="failed",
                reason_code=type(error).__name__,
                message=error,
            )
        except Exception as report_error:  # pragma: no cover - report I/O
            logger.warning(
                "Coregistration report could not record the failure: %s",
                report_error,
            )
        if finalize:
            try:
                writer.finish(outcome="failed")
            except Exception as report_error:  # pragma: no cover - report I/O
                logger.warning(
                    "Coregistration report could not be finalized: %s",
                    report_error,
                )
                return
        self._coregistration_report = writer.report

    @_writer_stage
    def prepare_and_coregister(
        self,
        *,
        on_error: Literal["warn", "raise"] = "warn",
        offline: bool = False,
        budget: RemoteResourceBudget | None = None,
        dates: Sequence[str] | None = None,
        overwrite: bool = False,
        merge: bool = False,
        verification: Literal["fast", "strict"] | None = None,
        strict: bool = False,
    ) -> Any:
        """Prepare inputs and coregister under one diagnostic attempt.

        The returned report includes preparation dispositions and the final
        coregistration records. Preparation and processing remain distinct
        stages; this entry point authorizes both in one call.

        Parameters
        ----------
        on_error : {"warn", "raise"}, default="warn"
            Preparation policy for unavailable independent targets.
        offline : bool, default=False
            Require local preparation dependencies without acquisition.
        budget : RemoteResourceBudget, optional
            Remote execution policy for preparation.
        dates : sequence of str, optional
            Secondary dates to coregister; defaults to every non-Reference.
            The streaming callback and the terminal pass both honour this
            selection.
        overwrite : bool, default=False
            Recompute selected coregistration products. A date already
            computed by the streaming callback is not recomputed by the
            terminal pass.
        merge : bool, default=False
            Publish merged scene products after coregistration.
        verification : {"fast", "strict"}, optional
            Override the session reuse-integrity policy for this call.
        strict : bool, default=False
            Require every planned NESD edge and every published target to
            succeed instead of warning about reference-connected omissions.

        Returns
        -------
        CoregistrationReport
            The finished combined diagnostic attempt.

        """
        from faninsar.stack.reporting import ReportWriter

        if verification is not None:
            if verification not in ("fast", "strict"):
                message = (
                    f"verification must be 'fast' or 'strict'; got {verification!r}"
                )
                reject(message, ValueError, logger=logger)
            self.verification = verification
        writer = self._new_report_writer()
        requested = None if dates is None else [str(date) for date in dates]
        # Do not resolve the Reference here: a configured Stack has no
        # prepared inputs yet. The callback excludes it after qualification.
        selected = None if requested is None else set(requested)
        completed: list[str] = []
        # Default to preparation; the streaming callback switches this so a
        # scene failure is classified as coregistration, not preparation.
        failure_stage = ["preparation", "prepare_data"]

        def _on_ready(ready_stack: Stack, ready_dates: tuple[str, ...]) -> None:
            """Coregister or measure only dates preparation just qualified."""
            del ready_stack
            failure_stage[:] = ["coregistration", "coregister_scenes"]
            usable = tuple(str(date) for date in ready_dates)
            if self.config.coreg_mode == "nesd":
                self._measure_ready_misreg(
                    usable, overwrite=overwrite, _report_writer=writer
                )
                return
            if selected is not None and not selected:
                # An explicit empty selection authorizes no scene work at all.
                return
            secondary = tuple(
                date
                for date in usable
                if date != self.reference and (selected is None or date in selected)
            )
            if not secondary:
                return
            self.coregister_scenes(
                dates=secondary,
                overwrite=overwrite,
                merge=False,
                _report_writer=writer,
                _finish_report=False,
            )
            completed.extend(date for date in secondary if date not in completed)

        try:
            from faninsar.stack.preparation_pipeline import run_preparation_pipeline

            preparation = run_preparation_pipeline(
                self,
                on_error=on_error,
                offline=offline,
                budget=budget,
                on_ready=_on_ready,
            )
        except BaseException as error:
            # The nested stage may have recorded its own unit without closing
            # the attempt. This outer owner records the summary and finalizes
            # once; report failures never replace the original exception.
            self._finish_report_failed(
                writer,
                error,
                unit_id=failure_stage[1],
                stage=failure_stage[0],
            )
            raise
        if writer is not None:
            self._record_preparation(writer, preparation)
        try:
            if self.config.coreg_mode == "nesd":
                # The measurement attempt is now terminal: close it with one
                # solve before the final corrected products.
                self.measure_misreg(overwrite=False, strict=strict)
                self._ensure_misreg_solution(strict=strict)
            if overwrite and completed:
                # The streaming callbacks already forced these products. The
                # final pass finishes only requested dates they did not reach.
                finished = set(completed)
                remaining = (
                    [
                        date
                        for date in self.catalog.dates
                        if date != self.reference and date not in finished
                    ]
                    if requested is None
                    else [date for date in requested if date not in finished]
                )
                self.coregister_scenes(
                    dates=remaining,
                    overwrite=True,
                    merge=merge,
                    _report_writer=writer,
                    _finish_report=False,
                )
                if merge:
                    # Merged products are published per pass; cover the dates
                    # the callback already coregistered without recomputing.
                    polygon_rois = self._roi_polygon_rois()
                    polygons = (
                        list(range(len(polygon_rois)))
                        if polygon_rois is not None
                        else [None]
                    )
                    self._publish_merged_scenes(completed, polygons, overwrite=True)
            else:
                self.coregister_scenes(
                    dates=dates,
                    overwrite=overwrite,
                    merge=merge,
                    _report_writer=writer,
                    _finish_report=False,
                )
        except BaseException as error:
            # The nested pass records its own unit and leaves finalization to
            # this outer owner, so the combined attempt closes exactly once.
            self._finish_report_failed(
                writer,
                error,
                unit_id="coregister_scenes",
                stage="coregistration",
            )
            raise
        if writer is None:
            return ReportWriter.load_latest(self.config.work_dir)
        report = writer.finish()
        self._coregistration_report = report
        return report

    @staticmethod
    def _record_preparation(writer: Any, report: PreparationReport) -> None:
        """Record preparation dispositions in one diagnostic attempt."""
        reused = set(report.reused)
        for target in report.ready:
            writer.record(
                stage="preparation",
                unit_id=str(target),
                status="reused" if target in reused else "completed",
                acquisition=str(target),
            )
        for failure in report.failed:
            writer.record(
                stage="preparation",
                unit_id=str(failure.target),
                status="failed",
                acquisition=str(failure.target),
                reason_code=failure.reason,
                message=failure.cause,
            )
        for prerequisite in report.prerequisites:
            writer.record(
                stage="preparation",
                unit_id=str(prerequisite),
                status="blocked",
                reason_code="blocked_prerequisite",
                message=str(prerequisite),
            )

    def __post_init__(self) -> None:
        """Initialize product views lazily.

        A raw Stack has no committed interferogram products until formation.
        Dataset-backed members start as empty views and are populated by a
        later product refresh.
        """
        self._geometry = None
        self._interferograms = None
        self._timeseries = None
        self._product_index = None
        self._capture_dem_source()

    def _product_group(self, family: str) -> Any:
        """Return a stable facade for a product family."""
        from faninsar.stack.product_groups import ProductGroup

        groups = self.__dict__.setdefault("_named_product_groups", {})
        if family not in groups:
            default = getattr(self, f"_default_{family}")
            groups[family] = ProductGroup(
                self.config.work_dir / "named_products" / family, family, default, self
            )
        return groups[family]

    @property
    def scenes(self) -> SceneDataset | ProductGroup:
        """Return the default scene leaf or the named product group."""
        return self._product_group("scenes")._public_view()

    @property
    def interferograms(self) -> InterferogramDataset | ProductGroup:
        """Return the default interferogram leaf or the named product group."""
        return self._product_group("interferograms")._public_view()

    @property
    def timeseries(self) -> TimeSeriesDataset | ProductGroup:
        """Return the default time-series leaf or the named product group."""
        return self._product_group("timeseries")._public_view()

    def add_scenes(
        self, name: str, data: Any = None, *, like: Any = None, schema: Any = None
    ) -> Any:
        """Publish a named scene product."""
        return self._product_group("scenes").add(name, data, like=like, schema=schema)

    def add_interferograms(
        self, name: str, data: Any = None, *, like: Any = None, schema: Any = None
    ) -> Any:
        """Publish a named interferogram product."""
        return self._product_group("interferograms").add(
            name, data, like=like, schema=schema
        )

    def add_timeseries(
        self, name: str, data: Any = None, *, like: Any = None, schema: Any = None
    ) -> Any:
        """Publish a named time-series product."""
        return self._product_group("timeseries").add(
            name, data, like=like, schema=schema
        )

    def _default_timeseries(self) -> TimeSeriesDataset | None:
        """Return the current committed time-series view without inversion.

        Returns
        -------
        TimeSeriesDataset or None
            Visible current product, or None when absent or stale.

        """
        result = self._current_timeseries_result(lazy=True)
        return result.to_dataset() if result is not None else None

    def _current_timeseries_result(self, *, lazy: bool = False) -> TimeSeries | None:
        """Read the current scientific result, hiding stale products."""
        from faninsar.io.storage.ifg_store import InterferogramArtifactStore
        from faninsar.timeseries.io import read_timeseries

        target = self.config.work_dir / "timeseries"
        if not (target / "item.json").is_file():
            return None
        product = open_product(target, kind="timeseries")
        if lazy:
            from faninsar.timeseries.io import read_timeseries_lazy

            result = read_timeseries_lazy(target, trusted_legacy_m=True)
        else:
            result = read_timeseries(target, trusted_legacy_m=True)
        if (
            not product.inputs
            or len(result.pair_ids) != len(set(result.pair_ids))
            or set(product.inputs) != set(result.pair_ids)
            or any(
                len(pair) != 17
                or pair[8] != "_"
                or not (pair[:8] + pair[9:]).isdigit()
                or not isinstance(write_id, str)
                or not write_id
                for pair, write_id in product.inputs.items()
            )
        ):
            reject_invalid_state("time-series product has invalid pair bindings")
        phase = product.properties.get("faninsar:phase_source")
        if phase not in {"unwrapped", "unwrapped_ion"}:
            reject_invalid_state("time-series product has invalid unwrap branch")
        range_looks = product.properties.get("faninsar:range_looks")
        azimuth_looks = product.properties.get("faninsar:azimuth_looks")
        if range_looks is None and azimuth_looks is None:
            roots = sorted((self.config.work_dir / "ifg").glob("ml_*"))
        elif (
            isinstance(range_looks, int)
            and not isinstance(range_looks, bool)
            and isinstance(azimuth_looks, int)
            and not isinstance(azimuth_looks, bool)
            and range_looks > 0
            and azimuth_looks > 0
        ):
            roots = [self.config.work_dir / "ifg" / f"ml_{range_looks}x{azimuth_looks}"]
        else:
            reject_invalid_state("time-series product has invalid look binding")
        matching_roots = 0
        for root in roots:
            matches = True
            for pair_id, write_id in product.inputs.items():
                path = root / pair_id
                if not (path / "item.json").is_file():
                    matches = False
                    break
                store = InterferogramArtifactStore.open(path)
                if phase == "unwrapped":
                    if not (store.unwrap_root / "item.json").is_file():
                        matches = False
                        break
                    upstream = open_product(store.unwrap_root, kind="unwrap")
                    if upstream.inputs.get("ifg") != store.write_id:
                        matches = False
                        break
                else:
                    from faninsar.io.storage.ifg_store import unwrap_ion_root

                    if not (unwrap_ion_root(path) / "item.json").is_file():
                        matches = False
                        break
                    try:
                        upstream = store.unwrap_ion_product()
                    except InvalidProcessingStateError as error:
                        if "bound to" in str(error) or "has no" in str(error):
                            matches = False
                            break
                        raise
                if upstream.write_id != write_id:
                    matches = False
                    break
            matching_roots += int(matches)
        if matching_roots > 1:
            reject_invalid_state("time-series product has ambiguous look bindings")
        if matching_roots == 0:
            return None
        return result

    def _scene_dir(self, date_id: str, polygon: int | None = None) -> Path:
        """Return the scene product directory of one acquisition.

        ``polygon`` selects the ``p<i>`` subtree written for a multi-polygon
        ROI; ``None`` keeps the un-suffixed single-polygon layout.
        """
        base = self.config.work_dir / "coreg" / date_id
        if polygon is None:
            return base
        return base / f"p{polygon}"

    def _layout_dir(self, polygon: int | None = None) -> Path:
        """Return the merge-layout product directory of one ROI subtree."""
        base = self.config.work_dir / "layout" / str(self.reference)
        if polygon is None:
            return base
        return base / f"p{polygon}"

    def _merged_scene_dir(self, date_id: str, polygon: int | None = None) -> Path:
        """Return the distinct merged-SLC product directory of one date."""
        base = self.config.work_dir / "coreg" / "merged" / date_id
        if polygon is None:
            return base
        return base / f"p{polygon}"

    def _default_scenes(self) -> SceneDataset | None:
        """Return the committed scenes as one indexed xarray Dataset view.

        Dates are the observation dimension, scientific quantities are data
        variables, and genuine Sentinel-1 physical burst identity adds the
        standard ``bursts`` MultiIndex. Select views with xarray and use
        ``stack.scenes.fis.merge_bursts()`` to merge physical bursts.
        """
        from faninsar.interferograms.readers._indexed import SceneDataset

        view = self._scene_collection().as_dataset()
        if not view.data_vars or any(size == 0 for size in view.sizes.values()):
            return None
        return SceneDataset.from_dataset(view)

    def _scene_provider(self) -> StackSceneCollection:
        """Return the complete private scene collection provider."""
        from faninsar.interferograms.readers.stack import StackSceneCollection

        return StackSceneCollection(
            self, dict(sorted(self._scene_stores(None).items()))
        )

    def _scene_collection(self) -> IndexedSceneCollection:
        """Return the public indexed scene Dataset over this Stack."""
        from faninsar.interferograms.readers._indexed import build_scene_collection

        return build_scene_collection(self, self._scene_provider())

    def _scene_stores(
        self, polygon: int | None = None
    ) -> dict[str, CoregisteredSceneStore]:
        """Return committed scene stores of one ROI polygon subtree.

        ``polygon=None`` discovers the un-suffixed ``coreg/<date>`` products
        (the single-polygon or no-ROI layout); a multi-polygon index reads
        ``coreg/<date>/p<i>``.
        """
        found: dict[str, CoregisteredSceneStore] = {}
        coreg_root = self.config.work_dir / "coreg"
        if not coreg_root.is_dir():
            return found
        for date_dir in sorted(coreg_root.iterdir()):
            if (
                not date_dir.is_dir()
                or date_dir.name.startswith(".")
                or date_dir.name == "merged"
            ):
                continue
            scene_root = date_dir if polygon is None else date_dir / f"p{polygon}"
            if not (scene_root / "item.json").is_file():
                continue
            store = CoregisteredSceneStore.open(scene_root)
            if store.representation == MERGED_REPRESENTATION:
                continue
            found[store.date_id] = store
        return found

    @property
    def bursts(self) -> Any:
        """Return committed physical burst footprints without reading rasters."""
        from faninsar.stack.bursts import stack_bursts

        return stack_bursts(self)

    @property
    def reference_scene(self) -> CoregisteredSceneStore | None:
        """Return the committed Reference scene product, if any."""
        return self._reference_scene_for(None)

    def _reference_scene_for(
        self, polygon: int | None
    ) -> CoregisteredSceneStore | None:
        """Return the Reference scene product of one ROI polygon subtree."""
        path = self._scene_dir(self.reference, polygon)
        if not (path / "item.json").is_file():
            return None
        store = CoregisteredSceneStore.open(path)
        if not store.is_reference:
            reject_invalid_state(f"{path} does not hold the Stack Reference scene")
        return store

    @property
    def coreg_paths(self) -> dict[str, Path]:
        """Return the scene product directory of every coregistered date."""
        return {
            date_id: store.root
            for date_id, store in self._scene_provider()._raw_stores().items()
        }

    @property
    def misreg(self) -> MisregRecord | None:
        """Return the committed misregistration product, if any."""
        from faninsar.stack.misreg import read_misreg

        return read_misreg(self.config.work_dir / "misreg")

    def _default_interferograms(self) -> InterferogramDataset | None:
        """Return the committed IFGs as one indexed xarray Dataset view.

        Pairs are the observation dimension, scientific quantities are data
        variables, and ``primary``/``secondary`` are Pair-local endpoint
        coordinates while ``reference`` stays the Stack registration identity.
        Use ``.fis`` for FanInSAR source-aware operations.
        """
        from faninsar.interferograms.readers._indexed import (
            InterferogramDataset,
            _catalog_leaf,
            build_stack_look_inventory,
        )
        from faninsar.interferograms.readers._product_indexes import bind_look_index

        provider = self._interferogram_provider()
        available = provider.available_looks
        if len(available) > 1:
            return build_stack_look_inventory(self, provider, available=available)
        if len(available) == 1:
            look = available[0]
            leaf = _catalog_leaf(self, provider.sel(looks=look))
            return InterferogramDataset.from_dataset(
                bind_look_index(leaf, [look], scalar=True),
                source=getattr(leaf, "_faninsar_source", None),
                supports=getattr(leaf, "_faninsar_supports", {}),
            )
        dataset = self._interferogram_collection().as_dataset()
        if not dataset.data_vars or any(size == 0 for size in dataset.sizes.values()):
            return None
        view = InterferogramDataset.from_dataset(
            bind_look_index(dataset, [provider.looks], scalar=True),
            source=getattr(dataset, "_faninsar_source", None),
            supports=getattr(dataset, "_faninsar_supports", {}),
        )
        view._bind_looks_provider(provider)
        return view

    def _interferogram_provider(self) -> StackInterferogramCollection:
        """Return the complete private interferogram collection provider."""
        from faninsar.interferograms.readers.stack import StackInterferogramCollection

        return StackInterferogramCollection(self)

    def _interferogram_collection(self) -> IndexedInterferogramCollection:
        """Return the public indexed IFG Dataset over this Stack."""
        from faninsar.interferograms.readers._indexed import (
            build_interferogram_collection,
        )

        return build_interferogram_collection(self, self._interferogram_provider())

    @property
    def unwrapped_phase(self) -> Any:
        """Return the unwrapped-phase cube of every planned Pair.

        Returns
        -------
        xarray.DataArray
            ``(pair, y, x)`` cube read from the per-Pair unwrap products.

        Raises
        ------
        InvalidProcessingStateError
            If any planned Pair has no current unwrap product.

        """
        return self._interferogram_provider().open_stack("unw_phase")

    def status(self) -> dict[str, object]:
        """Compare the planned networks with the committed products.

        Returns
        -------
        dict
            Per-stage ``planned``, ``committed``, ``missing``, and ``stale``
            identifiers. A stale product is bound to a replaced upstream;
            only ``overwrite=True`` recomputes it.

        """
        from faninsar.io.storage.ifg_store import (
            InterferogramArtifactStore,
            unwrap_root,
        )
        from faninsar.io.storage.product import open_product

        work = self.config.work_dir
        looks = self.config.multilook
        report: dict[str, object] = {
            "work_dir": str(work),
            "reference": self.reference,
        }
        planned_dates = list(self.dates)
        scene_stale: list[str] = []
        scene_committed: list[str] = []
        try:
            reference_scene = self.reference_scene
            reference_id = None if reference_scene is None else reference_scene.write_id
        except InvalidProcessingStateError:
            reference_id = None
        for date, view in sorted(self._scene_provider().items()):
            store = view.store
            scene_committed.append(date)
            if date != self.reference and store.inputs.get("reference") != reference_id:
                scene_stale.append(date)
        report["scenes"] = {
            "planned": planned_dates,
            "committed": scene_committed,
            "missing": [d for d in planned_dates if d not in scene_committed],
            "stale": scene_stale,
        }
        misreg_record = self.misreg
        report["misreg"] = {
            "committed": misreg_record is not None,
        }

        ifg_root = work / "ifg" / f"ml_{looks.range}x{looks.azimuth}"
        planned_pairs = [
            f"{first}_{second}" for first, second in _iter_pair_dates(self.pairs)
        ]
        ifg_committed: list[str] = []
        ifg_stale: list[str] = []
        scene_write_ids: dict[str, str] = {}
        for date, view in sorted(self._scene_provider().items()):
            scene_write_ids[date] = view.store.write_id
        if ifg_root.is_dir():
            for path in sorted(ifg_root.glob("*/item.json")):
                pair_id = path.parent.name
                ifg_committed.append(pair_id)
                try:
                    store = InterferogramArtifactStore.open(path.parent)
                except InvalidProcessingStateError:
                    ifg_stale.append(pair_id)
                    continue
                expected = {
                    "primary": scene_write_ids.get(store.pair[0]),
                    "secondary": scene_write_ids.get(store.pair[1]),
                }
                if any(
                    store.source_manifest_digests.get(role) != write_id
                    for role, write_id in expected.items()
                ):
                    ifg_stale.append(pair_id)
        report["interferograms"] = {
            "planned": planned_pairs,
            "committed": ifg_committed,
            "missing": [p for p in planned_pairs if p not in ifg_committed],
            "stale": ifg_stale,
        }

        unwrap_committed: list[str] = []
        unwrap_stale: list[str] = []
        for pair_id in ifg_committed:
            has_item = (ifg_root / pair_id).exists() and (
                unwrap_root(ifg_root / pair_id) / "item.json"
            ).is_file()
            if pair_id in ifg_stale:
                # Transitive staleness: the unwrap consumes the stale IFG.
                if has_item:
                    unwrap_stale.append(pair_id)
                continue
            store = InterferogramArtifactStore.open(ifg_root / pair_id)
            try:
                if store.has_unwrapped():
                    unwrap_committed.append(pair_id)
            except InvalidProcessingStateError:
                if has_item:
                    unwrap_stale.append(pair_id)
            finally:
                store.close()
        report["unwrap"] = {
            "planned": planned_pairs,
            "committed": unwrap_committed,
            "missing": [p for p in planned_pairs if p not in unwrap_committed],
            "stale": unwrap_stale,
        }

        from faninsar.io.storage.ifg_store import (
            COMPLEX_ION_KIND,
            UNWRAP_ION_KIND,
            complex_ion_root,
            unwrap_ion_root,
        )
        from faninsar.io.storage.ion_store import ION_KIND, ion_dir

        def _sibling_status(kind: str, root_for: Any) -> dict[str, list[str]]:
            committed: list[str] = []
            stale: list[str] = []
            for pair_id in planned_pairs:
                pair_root = ifg_root / pair_id
                target = root_for(pair_root)
                if not (target / "item.json").is_file():
                    continue
                try:
                    product = open_product(target, kind=kind)
                    store = InterferogramArtifactStore.open(pair_root)
                    if kind == COMPLEX_ION_KIND:
                        current = store.complex_ion_product()
                    else:
                        current = store.unwrap_ion_product()
                    if current.write_id == product.write_id:
                        committed.append(pair_id)
                    else:
                        stale.append(pair_id)
                except InvalidProcessingStateError:
                    if (target / "item.json").is_file():
                        stale.append(pair_id)
            return {
                "planned": planned_pairs,
                "committed": committed,
                "missing": [p for p in planned_pairs if p not in committed],
                "stale": stale,
            }

        report["complex_ion"] = _sibling_status(COMPLEX_ION_KIND, complex_ion_root)
        report["unwrap_ion"] = _sibling_status(UNWRAP_ION_KIND, unwrap_ion_root)

        ion_committed: list[str] = []
        ion_stale: list[str] = []
        ion_looks = looks
        for pair_id in planned_pairs:
            ion_path = ion_dir(work, pair_id, ion_looks)
            if not (ion_path / "item.json").is_file():
                continue
            try:
                open_product(ion_path, kind=ION_KIND)
                ion_committed.append(pair_id)
            except InvalidProcessingStateError:
                ion_stale.append(pair_id)
        report["ionosphere"] = {
            "planned": planned_pairs,
            "committed": ion_committed,
            "missing": [p for p in planned_pairs if p not in ion_committed],
            "stale": ion_stale,
        }

        timeseries_path = work / "timeseries"
        timeseries_committed = (timeseries_path / "item.json").is_file()
        timeseries_stale = False
        if timeseries_committed:
            try:
                timeseries_stale = self._default_timeseries() is None
            except Exception:
                logger.warning("timeseries product could not be checked", exc_info=True)
                timeseries_stale = True
        report["timeseries"] = {
            "committed": timeseries_committed,
            "stale": timeseries_stale,
        }

        masks_committed: list[str] = []
        masks_stale: list[str] = []
        from faninsar.stack.masks import (
            discover_mask_products,
            mask_recipe_identity,
        )

        registry = self.config.mask_plan.masks
        for product in discover_mask_products(self):
            name = str(product.properties.get("faninsar:mask_name", ""))
            domain = str(product.properties.get("faninsar:mask_domain", ""))
            masks_committed.append(f"{name}/{domain}")
            stale = False
            if name not in registry or product.properties.get(
                "faninsar:mask_recipe_identity"
            ) != mask_recipe_identity(registry[name]):
                stale = True
            if domain == "radar" and product.inputs.get("reference") != reference_id:
                stale = True
            if stale:
                masks_stale.append(f"{name}/{domain}")
        report["masks"] = {
            "planned": sorted(registry),
            "committed": masks_committed,
            "missing": [
                name
                for name in sorted(registry)
                if not any(entry.startswith(f"{name}/") for entry in masks_committed)
            ],
            "stale": masks_stale,
        }

        # PROPOSAL-0069: surface the identity layer.  ``schema`` is the value
        # recorded in stack.json at open time; ``repair`` carries the
        # RepairReport when this Stack was recovered from a drifted document.
        report["identity"] = {
            "schema": _stack_json_schema(work),
            "repair": (
                None if self.repair_report is None else self.repair_report.as_dict()
            ),
        }
        report["analysis_ready"] = self.analysis_ready
        return report

    def verify(self) -> list[str]:
        """Check committed product structure in this work directory.

        Each ``item.json`` below the work directory (``cache/`` and hidden
        names are skipped) is checked for required assets, path safety, and
        declared array shape/dtype metadata. Payload bytes and legacy
        ``file:checksum`` fields are not compared.

        Returns
        -------
        list of str
            One entry per failing asset, ``"<product>: <asset>"``; empty
            means every product passed the structural contract.

        """
        from faninsar.io.storage.product import verify_product
        from faninsar.processing.errors import InvalidProcessingStateError

        problems: list[str] = []
        for item_path in sorted(self.config.work_dir.rglob("item.json")):
            relative = item_path.relative_to(self.config.work_dir)
            if relative.parts[0] == "cache" or any(
                part.startswith(".") for part in relative.parts
            ):
                continue
            # A directory below the work root can hold an ``item.json`` that is
            # not a FanInSAR product: an export, a vendor layout, a hand-edited
            # file. One such item must not stop the scan, so it is reported and
            # the remaining products are still checked. Failures that are not
            # product-envelope rejections (for example a malformed declared
            # dtype) still propagate, so a broken product is never silently
            # reported as clean.
            try:
                problems.extend(
                    f"{item_path.parent}: {asset}"
                    for asset in verify_product(item_path.parent)
                )
            except InvalidProcessingStateError as error:
                problems.append(f"{item_path.parent}: invalid-item ({error})")
        return problems

    def serve_stac(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        persist_catalog: bool = True,
        *,
        page_size: int | Literal["all"] = 20,
    ) -> StackStacService:
        """Serve committed products as a read-only STAC API.

        The returned handle exposes ``base_url``, ``catalog_url``,
        ``api_url``, ``refresh()``, ``report()``, ``wait()``, and ``stop()``,
        and can be used as a context manager so the service always stops:

        .. code-block:: python

            with stack.serve_stac(port=0) as service:
                print(service.catalog_url)
                service.wait()

        Serving reads the committed ``item.json`` records and payloads below
        :attr:`StackConfig.work_dir`; it never prepares inputs, geocodes,
        republishes, or changes canonical products. The derived catalog and
        index are disposable views. With ``persist_catalog=False`` no file in
        the work directory is created or modified, so a read-only workspace
        is supported.

        Parameters
        ----------
        host : str, default="127.0.0.1"
            Interface to bind. Loopback is the default; any other host is
            honored only when passed explicitly.
        port : int, default=8000
            TCP port to bind. ``0`` selects an ephemeral port; the actual
            assigned port is reported in the returned handle and printed
            URLs.
        persist_catalog : bool, default=True
            Write the portable ``catalog.json`` and ``stac/`` views after the
            socket is bound. ``False`` performs no derived filesystem writes.
        page_size : int or {"all"}, default=20
            Positive number of Items per live browse page, or ``"all"`` to
            show all Items in a collection on one page. This does not change
            STAC search pagination.

        Returns
        -------
        StackStacService
            Running foreground-capable service handle. The actual Catalog and
            API URLs are printed once, after the service is ready and the
            initial persistence outcome is known.

        Raises
        ------
        ImportError
            If the serving runtime (``aiohttp``) is not available.
        OSError
            If the requested interface or port cannot be bound. No workspace
            file is written before a successful bind.

        """
        from faninsar.stack._stac_service import start_stac_service

        return start_stac_service(
            self.config.work_dir,
            host=host,
            port=port,
            persist_catalog=persist_catalog,
            page_size=page_size,
            stack=self,
        )

    def _reference_radar_geometry(self) -> tuple[object, tuple[int, int]]:
        """Return the persisted Reference radar geometry and scene-grid shape.

        Raises
        ------
        ValueError
            If no radar Reference scene with a geometry record is committed.

        """
        from faninsar.processing.geometry.record import radar_geometry_from_record

        reference = self.reference_scene
        record = None if reference is None else reference.radar_geometry
        if reference is None or reference.domain != "radar" or record is None:
            message = (
                "the Reference radar geometry is not available; run "
                "coregister_scenes with coregistration_grid='radar' first"
            )
            reject(message, ValueError, logger=logger)
        return radar_geometry_from_record(record), reference.grid_shape

    @property
    def dem(self) -> RasterDEM | object | None:
        """Return the live DEM after preparation.

        The default managed raster is geographic (EPSG:4326, ellipsoidal) and
        independent of the Stack output grid. A source recipe stays private
        until it is materialized. Constant DEMs are returned as given.
        """
        current = self.config.dem
        if current is None or isinstance(current, SourceDEM):
            return None
        return current

    def set_ref_points(
        self,
        points: Points | None,
        *,
        policy: Literal["common", "per_image"] = "common",
    ) -> None:
        """Set or clear the geographic reference points used by inversion and plotting.

        Calling with points alone always resets ``policy`` to ``"common"``.
        ``points=None`` clears the stored points; the policy is still replaced
        by this call. Both values are validated before the live config is
        mutated. Persistence is one ``stack.json`` write; a failed save rolls
        the in-memory settings back.

        Parameters
        ----------
        points : Points or None
            Geographic reference locations. CRS-less input is stored as WGS84
            longitude, latitude. Projected CRS is kept as given and converted
            to WGS84 only when sampling radar products. Empty or non-finite
            coordinates are rejected. The input object is copied.
        policy : {"common", "per_image"}, optional
            Valid-point subset used when subtracting arithmetic means.
            ``"common"`` (default, including when omitted) uses the nonempty
            intersection across every image. ``"per_image"`` uses each image's
            own nonempty subset. Subtracting a mean does not independently
            align disconnected unwrap components.

        Raises
        ------
        TypeError
            If ``points`` is not ``None`` or :class:`~faninsar.data.query.Points`.
        ValueError
            If ``points`` is empty or non-finite, or ``policy`` is invalid.

        Examples
        --------
        Set two WGS84 points and the default common subset::

            from faninsar.data.query import Points

            stack.set_ref_points(Points([[100.12, 31.45], [100.18, 31.50]]))

        Switch to per-image subsets without changing the points::

            stack.set_ref_points(stack.ref_points, policy="per_image")

        Clear stored points (later invert/plot inherit nothing)::

            stack.set_ref_points(None)

        """
        from faninsar.data.reference import copy_points, normalize_stored_points
        from faninsar.stack.identity import save_stack_identity

        if not isinstance(policy, str) or policy not in {"common", "per_image"}:
            message = "ref_policy must be 'common' or 'per_image'"
            reject(message, ValueError, logger=logger)
        stored = None if points is None else normalize_stored_points(points)
        previous_points = copy_points(self.config.ref_points)
        previous_policy = self.config.ref_policy
        self.config.ref_points = stored
        self.config.ref_policy = policy
        try:
            save_stack_identity(self)
        except Exception:
            self.config.ref_points = previous_points
            self.config.ref_policy = previous_policy
            raise

    @property
    def ref_points(self) -> Points | None:
        """Return a copy of the persisted reference points, or ``None``.

        The returned object is independent of the saved configuration. Missing
        fields on older workspaces behave as ``None``.
        """
        from faninsar.data.reference import copy_points

        return copy_points(self.config.ref_points)

    @property
    def ref_policy(self) -> Literal["common", "per_image"]:
        """Return the persisted reference-point subset policy.

        Missing fields on older workspaces behave as ``"common"``.
        """
        policy = self.config.ref_policy
        if policy not in {"common", "per_image"}:
            return "common"
        return policy

    def map_reference_points_to_radar(
        self,
        points: Points,
        *,
        origin: tuple[int, int],
        looks: Look | tuple[int, int],
        shape: tuple[int, int],
        device: str | None = None,
    ) -> object:
        """Map geographic points onto a cropped, multilooked radar layer.

        ``looks`` is range-first: range looks apply to columns and azimuth
        looks to rows.
        """
        from faninsar.data.reference import normalize_stored_points
        from faninsar.stack.reference import map_radar_points

        geometry, _grid_shape = self._reference_radar_geometry()
        return map_radar_points(
            normalize_stored_points(points),
            geometry=geometry,
            dem=self._geometry_dem(),
            origin=origin,
            looks=looks,
            shape=shape,
            device=str(self.config.device if device is None else device),
        )

    def export_water_geometry(self) -> Path | None:
        """Export the geographic water mask and its geometry metadata.

        The geo-domain ``water`` mask product fills the ``water_mask`` slot
        of the product geometry layout (PROPOSAL-0067 decision 7): the first
        water recipe in the MaskPlan is materialized on the EPSG:4326 grid
        and written COG-compatibly under ``<work_dir>/geometry/`` alongside a
        ``geometry.json`` record. ``None`` when no water recipe exists or the
        geographic grid is unavailable.

        Returns
        -------
        pathlib.Path or None
            Geometry directory containing the COG and metadata, or None when
            no water recipe or geographic grid is available.

        """
        from faninsar.stack.masks import water_mask_names

        names = water_mask_names(self)
        if not names:
            return None
        try:
            plane = self._mask_domain_plane(
                names[0], self._mask_registry(names[0]), domain="geo"
            )
        except Exception as error:
            logger.warning(
                "water mask for product geometry could not be materialized: %s",
                error,
            )
            return None
        try:
            target = self._mask_domain_grid("geo")
        except Exception as error:
            logger.warning("geo grid for product geometry is unavailable: %s", error)
            return None
        from affine import Affine

        from faninsar.interferograms.readers.metadata import build_geometry_metadata
        from faninsar.io.raster import write_cog
        from faninsar.processing.geometry.grids import GeoGrid

        geometry_dir = self.config.work_dir / "geometry"
        geometry_dir.mkdir(parents=True, exist_ok=True)
        geogrid = GeoGrid(
            Affine(*tuple(target.transform)[:6]),
            target.shape,
            str(target.crs),
        )
        water_path = geometry_dir / "water_mask.cog.tif"
        write_cog(
            np.asarray(plane, dtype=np.uint8),
            water_path,
            geogrid,
            nodata=255,
            dtype="uint8",
            overwrite=True,
        )
        bounds = geogrid.bounds
        metadata = build_geometry_metadata(
            crs=geogrid.crs,
            width=geogrid.width,
            height=geogrid.height,
            transform=geogrid.transform,
            bounds=(bounds.left, bounds.bottom, bounds.right, bounds.top),
            resolution=geogrid.res,
            assets={
                "water_mask": {
                    "href": "water_mask.cog.tif",
                    "dtype": "uint8",
                    "nodata": 255,
                    "shape": [int(target.height), int(target.width)],
                }
            },
            source_assets={
                "water_mask": {
                    "source_path": str(
                        getattr(
                            self._persisted_mask_products.get((names[0], "geo")),
                            "path",
                            "",
                        )
                    ),
                    "source_dtype": "uint8",
                }
            },
        )
        from faninsar.interferograms.readers.metadata import save_json

        save_json(metadata, geometry_dir / "geometry.json")
        return geometry_dir

    @property
    def grid(self) -> GridSpec:
        """Return the authoritative explicit or automatically selected grid.

        ``StackConfig.grid`` always wins when it contains a :class:`GridSpec`.
        Automatic selection uses the configured ROI, or the deterministic
        union of selected acquisition/swath/burst footprints, and performs no
        provider I/O.  Center-based UTM/UPS selection continues with a warning
        when a footprint crosses a seam; callers should provide an explicit
        grid for a multi-zone or polar-boundary study.
        """
        return self.resolve_grid()

    def resolve_grid(
        self,
        roi: object | None = None,
        *,
        resolution_m: float | None = None,
    ) -> GridSpec:
        """Resolve the Stack output grid from config or a WGS84 ROI.

        Parameters
        ----------
        roi : object, optional
            Footprint/ROI override.  It is treated as caller-explicit and an
            antimeridian crossing therefore fails before source I/O.
        resolution_m : float, optional
            Automatic-grid spacing override.  ``None`` uses
            :attr:`StackConfig.resolution_m`.  Ignored when the configured
            grid is an explicit :class:`GridSpec`.

        Notes
        -----
        When both ``roi`` and ``StackConfig.roi`` are absent, selected
        acquisition, swath, or burst footprints supplied by the adapter are
        unioned deterministically from ``StackConfig.extra``.

        """
        from faninsar.stack.grid import resolve_stack_grid

        selected_roi = self.config.roi if roi is None else roi
        if selected_roi is None:
            selected_roi = self._selected_footprint_roi()
        effective_resolution = (
            self.config.resolution_m if resolution_m is None else float(resolution_m)
        )
        return resolve_stack_grid(
            self.config.grid,
            roi=selected_roi,
            resolution_m=effective_resolution,
            budget=self.config.resource_budget,
            explicit_roi=roi is not None or self.config.roi is not None,
        )

    def _selected_footprint_roi(self) -> object | None:
        """Return the deterministic union of selected acquisition footprints.

        Adapters may expose selected acquisition, swath, or burst footprints
        through ``StackConfig.extra``.  This discovery is intentionally
        read-only and happens after adapter selection; an explicit ``roi``
        remains authoritative.  The result is a WGS84 Shapely geometry so the
        automatic UTM/UPS resolver can apply its center and seam policy.
        """
        values: object | None = None
        for key in (
            "selected_footprints",
            "burst_footprints",
            "swath_footprints",
            "acquisition_footprints",
            "footprints",
        ):
            candidate = self.config.extra.get(key)
            if candidate is not None:
                values = candidate
                break
        if values is None:
            return None
        from shapely.geometry import Polygon, box, shape
        from shapely.ops import unary_union

        if isinstance(values, (str, bytes)):
            values = (values,)
        if not isinstance(values, Iterable) or isinstance(values, dict):
            values = (values,)
        geometries: list[Any] = []
        for value in values:
            geometry = getattr(value, "geometry", value)
            if hasattr(value, "footprint") and value.footprint is not None:
                geometry = value.footprint
            if hasattr(geometry, "__geo_interface__"):
                geometry = shape(geometry.__geo_interface__)
            elif isinstance(geometry, dict) and "type" in geometry:
                geometry = shape(geometry)
            elif isinstance(geometry, (tuple, list)):
                numbers = tuple(geometry)
                if len(numbers) == 4 and all(
                    isinstance(item, (int, float)) for item in numbers
                ):
                    geometry = box(*map(float, numbers))
                else:
                    geometry = Polygon(numbers)
            if geometry is not None and not geometry.is_empty:
                geometries.append(geometry)
        if not geometries:
            return None
        return unary_union(sorted(geometries, key=lambda geometry: geometry.wkb))

    def materialize_dem(self, dem: DEM | None = None) -> RasterDEM:
        """Materialize the canonical WGS84 ellipsoidal workspace DEM.

        The source recipe remains inert until this method is called.  The
        raster is stored at ``work_dir/dem.tif`` on a source-native geographic
        grid, not on :attr:`grid`.  Stack supplies its work-directory cache
        when a source recipe needs it.
        """
        from faninsar.processing.geometry import api as dem_api

        selected = dem or self.config.dem
        if selected is None and self._missing_recorded_dem:
            if self._dem_source is not None:
                selected = self._dem_source
            else:
                from faninsar.processing.geometry.managed_dem import (
                    DEMCoverageInsufficientError,
                )

                message = (
                    "The recorded managed DEM is missing and no validated source "
                    "recipe is available; provide a DEM or an explicit SourceDEM"
                )
                logger.error(message)
                raise DEMCoverageInsufficientError(
                    message,
                    required_bounds=self._initial_dem_bounds() or (0.0, 0.0, 0.0, 0.0),
                    actual_bounds=None,
                    path=self._stack_dem_raster_path(),
                )
        if selected is None:
            selected = dem_api.DEM.from_source("auto")
        self._capture_dem_source(selected)
        if isinstance(selected, dem_api.SourceDEM):
            cache_dir = self.config.dem_cache_dir or (
                self.config.work_dir / "dem-cache"
            )
            if selected.cache_dir is None:
                selected.cache_dir = cache_dir
        return self._resolve_managed_dem(selected)

    def geocode(
        self,
        product: GeocodeableProduct,
        *,
        path: str | Path | None = None,
        grid: GridSpec | None = None,
        overwrite: bool = False,
    ) -> GeocodedRaster | GeocodeableProduct:
        """Geocode a committed layer or an in-memory radar product.

        The Stack supplies persisted Reference geometry, the DEM, and the
        default destination grid. The product's declared ``asset_kind``
        selects the resampling kernel; array dtype alone never determines
        phase semantics.

        Parameters
        ----------
        product : GeocodeableProduct
            Lazy layer such as ``stack.interferograms[pair].wrapped_phase`` or
            ``stack.interferograms[pair].unwrapped_phase``, or an in-memory
            :class:`~faninsar.processing.geocoding.RadarDomainProduct`.
            Products carry ``name``, two-dimensional ``values``,
            ``asset_kind``, ``full_radar_shape``, ``multilook``, and ``origin``.
            An in-memory radar product must declare ``asset_kind``;
            :attr:`~faninsar.interferograms.products.AssetKind.LABEL` is the label
            class.
        path : str or pathlib.Path, optional
            Complete output product directory containing ``item.json``,
            ``values.tif``. Relative paths are relative to
            the current working directory. Without a path, committed layers
            on the Stack grid save under ``<source>/geocoded/<asset>/``;
            other requests return in memory. A matching committed-layer
            result is reused without loading the input array. In-memory
            input arrays are never hashed or reused by output pathname.
        grid : GridSpec, optional
            Explicit destination grid. Otherwise the configured Stack grid
            wins over centre-selected UTM/UPS grid selection. Build automatic
            grids with :meth:`resolve_grid` or
            :func:`faninsar.stack.utm_ups_grid`.
        overwrite : bool, optional
            Recompute and replace an existing output. An in-memory product
            with an existing path raises unless this is true. Source-backed
            results reuse only matching source, Reference, grid, DEM, and
            kernel metadata.

        Returns
        -------
        GeocodedRaster or GeocodeableProduct
            Values, validity, and destination grid, also when saved to disk.
            An already georeferenced product passes through with a warning
            only when no output or resampling options are supplied.

        Raises
        ------
        FileExistsError
            If an in-memory product's output already exists without overwrite.
        ValueError
            If radar mapping, physical kind, output location, or geometry is
            invalid, a stored request differs, or georeferenced input is
            supplied with output/regridding options.

        Notes
        -----
        The shared geo2rdr LUT cache is independent of input-array values.
        Origin and multilook map sampling coordinates into the source layer;
        they never thin the destination grid. Bilinear unwrapped phase can
        remain unreliable across distinct connected components. Authoritative
        source masks exclude invalid samples; geocoding does not align the
        arbitrary phase references of disconnected regions.

        Examples
        --------
        >>> ifg = stack.interferograms["20240101_20240113"]
        >>> wrapped = stack.geocode(ifg.wrapped_phase)
        >>> unwrapped = stack.geocode(ifg.unwrapped_phase)
        >>> derived_geo = stack.geocode(derived, path="results/filtered_phase")
        >>> coarser = stack.geocode(
        ...     ifg.wrapped_phase, grid=stack.resolve_grid(resolution_m=60.0)
        ... )

        """
        from faninsar.interferograms.layers import ProductLayer

        layer = product if isinstance(product, ProductLayer) else None
        if layer is not None:
            layer.validate_source()
        name = _geocode_product_name(product)
        crs = getattr(product, "crs", None)
        if crs is not None:
            from pyproj import CRS

            parsed = CRS.from_user_input(crs)
            if any(value is not None for value in (path, grid)) or overwrite:
                message = (
                    f"geocode: product {name!r} is already georeferenced in "
                    f"{parsed.to_string()}; use raster reprojection or export "
                    "for an output or grid change"
                )
                reject(message, ValueError, logger=logger)
            logger.warning(
                "geocode: product %r is already georeferenced in %s; "
                "returning it unchanged",
                name,
                parsed.to_string(),
            )
            return product
        resolved_kind, asset_tag = _geocode_resolve_kind(product)
        full_radar_shape = _geocode_int_pair(product, "full_radar_shape")
        raw_looks = getattr(product, "multilook", None)
        try:
            looks = coerce_looks(raw_looks)
        except (TypeError, ValueError) as error:
            message = (
                "geocode product attribute 'multilook' must be a Look or a "
                f"(range, azimuth) pair; got {raw_looks!r}"
            )
            reject(message, ValueError, logger=logger, cause=error)
        origin = _geocode_int_pair(product, "origin")
        if any(value < 1 for value in looks):
            message = f"multilook must contain positive integers; got {looks}"
            reject(message, ValueError, logger=logger)
        if any(value < 0 for value in origin):
            message = f"origin must contain non-negative integers; got {origin}"
            reject(message, ValueError, logger=logger)
        from faninsar.processing.geocoding.product import layer_frame_shape

        layer_shape = layer_frame_shape(
            full_radar_shape, multilook=looks, origin=origin
        )
        values = None
        if layer is not None:
            shape = layer.shape
            extent = getattr(layer, "extent", None)
            if extent is not None:
                # A bounding-box-cropped layer carries its own frame shape;
                # the guard validates the crop rather than the full common
                # grid.  ``origin`` still feeds the Geocoder's frame
                # placement so the window lands in the right destination
                # cells.
                layer_shape = extent
        else:
            values = np.asarray(product.values)
            shape = values.shape
        if shape != layer_shape:
            message = (
                f"geocode product {name!r} values shape {shape} does not "
                "match the layer frame implied by full_radar_shape="
                f"{full_radar_shape}, origin={origin}, multilook={looks} "
                f"(expected {layer_shape})"
            )
            reject(message, ValueError, logger=logger)
        destination = self._geocode_destination_grid(grid)
        target_dir = None if path is None else Path(path)
        layer_extent = getattr(layer, "extent", None) if layer is not None else None
        if (
            layer is not None
            and path is None
            and destination == self.grid
            and layer_extent is None
        ):
            target_dir = layer.source.path / "geocoded" / layer.name
        if (
            layer is None
            and target_dir is not None
            and target_dir.exists()
            and not overwrite
        ):
            message = (
                f"geocode output already exists: {target_dir}; pass overwrite=True"
            )
            reject(message, FileExistsError, logger=logger)
        identity = _geocode_product_identity(
            name=name,
            kind=resolved_kind,
            asset_tag=asset_tag,
            grid=destination,
            full_radar_shape=full_radar_shape,
            looks=looks,
            origin=origin,
            extent=layer_extent,
            selection=(
                getattr(layer, "_scene_selection", None) if layer is not None else None
            ),
        )
        geometry = self._geocode_geometry(full_radar_shape)
        reference = self.reference_scene
        assert reference is not None
        if layer is not None:
            layer.validate_reference(reference.write_id)
        from faninsar.processing.geometry.api import dem_content_identity
        from faninsar.processing.geometry.managed_dem import wgs84_bounds

        dest_bounds = self._dem_request_bounds(wgs84_bounds(destination))
        self._ensure_dem_covers_request(dest_bounds)
        identity["dem"] = dem_content_identity(self._geometry_dem())
        inputs = (
            None
            if layer is None
            else {
                "source": layer.source.write_id,
                "reference": reference.write_id,
            }
        )
        if target_dir is not None:
            _validate_geocode_output(target_dir, self.config.work_dir, layer)
        if layer is not None and target_dir is not None and not overwrite:
            existing = _load_geocoded_product(
                target_dir, name, identity, destination, inputs=inputs
            )
            if existing is not None:
                return existing
        support = None if layer is None else layer.valid_mask
        if layer is not None:
            values = layer.read()
        assert values is not None
        if support is not None and resolved_kind != "label":
            values[~support] = np.nan
        from faninsar.processing.geocoding import Geocoder

        def correction(coords: Any) -> Any:
            """Map into the source frame and preserve authoritative support."""
            from faninsar.processing.geocoding import RadarCoordinates, sample

            mapped = coords.to_layer_frame(origin=origin, looks=looks)
            if support is None:
                return mapped
            sampled, admissible = sample(support, mapped, kind="label")
            return RadarCoordinates(
                mapped.az, mapped.rg, mapped.valid & admissible & sampled
            )

        def _apply() -> Any:
            engine = Geocoder(
                geometry,
                destination,
                dem=self._geometry_dem(),
                full_radar_shape=full_radar_shape,
                device=self.config.device,
                cache_dir=self.config.work_dir / "cache" / "geo-lut",
                cache_key=f"stack_{self.reference}",
                storage_dir=self.config.work_dir / "cache" / "geo-lut" / "storage",
            )
            raster = engine.apply(
                values,
                kind=resolved_kind,
                correction=correction,
                rows_per_chunk=_GEOCODE_ROWS_PER_CHUNK,
            )
            if layer is not None:
                from faninsar.processing.geocoding import GeocodedRaster

                valid = raster.valid & np.isfinite(raster.values)
                return GeocodedRaster(raster.values, valid, raster.grid)
            return raster

        raster = self._call_with_dem_coverage(dest_bounds, _apply)
        identity["dem"] = dem_content_identity(self._geometry_dem())
        if target_dir is not None:
            _commit_geocoded_product(
                target_dir,
                name,
                identity,
                raster,
                inputs=inputs,
                overwrite=overwrite,
            )
        return raster

    def _geocode_destination_grid(self, grid: GridSpec | None) -> GridSpec:
        """Resolve the destination grid with :meth:`resolve_grid` precedence."""
        if grid is None:
            return self.resolve_grid()
        from faninsar.stack.grid import resolve_stack_grid

        return resolve_stack_grid(grid, budget=self.config.resource_budget)

    def _geocode_geometry(self, full_radar_shape: tuple[int, int]) -> object:
        """Return the persisted Reference radar geometry for ``geocode``."""
        geometry, grid_shape = self._reference_radar_geometry()
        if tuple(full_radar_shape) != tuple(grid_shape):
            message = (
                "geocode product declares full_radar_shape "
                f"{tuple(full_radar_shape)} but the Reference scene grid is "
                f"{tuple(grid_shape)}"
            )
            reject(message, ValueError, logger=logger)
        return geometry

    def _capture_dem_source(self, dem: object | None = None) -> None:
        """Remember a source recipe so reopen can rematerialize it."""
        selected = self.config.dem if dem is None else dem
        if isinstance(selected, SourceDEM):
            self._dem_source = selected

    def _has_stack_extent(self) -> bool:
        """Return whether the Stack has an ROI or selected footprints."""
        return self.config.roi is not None or self._selected_footprint_roi() is not None

    def _dem_artifact_root(self) -> Path:
        """Return the workspace root that owns the canonical ``dem.tif``."""
        return self.config.work_dir

    def _stack_dem_raster_path(self) -> Path:
        """Return the durable raster path owned by this Stack.

        New workspaces persist ``dem.tif`` at the work-directory root;
        workspaces staged before the flat layout keep ``dem/stack.tif``.
        """
        from faninsar.stack.layout import dem_raster_path

        return dem_raster_path(self._dem_artifact_root())

    def _stack_dem_sidecar_path(self) -> Path:
        """Return the sidecar that records source and raster identity."""
        from faninsar.stack.layout import dem_sidecar_path

        return dem_sidecar_path(self._dem_artifact_root())

    def _stack_wgs84_raster_path(self) -> Path:
        """Return the legacy geographic sibling path if one already exists.

        New workspaces do not create ``dem_wgs84.tif``. The canonical DEM is
        :meth:`_stack_dem_raster_path`.
        """
        from faninsar.stack.layout import dem_wgs84_path

        return dem_wgs84_path(self._dem_artifact_root())

    def _geometry_dem(self) -> RasterDEM | object | None:
        """Return the DEM passed to radar geometry.

        Acquisition, preparation, and geometry share the canonical managed
        raster. A geographic ``_dem_wgs84`` alias, when present, is that same
        object rather than a second persistent file.
        """
        if self._dem_wgs84 is not None:
            return self._dem_wgs84
        return self.config.dem

    def _explicit_roi_bounds(self) -> tuple[float, float, float, float] | None:
        """Return WGS84 bounds of an explicit ROI, if the user supplied one."""
        roi = self.config.roi
        if roi is None:
            return None
        bounds = getattr(roi, "bounds", None)
        if bounds is None:
            geometry = getattr(roi, "geometry", roi)
            bounds = getattr(geometry, "bounds", None)
        if bounds is None:
            return None
        try:
            west, south, east, north = (float(value) for value in bounds)
        except (TypeError, ValueError):
            return None
        if west >= east or south >= north:
            return None
        crs = getattr(roi, "crs", None)
        if crs is not None:
            from faninsar.processing.geometry.dem_view import is_geodetic_crs

            if not is_geodetic_crs(crs):
                from pyproj import Transformer

                transformer = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
                longitudes, latitudes = transformer.transform(
                    [west, east, west, east],
                    [south, south, north, north],
                )
                west, east = min(longitudes), max(longitudes)
                south, north = min(latitudes), max(latitudes)
        return west, south, east, north

    def _initial_dem_bounds(self) -> tuple[float, float, float, float] | None:
        """Return an extent used only to create a missing managed DEM."""
        explicit = self._explicit_roi_bounds()
        if explicit is not None:
            return explicit
        grid = self.config.grid
        from faninsar.processing.geometry.grids import GridSpec

        if isinstance(grid, GridSpec):
            from faninsar.processing.geometry.managed_dem import wgs84_bounds

            return wgs84_bounds(grid)
        return None

    def _dem_cache_dir(self) -> Path:
        """Return the source tile/geoid cache for this workspace."""
        return self.config.dem_cache_dir or (self.config.work_dir / "dem-cache")

    def _restore_dem_source_recipe(self) -> None:
        """Restore only a source recipe bound to this workspace's managed DEM.

        Cache contents are never evidence of a raster's origin. Missing or
        incompatible metadata leaves existing products inspectable, but cannot
        authorize fetching terrain from an inferred source.
        """
        if self._dem_source is not None:
            return
        current = self.config.dem
        path = self._stack_dem_raster_path()
        if isinstance(current, RasterDEM) and (
            current.path is None or current.path.resolve() != path.resolve()
        ):
            return
        sidecar = self._stack_dem_sidecar_path()
        if not sidecar.is_file():
            return
        try:
            recorded = json.loads(sidecar.read_text(encoding="utf-8"))
            source = self._dem_source_from_record(recorded, sidecar, path)
        except (OSError, TypeError, ValueError) as error:
            logger.warning("Cannot restore DEM source from %s: %s", sidecar, error)
            return
        if source is not None:
            self._dem_source = source
            if not path.is_file():
                self.config.dem = source

    def _dem_source_from_record(
        self, recorded: object, sidecar: Path, path: Path
    ) -> SourceDEM | None:
        """Validate an existing source record against its managed raster header."""
        if not isinstance(recorded, dict):
            reject("DEM source record must be an object", TypeError, logger=logger)
        if recorded.get("kind") not in (None, "source"):
            return None
        product = recorded.get("product")
        provider = recorded.get("provider")
        if not isinstance(product, str) or not product.strip():
            reject("DEM source record has no product", ValueError, logger=logger)
        if not isinstance(provider, str) or not provider.strip():
            reject("DEM source record has no provider", ValueError, logger=logger)
        recorded_path = recorded.get("path")
        if not isinstance(recorded_path, str) or not recorded_path:
            reject("DEM source record has no raster path", ValueError, logger=logger)
        bound_path = Path(recorded_path)
        if not bound_path.is_absolute():
            bound_path = sidecar.parent / bound_path
        if bound_path.resolve() != path.resolve():
            reject(
                "DEM source record names a different raster", ValueError, logger=logger
            )
        identity = recorded.get("identity")
        datum = recorded.get("vertical_datum")
        if not isinstance(identity, str) or not identity:
            reject("DEM source record has no grid identity", ValueError, logger=logger)
        if datum not in ("ellipsoidal", "egm96", "egm2008"):
            reject(
                "DEM source record has no valid vertical datum",
                ValueError,
                logger=logger,
            )
        if path.is_file():
            from faninsar.processing.geometry.api import _identity
            from faninsar.processing.geometry.managed_dem import read_raster_header

            grid, header_datum = read_raster_header(path)
            if header_datum != datum or _identity(grid, header_datum) != identity:
                reject(
                    "DEM source record does not match raster metadata",
                    ValueError,
                    logger=logger,
                )
        cache_dir = recorded.get("cache_dir")
        if cache_dir is not None and not isinstance(cache_dir, str):
            reject(
                "DEM source cache path must be a string or null",
                TypeError,
                logger=logger,
            )
        cache_path = self._dem_cache_dir() if cache_dir is None else Path(cache_dir)
        if cache_dir is not None and not cache_path.is_absolute():
            cache_path = sidecar.parent / cache_path
        source = SourceDEM(f"{product}:{provider}", cache_dir=cache_path)
        if source.product != product or source.provider != provider:
            reject(
                "DEM source record must name a resolved source",
                ValueError,
                logger=logger,
            )
        return source

    def _dem_scratch_dir(self) -> Path:
        """Return workspace scratch used for atomic managed-DEM replacement."""
        from faninsar.stack.layout import TMP_DIRNAME

        return self.config.work_dir / TMP_DIRNAME

    def _source_record(self) -> dict[str, object] | None:
        """Return the serializable source recipe, if one was captured."""
        source = self._dem_source
        if source is None:
            return None
        return {
            "kind": "source",
            "product": source.product,
            "provider": source.provider,
            "cache_dir": None if source.cache_dir is None else str(source.cache_dir),
        }

    def _persist_raster_dem(self, raster: RasterDEM) -> Path:
        """Write the sidecar for the canonical managed DEM."""
        path = self._stack_dem_raster_path()
        sidecar = self._stack_dem_sidecar_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            **(self._source_record() or {"kind": "raster"}),
            "identity": raster.identity,
            "vertical_datum": raster.vertical_datum,
            "path": os.path.relpath(path, sidecar.parent),
        }
        cache_dir = record.get("cache_dir")
        if isinstance(cache_dir, str) and Path(cache_dir).resolve().is_relative_to(
            self.config.work_dir.resolve()
        ):
            record["cache_dir"] = os.path.relpath(cache_dir, sidecar.parent)
        source_path = getattr(raster, "path", None)
        if not path.is_file():
            raster.save(path)
        elif source_path is None or Path(source_path).resolve() != path.resolve():
            from faninsar.processing.geometry.managed_dem import _replace_managed_raster

            raster = _replace_managed_raster(raster, path, self._dem_scratch_dir())
        sidecar.write_text(json.dumps(record, indent=2) + chr(10), encoding="utf-8")
        return path

    def _load_persisted_raster_dem(self) -> RasterDEM | None:
        """Reload a previously materialized Stack raster, if it still matches."""
        path = self._stack_dem_raster_path()
        sidecar = self._stack_dem_sidecar_path()
        if not path.is_file():
            return None
        try:
            recorded = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            recorded = {}
        if not isinstance(recorded, dict):
            recorded = {}
        source = self._source_record()
        if source is not None and (
            recorded.get("product") != source["product"]
            or recorded.get("provider") != source["provider"]
        ):
            return None
        try:
            from faninsar.processing.geometry.managed_dem import read_raster_header

            _grid, datum = read_raster_header(path)
            return RasterDEM(path=path, vertical_datum=datum)
        except (OSError, ValueError):
            logger.warning("Persisted DEM %s is unreadable; rematerializing", path)
            return None

    def _bind_live_dem(self, raster: RasterDEM) -> RasterDEM:
        """Publish ``raster`` as the live managed DEM and drop stale views."""
        from faninsar.processing.geometry.dem_view import is_geodetic_crs
        from faninsar.processing.geometry.prepare_production import (
            drop_prepared_dem_state,
        )

        previous = self.config.dem
        if previous is not None and previous is not raster:
            drop_prepared_dem_state(previous)
        self.config.dem = raster
        self._dem_wgs84 = raster if is_geodetic_crs(raster.crs) else None
        if raster is not previous:
            drop_prepared_dem_state(raster)
        return raster

    def _resolve_managed_dem(self, selected: object | None = None) -> RasterDEM:
        """Create, reuse, or grow the canonical ``work_dir/dem.tif`` raster."""
        from faninsar.processing.geometry.api import RasterDEM as LiveRaster
        from faninsar.processing.geometry.managed_dem import resolve_managed_wgs84_dem

        current = self.config.dem if selected is None else selected
        self._capture_dem_source(current)
        if type(current).__name__ == "ConstantDEM":
            bounds = self._initial_dem_bounds()
            if bounds is None:
                message = "shared DEM has no usable extent"
                reject(message, FileNotFoundError, logger=logger)
            from faninsar.processing.geometry.dem_view import native_spacing_deg
            from faninsar.processing.geometry.managed_dem import (
                geographic_source_grid,
            )

            grid = geographic_source_grid(bounds, native_spacing_deg("glo30"))
            raster = current.to_raster(
                grid,
                vertical_datum="ellipsoidal",
                budget=self.config.resource_budget,
            )
            self._persist_raster_dem(raster)
            return self._bind_live_dem(raster)
        roi_bounds = self._explicit_roi_bounds()
        if isinstance(current, LiveRaster):
            existing = current
        else:
            existing = self._load_persisted_raster_dem()
        required = roi_bounds
        if existing is None and required is None:
            required = self._initial_dem_bounds()
        source = self._dem_source
        product = None
        if isinstance(existing, LiveRaster):
            product = existing.provenance.get("product")
        if source is not None:
            product = product or source.product
        raster = resolve_managed_wgs84_dem(
            managed_path=self._stack_dem_raster_path(),
            source=source,
            existing=existing if isinstance(existing, LiveRaster) else None,
            required_bounds=required,
            check_coverage=roi_bounds is not None,
            cache_dir=self._dem_cache_dir(),
            budget=self.config.resource_budget,
            scratch_dir=self._dem_scratch_dir(),
            product=product,
        )
        self._persist_raster_dem(raster)
        return self._bind_live_dem(raster)

    def _expand_managed_dem(
        self, required_bounds: tuple[float, float, float, float]
    ) -> RasterDEM:
        """Grow the managed DEM to ``required_bounds`` and refresh live state."""
        from faninsar.processing.geometry.api import RasterDEM as LiveRaster
        from faninsar.processing.geometry.managed_dem import resolve_managed_wgs84_dem

        existing = self.config.dem if isinstance(self.config.dem, LiveRaster) else None
        raster = resolve_managed_wgs84_dem(
            managed_path=self._stack_dem_raster_path(),
            source=self._dem_source,
            existing=existing,
            required_bounds=required_bounds,
            check_coverage=True,
            cache_dir=self._dem_cache_dir(),
            budget=self.config.resource_budget,
            scratch_dir=self._dem_scratch_dir(),
            product=None if self._dem_source is None else self._dem_source.product,
        )
        self._persist_raster_dem(raster)
        return self._bind_live_dem(raster)

    def _dem_request_bounds(
        self, bounds: tuple[float, float, float, float] | None
    ) -> tuple[float, float, float, float] | None:
        """Expand WGS84 bounds by the interpolation stencil, if present."""
        if bounds is None:
            return None
        from faninsar.processing.geometry.dem_view import native_spacing_deg
        from faninsar.processing.geometry.managed_dem import (
            expand_bounds,
            interpolation_margin_deg,
        )

        product = None if self._dem_source is None else self._dem_source.product
        return expand_bounds(
            bounds, interpolation_margin_deg(native_spacing_deg(product))
        )

    def _call_with_dem_coverage(
        self,
        required_bounds: tuple[float, float, float, float] | None,
        operation: Any,
    ) -> Any:
        """Run ``operation``, expanding the managed DEM once if coverage is short."""
        from faninsar.processing.geometry.api import RasterDEM as LiveRaster
        from faninsar.processing.geometry.managed_dem import (
            DEMCoverageInsufficientError,
            require_dem_coverage,
        )

        current = self.config.dem
        if required_bounds is not None and isinstance(current, LiveRaster):
            try:
                require_dem_coverage(current, required_bounds)
            except DEMCoverageInsufficientError:
                self._expand_managed_dem(required_bounds)
        try:
            return operation()
        except DEMCoverageInsufficientError as error:
            self._expand_managed_dem(error.required_bounds)
            current = self.config.dem
            if isinstance(current, LiveRaster):
                require_dem_coverage(current, error.required_bounds)
            return operation()

    def _ensure_dem_covers_request(
        self, required_bounds: tuple[float, float, float, float] | None
    ) -> None:
        """Expand the managed DEM once when a current request is uncovered."""
        if required_bounds is None:
            return

        def _noop() -> None:
            return None

        self._call_with_dem_coverage(required_bounds, _noop)

    def _ensure_raster_dem(self) -> RasterDEM | object | None:
        """Make the live Stack DEM a raster or leave a constant sampler.

        Source recipes are materialized onto a geographic ellipsoidal grid and
        persisted as ``work_dir/dem.tif``.  ``ConstantDEM`` stays a sampler so
        tests and flat-geometry campaigns do not allocate a scene-sized
        raster.  Pair production may still promote a constant when it has an
        extent.
        """
        self._capture_dem_source()
        current = self.config.dem
        if type(current).__name__ == "ConstantDEM":
            return current
        loaded = None
        if not isinstance(current, RasterDEM):
            loaded = self._load_persisted_raster_dem()
        if (
            current is None
            and loaded is None
            and self.config.grid == "utm_ups"
            and not self._has_stack_extent()
        ):
            return None
        if (
            loaded is None
            and not isinstance(current, RasterDEM)
            and self._dem_source is None
            and self._initial_dem_bounds() is None
        ):
            return None
        raster = self.materialize_dem(current)
        if isinstance(raster, RasterDEM):
            self._persist_raster_dem(raster)
            return self._bind_live_dem(raster)
        return raster

    def _restore_preparation_metadata(self) -> bool:
        """Restore local mission metadata, returning whether processing is safe.

        Mission adapters may recover omitted legacy metadata without preparing
        inputs or writing artifacts. A false result preserves product inspection
        while requiring explicit preparation before scientific processing.
        """
        return True

    def _restore_local_inputs(self) -> None:
        """Restore persisted local DEMs without preparing missing inputs."""
        self._capture_dem_source()
        current = self.config.dem
        if isinstance(current, RasterDEM) and (
            current.path is None
            or current.path.resolve() != self._stack_dem_raster_path().resolve()
        ):
            return
        self._restore_dem_source_recipe()
        from faninsar.processing.geometry.dem_view import is_geodetic_crs
        from faninsar.stack.preparation import unavailable_local_inputs

        if any(
            entry["kind"] == "dem" for entry in unavailable_local_inputs(self).values()
        ):
            self._dem_wgs84 = None
            logger.warning(
                "Prepared DEM artifacts are unavailable; "
                "product inspection remains local"
            )
            return
        raster = self._load_persisted_raster_dem()
        if raster is not None:
            self.config.dem = raster
            self._dem_wgs84 = raster if is_geodetic_crs(raster.crs) else None

    @classmethod
    def _search_profile(cls) -> MissionSearchProfile:
        """Return the mission profile used by :meth:`search`.

        Concrete remote-capable mission adapters override this protected
        method.  Keeping the default closed prevents a bare mission-neutral
        ``Stack`` from guessing a provider or mission.
        """
        message = f"{cls.__name__} does not provide a remote search profile"
        reject(message, NotImplementedError, logger=logger)

    @classmethod
    def search(
        cls,
        roi: Points | BoundingBox | Polygons,
        *,
        datetime_range: tuple[datetime, datetime] | None = None,
        flight_direction: Literal["ASCENDING", "DESCENDING"] | None = None,
        filters: Mapping[str, object] | None = None,
        auth_profile: str | None = None,
        limit: int | None = None,
        budget: RemoteResourceBudget | None = None,
    ) -> list[CatalogItem]:
        """Search a mission catalog through the provider-neutral remote API.

        Parameters
        ----------
        roi : Points, BoundingBox, or Polygons
            FanInSAR spatial query.
        datetime_range : tuple of datetime, optional
            Inclusive acquisition interval.
        flight_direction : {"ASCENDING", "DESCENDING"}, optional
            Common orbit direction filter.
        filters : mapping, optional
            Advanced provider filters accepted by the mission profile.
        auth_profile : str, optional
            Registered authentication and delivery profile.
        limit : int, optional
            Candidate limit after complete catalog traversal and mission
            normalization.
        budget : RemoteResourceBudget, optional
            Bound on the remote operation.

        Returns
        -------
        list of CatalogItem
            Mission-normalized selected catalog records.

        """
        profile = cls._search_profile()
        if not isinstance(profile, MissionSearchProfile):
            message = "mission search profile must be MissionSearchProfile"
            reject(message, TypeError, logger=logger)
        merged_filters = merge_profile_filters(profile.default_filters, filters)
        from faninsar.remote import search as remote_search

        items = remote_search(
            roi,
            catalog=profile.catalog,
            collections=profile.collections or None,
            datetime_range=datetime_range,
            flight_direction=flight_direction,
            filters=merged_filters,
            auth_profile=auth_profile,
            limit=limit,
            budget=budget,
        )
        normalized = profile.normalize(items)
        request = SelectionRequest(
            limit=limit,
            datetime_range=datetime_range,
            flight_direction=flight_direction,
            filters=merged_filters,
        )
        return profile.select(normalized, request)

    def _validate_mission_prepared(
        self,
        prepared: MissionPreparedInputs,
    ) -> MissionPreparedInputs:
        """Validate one immutable mission preparation result."""
        if not isinstance(prepared, MissionPreparedInputs):
            message = "_prepare_inputs mission value must be MissionPreparedInputs"
            reject(message, TypeError, logger=logger)
        paths = (
            *prepared.orbit_paths_by_acquisition.values(),
            *prepared.aux_cal_paths_by_acquisition.values(),
        )
        for path in paths:
            if not Path(path).is_file():
                message = f"mission preparation path is not a file: {path}"
                reject(message, FileNotFoundError, logger=logger)
        return prepared

    @classmethod
    def open(
        cls,
        work_dir: str | Path,
        *,
        verification: Literal["fast", "strict"] = "fast",
        on_error: Literal["warn", "raise"] = "warn",
        **runtime: Any,
    ) -> Stack:
        """Reopen a Stack from ``stack.json`` in an existing work directory.

        The method performs no remote search. Local inputs are checked by
        stat (the recorded size must match); runtime values (device, dask
        client and provider callback) are supplied as keyword arguments.
        Committed products are reused; a stage resumes from the first Pair
        without one.

        Parameters
        ----------
        work_dir : str or pathlib.Path
            Work directory holding ``stack.json``.
        verification : {"fast", "strict"}, default="fast"
            Reuse-integrity policy for this session. Fast is the hash-free
            default; strict can report unverifiable products without a real
            baseline. The policy is runtime-only and never persisted.
        on_error : {"warn", "raise"}, default="warn"
            Whether an ambiguous supported legacy adoption warns or raises.
        **runtime : Any
            Runtime-only :class:`StackConfig` values
            (``device``, ``invert_device``, ``executor``, ``n_jobs``,
            ``gpu_memory_reclaim``, ``resource_budget``).

        Returns
        -------
        Stack
            The reopened Stack with its science configuration restored and
            every committed product discoverable through the views.

        Raises
        ------
        InvalidProcessingStateError
            If ``stack.json`` is missing or is not a FanInSAR Stack identity
            (rebuild the work directory), a local input is missing or its
            size changed, the recorded science configuration cannot be
            restored, or an unknown runtime keyword is supplied.

        """
        from faninsar.stack.catalog import SceneCatalog
        from faninsar.stack.identity import (
            UNSAVED_FIELDS,
            decode_value,
            read_stack_identity,
            read_stack_identity_lenient,
        )
        from faninsar.stack.workspace import open_intent

        root = Path(work_dir)
        intent = open_intent(root, verification=verification, on_error=on_error)
        runtime_fields = UNSAVED_FIELDS - {"extra"}
        unknown = set(runtime) - runtime_fields - {"scene_provider"}
        if unknown:
            message = (
                "Stack.open accepts runtime values only; science options are "
                "fixed by stack.json: " + ", ".join(sorted(unknown))
            )
            reject(message, TypeError, logger=logger)

        document: dict[str, object] | None
        try:
            document = read_stack_identity(root)
        except InvalidProcessingStateError:
            # Tolerant open (PROPOSAL-0069): a missing stack.json has nothing
            # to recover and re-raises; a readable-but-drifted document is
            # decoded field-by-field so a degraded-but-usable Stack still
            # opens and the dropped/defaulted pieces are reported.
            document = read_stack_identity_lenient(root)
            if document is None:
                raise
            recovered = _recover_document(root, document, runtime, cls)
            stack = recovered._stack
            stack.repair_report = recovered._report
            stack.verification = verification
            from faninsar.stack._stac_reader import attach

            attach(stack, root)
            return stack

        mission = str(document["mission"])
        stack_cls = cls if mission == cls.__name__ else _mission_class(mission)

        missing_inputs = False

        def local_input(entry: Any) -> Path:
            nonlocal missing_inputs
            try:
                return _check_input(entry)
            except InvalidProcessingStateError:
                missing_inputs = True
                return Path(str(entry["path"]))

        inputs = document.get("inputs")
        inputs = inputs if isinstance(inputs, dict) else {}
        source_records = inputs.get("sources")
        source_records = source_records if isinstance(source_records, dict) else {}
        sources: dict[str, list[Path]] = {}
        for date, entries in source_records.items():
            sources[str(date)] = [local_input(entry) for entry in entries]
        orbits = {
            date: local_input(entry)
            for date, entry in (inputs.get("orbits") or {}).items()
        }
        aux_cal = {
            date: local_input(entry)
            for date, entry in (inputs.get("aux_cal") or {}).items()
        }

        science = {}
        missing_recorded_dem = False
        from faninsar.stack.layout import dem_raster_path

        science_records = document.get("science")
        science_records = science_records if isinstance(science_records, dict) else {}
        for name, value in science_records.items():
            dem_record = value.get("faninsar:dem") if isinstance(value, dict) else None
            if name == "dem" and isinstance(dem_record, dict):
                recorded_path = dem_record.get("path")
                managed_path = dem_raster_path(root)
                if (
                    dem_record.get("kind") == "raster"
                    and isinstance(recorded_path, str)
                    and Path(recorded_path).resolve() == managed_path.resolve()
                    and not managed_path.is_file()
                ):
                    science[name] = None
                    missing_recorded_dem = True
                    continue
            science[name] = decode_value(value)
        # Drop keys whose field was removed from StackConfig since the
        # document was written; an older stack.json records more science
        # than the current version owns.
        known = {f.name for f in fields(StackConfig)}
        dropped = sorted(set(science) - known)
        if dropped:
            logger.warning(
                "stack.json science keys not in StackConfig are ignored on reopen: %s",
                ", ".join(dropped),
            )
            for name in dropped:
                del science[name]
        science["work_dir"] = root
        science.update(
            {name: value for name, value in runtime.items() if name != "scene_provider"}
        )
        recorded_extra = document.get("science_extra")
        recorded_extra = recorded_extra if isinstance(recorded_extra, dict) else {}
        extra = {key: decode_value(value) for key, value in recorded_extra.items()}
        if orbits:
            extra["orbit_paths"] = orbits
        if aux_cal:
            extra["aux_cal_paths"] = aux_cal
        science["extra"] = extra
        config = StackConfig(**science)

        from faninsar import Pairs
        from faninsar.stack.preparation import PreparationFailure, restore_request

        pairs_document = document.get("pairs") or []
        misreg_document = document.get("misreg_pairs") or []
        recorded_reference = document.get("reference")
        if sources:
            stack = stack_cls(
                catalog=SceneCatalog(sources),
                config=config,
                pairs=Pairs.from_names(pairs_document),
                misreg_pairs=Pairs.from_names(misreg_document),
                reference=str(recorded_reference or next(iter(sources))),
            )
        else:
            # A configured intent may have no resolved inputs yet; it is still
            # a valid local workspace and must reopen without source I/O.
            stack = stack_cls(config=config)
        stack.scene_provider = (
            runtime.get("scene_provider") or stack_cls._default_scene_provider()
        )
        stack.intent_revision = 0 if intent is None else intent.revision
        stack.verification = verification
        stack._missing_recorded_dem = missing_recorded_dem
        if sources:
            stack._restore_local_inputs()
            stack._prepared = (
                not missing_inputs and stack._restore_preparation_metadata()
            )
        else:
            stack._prepared = False
        strict_source_blocked = False
        if sources and verification == "strict":
            from faninsar.stack.preparation import strict_source_failure

            strict_failures: list[PreparationFailure] = []
            verified_targets: list[str] = []
            for target, paths in stack.catalog.paths.items():
                reason = strict_source_failure(stack, paths)
                if reason is None:
                    verified_targets.append(target)
                else:
                    strict_failures.append(
                        PreparationFailure(
                            target,
                            "source_integrity",
                            "strict_source_unverifiable",
                            RuntimeError(reason),
                        )
                    )
                    logger.warning(
                        "Strict reopen found an unverified source for %s: %s",
                        target,
                        reason,
                    )
            if strict_failures:
                strict_source_blocked = True
                stack._prepared = False
                reference = (
                    None
                    if stack._inputs_state is None
                    else stack._inputs_state.reference
                )
                prerequisites = (
                    ()
                    if reference is None or reference in verified_targets
                    else (f"reference {reference} failed strict source verification",)
                )
                stack.preparation_report = PreparationReport(
                    tuple(stack.catalog.dates),
                    tuple(sorted(verified_targets)),
                    tuple(strict_failures),
                    prerequisites=prerequisites,
                )
        request_record = document.get("request")
        legacy_request = root / "inputs" / "request.json"
        if intent is not None and intent.request:
            # ``stack.json`` is the single authoritative intent. A legacy
            # inputs/request.json compatibility view must not roll an
            # extended target back during in-memory reopen, but it is still
            # decoded so legacy datum validation stays fail-closed.
            stack.request = freeze(dict(intent.request))
            requested = _requested_stack_config(document, root, runtime)
            legacy = (
                restore_request(root, runtime) if legacy_request.is_file() else None
            )
            if requested is not None:
                stack._request_config = requested
            elif legacy is not None:
                stack._request_config = legacy._request_config
            else:
                stack._request_config = replace(config, extra=dict(config.extra))
        elif legacy_request.is_file():
            # Legacy workspaces without an authoritative intent still use the
            # explicit original preparation science snapshot.
            configured = restore_request(root, runtime)
            stack.request = configured.request
            stack._request_config = configured._request_config
        elif isinstance(request_record, Mapping) and request_record:
            stack.request = freeze(decode_value(dict(request_record)))
            requested = _requested_stack_config(document, root, runtime)
            stack._request_config = requested or replace(
                config, extra=dict(config.extra)
            )
        if intent is not None and intent.conflicts:
            stack._prepared = False
        report = config.extra.get("preparation_report")
        if isinstance(report, dict) and not strict_source_blocked:
            stack.preparation_report = PreparationReport(
                tuple(report["requested"]),
                tuple(report["ready"]),
                tuple(PreparationFailure(**item) for item in report["failed"]),
                tuple(report.get("reused", ())),
                tuple(report.get("prerequisites", ())),
            )
        if sources:
            stack._refresh_products()
        from faninsar.stack._stac_reader import attach

        attach(stack, root)
        return stack

    @classmethod
    def rescan(cls, work_dir: str | Path) -> Any:
        """Diagnose a work directory without writing anything (PROPOSAL-0069).

        Returns the :class:`~faninsar.stack.repair.RepairReport` describing
        what a subsequent :meth:`repair` would recover versus leave
        defaulted.  Read-only.
        """
        from faninsar.stack.repair import rescan

        return rescan(work_dir)

    @classmethod
    def repair(
        cls,
        work_dir: str | Path,
        *,
        pairs: Pairs | None = None,
        misreg_pairs: Pairs | None = None,
        overwrite_science: dict[str, Any] | None = None,
        **runtime: Any,
    ) -> Stack:
        """Rebuild ``stack.json`` and reopen the Stack (PROPOSAL-0069).

        Recovers the identity layer from a drifted ``stack.json`` plus the
        committed products, rewrites ``stack.json`` at schema
        ``faninsar.stack.v1``, and returns the reopened Stack with
        ``stack.repair_report`` attached.  Committed product payloads and
        ``write_id`` lineage are never edited; stale products must be
        reprocessed through the normal ``overwrite=True`` stages.
        """
        from faninsar.stack.repair import repair

        return repair(
            cls,
            work_dir,
            pairs=pairs,
            misreg_pairs=misreg_pairs,
            overwrite_science=overwrite_science,
            **runtime,
        )

    @classmethod
    def _from_safes(
        cls,
        paths: Sequence[str | Path],
        *,
        work_dir: str | Path,
        pairs: Pairs | None = None,
        misreg_pairs: Pairs | None = None,
        reference: str | None = None,
        dem: DEM | None = None,
        geo_grid: GeoGridSpec | None = None,
        grid: GridSpec | Literal["utm_ups"] = "utm_ups",
        resolution_m: float = 30.0,
        dem_cache_dir: str | Path | None = None,
        roi: BoundingBox | Polygons | None = None,
        mask_plan: MaskPlan | None = None,
        coreg_mode: CoregMode = "geometry",
        flatten_stage: FlattenStage = "coregistration",
        coregistration_grid: CoregistrationGrid = "radar",
        multilook: Look | tuple[int, int] = _DEFAULT_MULTILOOK,
        goldstein_alpha: float = 0.5,
        nlooks_divisor: float | None = None,
        esd_coherence_threshold: float = 0.85,
        ampcor_snr_threshold: float = 6.0,
        swaths: tuple[str, ...] | None = None,
        bursts: BurstSelection | None = None,
        executor: str = "torch",
        device: str = "auto",
        dask_client: Any | None = None,
        invert_device: str = "cpu",
        pair_max_interval: int = 3,
        pair_max_days: int = 72,
        misreg_max_interval: int = 2,
        misreg_max_days: int = 36,
        retain_pair_states: bool = False,
        record_scientific_lineage: bool = False,
        gpu_memory_reclaim: GpuMemoryReclaim = "adaptive",
        resource_budget: ResourceBudget | None = None,
        _defer_persistence: bool = False,
    ) -> Stack:
        """Construct a Stack from SAFE paths and optional pair graphs."""
        config = StackConfig(
            work_dir=Path(work_dir),
            coreg_mode=coreg_mode,
            flatten_stage=flatten_stage,
            coregistration_grid=coregistration_grid,
            esd_coherence_threshold=esd_coherence_threshold,
            ampcor_snr_threshold=ampcor_snr_threshold,
            multilook=multilook,
            nlooks_divisor=nlooks_divisor,
            goldstein_alpha=goldstein_alpha,
            executor=executor,
            device=device,
            invert_device=invert_device,
            dem=dem,
            geo_grid=geo_grid,
            grid=grid,
            resolution_m=resolution_m,
            dem_cache_dir=(Path(dem_cache_dir) if dem_cache_dir is not None else None),
            roi=roi,
            mask_plan=mask_plan or MaskPlan(),
            swaths=swaths,
            bursts=bursts,
            retain_pair_states=retain_pair_states,
            record_scientific_lineage=record_scientific_lineage,
            gpu_memory_reclaim=gpu_memory_reclaim,
            resource_budget=resource_budget,
        )
        from faninsar.stack.preparation import topology_request

        stack = cls.configure(
            config=config,
            request={
                "kind": "safes",
                "paths": tuple(Path(path).absolute() for path in paths),
                "topology": topology_request(
                    reference,
                    pairs,
                    misreg_pairs,
                    pair_max_interval,
                    pair_max_days,
                    misreg_max_interval,
                    misreg_max_days,
                ),
            },
        )
        stack.dask_client = dask_client
        if not _defer_persistence:
            stack._establish_workspace()
        return stack

    @classmethod
    def _default_scene_provider(cls) -> Any:
        """Return the mission's default scene provider, if it defines one."""
        return None

    def _strict_source_failures(self) -> tuple[str, ...]:
        """Return strict original-source qualification failures for this Stack.

        Only ``verification="strict"`` calls this. Fast sessions perform no
        source walk or payload read; a source without a trusted baseline is
        reported as unverifiable instead of being silently certified from its
        current bytes.
        """
        from faninsar.stack.preparation import strict_source_failure

        failures: list[str] = []
        for target, paths in self.catalog.paths.items():
            reason = strict_source_failure(self, paths)
            if reason is not None:
                failures.append(f"{target}: {reason}")
        return tuple(failures)

    def _ensure_prepared(self) -> None:
        if self.verification == "strict":
            failures = self._strict_source_failures()
            if failures:
                reject_invalid_state(
                    "strict source qualification blocked science: "
                    + "; ".join(failures)
                )
        if not self.data_ready:
            reject_invalid_state("Stack inputs are not prepared; call prepare_data()")
        if self.reference not in self.catalog.paths:
            reject_invalid_state(
                f"explicit reference {self.reference} is unavailable; "
                "repair inputs or select available processing dependencies"
            )

    def _ensure_precise_orbits(self) -> None:
        """Require input readiness; preparation owns mission auxiliaries."""
        self._ensure_prepared()

    def _effective_roi_with_mask(self) -> _EffectiveRoi:
        """Resolve the explicit ROI mask stage once per Stack run."""
        if self._effective_roi_resolution is None:
            self._effective_roi_resolution = _resolve_effective_roi(
                self.config.roi, mask_plan=self.config.mask_plan
            )
        return self._effective_roi_resolution

    @property
    def roi_polygon_count(self) -> int:
        """Number of polygonal parts in the effective ROI.

        ``1`` for :class:`Points`, :class:`BoundingBox`, and a single-polygon
        :class:`Polygons`; ``> 1`` only when the effective ROI is a
        multi-polygon. ``0`` when no ROI was configured.
        """
        return len(self._effective_roi_with_mask().parts)

    def _roi_polygon_rois(self) -> list[object] | None:
        """Return one single-polygon ``Polygons`` per effective-ROI part.

        ``None`` when the effective ROI is absent, a point, a bounding box, or
        a single polygon — the whole run then uses the un-suffixed layout.
        A multi-polygon ROI returns one ``Polygons`` per part, in
        ``_EffectiveRoi.parts`` order, so ``list`` index ``i`` is the polygon
        selected by ``sel(polygon=i)``.
        """
        parts = self._effective_roi_with_mask().parts
        if len(parts) <= 1:
            return None
        return [_effective_roi_polygons([part]) for part in parts]

    # ------------------------------------------------------------------
    # Track-axis selectors (orbitalized workspaces, stage 5)
    # ------------------------------------------------------------------

    def _track_metadata(self) -> dict[str, object] | None:
        """Return per-date track metadata supplied by the mission provider.

        The base Stack has no orbital vocabulary; a mission adapter (e.g.
        :class:`~faninsar.missions.s1.stack.S1Stack`) overrides this hook
        and returns ``{"dates": {date_id: TrackAcquisitionInfo}}`` or
        ``None``.  The result is cached per session; persisted metadata
        recorded in ``stack.json``'s ``science_extra`` is read first so a
        reopened Stack keeps the same track map without reopening SAFEs.
        """
        persisted = self.config.extra.get("track_metadata")
        return persisted if isinstance(persisted, dict) else None

    def _selection_facts(self) -> tuple[AcquisitionFacts, ...]:
        """Return cached facts decoded only from this workspace's mission record.

        No source product, preparation hook, or remote operation is consulted.
        Missing metadata remains unknown; it is never filled by preparing a
        reopened Stack as a side effect of inspecting its products.
        """
        if self._selection_facts_cache is None:
            from faninsar.missions.base import get_mission

            key = self._sensor_registry_key
            decoder = None if key is None else get_mission(key).decode_selection
            self._selection_facts_cache = (
                () if decoder is None else decoder(self.config.extra)
            )
        return self._selection_facts_cache

    def _catalog_track_infos(self) -> dict[str, object]:
        """Return ``{date_id: TrackAcquisitionInfo}`` for catalog dates."""
        metadata = self._track_metadata() or {}
        dates = metadata.get("dates")
        return dict(dates) if isinstance(dates, dict) else {}

    @property
    def track_groups(self) -> tuple[str, ...]:
        """Return the sorted track labels this Stack's catalog occupies.

        Empty when no mission track metadata is available (the base
        ``Stack`` and catalogs whose track could not be resolved).
        """
        return tuple(
            sorted(
                {item.group_key for item in self._selection_facts() if item.group_key}
            )
        )

    @property
    def polygon_tracks(self) -> dict[int, str]:
        """Return ``{polygon_index: track_key}`` for the effective ROI.

        Each multi-polygon part is assigned to the track whose union of
        burst footprints covers it best; ``{}`` when the effective ROI is
        not multi-polygon or track metadata is unavailable.  The mapping
        is deterministic (best-area, then lexicographic tie-break) so a
        wrong-track ``sel(polygon=)`` error always names the same
        correction.
        """
        cached = getattr(self, "_polygon_tracks_cache", None)
        if cached is not None:
            return cached  # type: ignore[return-value]
        parts = self._effective_roi_with_mask().parts
        result: dict[int, str] = {}
        if len(parts) > 1:
            groups = {
                item.acquisition_key: item.group_key for item in self._selection_facts()
            }
            if groups:
                footprints = self._catalog_footprints(groups)
                if footprints:
                    from faninsar.stack.selection import polygon_track_assignment

                    result = polygon_track_assignment(list(parts), footprints, groups)
        self._polygon_tracks_cache = result
        return result

    def _catalog_footprints(
        self, infos: dict[str, object]
    ) -> dict[str, tuple[object, ...]]:
        """Return ``{date_id: (footprint geometry, ...)}`` for polygon mapping.

        Burst footprints come from ``config.extra`` first (recorded by
        :meth:`_prepare_mission`); dates without recorded footprints fall
        back to the mission's own reader through the provider hook.
        """
        cached = getattr(self, "_catalog_footprints_cache", None)
        if cached is not None:
            return cached  # type: ignore[return-value]
        result: dict[str, tuple[object, ...]] = {}
        resolver = getattr(self, "_date_footprints", None)
        for date_id in infos:
            footprints: tuple[object, ...] = ()
            if callable(resolver):
                footprints = tuple(resolver(date_id) or ())
            if footprints:
                result[date_id] = footprints
        self._catalog_footprints_cache = result
        return result

    def _date_footprints(self, date_id: str) -> tuple[object, ...]:
        """Return burst-footprint geometries of one catalog date.

        Mission adapters override this hook (Sentinel-1 reads the parsed
        burst footprints); the default returns none so polygon→track
        mapping degrades to no-op instead of guessing.
        """
        del date_id
        return ()

    def _catalog_dates_for_track(
        self,
        *,
        track: str | None = None,
        direction: str | None = None,
        pol: str | Sequence[str] | None = None,
        burst: int | Sequence[int] | None = None,
    ) -> tuple[str, ...]:
        """Return catalog identities matching registered mission selection.

        Shared readers pass their existing selectors through this one seam;
        only the mission adapter interprets its native aliases. No configured
        channel default substitutes for unknown persisted acquisition facts.
        """
        from faninsar.missions.base import get_mission

        if all(value is None for value in (track, direction, pol, burst)):
            return self.catalog.dates
        key = self._sensor_registry_key
        sensor = None if key is None else get_mission(key)
        if sensor is None or sensor.decode_selection is None:
            message = (
                f"{type(self).__name__} does not support constrained selection: "
                "no registered mission selection decoder"
            )
            reject(message, NotImplementedError, logger=logger)
        selected = sensor.select_acquisitions(
            self._selection_facts(),
            track=track,
            direction=direction,
            pol=pol,
            burst=burst,
        )
        catalog = set(self.catalog.dates)
        return tuple(value for value in selected if value in catalog)

    def _normalize_track_selector(self, track: str | None) -> str | None:
        """Resolve a mission alias to one known group for a reader view."""
        if track is None:
            return None
        text = str(track).strip().upper()
        selected = set(self._catalog_dates_for_track(track=text))
        groups = sorted(
            {
                item.group_key
                for item in self._selection_facts()
                if item.acquisition_key in selected and item.group_key is not None
            }
        )
        if len(groups) > 1:
            message = f"track {track!r} is ambiguous across tracks: {groups!r}"
            reject(message, ValueError, logger=logger)
        if groups:
            return groups[0]
        if not text or self.track_groups:
            message = (
                f"track {track!r} is not one of this Stack's tracks: "
                f"{list(self.track_groups)!r}"
            )
            reject(message, ValueError, logger=logger)
        return text

    def _select_pairs_for_track(self, dates: tuple[str, ...]) -> Pairs:
        """Return the planned pairs whose endpoints both lie in ``dates``.

        The single-track rule: a pair is kept only when *both* its
        acquisitions sit on the selected track set, so cross-track pairs
        are never produced by a track-narrowed view.
        """
        from faninsar.core.pair import Pairs as PairsType

        selected = set(dates)
        names = [
            f"{first}_{second}"
            for first, second in _iter_pair_dates(self.pairs)
            if first in selected and second in selected
        ]
        return PairsType.from_names(names)

    def _mask_lineage_record(self) -> dict[str, object]:
        """Return normalized mask-plan lineage for run manifests."""
        return self._effective_roi_with_mask().lineage

    def _ifg_geo_grid(
        self, looks: Look | tuple[int, int]
    ) -> tuple[Any, tuple[int, int]] | None:
        """Return the multilooked ``(transform, shape)`` of the geo IFG grid.

        The shared study-area :attr:`StackConfig.geo_grid` is the only
        geo-referenced grid the Stack session carries; multilooking scales
        the pixel size by the look factors and keeps the grid origin (the
        scene-grid alignment convention of ``form_interferograms``).
        ``looks`` is range-first: range looks scale columns (affine ``a``)
        and azimuth looks scale rows (affine ``e``).
        ``None`` when no geo grid is configured or its CRS is not EPSG:4326
        (the v1 water pipeline is geographic-only, fail-closed).
        """
        from affine import Affine

        grid = self.config.geo_grid
        if grid is None:
            return None
        if _grid_crs_epsg(grid) != 4326:
            return None
        aff_a, aff_b, aff_c, aff_d, aff_e, aff_f = (
            float(value) for value in tuple(grid.transform)[:6]
        )
        rg_looks, az_looks = coerce_looks(looks)
        transform = Affine(
            aff_a * rg_looks,
            aff_b,
            aff_c,
            aff_d,
            aff_e * az_looks,
            aff_f,
        )
        shape = (
            -(-int(grid.height) // az_looks),
            -(-int(grid.width) // rg_looks),
        )
        return transform, shape

    def _stage_mask_plane(
        self,
        *,
        stage: StageName,
        domain: str,
        looks: Look | tuple[int, int],
        expected_shape: tuple[int, int] | None = None,
    ) -> np.ndarray | None:
        """Return one stage's canonical mask plane on its target domain/grid."""
        resolved_looks = coerce_looks(looks)
        if not self.config.mask_plan.references(stage):
            return None
        if domain == "radar":
            from faninsar.processing.masking.mask import GridSpec
            from faninsar.processing.masking.radar_projection import (
                project_mask_to_radar,
            )

            master = self.config.geo_grid
            if master is None:
                message = (
                    "radar mask projection requires the authoritative geographic "
                    "mask GridSpec (configure StackConfig.geo_grid)"
                )
                reject(message, ValueError, logger=logger)
            if isinstance(master, dict):
                if not all(key in master for key in ("crs", "transform", "shape")):
                    message = "radar mask projection master GridSpec is incomplete"
                    reject(message, ValueError, logger=logger)
                target = GridSpec(
                    master["crs"], master["transform"], shape=tuple(master["shape"])
                )
            elif all(hasattr(master, name) for name in ("crs", "transform", "shape")):
                target = GridSpec(master.crs, master.transform, shape=master.shape)
            else:
                message = "radar mask projection master GridSpec is incomplete"
                reject(message, ValueError, logger=logger)
            materialized = self._materialize_stage_mask(stage, target)
            if materialized is None:
                return None
            from faninsar.processing.masking.radar_projection import (
                radar_projection_cache_key,
            )

            geometry, full_shape = self._reference_radar_geometry()
            lut = None

            projection_key = radar_projection_cache_key(
                source_mask_identity=materialized.identity,
                master_grid=target,
                target_grid={
                    "shape": tuple(int(value) for value in full_shape),
                    "multilook": [
                        int(resolved_looks.range),
                        int(resolved_looks.azimuth),
                    ],
                },
                reference_scene=self.reference,
                lut=lut,
                geometry=geometry,
                dem=self._geometry_dem(),
            )
            if projection_key not in self._radar_projected_masks:

                def _project() -> Any:
                    return project_mask_to_radar(
                        materialized,
                        full_radar_shape=tuple(int(value) for value in full_shape),
                        lut=lut,
                        geometry=geometry,
                        mask_transform=target.transform,
                        dem=self._geometry_dem(),
                        device=self.config.device,
                        multilook=resolved_looks,
                        master_grid=target,
                        reference_scene=self.reference,
                    )

                projected = self._call_with_dem_coverage(None, _project)
                self._radar_projected_masks[projection_key] = projected
            projected_shape = tuple(
                expected_shape or self._radar_projected_masks[projection_key].shape
            )
            self._radar_mask_identities[(stage, resolved_looks, projected_shape)] = (
                projection_key
            )
            projected = self._radar_projected_masks[projection_key]
            if expected_shape is not None and tuple(expected_shape) != projected.shape:
                message = (
                    f"projected radar mask shape {projected.shape} does not match "
                    f"IFG shape {expected_shape}"
                )
                reject(message, ValueError, logger=logger)
            return projected
        if domain != "geo":
            message = f"unsupported mask projection domain {domain!r}"
            reject(message, ValueError, logger=logger)
        grid = self._ifg_geo_grid(resolved_looks)
        if grid is None:
            raise ValueError("interferogram masks require an EPSG:4326 geo_grid")
        transform, shape = grid
        if expected_shape is not None and tuple(expected_shape) != shape:
            reject_invalid_state("mask target grid shape does not match IFG shape")
        from faninsar.processing.masking.mask import GridSpec

        target = GridSpec("EPSG:4326", transform, shape=shape)
        materialized = self._materialize_stage_mask(stage, target)
        return None if materialized is None else materialized.data

    def _ifg_mask_plane(
        self,
        *,
        domain: str,
        looks: Look | tuple[int, int],
        expected_shape: tuple[int, int] | None = None,
    ) -> np.ndarray | None:
        """Return the interferogram-stage mask on its target grid."""
        return self._stage_mask_plane(
            stage="interferogram",
            domain=domain,
            looks=looks,
            expected_shape=expected_shape,
        )

    def _materialize_stage_mask(
        self, stage: StageName, target: object
    ) -> object | None:
        """Materialize, union, and cache one normalized stage mask exactly once."""
        refs = self.config.mask_plan.references(stage)
        if not refs:
            return None
        target_identity = hashlib.sha256(
            json.dumps(
                {
                    "crs": str(target.crs),
                    "transform": tuple(float(value) for value in target.transform),
                    "shape": tuple(int(value) for value in target.shape),
                    "validity": (
                        None
                        if target.validity is None
                        else np.asarray(target.validity, dtype=bool).tobytes().hex()
                    ),
                },
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()
        # The identity is the normalized mask set plus target grid.  Stage is
        # deliberately excluded: the same declared set must materialize once
        # and be reusable when two stages share it.
        key = (refs, target_identity)
        if key in self._materialized_masks:
            return self._materialized_masks[key]
        from faninsar.processing.masking.mask import GridSpec, Mask

        if not isinstance(target, GridSpec):
            raise TypeError("mask targets must be GridSpec instances")

        def _water_mask(provider: str = "auto", policy: object | None = None) -> Mask:
            """Bind a deferred water mask to this Stack target grid."""
            bounds = target.bounds
            if target.crs != "EPSG:4326":
                import pyproj

                transformer = pyproj.Transformer.from_crs(
                    target.crs, "EPSG:4326", always_xy=True
                )
                corners = [
                    transformer.transform(x, y)
                    for x, y in (
                        (bounds[0], bounds[1]),
                        (bounds[0], bounds[3]),
                        (bounds[2], bounds[1]),
                        (bounds[2], bounds[3]),
                    )
                ]
                bounds = (
                    min(point[0] for point in corners),
                    min(point[1] for point in corners),
                    max(point[0] for point in corners),
                    max(point[1] for point in corners),
                )
            return Mask.from_water(
                bounds=bounds,
                provider=provider,
                policy=policy if policy is not None else None,
            )

        masks = []
        named_masks: list[tuple[str, Mask]] = []
        for name, definition in zip(
            refs, self.config.mask_plan.for_stage(stage), strict=True
        ):
            # Python callers may register an already normalized Mask (including
            # the deferred VectorMask returned by Mask.from_water()).  Check
            # this before looking at recipe-only fields such as ``kind``.
            if isinstance(definition, Mask):
                recipe = getattr(definition, "_water_recipe", None)
                if recipe is not None and recipe.get("bounds") is None:
                    resolved_mask: Mask = _water_mask(
                        provider=str(recipe.get("provider", "auto")),
                        policy=recipe.get("policy"),
                    )
                else:
                    resolved_mask = definition
            elif definition.kind == "raster":
                import rasterio

                with rasterio.open(definition.path) as source:
                    data = source.read(1)
                    source_grid = GridSpec(
                        source.crs,
                        source.transform,
                        shape=(source.height, source.width),
                    )
                resolved_mask = Mask.from_raster(data, grid=source_grid)
            elif definition.kind == "vector":
                import geopandas as gpd

                frame = gpd.read_file(definition.path)
                resolved_mask = Mask.from_vector(frame)
            else:
                resolved_mask = _water_mask(provider=definition.provider or "auto")
            masks.append(resolved_mask)
            named_masks.append((name, resolved_mask))
        combined = masks[0]
        for mask in masks[1:]:
            combined = combined + mask
        result = combined.to_raster(target)
        self._materialized_masks[key] = result
        self._persist_stage_mask_products(stage, target, named_masks)
        return result

    def _persist_stage_mask_products(
        self,
        stage: StageName,
        target: object,
        named_masks: list[tuple[str, object]],
    ) -> None:
        """Commit each referenced mask on this stage's target grid.

        The product is owned by the mask (``masks/<name>/<domain>/``) and
        bound to ``(mask_name, target_grid_identity)`` — the stage name is
        deliberately absent so two stages sharing a mask set on the same
        grid never write the raster twice (PROPOSAL-0067 decision 5).
        """
        from faninsar.stack.masks import (
            mask_recipe_identity,
            persist_mask_product,
            stage_domain,
        )

        domain = stage_domain(self, stage)
        for name, mask in named_masks:
            registry_value = self.config.mask_plan.masks[name]
            recipe_id = mask_recipe_identity(registry_value)
            if self._committed_mask_products.get((name, domain)) == recipe_id:
                continue
            raster = mask.to_raster(target)
            product = persist_mask_product(
                self,
                name=name,
                definition=registry_value,
                domain=domain,
                target=target,
                mask=raster,
            )
            self._committed_mask_products[(name, domain)] = recipe_id
            self._persisted_mask_products[(name, domain)] = product

    def _ionosphere_mask_plane(
        self, ion_multilook: Look | tuple[int, int] | None
    ) -> np.ndarray | None:
        """Return the explicit ionosphere-stage mask plane."""
        if not self.config.mask_plan.references("ionosphere"):
            return None
        looks = coerce_looks(ion_multilook or self.config.multilook)
        grid = self._ifg_geo_grid(looks)
        if grid is None:
            raise ValueError("ionosphere masks require an EPSG:4326 geo_grid")
        from faninsar.processing.masking.mask import GridSpec

        transform, shape = grid
        return self._materialize_stage_mask(
            "ionosphere", GridSpec("EPSG:4326", transform, shape=shape)
        ).data

    def _unwrap_mask_plane(self, shape: tuple[int, int]) -> np.ndarray | None:
        """Materialize the explicit unwrap-stage mask on the IFG grid.

        Radar-domain unwrap uses the same authoritative master grid and
        projection cache as interferogram formation.  Geographic unwrap keeps
        the shared geo grid directly.  Keeping both paths in the common stage
        helper prevents the two consumers from silently materializing masks on
        different grids.
        """
        return self._stage_mask_plane(
            stage="unwrap",
            domain=self.config.coregistration_grid,
            looks=self.config.multilook,
            expected_shape=shape,
        )

    # ------------------------------------------------------------------
    # PROPOSAL-0067 persisted mask products and the ``stack.masks`` facade
    # ------------------------------------------------------------------

    @property
    def masks(self) -> StackMasks:
        """Return the Mapping facade over this Stack's registered masks.

        ``stack.masks["water"]`` / ``stack.masks.water`` return a
        :class:`~faninsar.stack.masks.StackMaskView`; ``combined`` is a
        reserved virtual name for the per-stage union and is never a
        registry key or a persisted product.
        """
        from faninsar.stack.masks import StackMasks

        return StackMasks(self)

    def _mask_domain_plane(
        self,
        name: str,
        definition: object,
        *,
        domain: str,
    ) -> np.ndarray:
        """Return one mask's committed plane on the requested domain grid.

        The first read materializes and commits ``masks/<name>/<domain>/``;
        later reads (including reopened Stacks) reuse the persisted zarr.
        """
        from faninsar.stack.masks import (
            grid_identity,
            persist_mask_product,
            read_mask_product,
        )

        key = (name, domain)
        if key not in self._persisted_mask_products:
            target, resolved = self._mask_domain_target(definition, domain)
            raster = resolved.to_raster(target)
            product = persist_mask_product(
                self,
                name=name,
                definition=definition,
                domain=domain,  # type: ignore[arg-type]
                target=target,
                mask=raster,
            )
            self._persisted_mask_products[key] = product
            self._committed_mask_products[key] = self._recipe_identity(definition)
            self._materialized_masks[((name,), grid_identity(target))] = raster
        return read_mask_product(self, name=name, domain=domain)  # type: ignore[arg-type]

    def _combined_mask_plane(
        self,
        stage: StageName,
        refs: tuple[str, ...],
        *,
        domain: str,
    ) -> np.ndarray:
        """Return the union of the masks ``refs`` names on the domain grid.

        ``combined`` is virtual: the union reuses the materialized stage
        mask and its cache key — stage name excluded — but nothing is
        persisted under the reserved name.
        """
        if not refs:
            message = (
                f"mask stage {stage!r} references no masks; "
                "register stage references in the MaskPlan first"
            )
            reject(message, ValueError, logger=logger)
        target = self._mask_domain_grid(domain)
        resolved_refs: list[tuple[str, object]] = [
            (name, self._definition_to_mask(self._mask_registry(name), target))
            for name in refs
        ]
        # Reuse the stage materialization cache so a stage read and a
        # ``combined`` read never materialize the same union twice.
        from faninsar.stack.masks import grid_identity

        cache_key = (refs, grid_identity(target))
        cached = self._materialized_masks.get(cache_key)
        if cached is not None:
            return np.asarray(cached.data, dtype=np.uint8)
        combined = resolved_refs[0][1]
        for _name, mask in resolved_refs[1:]:
            combined = combined + mask
        raster = combined.to_raster(target)
        self._materialized_masks[cache_key] = raster
        return np.asarray(raster.data, dtype=np.uint8)

    def _mask_registry(self, name: str) -> object:
        """Return the MaskPlan registry value for ``name``."""
        registry = self.config.mask_plan.masks
        if name not in registry:
            message = f"unknown mask {name!r}"
            raise KeyError(message)
        return registry[name]

    def _definition_to_mask(self, definition: object, target: object) -> object:
        """Bind one registry value to a concrete Mask for ``target``."""
        from faninsar.processing.masking.mask import Mask

        if isinstance(definition, Mask):
            recipe = getattr(definition, "_water_recipe", None)
            if recipe is not None and recipe.get("bounds") is None:
                return self._stack_bound_water_mask(
                    target,
                    provider=str(recipe.get("provider", "auto")),
                    policy=recipe.get("policy"),
                )
            return definition
        kind = getattr(definition, "kind", None)
        if kind == "raster":
            import rasterio

            from faninsar.processing.masking.mask import GridSpec

            with rasterio.open(definition.path) as source:
                data = source.read(1)
                source_grid = GridSpec(
                    source.crs,
                    source.transform,
                    shape=(source.height, source.width),
                )
            return Mask.from_raster(data, grid=source_grid)
        if kind == "vector":
            import geopandas as gpd

            return Mask.from_vector(gpd.read_file(definition.path))
        return self._stack_bound_water_mask(
            target, provider=getattr(definition, "provider", None) or "auto"
        )

    @staticmethod
    def _recipe_identity(definition: object) -> str:
        """Return the canonical recipe identity of one registry value."""
        from faninsar.stack.masks import mask_recipe_identity

        return mask_recipe_identity(definition)  # type: ignore[arg-type]

    def _stack_bound_water_mask(
        self, target: object, *, provider: str, policy: object | None = None
    ) -> object:
        """Return the deferred water recipe bound to this Stack's grid bounds."""
        from faninsar.processing.masking.mask import Mask

        bounds = target.bounds
        if str(target.crs) != "EPSG:4326":
            import pyproj

            transformer = pyproj.Transformer.from_crs(
                target.crs, "EPSG:4326", always_xy=True
            )
            corners = [
                transformer.transform(x, y)
                for x, y in (
                    (bounds[0], bounds[1]),
                    (bounds[0], bounds[3]),
                    (bounds[2], bounds[1]),
                    (bounds[2], bounds[3]),
                )
            ]
            bounds = (
                min(point[0] for point in corners),
                min(point[1] for point in corners),
                max(point[0] for point in corners),
                max(point[1] for point in corners),
            )
        return Mask.from_water(bounds=bounds, provider=provider, policy=policy)

    def _mask_domain_grid(self, domain: str) -> GridSpec:
        """Return the target grid of one persisted mask domain.

        ``geo`` is the authoritative study-area ``geo_grid`` (EPSG:4326).
        ``radar`` is the same master grid the stage path projects masks
        through — the radar raster itself is produced by the projection
        machinery during stage consumption; the persisted radar-domain
        product is the canonical mask raster on that master grid bound to
        the Reference write id.
        """
        from faninsar.processing.masking.mask import GridSpec

        if domain == "geo":
            grid = self._ifg_geo_grid(self.config.multilook)
            if grid is None:
                message = (
                    "geo-domain mask products require an EPSG:4326 StackConfig.geo_grid"
                )
                reject(message, ValueError, logger=logger)
            transform, shape = grid
            return GridSpec("EPSG:4326", transform, shape=shape)
        if domain == "radar":
            master = self.config.geo_grid
            if master is None:
                message = (
                    "radar-domain mask products require the authoritative "
                    "geographic mask GridSpec (configure StackConfig.geo_grid)"
                )
                reject(message, ValueError, logger=logger)
            if isinstance(master, dict):
                if not all(key in master for key in ("crs", "transform", "shape")):
                    reject(
                        "radar mask projection master GridSpec is incomplete",
                        ValueError,
                        logger=logger,
                    )
                return GridSpec(
                    master["crs"], master["transform"], shape=tuple(master["shape"])
                )
            if all(hasattr(master, name) for name in ("crs", "transform", "shape")):
                return GridSpec(master.crs, master.transform, shape=master.shape)
            reject(
                "radar mask projection master GridSpec is incomplete",
                ValueError,
                logger=logger,
            )
        message = f"unsupported mask projection domain {domain!r}"
        reject(message, ValueError, logger=logger)
        raise AssertionError("unreachable")

    def _mask_domain_target(
        self, definition: object, domain: str
    ) -> tuple[GridSpec, object]:
        """Return ``(target_grid, resolved Mask)`` for one facade read."""
        target = self._mask_domain_grid(domain)
        resolved = self._definition_to_mask(definition, target)
        return target, resolved

    def _unwrap_mask_identity(self, shape: tuple[int, int]) -> str | None:
        """Return the materialized unwrap-mask identity for generation binding."""
        if not self.config.mask_plan.references("unwrap"):
            return None
        # Resolve through the exact same target-domain path as
        # ``_unwrap_mask_plane`` so identity and payload cannot diverge.
        plane = self._stage_mask_plane(
            stage="unwrap",
            domain=self.config.coregistration_grid,
            looks=self.config.multilook,
            expected_shape=shape,
        )
        if plane is None:
            return None
        if self.config.coregistration_grid == "geo":
            grid = self._ifg_geo_grid(self.config.multilook)
            if grid is None:
                reject_invalid_state("unwrap masks require an EPSG:4326 geo_grid")
            transform, target_shape = grid
            if tuple(shape) != target_shape:
                reject_invalid_state("unwrap mask target grid shape does not match IFG")
            from faninsar.processing.masking.mask import GridSpec

            target = GridSpec("EPSG:4326", transform, shape=target_shape)
            materialized = self._materialize_stage_mask("unwrap", target)
            return None if materialized is None else str(materialized.identity)
        key = self._radar_mask_identities.get(
            ("unwrap", self.config.multilook, tuple(shape))
        )
        if key is None:
            reject_invalid_state(
                "radar unwrap mask identity requires a projected mask result"
            )
        return key

    def _burst_kwargs(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "swaths": cfg.swaths,
            "bursts": cfg.bursts,
            "dem": cfg.dem,
            "geo_grid": cfg.geo_grid,
            "executor": cfg.executor,
            "device": cfg.device,
            "dask_client": self.dask_client,
            "record_scientific_lineage": cfg.record_scientific_lineage,
            "coregistration_grid": cfg.coregistration_grid,
            "roi": self._effective_roi_with_mask().roi,
            "control_spacing": cfg.control_spacing,
            "n_jobs": cfg.n_jobs,
        }

    def _reclaim_accelerator(self, kind: str) -> None:
        """Evaluate gpu_memory_reclaim on the CUDA-owning process."""
        from faninsar.processing.runtime.dask_gpu import run_reclaim_checkpoint
        from faninsar.processing.runtime.device import reclaim_checkpoint

        policy = self.config.gpu_memory_reclaim
        device = self.config.device
        client = self.dask_client
        if client is not None:
            try:
                run_reclaim_checkpoint(client, device, policy, kind=kind)
            except Exception:
                logger.exception(
                    "reclaim_checkpoint on Dask GPU workers failed (kind=%s)",
                    kind,
                )
            return
        try:
            reclaim_checkpoint(device, policy, kind=kind)
        except Exception:
            logger.exception("reclaim_checkpoint failed (kind=%s)", kind)

    def _produce_pair(
        self,
        primary_path: SourceHandle | Path | tuple[Path, ...],
        secondary_path: SourceHandle | Path | tuple[Path, ...],
        *,
        output_dir: Path,
        **options: Any,
    ) -> Any:
        """Produce one pair through the admitted mission provider.

        Mission adapters supply a normalized callback; an unconfigured Stack
        fails closed rather than guessing how to open or produce a source.
        """
        if self.scene_provider is None:
            from faninsar.stack.provider import (
                UnsupportedStackCapabilityError,
            )

            mission = "Stack"
            capability = "scene-production"
            reason = "no mission scene provider was admitted"
            raise UnsupportedStackCapabilityError(
                mission,
                capability,
                reason,
            )
        options = dict(options)
        # One live geographic DEM. Source recipes are materialized by
        # _ensure_raster_dem; a constant sampler is promoted only when
        # this production callback has a geographic extent.
        self._ensure_raster_dem()
        has_extent = self._has_stack_extent()
        if type(self.config.dem).__name__ == "ConstantDEM" and has_extent:
            self.config.dem = self.materialize_dem(self.config.dem)

        def _run() -> Any:
            live_options = dict(options)
            if self.config.dem is not None:
                live_options["dem"] = self._geometry_dem()
            return self.scene_provider(
                SourceHandle._from_source(primary_path),
                SourceHandle._from_source(secondary_path),
                output_dir=output_dir,
                options=live_options,
            )

        return self._call_with_dem_coverage(
            self._dem_request_bounds(self._explicit_roi_bounds()),
            _run,
        )

    def release_accelerator(self) -> None:
        """Explicitly return unused accelerator slabs before yielding the GPU."""
        self._reclaim_accelerator("explicit")

    def _source_processing_identity(self, date_id: str) -> Mapping[str, object]:
        """Return mission-owned source corrections qualifying scene reuse.

        The default adds no interpretation. Missions with source calibration
        or phase corrections provide their local content/version identity here.
        """
        del date_id
        return {}

    def _coreg_resume_identity(
        self,
        date_id: str,
        *,
        misreg_az_px: float,
        misreg_rg_px: float,
        polygon: int | None = None,
    ) -> str:
        """Return the canonical identity of one coregistration request.

        The identity binds the serialized science configuration, the pair of
        source inputs (path + stat), the applied misregistration constants,
        and the upstream ``write_id`` bindings.  It is deliberately
        environment-free: reopening the same Stack under another Python or
        CUDA runtime resumes rather than recomputing an unchanged scene.
        """

        def source_identity(path: Path | Sequence[Path]) -> object:
            if not isinstance(path, Path):
                return [source_identity(item) for item in path]
            resolved = path.resolve()
            try:
                stat = resolved.stat()
            except OSError:
                return {"path": str(resolved)}
            return {
                "path": str(resolved),
                "device": int(stat.st_dev),
                "inode": int(stat.st_ino),
                "size": int(stat.st_size),
                "mtime_ns": int(stat.st_mtime_ns),
            }

        def digest_payload(value: object) -> str:
            try:
                encoded = json.dumps(
                    value,
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode()
            except (TypeError, ValueError) as error:
                reject_invalid_state(
                    f"coregistration identity cannot be canonicalized: {error}"
                )
            return hashlib.sha256(encoded).hexdigest()

        reference = self._reference_scene_for(polygon)
        payload = {
            "schema": "stack_coreg_request_v1",
            "reference_id": self.reference,
            "date_id": date_id,
            "polygon": polygon,
            "reference_source": source_identity(self.catalog.paths_for(self.reference)),
            "secondary_source": source_identity(self.catalog.paths_for(date_id)),
            "reference_source_processing": dict(
                self._source_processing_identity(self.reference)
            ),
            "secondary_source_processing": dict(
                self._source_processing_identity(date_id)
            ),
            "science": self._coreg_science_config(),
            "misreg_az_px": float(misreg_az_px),
            "misreg_rg_px": float(misreg_rg_px),
            "misreg_correction": self._date_correction_signature(date_id),
            "inputs": {
                "reference": None if reference is None else reference.write_id,
            },
        }
        return digest_payload(payload)

    def _coreg_science_config(self) -> dict[str, object]:
        """Return the JSON-encoded science config that shapes one scene."""
        from faninsar.stack.identity import encode_value

        config = self.config
        effective_roi = self._effective_roi_with_mask()
        roi = (
            effective_roi.geometry if effective_roi.geometry is not None else config.roi
        )
        return {
            "coreg_mode": config.coreg_mode,
            "flatten_stage": config.flatten_stage,
            "coregistration_grid": config.coregistration_grid,
            "esd_coherence_threshold": config.esd_coherence_threshold,
            "ampcor_snr_threshold": config.ampcor_snr_threshold,
            "multilook": [int(config.multilook.range), int(config.multilook.azimuth)],
            "goldstein_alpha": config.goldstein_alpha,
            "control_spacing": config.control_spacing,
            "swaths": config.swaths,
            "bursts": encode_value(config.bursts),
            "roi": encode_value(roi),
            "dem": _dem_sampler_identity(config.dem),
            "geo_grid": encode_value(config.geo_grid),
            "mask_plan": encode_value(config.mask_plan),
            "extra": encode_value(
                {
                    key: value
                    for key, value in config.extra.items()
                    if key
                    not in {
                        "preparation_report",
                        "preparation_dem_scope",
                        "preparation_local_inputs",
                    }
                }
            ),
        }

    def _misreg_dir(self) -> Path:
        """Return the misreg product directory."""
        return self.config.work_dir / "misreg"

    def _misreg_store(self) -> Any:
        """Return the independent per-edge NESD measurement store.

        The aggregate ``misreg`` product is replaced as one directory, so the
        per-edge commits live beside it under ``unit-checkpoints/misreg`` and
        survive aggregate republication.
        """
        from faninsar.stack.nesd_recovery import PairMeasurementStore

        return PairMeasurementStore(
            self.config.work_dir / "unit-checkpoints" / "misreg"
        )

    def _misreg_overlap_support(
        self, primary: str, secondary: str
    ) -> Mapping[str, object]:
        """Return the actual measurement support identity of one pair.

        The base implementation records the Stack-selected swaths/bursts/ROI.
        Missions with a richer overlap selection override this hook. The
        record is pair-local: it never names the whole date catalog or the
        global Reference.
        """
        del primary, secondary
        from faninsar.stack.identity import encode_value

        return {
            "kind": "stack-selection",
            "swaths": (
                None
                if self.config.swaths is None
                else [str(item) for item in self.config.swaths]
            ),
            "bursts": _plain_selection(self.config.bursts),
            "roi": encode_value(self.config.roi),
        }

    def _misreg_edge_spec(self, primary: str, secondary: str) -> Any:
        """Return the stable per-edge measurement specification.

        Only the two endpoint sources, their mission-owned source corrections,
        the orbit/AUX_CAL inputs, and the actual overlap support enter the
        fingerprint. Adding an unrelated date, solving a new network or
        re-pinning the global Reference cannot invalidate this edge.
        """
        from faninsar.stack.identity import (
            auxiliary_input_identity,
            endpoint_source_identity,
        )
        from faninsar.stack.nesd_recovery import measurement_spec

        orbits: dict[str, object] = {}
        aux_cal: dict[str, object] = {}
        for date_id in (primary, secondary):
            orbit = self._orbit_path_for(date_id)
            if orbit is not None:
                orbits[date_id] = auxiliary_input_identity(orbit)
            aux = self._aux_cal_path_for(date_id)
            if aux is not None:
                aux_cal[date_id] = auxiliary_input_identity(aux)
        support = {
            "primary": endpoint_source_identity(self, primary),
            "secondary": endpoint_source_identity(self, secondary),
            "overlap": self._misreg_overlap_support(primary, secondary),
            "orbits": orbits,
            "aux_cal": aux_cal,
        }
        return measurement_spec(primary, secondary, support=support)

    def _misreg_planned_pairs(
        self, pairs: Any | None = None
    ) -> tuple[tuple[str, str], ...]:
        """Return planned misreg edges whose endpoints are in the catalog."""
        use_pairs = pairs if pairs is not None else self.misreg_pairs
        known = set(self.catalog.dates)
        return tuple(
            (primary, secondary)
            for primary, secondary in _iter_pair_dates(use_pairs)
            if primary in known and secondary in known
        )

    def _misreg_quality_policy(
        self, min_n_valid: int = 0, max_sigma_px: float = 1e3
    ) -> Any:
        """Return the enforced per-axis quality policy for NESD solves."""
        from faninsar.stack.nesd_recovery import NESDQualityPolicy

        return NESDQualityPolicy.uniform(
            min_n_valid=int(min_n_valid), max_sigma_px=float(max_sigma_px)
        )

    def _misreg_graph_key(
        self,
        planned: Sequence[tuple[str, str]],
        quality: Any,
        strict: bool,
    ) -> str:
        """Return the exact graph inputs of one pending network solve."""
        from faninsar.stack.misreg import misreg_arc_to_properties

        payload = {
            "reference": self.reference,
            "dates": list(self.catalog.dates),
            "planned_pairs": [
                f"{primary}_{secondary}" for primary, secondary in planned
            ],
            "quality": quality.document(),
            "strict": bool(strict),
            "arcs": [
                misreg_arc_to_properties(arc)
                for arc in sorted(self.arcs, key=lambda item: item.pair_id)
            ],
        }
        try:
            encoded = json.dumps(
                payload,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        except (TypeError, ValueError) as error:
            reject_invalid_state(
                f"NESD solution identity cannot be canonicalized: {error}"
            )
        return hashlib.sha256(encoded).hexdigest()

    def _ensure_misreg_solution(
        self,
        *,
        strict: bool | None = None,
        min_n_valid: int = 0,
        max_sigma_px: float = 1e3,
        persist: bool = True,
    ) -> Any | None:
        """Qualify the current graph and solve one network before final apply.

        A changed graph, quality policy or completeness policy forces a fresh
        solve; an unchanged graph reuses the in-memory solution. Successful
        edges already committed by earlier runs are reused. Blocked dates and
        components are reported by the solution and are never published as
        zero corrections.
        """
        if self.config.coreg_mode != "nesd":
            return None
        if strict is not None:
            self._misreg_strict = bool(strict)
        if self._nesd_skipped_no_windows:
            if self.date_misreg is None:
                self.date_misreg = self._zero_date_misreg(reason="no_overlap_windows")
                if persist:
                    self._persist_misreg()
            return None
        if not self.arcs:
            return None
        quality = self._misreg_quality_policy(min_n_valid, max_sigma_px)
        planned = self._misreg_planned_pairs()
        key = self._misreg_graph_key(planned, quality, self._misreg_strict)
        if self._misreg_solution is not None and self._misreg_solution_key == key:
            return self._misreg_solution
        from faninsar.stack.nesd_recovery import solve_misreg

        solution = solve_misreg(
            self.arcs,
            reference=self.reference,
            dates=list(self.catalog.dates),
            planned_pairs=planned,
            quality=quality,
            strict_completeness=self._misreg_strict,
            no_overlap=False,
        )
        self._misreg_solution = solution
        self._misreg_solution_key = key
        self._misreg_quality = quality
        self.date_misreg = solution.date_misreg
        if persist:
            self._persist_misreg()
        return solution

    def _misreg_blocked_dates(self) -> tuple[str, ...]:
        """Return dates the current qualified solve excludes from publication."""
        solution = self._misreg_solution
        return () if solution is None else tuple(solution.blocked_dates)

    def _misreg_blocked_reason(self, date_id: str) -> tuple[str, str] | None:
        """Return the first blocked component and reason recorded for a date.

        A wholly quality-rejected axis has no usable observation, so the
        report keeps the measured ``quality_rejected`` cause rather than the
        generic aggregation label.
        """
        solution = self._misreg_solution
        if solution is None:
            return None
        for date, component, reason in solution.blocked_components:
            if date != date_id:
                continue
            if reason == "no_usable_observations" and any(
                item.component == component and item.reason == "quality_rejected"
                for item in solution.exclusions
            ):
                return str(component), "quality_rejected"
            return str(component), str(reason)
        return None

    def _date_correction_signature(self, date_id: str) -> str | None:
        """Return the effective local correction signature of one date."""
        if self.date_misreg is None:
            return None
        if (
            date_id not in self.date_misreg.azimuth_px
            or date_id not in self.date_misreg.range_px
        ):
            return None
        from faninsar.stack.nesd_recovery import effective_correction_signature

        return effective_correction_signature(self.date_misreg, dates=[date_id])

    def _misreg_solution_provenance(self, date_id: str) -> dict[str, object] | None:
        """Return the exact persisted solution provenance consumed by one date."""
        if self.date_misreg is None:
            return None
        metadata = self.date_misreg.metadata
        provenance = metadata.get("nesd_recovery")
        document: dict[str, object] = {
            "schema": 1,
            "date": date_id,
            "reference": self.date_misreg.reference,
        }
        if isinstance(provenance, Mapping):
            document.update(dict(provenance))
        else:
            document["provider"] = "external"
            document["correction_signature"] = self._date_correction_signature(date_id)
        return document

    def _persist_misreg(self) -> None:
        """Commit arcs, constants, and the NESD skip outcome as one product."""
        from faninsar.stack.misreg import write_misreg

        write_misreg(
            self._misreg_dir(),
            arcs=list(self.arcs),
            date_misreg=self.date_misreg,
            skipped_no_windows=self._nesd_skipped_no_windows,
        )

    def _restore_misreg(self) -> bool:
        """Load the persisted misreg product into the Stack, if present."""
        from faninsar.stack.misreg import read_misreg

        record = read_misreg(self._misreg_dir())
        if record is None:
            return False
        self.arcs = list(record.arcs)
        self._nesd_skipped_no_windows = (
            record.skipped_no_windows and _certifies_no_overlap(self.arcs)
        )
        if record.skipped_no_windows and not self._nesd_skipped_no_windows:
            logger.warning(
                "Ignoring a legacy NESD no-window skip whose arcs carry no "
                "measured omission reasons; the affected edges will be "
                "re-measured or reported blocked"
            )
            self.date_misreg = None
        else:
            self.date_misreg = record.date_misreg
        return True

    def _adopt_persisted_constants(self, arcs: Sequence[MisregArc]) -> bool:
        """Adopt persisted constants only while their committed arcs still match.

        A restored solution is a reusable view, not a completion authority: a
        changed edge set leaves ``date_misreg`` unset so the next solve cannot
        publish stale constants.
        """
        from faninsar.stack.misreg import misreg_arc_to_properties, read_misreg

        record = read_misreg(self._misreg_dir())
        if record is None or record.date_misreg is None:
            return False

        def key(items: Sequence[MisregArc]) -> list[dict[str, object]]:
            return [
                misreg_arc_to_properties(arc)
                for arc in sorted(items, key=lambda item: item.pair_id)
            ]

        if key(record.arcs) != key(arcs):
            return False
        self.date_misreg = record.date_misreg
        self._misreg_solution = None
        self._misreg_solution_key = None
        return True

    @property
    def _misreg_write_id(self) -> str | None:
        """Return the misreg product write id NESD secondaries bind."""
        if self.config.coreg_mode != "nesd":
            return None
        from faninsar.stack.misreg import read_misreg

        record = read_misreg(self._misreg_dir())
        return None if record is None else record.write_id

    def _zero_date_misreg(self, *, reason: str) -> DateMisreg:
        """Return geometry-zero constants for every catalog date."""
        dates = list(self.catalog.dates)
        return DateMisreg(
            reference=self.reference,
            azimuth_px=dict.fromkeys(dates, 0.0),
            range_px=dict.fromkeys(dates, 0.0),
            metadata={"skipped": reason, "n_arcs": 0},
        )

    def _apply_misreg_constants(self, date_id: str) -> tuple[float, float]:
        """Return apply-time az/rg constants and reject omitted NESD axes."""
        if self.date_misreg is None:
            return 0.0, 0.0
        if date_id not in self.date_misreg.azimuth_px:
            reject_invalid_state(
                f"azimuth misregistration is omitted for {date_id}; "
                "apply cannot substitute a numeric zero"
            )
        if date_id not in self.date_misreg.range_px:
            reject_invalid_state(
                f"range misregistration is omitted for {date_id}; "
                "apply cannot substitute a numeric zero"
            )
        return (
            float(self.date_misreg.azimuth_px[date_id]),
            float(self.date_misreg.range_px[date_id]),
        )

    def _requires_inverted_nesd_constants(self) -> bool:
        """Return whether apply must have inverted NESD constants.

        Sentinel-1 overrides this to ``True`` in ``nesd`` mode. Other missions
        still coregister through the pair engine without a prior invert.
        """
        return False

    def _reject_nesd_apply_without_constants(self) -> None:
        """Fail closed when nesd apply has no inverted constants and did not skip."""
        if (
            self._requires_inverted_nesd_constants()
            and self.date_misreg is None
            and not self._nesd_skipped_no_windows
        ):
            reject_invalid_state(
                "coreg_mode='nesd' requires date_misreg from invert_misreg "
                "before coregister_scenes"
            )

    def _orbit_path_for(self, date_id: str) -> Path | None:
        """Return the extra orbit path bound to ``date_id``, if any."""
        orbit_paths = self.config.extra.get("orbit_paths")
        if not isinstance(orbit_paths, dict):
            return None
        value = orbit_paths.get(date_id)
        return None if value is None else Path(value)

    def _aux_cal_path_for(self, date_id: str) -> Path | None:
        """Return the AUX_CAL file bound to ``date_id``, if any."""
        aux_cal_paths = self.config.extra.get("aux_cal_paths")
        if not isinstance(aux_cal_paths, dict):
            return None
        value = aux_cal_paths.get(date_id)
        return None if value is None else Path(value)

    def _measure_pair_misreg(self, primary: str, secondary: str) -> MisregArc:
        """Measure one misreg pair through the mission scene provider.

        Sentinel-1 overrides this hook with
        :func:`~faninsar.missions.s1.measure.measure_s1_pair_misreg`.
        """
        out = self.config.work_dir / "misreg" / "measure" / f"{primary}_{secondary}"
        state = self._produce_pair(
            self.catalog.paths_for(primary),
            self.catalog.paths_for(secondary),
            output_dir=out,
            multilook=self.config.multilook,
            goldstein_alpha=self.config.goldstein_alpha,
            esd_enabled=True,
            amplitude_refinement_enabled=True,
            unwrap=False,
            overwrite=True,
            **self._burst_kwargs(),
        )
        azimuth = _optional_shift(getattr(state, "esd_azimuth_shift_px", None))
        range_shift = _optional_shift(getattr(state, "amplitude_residual_rg_px", None))
        n_valid = int(getattr(state, "n_valid", 0) or 0)
        if n_valid <= 0:
            n_valid = int(azimuth is not None or range_shift is not None)
        return MisregArc(
            primary=primary,
            secondary=secondary,
            azimuth_shift_px=azimuth,
            range_shift_px=range_shift,
            azimuth_sigma_px=0.05 if azimuth is not None else 1.0,
            range_sigma_px=0.1 if range_shift is not None else 1.0,
            method="overlap",
            n_valid=n_valid,
        )

    def _prepare_reference_scene(
        self, *, overwrite: bool, polygon: int | None = None
    ) -> object | None:
        """Compute the Reference scene product once for this run.

        Missions that split Reference preparation from secondary resampling
        (Sentinel-1) return a Reference context reused by every
        :meth:`_coregister_one_scene` call. The default provider path
        publishes the Reference inside its first pair call and returns
        ``None``. ``polygon`` selects the ``p<i>`` subtree of a multi-polygon
        ROI; ``None`` is the un-suffixed single-polygon layout.
        """
        del overwrite, polygon
        return None

    def _coregister_one_scene(
        self,
        date_id: str,
        *,
        output_dir: Path,
        misreg_az_px: float,
        misreg_rg_px: float,
        overwrite: bool,
        reference_context: object | None = None,
        inputs: Mapping[str, str] | None = None,
        properties: Mapping[str, object] | None = None,
        polygon: int | None = None,
    ) -> Any:
        """Resample one secondary date onto the Reference scene product.

        The default implementation calls the mission pair provider with
        ``scene_dir`` (the secondary product, ``coreg/<date>``) and
        ``reference_scene_dir`` (``coreg/<reference>``). The provider writes
        the Reference product once if it is missing, then the secondary
        product bound to it with ``inputs`` and ``properties``. Sentinel-1
        overrides this hook.
        """
        del reference_context
        pair_kwargs = dict(self._burst_kwargs())
        orbit_paths = self.config.extra.get("orbit_paths")
        if isinstance(orbit_paths, dict):
            reference_orbit = orbit_paths.get(self.reference)
            date_orbit = orbit_paths.get(date_id)
            if reference_orbit is not None:
                pair_kwargs["primary_orbit_path"] = reference_orbit
            if date_orbit is not None:
                pair_kwargs["secondary_orbit_path"] = date_orbit
        aux_cal_paths = self.config.extra.get("aux_cal_paths")
        if isinstance(aux_cal_paths, dict):
            reference_aux = aux_cal_paths.get(self.reference)
            date_aux = aux_cal_paths.get(date_id)
            if reference_aux is not None:
                pair_kwargs["primary_aux_cal_path"] = reference_aux
            if date_aux is not None:
                pair_kwargs["secondary_aux_cal_path"] = date_aux
        for extra_key in (
            "geoid_correction",
            "geo_lut_cache_dir",
            "geo_footprint_mask_enabled",
        ):
            if extra_key in self.config.extra:
                pair_kwargs[extra_key] = self.config.extra[extra_key]
        geo_work = self.config.extra.get("geo_work_dir")
        if geo_work is not None:
            pair_kwargs["geo_work_dir"] = Path(geo_work) / date_id
        return self._produce_pair(
            self.catalog.paths_for(self.reference),
            self.catalog.paths_for(date_id),
            output_dir=output_dir,
            multilook=self.config.multilook,
            goldstein_alpha=0.0,
            unwrap=False,
            overwrite=overwrite,
            misreg_az_px=misreg_az_px,
            misreg_rg_px=misreg_rg_px,
            scene_dir=output_dir,
            reference_scene_dir=self._scene_dir(self.reference, polygon),
            scene_inputs=dict(inputs or {}),
            scene_properties=dict(properties or {}),
            **pair_kwargs,
        )

    @_reclaim_after_stage
    def measure_misreg(
        self,
        *,
        pairs: Pairs | None = None,
        overwrite: bool = False,
        strict: bool | None = None,
    ) -> Self:
        """Measure per-pair NESD misreg arcs (no full IFG products).

        ``coreg_mode="geometry"`` is a no-op. ``nesd`` measures each planned
        misreg pair and commits each completed edge independently under
        ``misreg/measurements/<primary>_<secondary>``. A repeated call reuses
        every edge whose endpoint sources, orbit/AUX_CAL inputs and actual
        overlap support are unchanged, so an interrupted campaign resumes
        instead of remeasuring committed work.

        A failed edge is retained as a retryable exclusion; already committed
        edges and their independent successes are preserved. ``strict=True``
        re-raises the first measurement failure instead. A campaign whose
        every measured component is omitted warns and skips NESD so apply does
        not see ``date_misreg is None``.

        Parameters
        ----------
        pairs : Pairs, optional
            Measurement network; defaults to :attr:`misreg_pairs`.
        overwrite : bool, default=False
            Remeasure selected edges even when a matching commit exists.
        strict : bool, optional
            Require every planned edge and component to succeed.

        Returns
        -------
        Stack
            This Stack with the committed arcs installed.

        """
        self._ensure_prepared()
        if self.config.coreg_mode == "geometry":
            logger.info("measure_misreg skipped (coreg_mode=geometry)")
            return self
        if strict is not None:
            self._misreg_strict = bool(strict)
        self._ensure_precise_orbits()
        self._ensure_raster_dem()
        with self._writer_locked(stage="measure_misreg"):
            return self._measure_misreg_locked(pairs=pairs, overwrite=overwrite)

    def _measure_misreg_locked(self, *, pairs: Pairs | None, overwrite: bool) -> Self:
        """Measure or reuse each planned edge while the writer lock is held."""
        store = self._misreg_store()
        arcs: list[MisregArc] = []
        reused = 0
        failures: dict[str, str] = {}
        for primary, secondary in self._misreg_planned_pairs(pairs):
            pair_id = f"{primary}_{secondary}"
            spec = self._misreg_edge_spec(primary, secondary)
            if not overwrite:
                saved = store.load(pair_id, spec)
                if saved is not None:
                    arcs.append(saved)
                    reused += 1
                    continue
            try:
                arc = self._measure_pair_misreg(primary, secondary)
            except Exception as error:
                if self._misreg_strict:
                    raise
                failures[pair_id] = f"{type(error).__name__}: {error}"
                logger.warning(
                    "NESD pair %s measurement failed; retaining earlier edges "
                    "and retrying this edge on the next call: %s",
                    pair_id,
                    error,
                )
                continue
            store.commit(pair_id, spec, arc)
            arcs.append(arc)
        skipped = not failures and (not arcs or _certifies_no_overlap(arcs))
        if skipped:
            logger.warning(
                "No burst-overlap windows in the resolved NESD selection; "
                "skipping NESD (geometry constants)"
            )
        self._nesd_skipped_no_windows = skipped
        self.arcs = arcs
        self._misreg_measure_failures = failures
        self._misreg_solution = None
        self._misreg_solution_key = None
        self.date_misreg = None
        if not overwrite and not failures:
            self._adopt_persisted_constants(arcs)
        logger.info(
            "Measured %s misreg arcs, reused %s (method=overlap)",
            len(arcs) - reused,
            reused,
        )
        if failures and not arcs:
            reject_invalid_state(
                f"no NESD pair measurement succeeded; failed edges: {sorted(failures)}"
            )
        return self

    def _measure_ready_misreg(
        self,
        ready_dates: Sequence[str],
        *,
        overwrite: bool = False,
        _report_writer: Any = None,
    ) -> Self:
        """Measure only edges whose two endpoints preparation has qualified.

        Runs on the controlling thread while the remaining preparation futures
        continue. Each finished edge is committed immediately; edges that stay
        blocked on a not-yet-ready endpoint are left for a later callback or
        the terminal attempt. No network solve runs here.
        """
        if self.config.coreg_mode != "nesd":
            return self
        ready = {str(date) for date in ready_dates}
        planned = tuple(
            (primary, secondary)
            for primary, secondary in self._misreg_planned_pairs()
            if primary in ready and secondary in ready
        )
        if not planned:
            return self
        with self._writer_locked(stage="measure_misreg_ready"):
            store = self._misreg_store()
            existing = {arc.pair_id: arc for arc in self.arcs}
            failures = dict(self._misreg_measure_failures)
            for primary, secondary in planned:
                pair_id = f"{primary}_{secondary}"
                spec = self._misreg_edge_spec(primary, secondary)
                saved = None if overwrite else store.load(pair_id, spec)
                if saved is None:
                    try:
                        saved = self._measure_pair_misreg(primary, secondary)
                    except Exception as error:
                        if self._misreg_strict:
                            raise
                        failures[pair_id] = f"{type(error).__name__}: {error}"
                        logger.warning(
                            "NESD pair %s measurement failed during preparation: %s",
                            pair_id,
                            error,
                        )
                        if _report_writer is not None:
                            _report_writer.record(
                                stage="measurement",
                                unit_id=pair_id,
                                status="failed",
                                pair=pair_id,
                                reason_code="measurement_failed",
                                message=error,
                                retry="rerun the combined entry to retry this edge",
                            )
                        continue
                    store.commit(pair_id, spec, saved)
                    if _report_writer is not None:
                        _report_writer.record(
                            stage="measurement",
                            unit_id=pair_id,
                            status="completed",
                            pair=pair_id,
                        )
                elif _report_writer is not None:
                    _report_writer.record(
                        stage="measurement",
                        unit_id=pair_id,
                        status="reused",
                        pair=pair_id,
                    )
                existing[pair_id] = saved
                failures.pop(pair_id, None)
            self.arcs = [existing[key] for key in sorted(existing)]
            self._misreg_measure_failures = failures
            self._misreg_solution = None
            self._misreg_solution_key = None
        return self

    @_reclaim_after_stage
    def invert_misreg(
        self,
        *,
        reference: str | None = None,
        min_n_valid: int = 0,
        max_sigma_px: float = 1e3,
        strict: bool | None = None,
    ) -> Self:
        """Invert optional az/rg arcs to per-date constants (Reference = 0).

        ``coreg_mode="geometry"`` is a no-op. A measure campaign that warned
        and skipped NESD writes geometry zeros for every date. The declared
        quality limits are applied before inversion; the final apply always
        re-qualifies the current graph with
        :func:`~faninsar.stack.nesd_recovery.solve_misreg`.
        """
        self._ensure_prepared()
        if self.config.coreg_mode == "geometry":
            logger.info("invert_misreg skipped (coreg_mode=%s)", self.config.coreg_mode)
            return self
        if strict is not None:
            self._misreg_strict = bool(strict)
        with self._writer_locked(stage="invert_misreg"):
            if not self.arcs and not self._nesd_skipped_no_windows:
                self.measure_misreg()
            if self._nesd_skipped_no_windows:
                self.date_misreg = self._zero_date_misreg(reason="no_overlap_windows")
                self._persist_misreg()
                return self
            ref = reference or self.reference
            quality = self._misreg_quality_policy(min_n_valid, max_sigma_px)
            from faninsar.stack.nesd_recovery import qualify_arcs

            eligible = qualify_arcs(
                self.arcs,
                reference=ref,
                dates=list(self.catalog.dates),
                planned_pairs=self._misreg_planned_pairs(),
                quality=quality,
                strict_completeness=self._misreg_strict,
            )
            if not eligible.arcs:
                reject_invalid_state(
                    "no quality-qualified NESD arcs remain for inversion"
                )
            try:
                self.date_misreg = invert_optional_pair_misregistration(
                    list(eligible.arcs),
                    reference=ref,
                    dates=list(self.catalog.dates),
                )
            except Exception:
                logger.exception("misreg network inversion failed; aborting Stack")
                raise
            self._misreg_quality = quality
            self._misreg_solution = None
            self._misreg_solution_key = None
            self._persist_misreg()
        return self

    @_reclaim_after_stage
    @_writer_stage
    def coregister_scenes(
        self,
        *,
        dates: Sequence[str] | None = None,
        overwrite: bool = False,
        merge: bool = False,
        _report_writer: Any = None,
        _finish_report: bool = True,
    ) -> Self:
        """Coregister each non-Reference date onto the Reference scene.

        The Reference scene product (``coreg/<reference>``) is computed once;
        every secondary product (``coreg/<date>``) binds its ``write_id``. A
        persisted secondary is reused only while it is bound to the current
        Reference and its coregistration identity matches this request.

        With no ``dates`` argument, process non-Reference dates in the active
        plan. Explicit available dates override that default for this call
        without changing the plan. The Reference remains an internal anchor.

        This stage does **not** form interferograms and never measures NESD.
        ``coreg_mode="nesd"`` requires :attr:`date_misreg` unless measure
        warned and skipped because the selection had no overlap windows.
        ``geometry`` applies zero date constants.
        ``merge=False`` (the default) keeps per-burst scene products.
        ``merge=True`` publishes a distinct ``coreg/merged/<date>`` product
        through ``merge_bursts`` without overwriting the burst inputs.
        """
        self._ensure_prepared()
        target_dates = (
            list(dates)
            if dates is not None
            else [d for d in self.dates if d != self.reference]
        )
        if len(set(target_dates)) != len(target_dates) or any(
            date not in self.catalog.paths for date in target_dates
        ):
            reject(
                "coregistration dates must be unique and available",
                ValueError,
                logger=logger,
            )
        if self.reference in target_dates:
            reject_invalid_state(
                "coregister_scenes dates must not include the Reference; its "
                "scene product is computed once for the whole Stack"
            )
        if merge:
            self._require_scene_merge_kernel()
        self._ensure_precise_orbits()
        self._ensure_raster_dem()
        self._ensure_misreg_solution()
        writer = (
            _report_writer if _report_writer is not None else self._new_report_writer()
        )
        if writer is not None and self._misreg_measure_failures:
            for pair_id, failure in sorted(self._misreg_measure_failures.items()):
                writer.record(
                    stage="measurement",
                    unit_id=pair_id,
                    status="failed",
                    pair=pair_id,
                    reason_code="measurement_failed",
                    message=failure,
                    retry="rerun measure_misreg to retry only this edge",
                )
        blocked_dates = set(self._misreg_blocked_dates())
        orbit_paths = self.config.extra.get("orbit_paths")
        if orbit_paths is not None and not isinstance(orbit_paths, dict):
            reject_invalid_state(
                "Stack extra orbit_paths must be a date-to-path mapping"
            )
        polygon_rois = self._roi_polygon_rois()
        polygons: list[int | None] = (
            list(range(len(polygon_rois))) if polygon_rois is not None else [None]
        )
        for polygon in polygons:
            try:
                # The default selection always commits the Reference anchor,
                # even when no secondary is ready yet. An explicit empty
                # ``dates=[]`` selection authorizes no scene work at all.
                reference_context = (
                    self._prepare_reference_scene(overwrite=overwrite, polygon=polygon)
                    if target_dates or dates is None
                    else None
                )
            except InvalidProcessingStateError as error:
                # A polygon may intersect a burst's radar frame yet project
                # onto lines the canvas never fetched; it then has no scene
                # units in this subtree and is skipped, not fatal.
                if polygon is not None and "no scene units" in str(error):
                    logger.info(
                        "ROI polygon %d produced no scene units; skipped",
                        polygon,
                    )
                    if writer is not None:
                        writer.record(
                            stage="coregistration",
                            unit_id=f"reference_p{polygon}",
                            status="skipped",
                            reason_code="no_scene_units",
                            message=error,
                        )
                    continue
                self._finish_report_failed(
                    writer,
                    error,
                    unit_id="reference",
                    finalize=_finish_report,
                )
                raise
            except RuntimeError as error:
                # A multi-polygon part may fall between every Reference burst;
                # it owns no scene subtree and is skipped rather than failing
                # the whole run. A single-polygon ROI still fails loudly.
                if polygon is not None and "contains no bursts" in str(error):
                    logger.info(
                        "ROI polygon %d selects no Reference burst; skipped",
                        polygon,
                    )
                    if writer is not None:
                        writer.record(
                            stage="coregistration",
                            unit_id=f"reference_p{polygon}",
                            status="skipped",
                            reason_code="no_reference_burst",
                            message=error,
                        )
                    continue
                self._finish_report_failed(
                    writer,
                    error,
                    unit_id="reference",
                    finalize=_finish_report,
                )
                raise
            if writer is not None and reference_context is not None:
                writer.record(
                    stage="reference",
                    unit_id=str(self.reference),
                    status="completed",
                    acquisition=str(self.reference),
                    output=str(self._reference_scene_for(polygon)),
                )
            for date_id in target_dates:
                out = self._scene_dir(date_id, polygon)
                if date_id in blocked_dates:
                    component, reason = self._misreg_blocked_reason(date_id) or (
                        "network",
                        "blocked",
                    )
                    logger.warning(
                        "NESD date %s is not reference-connected/identifiable "
                        "(%s: %s); excluded from publication",
                        date_id,
                        component,
                        reason,
                    )
                    if writer is not None:
                        writer.record(
                            stage="coregistration",
                            unit_id=str(date_id),
                            status="blocked",
                            acquisition=str(date_id),
                            date=str(date_id),
                            reason_code=f"nesd_{reason}",
                            dependency=str(component),
                            message=(
                                "date is outside the qualified reference-connected "
                                "NESD component"
                            ),
                            retry="provide the missing connecting measurement edge",
                        )
                    continue
                misreg_az, misreg_rg = self._apply_misreg_constants(date_id)
                coreg_identity = self._coreg_resume_identity(
                    date_id,
                    misreg_az_px=misreg_az,
                    misreg_rg_px=misreg_rg,
                    polygon=polygon,
                )
                if not overwrite and self._reuse_scene(
                    date_id, coreg_identity, polygon=polygon
                ):
                    if writer is not None:
                        writer.record(
                            stage="coregistration",
                            unit_id=str(date_id),
                            status="reused",
                            acquisition=str(date_id),
                            output=str(out),
                        )
                    continue
                self._reject_nesd_apply_without_constants()
                properties: dict[str, object] = {
                    "faninsar:coreg_identity": coreg_identity,
                    "faninsar:coreg_mode": self.config.coreg_mode,
                    "faninsar:geometric_phase_removed": (
                        "topo" if self.config.dem is not None else "flat"
                    ),
                    "faninsar:mask_lineage": self._mask_lineage_record(),
                    "faninsar:misreg_solution": self._misreg_solution_provenance(
                        date_id
                    ),
                    "faninsar:misreg_correction": self._date_correction_signature(
                        date_id
                    ),
                }
                inputs = self._scene_misreg_inputs()
                try:
                    state = self._coregister_one_scene(
                        date_id,
                        output_dir=out,
                        misreg_az_px=misreg_az,
                        misreg_rg_px=misreg_rg,
                        overwrite=True,
                        reference_context=reference_context,
                        inputs=inputs,
                        properties=properties,
                        polygon=polygon,
                    )
                except InvalidProcessingStateError as error:
                    # A secondary that covers no Reference unit of this polygon
                    # simply has no product under that subtree; it is not a run
                    # failure when the ROI holds more than one polygon.
                    if polygon is not None and "covers no Reference unit" in str(error):
                        logger.info(
                            "Scene %s covers no unit of polygon %d; skipped",
                            date_id,
                            polygon,
                        )
                        if writer is not None:
                            writer.record(
                                stage="coregistration",
                                unit_id=str(date_id),
                                status="skipped",
                                acquisition=str(date_id),
                                reason_code="covers_no_reference_unit",
                                message=error,
                            )
                        continue
                    self._finish_report_failed(
                        writer,
                        error,
                        unit_id=str(date_id),
                        finalize=_finish_report,
                    )
                    raise
                except BaseException as error:
                    self._finish_report_failed(
                        writer,
                        error,
                        unit_id=str(date_id),
                        finalize=_finish_report,
                    )
                    raise
                reference = self._reference_scene_for(polygon)
                if reference is None:
                    reject_invalid_state(
                        "scene provider did not publish the Reference scene product"
                    )
                validate_reference_binding(reference, CoregisteredSceneStore.open(out))
                self._establish_scene_integrity(
                    out, CoregisteredSceneStore.open(out).write_id
                )
                if state is not None and self.config.retain_pair_states:
                    key = f"{self.reference}_{date_id}"
                    if polygon is not None:
                        key = f"{key}_p{polygon}"
                    self.pair_states[key] = state
                logger.info(
                    "Coregistered %s → Reference %s%s",
                    date_id,
                    self.reference,
                    "" if polygon is None else f" (polygon {polygon})",
                )
                if writer is not None:
                    writer.record(
                        stage="coregistration",
                        unit_id=str(date_id),
                        status="completed",
                        acquisition=str(date_id),
                        output=str(out),
                    )
                del state
                gc.collect()
                self._reclaim_accelerator("persist")
        if merge:
            self._publish_merged_scenes(target_dates, polygons, overwrite=overwrite)
        if writer is not None and _finish_report:
            self._coregistration_report = writer.finish()
        return self

    def _require_scene_merge_kernel(self) -> None:
        """Reject explicit scene merge when the shared selector is unavailable."""
        try:
            import inspect

            from faninsar.processing.mosaicking import merge_bursts
        except ImportError:
            merge_bursts = None
        if merge_bursts is None or not callable(merge_bursts):
            reject_invalid_state(
                "coregister_scenes(merge=True) requires "
                "processing.mosaicking.merge_bursts with BurstWindow "
                "(P0074 midpoint kernel)"
            )
        if "layout" not in inspect.signature(merge_bursts).parameters:
            reject_invalid_state(
                "coregister_scenes(merge=True) requires the P0074 "
                "merge_bursts(layout=...) midpoint kernel"
            )
        try:
            from faninsar.io.storage.merge_layout import open_merge_layout
        except ImportError:
            open_merge_layout = None
        if open_merge_layout is None:
            reject_invalid_state(
                "coregister_scenes(merge=True) requires io.storage.merge_layout"
            )

    def _open_committed_layout(self, polygon: int | None) -> Product | None:
        """Open the Reference merge layout at ``layout/{reference}[/pN]``.

        The path is canonical. This method does not fall back to another ROI's
        layout, including the unsuffixed ``layout/{reference}`` product, when
        ``pN`` is requested.

        Returns
        -------
        Product or None
            The layout product, or ``None`` when no layout was published at
            the canonical path.

        Raises
        ------
        InvalidProcessingStateError
            If a layout exists but its write id disagrees with the Reference
            ``faninsar:layout_id`` / ``inputs.layout`` binding, or its merge
            scope disagrees with the Reference scene.

        """
        from faninsar.io.storage.merge_layout import LAYOUT_KIND, open_merge_layout

        target = self._layout_dir(polygon)
        if not (target / "item.json").is_file():
            return None
        product = open_product(target, kind=LAYOUT_KIND)
        layout = open_merge_layout(product)
        reference = self._reference_scene_for(polygon)
        if reference is not None:
            expected = reference.layout_id or str(reference.inputs.get("layout") or "")
            if expected and expected != product.write_id:
                reject_invalid_state(
                    "committed merge_layout write_id does not match the "
                    "Reference layout binding"
                )
            if layout.scope.reference_id != reference.reference_id:
                reject_invalid_state(
                    "committed merge_layout reference_id does not match the "
                    "Reference scene"
                )
            if layout.scope.grid_identity != reference.grid_identity:
                reject_invalid_state(
                    "committed merge_layout grid_identity does not match the "
                    "Reference scene"
                )
            if layout.scope.domain != reference.domain:
                reject_invalid_state(
                    "committed merge_layout domain does not match the Reference scene"
                )
        return product

    def _require_committed_layout(self, polygon: int | None) -> Product:
        """Return the committed layout or reject overlapping-merge work."""
        product = self._open_committed_layout(polygon)
        if product is None:
            reject_invalid_state(
                "committed merge_layout is missing; publish the Reference "
                "layout before merging scenes or forming merged interferograms"
            )
        return product

    def _publish_merged_scenes(
        self,
        dates: Sequence[str],
        polygons: Sequence[int | None],
        *,
        overwrite: bool,
    ) -> None:
        """Persist distinct merged SLC products beside the burst scene inputs."""
        date_set = set(dates)
        for polygon in polygons:
            reference = self._reference_scene_for(polygon)
            if reference is None:
                reject_invalid_state(
                    "merged scene publication requires a Reference scene product"
                )
            layout_product = self._require_committed_layout(polygon)
            from faninsar.io.storage.merge_layout import open_merge_layout

            layout = open_merge_layout(layout_product)
            stores = self._scene_stores(polygon)
            for date_id, store in stores.items():
                if date_id != self.reference and date_id not in date_set:
                    continue
                target = self._merged_scene_dir(date_id, polygon)
                if (target / "item.json").is_file() and not overwrite:
                    existing = CoregisteredSceneStore.open(target)
                    if (
                        existing.representation == MERGED_REPRESENTATION
                        and existing.layout_id == layout_product.write_id
                        and existing.inputs.get("scene") == store.write_id
                    ):
                        logger.info("Reusing merged scene %s", date_id)
                        continue
                    reject_invalid_state(
                        f"merged scene {target} exists with different layout or "
                        "burst scene lineage; pass overwrite=True"
                    )
                selected = merge_scene_slc(store, layout=layout)
                properties = {
                    key: value
                    for key, value in store.properties.items()
                    if key
                    not in {
                        "datetime",
                        "faninsar:date",
                        "faninsar:domain",
                        "faninsar:flatten_stage",
                        "faninsar:grid_identity",
                        "faninsar:inputs",
                        "faninsar:kind",
                        "faninsar:reference",
                        "faninsar:role",
                        "faninsar:shape",
                        "faninsar:wavelength_m",
                        "faninsar:write_id",
                        "proj:code",
                        "proj:transform",
                    }
                }
                properties["faninsar:representation"] = MERGED_REPRESENTATION
                properties["faninsar:layout_id"] = layout_product.write_id
                inputs = dict(store.inputs)
                inputs["layout"] = layout_product.write_id
                inputs["scene"] = store.write_id
                write_scene(
                    target,
                    date_id=store.date_id,
                    reference_id=store.reference_id,
                    domain=store.domain,
                    units=[
                        {
                            "tag": MERGED_SCENE_UNIT_TAG,
                            "payload": np.asarray(selected.complex, dtype=np.complex64),
                            "row_origin": int(layout.window[0]),
                            "col_origin": int(layout.window[2]),
                            "valid_mask": np.asarray(selected.valid_mask, dtype=bool),
                            "phase_state": {
                                "flatten_stage": store.flatten_stage,
                            },
                        }
                    ],
                    grid_shape=store.grid_shape,
                    wavelength_m=store.wavelength_m,
                    grid_identity=store.grid_identity,
                    crs=store.crs,
                    transform=store.transform,
                    inputs=inputs,
                    properties=properties,
                    overwrite=overwrite,
                )
                logger.info("Published merged scene %s → %s", date_id, target)

    def _scene_misreg_inputs(self) -> dict[str, str]:
        """Return the misreg product binding of a secondary scene, if any."""
        misreg = self._misreg_write_id
        return {} if misreg is None else {"misreg": misreg}

    def _reuse_scene(
        self, date_id: str, coreg_identity: str, *, polygon: int | None = None
    ) -> bool:
        """Return whether the persisted secondary scene is current.

        A changed global NESD solution alone does not stale a scene whose
        effective per-date correction is unchanged: the historical receipt
        keeps the solution it actually consumed. A changed correction, source,
        Reference binding or science identity does stale it.
        """
        if self.verification == "strict":
            from faninsar.stack.preparation import strict_source_failure

            reason = strict_source_failure(self, self.catalog.paths_for(date_id))
            if reason is not None:
                reject_invalid_state(
                    "strict source qualification blocks cached scene reuse: " + reason
                )
        out = self._scene_dir(date_id, polygon)
        if not (out / "item.json").is_file():
            return False
        reference = self._reference_scene_for(polygon)
        if reference is None:
            return False
        store = CoregisteredSceneStore.open(out)
        current = {"reference": reference.write_id, **self._scene_misreg_inputs()}
        stale = store.stale_inputs(current)
        if stale == ["misreg"] and self._stored_correction_matches(store, date_id):
            stale = []
        if (
            store.date_id != date_id
            or store.reference_id != self.reference
            or store.domain != self.config.coregistration_grid
            or store.properties.get("faninsar:coreg_identity") != coreg_identity
            or stale
            or not self._scene_integrity_reusable(out, store.write_id)
        ):
            logger.info("Scene %s is stale; recoregistering", date_id)
            return False
        validate_reference_binding(reference, store)
        logger.info("Reusing coregistered scene %s", date_id)
        return True

    def _scene_integrity_reusable(self, out: Path, write_id: str) -> bool:
        """Return whether the current integrity policy permits scene reuse.

        Fast mode accepts a product without a historical baseline, per P0082.
        Strict mode reuses only a product with a trusted baseline or verified
        provider evidence; an unverifiable product is recomputed when that is
        authorized. Verification never creates a baseline from current bytes.
        """
        from faninsar.stack.integrity import verify_integrity

        verdict = verify_integrity(
            Path(self.config.work_dir) / "integrity",
            out,
            strict=self.verification == "strict",
            write_id=write_id,
        )
        if verdict.status in {"metadata_verified", "verified"}:
            return True
        if verdict.status == "integrity_unverifiable" and self.verification != "strict":
            return True
        logger.warning(
            "Scene %s cannot be reused under %s verification (%s: %s)",
            out,
            self.verification,
            verdict.status,
            verdict.detail or verdict.basis or "no trusted baseline",
        )
        return False

    def _establish_scene_integrity(self, out: Path, write_id: str) -> None:
        """Record a strict baseline for a scene this process just published."""
        if self.verification != "strict":
            return
        from faninsar.stack.integrity import establish_integrity

        try:
            establish_integrity(
                Path(self.config.work_dir) / "integrity", out, write_id=write_id
            )
        except Exception as error:  # pragma: no cover - local integrity I/O
            logger.warning(
                "Strict scene baseline could not be established for %s: %s",
                out,
                error,
            )

    def _stored_correction_matches(
        self, store: CoregisteredSceneStore, date_id: str
    ) -> bool:
        """Return whether a scene consumed this date's effective correction."""
        stored = store.properties.get("faninsar:misreg_correction")
        current = self._date_correction_signature(date_id)
        return stored is not None and current is not None and stored == current

    def _persist_nlooks_divisor(self) -> None:
        """Write the live unwrap coefficient into ``stack.json``.

        Called after a successful unwrap or ionosphere estimate. A mutable
        ``StackConfig.nlooks_divisor`` change is the normal seam before those
        stages. Without this write, reopen would restore the previous number
        and reuse would disagree with the products just written. Source and
        coregistration identity are unchanged.
        """
        from faninsar.stack.identity import save_stack_identity

        save_stack_identity(self)

    @_reclaim_after_stage
    @_writer_stage
    def form_interferograms(
        self,
        *,
        pairs: Pair | Pairs | str | Iterable[Pair | str] | None = None,
        multilook: Look
        | Looks
        | tuple[int, int]
        | Iterable[Look | tuple[int, int]]
        | None = None,
        coherence_window: tuple[int, int] | None = None,
        phase_filter: PhaseFilter | None = _DEFAULT_PHASE_FILTER,
        goldstein_alpha: float | None = None,
        overwrite: bool = False,
        merge: bool = True,
    ) -> InterferogramDataset:
        """Form wrapped interferograms from persisted Reference-aligned scenes.

        Parameters
        ----------
        pairs : Pair, Pairs, str, or iterable, optional
            Pair graph to form. ``None`` uses the active Stack plan; an
            explicit graph is a per-call override and does not change the plan.
            Pair endpoints are acquisition dates, ordered chronologically.
        multilook : Look, Looks, tuple, or iterable, optional
            One or more range-first true boxcar look factors: range looks
            apply to columns and azimuth looks to rows. ``None`` uses
            :attr:`StackConfig.multilook`, whose default is
            ``Look(10, 2)``. Each result is aligned to the common
            scene-grid origin. Scene-grid edge coverage and incomplete look
            support are represented by the validity mask rather than
            interpolation.
        coherence_window : tuple[int, int] or None, default=None
            ``None`` (the default) estimates coherence per multilook block
            from that block's own samples (pure block MLE). A tuple enables
            the P0038 two-stage sliding window instead.
            Odd, centered ``(azimuth, range)`` MLE support, with each axis at
            least three pixels. This selects the ISCE2-like first stage: a
            stride-one, clipped local coherence image followed by multilook
            averaging. ``None`` instead estimates coherence directly in each
            output look block, matching a direct-multilook workflow. The value
            is validated before this method reads scenes or opens stores.
        phase_filter : PhaseFilter or None, default=GoldsteinWerner()
            Runtime wrapped-phase strategy applied after multilooking.
            ``GoldsteinWerner(alpha=0.5, patch_size=32)`` is the default.
            ``None`` preserves the unfiltered complex interferogram. A custom
            strategy is a trusted in-memory object, is not persisted for later
            restoration, and must return an equal-shape, same-device, same
            complex-dtype tensor with a boolean support mask that is a subset
            of its input support. Valid returned samples must be finite.
        goldstein_alpha : float, optional
            Deprecated internal compatibility path for legacy callers. New
            callers should use ``phase_filter=GoldsteinWerner(alpha=...)``.
            An explicitly supplied ``phase_filter`` (including ``None``)
            takes precedence.
        overwrite : bool, default=False
            Replace existing IFG products (``work_dir/ifg/ml_RxA/<pair>`` or
            ``work_dir/ifg/bursts/ml_RxA/<pair>/<burst>``). Without it a
            current product is reused and a stale or differently configured
            one is rejected.
        merge : bool, default=True
            ``True`` writes the default merged Pair product under
            ``ifg/ml_RxA/<pair>``. ``False`` writes independent burst products
            under ``ifg/bursts/ml_RxA/<pair>/<burst_id>`` and does not create
            the merged product. Unwrapping and product views consume merged products.

        Returns
        -------
        InterferogramDataset
            The newly selected product. Scalar looks return a grid leaf;
            look vectors return an inventory of independent grids.

        Raises
        ------
        ValueError
            If ``coherence_window`` is not ``None`` or two odd integers at
            least three, or if other public numeric options are invalid.
        InvalidProcessingStateError
            If prerequisite scene generations are absent, incomplete, mixed in
            domain or grid, or a phase-filter result violates its runtime
            contract.

        Notes
        -----
        Invalid, nonfinite, and uncovered samples remain invalid through
        formation and filtering; filters may never resurrect masked support.
        The stored coherence is clamped to ``[0, 1]`` where it is defined.
        This method deliberately has no SAFE-path or pair-runner fallback.
        Missing, incomplete, mixed-domain, or multi-unit generations fail
        closed until the provider supplies a complete scene manifest.
        With an active PROPOSAL-0039 mask, the mask is a support input
        intersected into the persisted ``valid_mask`` after formation and
        filtering (``valid_mask &= ~mask``); it is never routed through the
        :class:`~faninsar.processing.interferometry.phase_filter.PhaseFilter`
        and never touches the complex/phase numerics.

        References
        ----------
        The centered two-stage coherence layout follows the TOPS Stack
        convention used by ISCE2. Goldstein-Werner filtering follows
        Goldstein and Werner (1998), *Radar interferogram filtering for
        geophysical applications*.

        """
        coherence_window = validate_coherence_window(coherence_window)
        self._resolved_inputs()

        from faninsar.core.pair import normalize_pair_selection
        from faninsar.processing.runtime.resources import (
            ResourceAdmissionLedger,
            estimate_formation_resources,
            reserve_estimate,
        )

        use_pairs, _ = normalize_pair_selection(
            pairs if pairs is not None else self.pairs, unique=True
        )
        edges = _iter_pair_dates(use_pairs)
        if len(set(edges)) != len(edges) or any(a == b for a, b in edges):
            reject(
                "formation pairs must be unique non-self edges",
                ValueError,
                logger=logger,
            )
        if any(
            a not in self.catalog.paths or b not in self.catalog.paths for a, b in edges
        ):
            reject(
                "formation pair endpoints must be available", ValueError, logger=logger
            )
        looks_list, scalar_look = normalize_look_selection(
            multilook if multilook is not None else self.config.multilook
        )
        if not looks_list:
            reject("formation requires at least one look", ValueError, logger=logger)
        # ``goldstein_alpha`` remains an internal transition path for existing
        # callers.  The public MVP API is ``phase_filter``; an explicit filter
        # (including None) always takes precedence over the old scalar option.
        legacy_filter = (
            phase_filter is _DEFAULT_PHASE_FILTER and goldstein_alpha is not None
        )
        alpha = float(goldstein_alpha) if legacy_filter else 0.0
        selected_filter = None if legacy_filter else phase_filter
        selected_coherence_window = None if legacy_filter else coherence_window
        filter_name, filter_parameters = _phase_filter_metadata(selected_filter)
        representation = MERGED_REPRESENTATION if merge else BURST_REPRESENTATION
        formation_ledger = (
            ResourceAdmissionLedger(self.config.resource_budget, self.config.work_dir)
            if self.config.resource_budget is not None
            else None
        )

        polygon_rois = self._roi_polygon_rois()
        polygons: list[int | None] = (
            list(range(len(polygon_rois))) if polygon_rois is not None else [None]
        )
        scenes_by_polygon = {
            polygon: self._scene_stores(polygon) for polygon in polygons
        }
        # Validate the complete requested graph against each current Reference
        # before opening any output. A shared old Reference binding between two
        # secondaries is insufficient after the Reference has been replaced.
        for polygon, scenes in scenes_by_polygon.items():
            required_dates: set[str] = set()
            for primary, secondary in edges:
                if primary not in scenes or secondary not in scenes:
                    if polygon is not None:
                        continue
                    reject_invalid_state(
                        f"scene product missing for {primary}_{secondary}; run "
                        "coregister_scenes first"
                    )
                required_dates.update((primary, secondary))
            if not required_dates:
                continue
            reference = scenes.get(self.reference)
            if reference is None or not reference.is_reference:
                reject_invalid_state(
                    "formation requires the current Reference scene product"
                )
            for date in sorted(required_dates - {self.reference}):
                validate_reference_binding(reference, scenes[date])
            for primary, secondary in edges:
                if primary not in scenes or secondary not in scenes:
                    continue
                first, second = scenes[primary], scenes[secondary]
                _validate_pair_binding(first, second)
                if first.flatten_stage != second.flatten_stage:
                    reject_invalid_state("scene artifacts mix flattening stages")
                _phase_screen_lineage(first, second, first.flatten_stage)
        if not merge:
            from faninsar.interferograms.readers._indexed import _ifg_burst_lookup

            identities = _ifg_burst_lookup(self)
            for polygon, scenes in scenes_by_polygon.items():
                for primary, secondary in edges:
                    if primary not in scenes or secondary not in scenes:
                        if polygon is not None:
                            continue
                        reject_invalid_state(
                            "burst formation requires both scene products"
                        )
                    first_units = scenes[primary].unit_map()
                    second_units = scenes[secondary].unit_map()
                    for tag in set(first_units) & set(second_units):
                        identity = first_units[tag].burst_id
                        if (
                            not identity
                            or identity not in identities
                            or second_units[tag].burst_id != identity
                        ):
                            reject_invalid_state(
                                "burst formation requires matching persisted physical "
                                "burst identity in both scenes and the Reference"
                            )
        layout_ids: dict[int | None, str] = {}
        layouts: dict[int | None, MergeLayoutWindow] = {}
        if merge:
            from faninsar.io.storage.merge_layout import open_merge_layout

            for polygon in polygons:
                layout_product = self._open_committed_layout(polygon)
                if layout_product is None:
                    reference = self._reference_scene_for(polygon)
                    if reference is not None and scene_units_overlap(reference):
                        reject_invalid_state(
                            "overlapping scene units require a committed "
                            "physical merge_layout"
                        )
                    continue
                layouts[polygon] = open_merge_layout(layout_product)
                layout_ids[polygon] = layout_product.write_id
        for primary, secondary in _iter_pair_dates(use_pairs):
            if primary not in self.catalog.paths or secondary not in self.catalog.paths:
                continue
            for looks in looks_list:
                rg_l, az_l = coerce_looks(looks)
                for polygon in polygons:
                    scenes = scenes_by_polygon[polygon]
                    if primary not in scenes or secondary not in scenes:
                        if polygon is not None:
                            # A secondary that covers none of this polygon's
                            # Reference units has no product in its subtree.
                            continue
                        reject_invalid_state(
                            f"scene product missing for {primary}_{secondary}; run "
                            "coregister_scenes first"
                        )
                    primary_store = scenes[primary]
                    secondary_store = scenes[secondary]
                    if primary_store.flatten_stage != secondary_store.flatten_stage:
                        reject_invalid_state("scene artifacts mix flattening stages")
                    flatten_stage = primary_store.flatten_stage
                    phase_screen_model, phase_screen_digests = _phase_screen_lineage(
                        primary_store,
                        secondary_store,
                        flatten_stage,
                    )
                    expected_sources = {
                        "primary": primary_store.manifest_digest,
                        "secondary": secondary_store.manifest_digest,
                    }
                    mask_plan_identity = self.config.mask_plan.identity
                    mask_identity = None
                    if self.config.mask_plan.references("interferogram"):
                        mask_grid = self._ifg_geo_grid(looks)
                        if mask_grid is not None:
                            from faninsar.processing.masking.mask import GridSpec

                            mask_identity = self._materialize_stage_mask(
                                "interferogram",
                                GridSpec("EPSG:4326", mask_grid[0], shape=mask_grid[1]),
                            ).identity
                    expected_filter_name = filter_name
                    expected_filter_parameters = filter_parameters
                    if merge:
                        burst_jobs: list[tuple[str | None, str | None]] = [(None, None)]
                    else:
                        common = sorted(
                            set(primary_store.unit_map())
                            & set(secondary_store.unit_map())
                        )
                        if not common:
                            reject_invalid_state(
                                "scene products share no unit for "
                                f"{primary}_{secondary}"
                            )
                        burst_jobs = [
                            (primary_store.unit_map()[tag].burst_id or tag, tag)
                            for tag in common
                        ]
                    for burst_id, tag in burst_jobs:
                        sub = ifg_artifact_dir(
                            self.config.work_dir,
                            looks,
                            (primary, secondary),
                            representation=representation,
                            burst_id=burst_id,
                            polygon=polygon,
                        )
                        if tag is None:
                            layout = layouts.get(polygon)
                            if layout is not None:
                                window = layout.window
                                row_origin, col_origin, look_origin = (
                                    _merged_ifg_origins(
                                        window,
                                        az_l,
                                        rg_l,
                                        geo=(primary_store.domain == "geo"),
                                    )
                                )
                            else:
                                row_origin = 0
                                col_origin = 0
                                look_origin = (0, 0)
                        else:
                            unit = primary_store.unit_map()[tag]
                            row_origin = unit.row_origin
                            col_origin = unit.col_origin
                            look_origin = (
                                unit.row_origin // az_l,
                                unit.col_origin // rg_l,
                            )
                        parent_grid = (
                            primary_store.grid_shape[0] // az_l,
                            primary_store.grid_shape[1] // rg_l,
                        )
                        layout_id = layout_ids.get(polygon) or primary_store.layout_id
                        if (sub / "item.json").exists() and not overwrite:
                            from faninsar.io.storage.ifg_store import (
                                InterferogramArtifactStore,
                            )

                            existing_store = InterferogramArtifactStore.open(sub)
                            observed = {
                                "pair": existing_store.pair,
                                "looks": existing_store.looks,
                                "domain": existing_store.domain,
                                "wavelength_m": existing_store.wavelength_m,
                                "grid_identity": existing_store.grid_identity,
                                "filter_name": existing_store.filter_name,
                                "filter_parameters": existing_store.filter_parameters,
                                # Products written before the runtime fingerprint was
                                # removed still carry a ``runtime`` entry next to the
                                # real scene digests; it is not a source, so it does
                                # not participate in the lineage comparison. The
                                # merge-layout input is also structural and is
                                # compared separately through ``layout_id``.
                                "sources": {
                                    role: digest
                                    for role, digest in (
                                        existing_store.source_manifest_digests.items()
                                    )
                                    if role not in {"layout", "runtime"}
                                },
                                "flatten_stage": existing_store.flatten_stage,
                                "phase_screen_model": existing_store.phase_screen_model,
                                "phase_screen_digests": (
                                    existing_store.phase_screen_digests
                                ),
                                "phase_screen_domain": (
                                    existing_store.phase_screen_domain
                                ),
                                "phase_screen_grid_identity": (
                                    existing_store.phase_screen_grid_identity
                                ),
                                "mask_plan_identity": existing_store.mask_plan_identity,
                                "mask_identity": existing_store.mask_identity,
                                "representation": existing_store.representation,
                                "burst_id": existing_store.burst_id,
                                "look_origin": existing_store.look_origin,
                                "layout_id": existing_store.layout_id,
                            }
                            expected = {
                                "pair": (primary, secondary),
                                "looks": looks,
                                "domain": primary_store.domain,
                                "wavelength_m": primary_store.wavelength_m,
                                "grid_identity": primary_store.grid_identity,
                                "filter_name": expected_filter_name,
                                "filter_parameters": expected_filter_parameters,
                                "sources": expected_sources,
                                "flatten_stage": flatten_stage,
                                "phase_screen_model": phase_screen_model,
                                "phase_screen_digests": phase_screen_digests,
                                "phase_screen_domain": primary_store.domain,
                                "phase_screen_grid_identity": (
                                    primary_store.grid_identity
                                ),
                                "mask_plan_identity": mask_plan_identity,
                                "mask_identity": mask_identity,
                                "representation": representation,
                                "burst_id": burst_id,
                                "look_origin": look_origin,
                                "layout_id": layout_id,
                            }
                            mismatched = [
                                name
                                for name, expected_value in expected.items()
                                if observed[name] != expected_value
                            ]
                            if mismatched:
                                reject_invalid_state(
                                    "persisted IFG artifact does not match "
                                    "current scene lineage or processing "
                                    f"parameters: {', '.join(sorted(mismatched))} "
                                    "differ"
                                )
                            existing_store.read()
                            self.ifg_dirs.append(sub)
                            continue
                        if sub.exists() and not overwrite:
                            reject_invalid_state(
                                f"{sub} exists without item.json; it is not an IFG "
                                "product of this FanInSAR version "
                                "(pass overwrite=True to replace it)"
                            )
                        reservation = None
                        if formation_ledger is not None:
                            estimate = estimate_formation_resources(
                                shape=primary_store.grid_shape,
                                multilook=looks,
                                coherence_window=selected_coherence_window,
                                phase_filter=selected_filter,
                            )
                            reservation = reserve_estimate(formation_ledger, estimate)
                        try:
                            if merge:
                                product = form_merged_scene_interferogram(
                                    primary_store,
                                    secondary_store,
                                    multilook=looks,
                                    goldstein_alpha=alpha,
                                    coherence_window=selected_coherence_window,
                                    phase_filter=selected_filter,
                                    device=self.config.device,
                                    dask_client=self.dask_client,
                                    flatten_stage=flatten_stage,
                                    layout=layouts.get(polygon),
                                )
                            else:
                                if tag is None:
                                    reject_invalid_state(
                                        "burst IFG formation requires a scene unit tag"
                                    )
                                product = form_burst_scene_interferogram(
                                    primary_store,
                                    secondary_store,
                                    tag,
                                    multilook=looks,
                                    goldstein_alpha=alpha,
                                    coherence_window=selected_coherence_window,
                                    phase_filter=selected_filter,
                                    device=self.config.device,
                                    dask_client=self.dask_client,
                                    flatten_stage=flatten_stage,
                                )
                        finally:
                            if reservation is not None:
                                reservation.release()
                        from faninsar.io.storage.ifg_store import write_ifg_artifact

                        # PROPOSAL-0039 (AC-5): the active mask is a support input
                        # intersected into the persisted valid_mask AFTER formation
                        # and filtering. It never routes through the PhaseFilter and
                        # never touches the complex/phase numerics.
                        valid_mask = product.valid_mask
                        if merge:
                            mask_plane = self._ifg_mask_plane(
                                domain=primary_store.domain,
                                looks=looks,
                                expected_shape=(
                                    valid_mask.shape
                                    if valid_mask is not None
                                    else product.complex.shape
                                ),
                            )
                            if mask_plane is not None:
                                if valid_mask is None:
                                    valid_mask = np.isfinite(product.complex)
                                valid_mask = _apply_mask_to_valid_mask(
                                    valid_mask, mask_plane
                                )

                        write_ifg_artifact(
                            sub,
                            pair=(primary, secondary),
                            looks=looks,
                            domain=primary_store.domain,
                            wavelength_m=primary_store.wavelength_m,
                            grid_identity=primary_store.grid_identity,
                            crs=primary_store.crs,
                            transform=_scale_geo_artifact_transform(
                                primary_store.transform, looks
                            ),
                            filter_name=expected_filter_name,
                            filter_parameters=expected_filter_parameters,
                            source_manifest_digests=expected_sources,
                            mask_plan_identity=mask_plan_identity,
                            mask_identity=mask_identity,
                            flatten_stage=flatten_stage,
                            phase_screen_model=phase_screen_model,
                            phase_screen_digests=phase_screen_digests,
                            phase_screen_domain=primary_store.domain,
                            phase_screen_grid_identity=primary_store.grid_identity,
                            complex_ifg=product.complex,
                            coherence=product.coherence,
                            valid_mask=valid_mask,
                            replace_existing=overwrite,
                            representation=representation,
                            burst_id=burst_id,
                            row_origin=row_origin,
                            col_origin=col_origin,
                            grid_shape=parent_grid,
                            look_origin=look_origin,
                            layout_id=layout_id or None,
                            polygon_identity=(
                                None if polygon is None else str(polygon)
                            ),
                        )
                        self.ifg_dirs.append(sub)
        return self._formation_result(use_pairs, looks_list, scalar_look, merge=merge)

    def _formation_result(
        self, pairs: Pairs, looks: Looks, scalar: bool, *, merge: bool
    ) -> InterferogramDataset:
        """Open exactly the products produced by this call, including overrides."""
        from faninsar.interferograms.readers._indexed import (
            InterferogramDataset,
            _build_burst_interferogram_collection,
            build_interferogram_collection,
            build_look_inventory,
        )
        from faninsar.interferograms.readers._product_indexes import bind_look_index
        from faninsar.interferograms.readers.stack import (
            StackInterferogramCollection,
            _Selection,
        )

        leaves = {}
        for look in looks:
            provider = StackInterferogramCollection(
                self,
                _Selection(
                    looks=look,
                    pairs=pairs.copy(),
                    representation="merged" if merge else "burst",
                ),
            )
            collection = (
                build_interferogram_collection(self, provider)
                if merge
                else _build_burst_interferogram_collection(
                    self, provider, pairs.to_names().tolist()
                )
            )
            leaves[look] = collection.as_dataset()
        if not scalar:
            return build_look_inventory(leaves)
        leaf = leaves[looks[0]]
        return InterferogramDataset.from_dataset(
            bind_look_index(leaf, [looks[0]], scalar=True),
            source=getattr(leaf, "_faninsar_source", None),
            supports=getattr(leaf, "_faninsar_supports", {}),
        )

    def _refresh_products(self) -> None:
        """Rebuild the product index from the committed products.

        The index exists only when every planned Pair has a current IFG and a
        complete unwrap branch: ordinary ``unwrap/`` for all pairs, or
        ``unwrap_ion/`` for all pairs, each of one unwrap method. Mixed
        per-pair branches do not admit a view. Default inversion still
        requires the ordinary branch; ``phase='unwrapped_ion'`` is explicit.
        """
        try:
            stores = self._pair_artifact_stores(looks=self.config.multilook)
        except InvalidProcessingStateError:
            self._clear_products()
            return
        if not stores:
            self._clear_products()
            return
        ordinary_complete = all(store.has_unwrapped() for store in stores)
        ion_complete = all(store.has_unwrap_ion() for store in stores)
        if not ordinary_complete and not ion_complete:
            self._clear_products()
            return
        if ordinary_complete:
            unwraps = [store.unwrap_product() for store in stores]
        else:
            unwraps = [store.unwrap_ion_product() for store in stores]
        methods = {
            json.dumps(product.properties.get("faninsar:method"), sort_keys=True)
            for product in unwraps
        }
        if len(methods) != 1:
            logger.warning(
                "Stack unwrap products mix methods; rerun unwrap(overwrite=True)"
            )
            self._clear_products()
            return
        dimensions = self.config.extra
        frame = str(dimensions.get("frame_id", "stack"))
        swath = str(dimensions.get("swath", "merged"))
        channel = str(dimensions.get("channel", "merged"))
        polarization = str(dimensions.get("polarization", "merged"))
        products: list[InterferogramProduct] = []
        for store, unwrap in zip(stores, unwraps, strict=True):
            primary, secondary = _canonical_pair_strings(store.pair)
            unwrap_location = unwrap.asset_path("unwrapped_phase")
            for kind, location, digest, lineage in (
                (
                    AssetKind.COMPLEX_INTERFEROGRAM,
                    store.root / str(store._payloads["complex"]["href"]),
                    store.write_id,
                    (store.write_id,),
                ),
                (
                    AssetKind.UNWRAPPED_PHASE,
                    unwrap_location,
                    unwrap.write_id,
                    (store.write_id, unwrap.write_id),
                ),
            ):
                products.append(
                    InterferogramProduct(
                        key=InterferogramProductKey(
                            AcquisitionKey(
                                primary, frame, swath, channel, polarization
                            ),
                            AcquisitionKey(
                                secondary, frame, swath, channel, polarization
                            ),
                            kind,
                        ),
                        asset_location=str(location),
                        geometry_identity=store.grid_identity,
                        source_software="faninsar",
                        phase_convention=PhaseConvention.PRIMARY_MINUS_SECONDARY,
                        asset_transform=AssetTransform.for_convention(
                            kind, PhaseConvention.PRIMARY_MINUS_SECONDARY
                        ),
                        content_digest=digest,
                        lineage=lineage,
                    )
                )
        self._set_product_snapshot(_product_snapshot_id(stores), tuple(products))

    def _clear_products(self) -> None:
        """Drop the product snapshot until the next complete refresh."""
        object.__setattr__(self, "_product_snapshot", None)

    @property
    def product_generation_id(self) -> str | None:
        """Return the id of the product snapshot visible to analysis."""
        snapshot = self._product_snapshot
        return snapshot[0] if snapshot is not None else None

    @property
    def product_index(self) -> InterferogramProductIndex | None:
        """Return the immutable product index, if refreshed."""
        snapshot = self._product_snapshot
        return snapshot[1] if snapshot is not None else None

    @property
    def analysis_ready(self) -> bool:
        """Whether every planned Pair has a current IFG and complete unwrap branch."""
        return self._product_snapshot is not None

    def _set_product_snapshot(
        self,
        generation_id: str,
        products: (
            InterferogramProductIndex
            | tuple[InterferogramProduct, ...]
            | list[InterferogramProduct]
        ),
    ) -> Self:
        """Validate and atomically replace the product snapshot.

        Parameters
        ----------
        generation_id : str
            Identity derived from product write IDs.
        products : InterferogramProductIndex or sequence of InterferogramProduct
            A nonempty homogeneous set of products.

        Returns
        -------
        Self
            This Stack with the validated snapshot.

        """
        _require_text(generation_id, "generation_id")
        index = (
            products
            if isinstance(products, InterferogramProductIndex)
            else InterferogramProductIndex(tuple(products))
        )
        if not index.products:
            reject(
                "Product snapshot requires at least one product",
                ValueError,
                logger=logger,
            )
        index.homogeneous()
        object.__setattr__(self, "_product_snapshot", (generation_id, index))
        return self

    @_reclaim_after_stage
    def unwrap(
        self,
        unwrapper: SpatialUnwrapper | None = None,
        *,
        overwrite: bool = False,
        source: Literal["complex", "complex_ion"] = "complex",
    ) -> Self:
        """Spatially unwrap every persisted interferogram in this Stack.

        ``Stack`` owns pair iteration, Dataset materialization, and one unwrap
        product per Pair. Ordinary unwrap is the pair sibling
        ``ifg/ml_RxA/<pair>/unwrap`` bound to the IFG ``write_id``.
        ``source="complex_ion"`` unwraps the ion-corrected complex sibling
        into ``unwrap_ion/`` and never falls back to the ordinary branch.
        ``unwrapper`` owns the numerical solve for one two-dimensional pair.
        This method has no temporal/network options and does not perform
        temporal reconciliation or time-series inversion.

        Parameters
        ----------
        unwrapper : SpatialUnwrapper, optional
            Trusted runtime strategy for one pair.  ``None`` builds a fresh
            :class:`~faninsar.processing.unwrapping.snaphu_backend.Snaphu`
            for this call.  ``SpatialIRLS`` remains available as an explicit
            developer/experimental strategy.  The strategy receives Torch
            tensors in ``(azimuth, range)`` order.  Its result must be a
            same-shape, same-device :class:`SpatialUnwrapResult` whose valid
            output is finite and is a subset of the Dataset support.
        overwrite : bool, default=False
            Recompute every Pair. Without it a Pair whose unwrap product is
            bound to the current IFG with the same method and mask is reused,
            and a stale or differently configured product is rejected.
        source : {"complex", "complex_ion"}, default="complex"
            Ordinary unwrap of the original complex IFG, or unwrap of the
            ``complex_ion`` sibling. A missing named branch raises.

        Returns
        -------
        Stack
            This Stack after every Pair's unwrap product is committed and its
            product index rebuilt from them.

        Raises
        ------
        ValueError
            If the Pair set, IFG Dataset, or unwrapper result violates the
            scientific shape, dtype, mask, or finite-value contract.
        NoValidSupportError, ResourceAdmissionError
            Propagated from the selected unwrapper before numerical work.
        UnwrapFailedError
            If an admitted strategy fails, returns ``converged=False``, or
            the product cannot be committed.  The failed result, when
            available, is attached as ``error.result`` and is never committed.
        InvalidProcessingStateError
            If an existing unwrap product is stale or was produced by another
            method or mask and ``overwrite`` is false.

        Notes
        -----
        Pairs are committed one at a time, so an interrupted call resumes from
        the first Pair without a current product. The product index exists
        only when every planned Pair has one; a partial set never becomes
        visible to analysis. Normal Dataset reads do not recompute payload
        hashes. With an active PROPOSAL-0039 mask, the inverted mask is the
        caller-supplied mask of the PROPOSAL-0038 support rule: it is
        intersected with the persisted IFG mask before the strategy is
        invoked (finite phase and finite coherence remain the strategy's
        rule) and is converted to :attr:`StackConfig.device` exactly once.

        """
        import torch

        from faninsar.data.datasets.ifg import StackInterferogramDataset
        from faninsar.io.storage.ifg_store import (
            UNWRAP_ION_KIND,
            unwrap_ion_root,
            write_unwrapped_artifact,
        )
        from faninsar.processing.runtime.device import parse_device
        from faninsar.processing.runtime.resources import (
            ResourceAdmissionError,
            ResourceAdmissionLedger,
            estimate_spatial_irls_resources,
            estimate_unwrap_decode_resources,
            reserve_estimate,
        )
        from faninsar.processing.unwrapping.common import (
            SpatialUnwrapper,
            SpatialUnwrapResult,
        )
        from faninsar.processing.unwrapping.errors import (
            NoValidSupportError,
            UnwrapFailedError,
        )

        if source not in {"complex", "complex_ion"}:
            reject_invalid_state("unwrap source must be 'complex' or 'complex_ion'")
        if unwrapper is None:
            unwrapper = Snaphu()
        if not isinstance(unwrapper, SpatialUnwrapper):
            message = "unwrapper must be a SpatialUnwrapper"
            reject(message, TypeError, logger=logger)

        expected_pairs = tuple(_iter_pair_dates(self.pairs))
        if not expected_pairs or len(set(expected_pairs)) != len(expected_pairs):
            reject_invalid_state(
                "Stack unwrap requires a non-empty, unique Pair network"
            )
        pair_ids = tuple(
            f"{primary}_{secondary}" for primary, secondary in expected_pairs
        )
        stores = self._pair_artifact_stores(looks=self.config.multilook)
        requested_snaphu = unwrapper.config if type(unwrapper) is Snaphu else None
        unwrapper = _bound_stack_unwrapper(
            self,
            unwrapper,
            shape=stores[0].shape,
            looks=stores[0].looks,
        )
        nlooks_record = None
        if requested_snaphu is not None:
            from faninsar.processing.unwrapping.snaphu_backend import (
                _nlooks_diagnostics,
            )

            nlooks_record = _nlooks_diagnostics(
                requested_snaphu,
                looks=stores[0].looks,
                nlooks_divisor=self.config.nlooks_divisor,
                nlooks=float(unwrapper.config.nlooks),
            )
        device = parse_device(self.config.device)
        method_name, method_parameters = _unwrapper_metadata(unwrapper)
        failed_result: SpatialUnwrapResult | None = None
        # PROPOSAL-0039 (AC-5): the active mask is the caller-supplied mask of
        # the PROPOSAL-0038 authoritative support rule. The plane is resolved
        # once per call and converted to the Stack device exactly once with
        # the other arrays; per pair it intersects the persisted IFG mask
        # (finite phase and finite coherence remain the unwrapper's rule).
        mask_plane = self._unwrap_mask_plane(stores[0].shape)
        mask_plan_identity = self.config.mask_plan.identity
        mask_identity = self._unwrap_mask_identity(stores[0].shape)
        mask_removed: Any = None
        if mask_plane is not None:
            mask_removed = torch.as_tensor(
                np.asarray(mask_plane) != 0,
                dtype=torch.bool,
                device=device,
            )
        unwrap_ledger = (
            ResourceAdmissionLedger(self.config.resource_budget, self.config.work_dir)
            if self.config.resource_budget is not None
            else None
        )
        lineage = {
            "faninsar:mask_plan_identity": mask_plan_identity,
            "faninsar:mask_identity": mask_identity,
        }
        unwrap_properties = dict(lineage)
        if nlooks_record is not None:
            unwrap_properties["faninsar:nlooks"] = nlooks_record
        try:
            for pair_id, store in zip(pair_ids, stores, strict=True):
                unwrap_dir = (
                    store.unwrap_root
                    if source == "complex"
                    else unwrap_ion_root(store.root)
                )
                unwrap_kind = UNWRAP_KIND if source == "complex" else UNWRAP_ION_KIND
                if (unwrap_dir / "item.json").is_file() and not overwrite:
                    existing = open_product(unwrap_dir, kind=unwrap_kind)
                    recorded = existing.properties
                    expected_ifg = existing.inputs.get("ifg") == store.write_id
                    if source == "complex_ion":
                        complex_ion = store.complex_ion_product()
                        expected_ifg = expected_ifg and (
                            existing.inputs.get("complex_ion") == complex_ion.write_id
                        )
                    if (
                        expected_ifg
                        and recorded.get("faninsar:method")
                        == {"name": method_name, "parameters": method_parameters}
                        and all(
                            recorded.get(key) == value for key, value in lineage.items()
                        )
                    ):
                        continue
                    reject_invalid_state(
                        f"unwrap product for {pair_id} is stale or was produced by "
                        "another unwrapper or mask; pass overwrite=True to recompute"
                    )
                decode_reservation = None
                solver_reservation = None
                if unwrap_ledger is not None:
                    decode_reservation = reserve_estimate(
                        unwrap_ledger,
                        estimate_unwrap_decode_resources(
                            shape=store.shape,
                            coherence_present="coherence" in store._payloads,
                        ),
                    )
                try:
                    dataset = StackInterferogramDataset.from_product(store)
                    if source == "complex_ion":
                        wrapped_np = np.asarray(
                            store.read_layer("wrapped_ion"), dtype=np.float32
                        )
                        complex_ion = store.complex_ion_product()
                        valid_np = (
                            np.asarray(complex_ion.read("valid_mask"))
                            if "valid_mask" in complex_ion.assets
                            else np.ones(store.shape, dtype=bool)
                        )
                        if valid_np.dtype != np.bool_ or valid_np.shape != store.shape:
                            reject_invalid_state(
                                "complex_ion requires a matching boolean valid_mask"
                            )
                    else:
                        wrapped_np = np.asarray(dataset.wrapped_phase, dtype=np.float32)
                        valid_np = (
                            dataset.valid_mask
                            if dataset.valid_mask is not None
                            else np.ones(store.shape, dtype=bool)
                        )
                    wrapped_phase = torch.as_tensor(
                        wrapped_np,
                        dtype=torch.float32,
                        device=device,
                    )
                    coherence = None
                    if dataset.coherence is not None and bool(
                        np.any(np.isfinite(dataset.coherence))
                    ):
                        coherence = torch.as_tensor(
                            dataset.coherence,
                            dtype=torch.float32,
                            device=device,
                        )
                    valid_mask = torch.as_tensor(
                        valid_np,
                        dtype=torch.bool,
                        device=device,
                    )
                    if mask_removed is not None:
                        valid_mask = valid_mask & ~mask_removed
                    if unwrap_ledger is not None and isinstance(unwrapper, SpatialIRLS):
                        support = torch.isfinite(wrapped_phase) & valid_mask
                        if coherence is not None:
                            support &= torch.isfinite(coherence)
                        labels, anchors, horizontal, vertical = unwrapper._graph(
                            support, coherence
                        )
                        if int(anchors.numel()) > 0:
                            areas: list[int] = []
                            for component in range(int(anchors.numel())):
                                rows, columns = torch.where(labels == component)
                                if int(rows.numel()) == 0:
                                    continue
                                height = int(rows.max().item() - rows.min().item() + 1)
                                width = int(
                                    columns.max().item() - columns.min().item() + 1
                                )
                                areas.append(height * width)
                            active_edges = int(
                                horizontal[2].sum().item() + vertical[2].sum().item()
                            )
                            solver_reservation = reserve_estimate(
                                unwrap_ledger,
                                estimate_spatial_irls_resources(
                                    shape=tuple(wrapped_phase.shape),
                                    active_edges=active_edges,
                                    component_bbox_areas=tuple(areas),
                                    max_iter=unwrapper.max_iter,
                                    cg_max_iter=unwrapper.cg_max_iter,
                                    phase_itemsize=wrapped_phase.element_size(),
                                ),
                            )
                    try:
                        if type(unwrapper) is Snaphu:
                            unwrapper._pair_id = pair_id
                        result = unwrapper.unwrap(
                            wrapped_phase,
                            coherence=coherence,
                            valid_mask=valid_mask,
                        )
                    except (NoValidSupportError, ResourceAdmissionError):
                        raise
                    except Exception as error:
                        message = f"spatial unwrap failed for Pair {pair_id}"
                        reject(message, UnwrapFailedError, cause=error, logger=logger)
                finally:
                    if solver_reservation is not None:
                        solver_reservation.release()
                    if decode_reservation is not None:
                        decode_reservation.release()
                failed_result = (
                    result if isinstance(result, SpatialUnwrapResult) else None
                )
                if not isinstance(result, SpatialUnwrapResult):
                    logger.error(
                        "spatial unwrapper returned an invalid result for %s",
                        pair_id,
                    )
                    message = (
                        "spatial unwrapper returned an invalid result for Pair "
                        f"{pair_id}"
                    )
                    _raise_unwrap_failed(message)
                support = torch.isfinite(wrapped_phase) & valid_mask
                if coherence is not None:
                    support &= torch.isfinite(coherence)
                if result.phase.shape != wrapped_phase.shape:
                    _raise_unwrap_failed(
                        f"spatial unwrapper changed shape for Pair {pair_id}", result
                    )
                # Compare against the materialized input tensor rather than the
                # requested device.  ``torch.device("cuda")`` and
                # ``torch.device("cuda:0")`` are equivalent execution targets,
                # but they are not equal values; tensors materialized from the
                # former carry the latter as their concrete device identity.
                if (
                    result.phase.device != wrapped_phase.device
                    or result.valid_mask.device != wrapped_phase.device
                ):
                    _raise_unwrap_failed(
                        f"spatial unwrapper changed device for Pair {pair_id}", result
                    )
                if bool(torch.any(result.valid_mask & ~support)):
                    _raise_unwrap_failed(
                        f"spatial unwrapper expanded support for Pair {pair_id}",
                        result,
                    )
                if bool(torch.any(~torch.isfinite(result.phase[result.valid_mask]))):
                    _raise_unwrap_failed(
                        "spatial unwrapper returned nonfinite valid phase for "
                        f"Pair {pair_id}",
                        result,
                    )
                if not result.converged or result.failure_reason is not None:
                    _raise_unwrap_failed(
                        f"spatial unwrap did not converge for Pair {pair_id}",
                        result,
                    )
                write_unwrapped_artifact(
                    store.root,
                    unwrapped_phase=result.phase.detach().cpu().numpy(),
                    connected_components=result.component_labels.detach().cpu().numpy(),
                    method=method_name,
                    method_parameters=method_parameters,
                    ifg_manifest_digest=store.write_id,
                    extra_layers={
                        "valid_mask": result.valid_mask.detach().cpu().numpy(),
                        "reference_values": result.reference_values.detach()
                        .cpu()
                        .numpy(),
                    },
                    properties=unwrap_properties,
                    replace_existing=overwrite,
                    source=source,
                )
        except (
            NoValidSupportError,
            ResourceAdmissionError,
            UnwrapFailedError,
            InvalidProcessingStateError,
        ):
            raise
        except Exception as error:
            logger.exception("Stack unwrap failed")
            message = "Stack unwrap failed"
            raise UnwrapFailedError(message, failed_result) from error
        finally:
            # A failed call may have committed some Pairs; the index is
            # rebuilt only from a complete set.
            self._clear_products()
        self._refresh_products()
        self._persist_nlooks_divisor()
        return self

    def _validate_product_snapshot(
        self, stores: Sequence[InterferogramArtifactStore], looks: Look
    ) -> None:
        """Reject changed products for the configured snapshot before inversion."""
        snapshot = self._product_snapshot
        if snapshot is None or looks != coerce_looks(self.config.multilook):
            return
        try:
            if _product_snapshot_id(stores) != snapshot[0]:
                reject_invalid_state(
                    "Stack IFG or unwrap products changed after the product index "
                    "was built; reopen the Stack"
                )
        except Exception:
            for store in stores:
                store.close()
            raise

    @_reclaim_after_stage
    def invert_timeseries(
        self,
        *,
        pair_phases: dict[str, np.ndarray] | None = None,
        device: str | None = None,
        multilook: Look | tuple[int, int] | None = None,
        phase: Literal["unwrapped", "unwrapped_ion"] = "unwrapped",
        pairs: Pairs | None = None,
        overwrite: bool = False,
        ref_points: object = "inherit",
        **kwargs: Any,
    ) -> TimeSeries:
        """Invert the persisted unwrapped Pair network with SBAS.

        Reference-point means are subtracted from copies of each pair before
        the solver. Stored unwrap rasters are not modified. The arithmetic
        mean does not independently align disconnected unwrap components.

        Parameters
        ----------
        pair_phases : dict[str, numpy.ndarray], optional
            In-memory Pair phases to invert directly; nothing is persisted.
            Referencing still uses the resolved points when they are not
            disabled.
        device : str, optional
            Solver device. Defaults to :attr:`StackConfig.invert_device`.
        multilook : Look or tuple[int, int], optional
            Range-first product view to consume. Defaults to the configured
            look factors.
        phase : {"unwrapped", "unwrapped_ion"}, default="unwrapped"
            Ordinary unwrap products, or the unwrap of ``complex_ion``. A
            missing named branch raises; there is no fallback.
        pairs : Pairs, optional
            Pair subset to invert. Defaults to every planned Pair. The
            canonical time-series product always reflects the latest call.
        overwrite : bool, default=False
            Replace an existing time-series product bound to other inputs or
            a different reference-point definition.
        ref_points : Points, None, ``"inherit"``, or Parameter.INHERIT, optional
            ``"inherit"`` (default) uses :meth:`set_ref_points` values.
            ``None`` disables referencing for this call. Explicit
            :class:`~faninsar.data.query.Points` override the locations and
            keep the current Stack policy.
        **kwargs : Any
            Must be empty. The retired ``ionosphere_corrected`` flag raises
            ``TypeError``.

        Returns
        -------
        TimeSeries
            The result, committed as ``work_dir/timeseries`` whose Item
            records the ``write_id`` of every consumed unwrap product. Applied
            reference provenance is stored in ``result.metadata["reference"]``.

        Raises
        ------
        InvalidProcessingStateError
            If a planned Pair has no current (or corrected) unwrap, or the
            existing time-series product is bound to other inputs or a
            different reference definition and ``overwrite`` is false.
        ValueError
            If requested reference points cannot be sampled.

        """
        from faninsar.data.reference import (
            definitions_match,
            reference_definition,
            resolve_ref_points_argument,
            stored_definition_from_record,
        )
        from faninsar.timeseries.io import read_timeseries, write_timeseries_product
        from faninsar.timeseries.results import SpatialMetadata, invert_unwrapped_pairs

        if "ionosphere_corrected" in kwargs:
            raise TypeError(
                "ionosphere_corrected is no longer accepted; pass "
                "phase='unwrapped' or phase='unwrapped_ion'"
            )
        if kwargs:
            unexpected = ", ".join(sorted(kwargs))
            message = (
                f"invert_timeseries got unexpected keyword argument(s): {unexpected}"
            )
            raise TypeError(message)
        if phase not in {"unwrapped", "unwrapped_ion"}:
            reject_invalid_state("phase must be 'unwrapped' or 'unwrapped_ion'")
        solver_device = device or self.config.invert_device
        resolved_points, resolved_policy = resolve_ref_points_argument(
            ref_points,
            self.ref_points,
            self.ref_policy,
        )
        requested_definition = reference_definition(resolved_points, resolved_policy)
        if pair_phases is not None:
            phases = pair_phases
            record = None
            if resolved_points is not None:
                phases, record = self._apply_reference_points(
                    pair_phases,
                    points=resolved_points,
                    policy=resolved_policy,
                )
            result = invert_unwrapped_pairs(phases, device=solver_device)
            if record is not None:
                metadata = dict(result.metadata)
                metadata["reference"] = record
                result = replace(result, metadata=metadata)
            return result
        looks = coerce_looks(multilook or self.config.multilook)
        stores = self._pair_artifact_stores(looks=looks)
        self._validate_product_snapshot(stores, looks)
        if pairs is not None:
            selected = set(_iter_pair_dates(pairs))
            stores = [store for store in stores if store.pair in selected]
            if not stores:
                reject_invalid_state("requested Pair subset matches no IFG product")
        sources = _pair_phase_sources(self.config.work_dir, stores, phase=phase)
        inputs = {pair_id: source.write_id for pair_id, source in sources.items()}
        phase_source = phase
        target = self.config.work_dir / "timeseries"
        complete_network = pairs is None
        if complete_network and (target / "item.json").is_file() and not overwrite:
            existing = open_product(target)
            existing_meta = existing.properties.get("faninsar:metadata")
            stored_record = (
                existing_meta.get("reference")
                if isinstance(existing_meta, dict)
                else None
            )
            if (
                existing.inputs == inputs
                and existing.properties.get("faninsar:phase_source") == phase_source
                and definitions_match(
                    stored_definition_from_record(stored_record),
                    requested_definition,
                )
            ):
                return read_timeseries(target, trusted_legacy_m=True)
            reject_invalid_state(
                "the time-series product is bound to other unwrap products or a "
                "different reference-point definition; pass overwrite=True to "
                "recompute it"
            )
        wavelengths = {store.wavelength_m for store in stores}
        if len(wavelengths) != 1:
            reject_invalid_state("Stack IFG products use mixed wavelengths")
        raw_phases: dict[str, np.ndarray] = {}
        for pair_id, source in sources.items():
            phase_values = np.asarray(source.read("unwrapped_phase"))
            if "valid_mask" in source.assets:
                valid_mask = np.asarray(source.read("valid_mask"))
                if (
                    valid_mask.dtype != np.bool_
                    or valid_mask.shape != phase_values.shape
                ):
                    reject_invalid_state(
                        f"Pair {pair_id} unwrap has no matching boolean valid_mask"
                    )
                phase_values = np.where(valid_mask, phase_values, np.nan)
            raw_phases[pair_id] = phase_values
        phases = raw_phases
        record = None
        if resolved_points is not None:
            phases, record = self._apply_reference_points(
                raw_phases,
                points=resolved_points,
                policy=resolved_policy,
                stores=stores,
                sources=sources,
            )
        result = invert_unwrapped_pairs(
            phases,
            device=solver_device,
            wavelength_m=next(iter(wavelengths)),
        )
        if record is not None:
            metadata = dict(result.metadata)
            metadata["reference"] = record
            result = replace(result, metadata=metadata)
        first = stores[0]
        result = replace(
            result,
            spatial=SpatialMetadata(
                domain=first.domain,
                shape=first.shape,
                grid_identity=first.grid_identity,
                crs=first.crs,
                transform=first.transform,
            ),
        )
        path = write_timeseries_product(
            result,
            target,
            inputs=inputs,
            properties={
                "faninsar:phase_source": phase_source,
                "faninsar:range_looks": int(looks.range),
                "faninsar:azimuth_looks": int(looks.azimuth),
            },
            overwrite=overwrite or (target / "item.json").is_file(),
        )
        return replace(result, canonical_path=path)

    def _apply_reference_points(
        self,
        pair_phases: Mapping[str, np.ndarray],
        *,
        points: Points,
        policy: str,
        stores: Sequence[InterferogramArtifactStore] | None = None,
        sources: Mapping[str, Product] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Subtract reference means from copies of ``pair_phases``."""
        from faninsar.stack.reference import (
            grid_payload_from_store,
            map_points_for_store,
            map_radar_points,
            reference_phase_arrays,
            support_mask_from_product,
        )

        shape = next(iter(pair_phases.values())).shape
        if stores is None:
            try:
                candidate = self._pair_artifact_stores(looks=self.config.multilook)
            except InvalidProcessingStateError:
                candidate = None
            if candidate and candidate[0].shape == shape:
                stores = candidate
        if stores:
            mapping = map_points_for_store(self, points, stores[0])
            grid = grid_payload_from_store(stores[0])
        else:
            geometry, _grid_shape = self._reference_radar_geometry()
            looks = coerce_looks(self.config.multilook)
            mapping = map_radar_points(
                points,
                geometry=geometry,
                dem=self._geometry_dem(),
                origin=(0, 0),
                looks=looks,
                shape=shape,
                device=str(self.config.device),
            )
            grid = {
                "domain": "radar",
                "shape": [int(shape[0]), int(shape[1])],
                "looks": [int(looks.range), int(looks.azimuth)],
                "origin": [0, 0],
                "crs": None,
                "transform": None,
                "grid_identity": None,
            }
        support_masks: dict[str, np.ndarray | None]
        if sources is None:
            support_masks = dict.fromkeys(pair_phases)
        else:
            support_masks = {
                key: support_mask_from_product(sources[key]) for key in pair_phases
            }
        return reference_phase_arrays(
            pair_phases,
            mapping=mapping,
            support_masks=support_masks,
            points=points,
            policy=policy,
            grid=grid,
        )

    def estimate_ionosphere(self, **kwargs: Any) -> list[Any]:
        """Estimate per-pair ionospheric screens (PROPOSAL-0036).

        See
        :func:`faninsar.stack.analysis.estimate_ionosphere`
        for the full parameter contract.

        The explicit ``ionosphere`` mask stage feeds the estimator's existing
        ``valid_mask`` seam unless the caller supplies one.
        """
        from faninsar.stack.analysis import estimate_ionosphere

        if (
            self.config.mask_plan.references("ionosphere")
            and kwargs.get("valid_mask") is None
        ):
            mask_plane = self._ionosphere_mask_plane(kwargs.get("ion_multilook"))
            if mask_plane is not None:
                kwargs = {**kwargs, "valid_mask": mask_plane}
        return estimate_ionosphere(self, **kwargs)

    def apply_ionosphere_correction(self, **kwargs: Any) -> dict[str, Path]:
        """Map ion screens onto IFG grids and commit ``complex_ion`` siblings.

        See
        :func:`faninsar.stack.analysis.apply_ionosphere_correction`
        for the full parameter contract.
        """
        from faninsar.stack.analysis import apply_ionosphere_correction

        return apply_ionosphere_correction(self, **kwargs)

    def invert_ionosphere_dates(self, **kwargs: Any) -> Any:
        """Invert published pair ion screens into per-date screens.

        See
        :func:`faninsar.stack.analysis.invert_ionosphere_dates`
        for the full parameter contract.
        """
        from faninsar.stack.analysis import invert_ionosphere_dates

        return invert_ionosphere_dates(self, **kwargs)

    def _pair_artifact_stores(
        self,
        *,
        looks: Look | tuple[int, int],
        polygon: int | None = None,
    ) -> list[InterferogramArtifactStore]:
        """Open the exact planned IFG product set of one multilook view.

        ``looks`` is range-first: the view directory is
        ``ifg/ml_{range}x{azimuth}``. ``polygon`` selects the ``p<i>``
        subtree written for a multi-polygon ROI; ``None`` reads the
        un-suffixed single-polygon layout.

        Raises
        ------
        InvalidProcessingStateError
            If a planned Pair has no IFG product for the requested looks,
            or the planned products do not share one grid.

        """
        from faninsar.io.storage.ifg_store import InterferogramArtifactStore

        resolved = coerce_looks(looks)
        root = self.config.work_dir / "ifg" / f"ml_{resolved.range}x{resolved.azimuth}"
        expected_pairs = _iter_pair_dates(self.pairs)
        expected_ids = [
            f"{primary}_{secondary}" for primary, secondary in expected_pairs
        ]
        if not root.is_dir():
            reject_invalid_state(
                "Stack IFG product view is missing for the requested looks "
                f"(range={resolved.range}, azimuth={resolved.azimuth}): {root}"
            )
        if polygon is None:
            discovered_ids = sorted(
                path.parent.name for path in root.glob("*/item.json")
            )
            pair_dir = root
        else:
            discovered_ids = sorted(
                path.parent.parent.name for path in root.glob(f"*/p{polygon}/item.json")
            )
            pair_dir = None
        missing_ids = sorted(set(expected_ids) - set(discovered_ids))
        if missing_ids:
            reject_invalid_state(
                "Stack IFG product Pair set is missing planned network members: "
                f"missing={missing_ids!r}, discovered={discovered_ids!r}"
            )
        if pair_dir is None:
            stores = [
                InterferogramArtifactStore.open(root / pair_id / f"p{polygon}")
                for pair_id in expected_ids
            ]
        else:
            stores = [
                InterferogramArtifactStore.open(pair_dir / pair_id)
                for pair_id in expected_ids
            ]
        shapes = {store.shape for store in stores}
        artifact_looks = {store.looks for store in stores}
        artifact_domains = {store.domain for store in stores}
        artifact_wavelengths = {store.wavelength_m for store in stores}
        artifact_grid_identities = {store.grid_identity for store in stores}
        if len(shapes) != 1:
            reject_invalid_state("Stack IFG artifacts do not share one common grid")
        if artifact_looks != {resolved}:
            observed = sorted(
                artifact_looks, key=lambda value: (value.range, value.azimuth)
            )
            reject_invalid_state(
                "Stack IFG artifacts use mixed or unexpected looks: expected "
                f"range={resolved.range}, azimuth={resolved.azimuth}; got "
                f"{[(value.range, value.azimuth) for value in observed]!r}"
            )
        if artifact_domains != {self.config.coregistration_grid}:
            reject_invalid_state("Stack IFG artifacts use mixed or unexpected domains")
        if len(artifact_wavelengths) != 1:
            reject_invalid_state("Stack IFG artifacts use mixed radar wavelengths")
        if len(artifact_grid_identities) != 1:
            reject_invalid_state("Stack IFG artifacts use mixed coordinate grids")
        for expected_pair, store in zip(expected_pairs, stores, strict=True):
            if store.pair != expected_pair:
                reject_invalid_state(
                    "Stack IFG artifact pair order differs from the configured network"
                )
        return stores


def _plain_selection(value: object) -> object:
    """Replace range selectors with explicit lists for strict JSON."""
    if isinstance(value, Mapping):
        return {str(key): _plain_selection(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain_selection(item) for item in value]
    if isinstance(value, range):
        return list(value)
    return value


def _iter_pair_dates(pairs: Pairs) -> list[tuple[str, str]]:
    """Yield chronological ``(primary, secondary)`` IDs from ``Pairs``.

    ``Pair`` is the single authority for role direction.  Reconstructing the
    roles from a filename would duplicate (and eventually drift from) the
    FanInSAR ordering contract, so each edge is normalized through ``Pair``
    before it enters Stack persistence or analysis.
    """
    from faninsar.core.pair import Pair

    out: list[tuple[str, str]] = []
    for values in pairs.values:
        pair = Pair(values)
        out.append((pair.primary_string(), pair.secondary_string()))
    return out


def _canonical_pair_strings(values: tuple[str, str]) -> tuple[str, str]:
    """Normalize persisted pair roles through the FanInSAR :class:`Pair` type."""
    from faninsar.core.pair import Pair

    try:
        pair = Pair(
            tuple(
                datetime.strptime(value, "%Y%m%d").replace(tzinfo=UTC)
                for value in values
            )
        )
    except (TypeError, ValueError):
        reject_invalid_state(f"Stack IFG artifact has an invalid Pair: {values!r}")
    return pair.primary_string(), pair.secondary_string()


def _bound_stack_unwrapper(
    stack: Stack,
    unwrapper: object,
    *,
    shape: tuple[int, int],
    looks: Look | tuple[int, int],
) -> object:
    """Return a WorkDir-bound built-in SNAPHU invocation, or ``unwrapper``.

    Exact :class:`Snaphu` instances are replaced with a fresh object that
    carries the resolved config and owning WorkDir. Subclasses and other
    strategies are returned unchanged.
    """
    from faninsar.processing.unwrapping.snaphu_backend import _resolve_snaphu_config

    if type(unwrapper) is not Snaphu:
        return unwrapper
    budget = stack.config.resource_budget
    process_limit = None if budget is None else budget.max_processes
    resolved = _resolve_snaphu_config(
        unwrapper.config,
        shape=shape,
        looks=looks,
        nlooks_divisor=stack.config.nlooks_divisor,
        process_limit=process_limit,
    )
    return Snaphu(resolved, work_dir=stack.config.work_dir)


def _unwrapper_metadata(unwrapper: object) -> tuple[str, dict[str, Any]]:
    """Return the persisted identity of a spatial unwrapper.

    The name is the class name; the parameters are its public attributes
    that have a strict-JSON form (dataclass configurations included), so a
    resumed unwrap reuses only products of the same method.
    """
    parameters: dict[str, Any] = {}
    for name, value in sorted(getattr(unwrapper, "__dict__", {}).items()):
        if name.startswith("_"):
            continue
        candidate = (
            asdict(value)
            if is_dataclass(value) and not isinstance(value, type)
            else value
        )
        try:
            parameters[name] = json.loads(json.dumps(candidate, allow_nan=False))
        except (TypeError, ValueError):
            continue
    return type(unwrapper).__name__, parameters


def _pair_phase_sources(
    work_dir: Path,
    stores: Sequence[InterferogramArtifactStore],
    *,
    phase: str,
) -> dict[str, Product]:
    """Return the current unwrap (or unwrap_ion) product of each Pair.

    Raises
    ------
    InvalidProcessingStateError
        If a Pair has no current unwrap of the named branch, or the
        ``unwrapped_ion`` product is bound to a replaced complex_ion or ion.

    """
    del work_dir
    sources: dict[str, Product] = {}
    for store in stores:
        pair_id = f"{store.pair[0]}_{store.pair[1]}"
        if phase == "unwrapped":
            if not store.has_unwrapped():
                reject_invalid_state(
                    f"Pair {pair_id} has no unwrap product bound to its current IFG; "
                    "run unwrap() first"
                )
            sources[pair_id] = store.unwrap_product()
            continue
        try:
            sources[pair_id] = store.unwrap_ion_product()
        except InvalidProcessingStateError as error:
            message = str(error)
            if "unwrap_ion" in message or "complex_ion" in message or "ion" in message:
                reject_invalid_state(
                    f"Pair {pair_id} has no current unwrapped_ion product; {message}"
                )
            raise
    return sources


def _product_snapshot_id(stores: Sequence[InterferogramArtifactStore]) -> str:
    """Return the identity of one IFG-plus-unwrap product snapshot."""
    components = [*(f"ifg:{store.write_id}" for store in stores)]
    for store in stores:
        if store.has_unwrapped():
            components.append(f"unwrap:{store.unwrap_product().write_id}")
        if store.has_unwrap_ion():
            components.append(f"unwrap_ion:{store.unwrap_ion_product().write_id}")
    return hashlib.sha256("|".join(sorted(components)).encode("utf-8")).hexdigest()


def _scale_geo_artifact_transform(
    transform: object | None, looks: Look | tuple[int, int]
) -> tuple[float, ...] | None:
    """Scale one geo artifact transform by the look factors.

    ``looks`` is range-first: range looks scale columns (affine ``a``) and
    azimuth looks scale rows (affine ``e``). Block multilooking multiplies
    the pixel sizes by the look factors and keeps the grid origin, matching
    the scene-grid alignment convention of ``form_interferograms``.
    Radar-domain artifacts carry no transform, so ``None`` passes through
    unchanged.  The stored convention is the six-coefficient affine order of
    the persisted manifest.
    """
    if transform is None:
        return None
    from affine import Affine

    aff_a, aff_b, aff_c, aff_d, aff_e, aff_f = (
        float(value) for value in tuple(transform)[:6]
    )
    rg_looks, az_looks = coerce_looks(looks)
    scaled = Affine(
        aff_a * rg_looks,
        aff_b,
        aff_c,
        aff_d,
        aff_e * az_looks,
        aff_f,
    )
    return tuple(float(value) for value in scaled)[:6]


def _optional_shift(value: object) -> float | None:
    """Return a finite float observation, else ``None`` (F17).

    JSON ``null`` and non-finite sentinels stay omitted. A measured ``0.0``
    is preserved; it is never used to fill a missing component.
    """
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(number):
        return None
    return number


def _certifies_no_overlap(arcs: Sequence[MisregArc]) -> bool:
    """Return True only when every arc explicitly records no overlap windows."""
    return bool(arcs) and all(
        arc.azimuth_shift_px is None
        and arc.azimuth_omission == "no_overlap"
        and arc.range_shift_px is None
        and arc.range_omission == "no_overlap"
        for arc in arcs
    )


def _requested_stack_config(
    document: Mapping[str, object], root: Path, runtime: Mapping[str, Any]
) -> StackConfig | None:
    """Rebuild the construction snapshot recorded by a supported factory.

    ``_request_config`` must describe the caller's requested science, not the
    automatically resolved grid or materialized DEM. Using the requested
    snapshot keeps a repeated preparation request equal after reopen.
    """
    from faninsar.stack.identity import decode_value
    from faninsar.stack.workspace import requested_extras

    source = document.get("requested_science")
    if not isinstance(source, Mapping):
        return None
    values = {str(key): decode_value(value) for key, value in source.items()}
    known = {item.name for item in fields(StackConfig)}
    values = {key: value for key, value in values.items() if key in known}
    values["work_dir"] = root
    values.update(
        {name: value for name, value in runtime.items() if name != "scene_provider"}
    )
    extra_record = requested_extras(document.get("requested_science_extra"))
    if not extra_record:
        # A document adopted by an earlier durable-workspace build records no
        # requested extras; the persisted science extra still carries the
        # mission-owned request values (for example ``polarizations``). Never
        # fall back to an empty request config: preparation needs them.
        extra_record = requested_extras(document.get("science_extra"))
    values["extra"] = {
        str(key): decode_value(value) for key, value in extra_record.items()
    }
    return StackConfig(**values)


def _stack_json_schema(work_dir: Path) -> str | None:
    """Return the ``schema`` recorded in ``stack.json``, or ``None``."""
    from faninsar.stack.identity import read_stack_identity_lenient

    document = read_stack_identity_lenient(work_dir)
    if document is None:
        return None
    schema = document.get("schema")
    return None if schema is None else str(schema)


class _RecoveredOpen:
    """Internal carrier for a tolerant-``open`` result (PROPOSAL-0069)."""

    __slots__ = ("_report", "_stack")

    def __init__(self, stack: Stack, report: object) -> None:
        self._stack = stack
        self._report = report


def _recover_document(
    root: Path,
    document: dict[str, object],
    runtime: dict[str, Any],
    cls: type[Stack],
) -> _RecoveredOpen:
    """Build a degraded-but-usable Stack from a drifted ``stack.json``.

    Each section is decoded independently: decodable science fields are
    recovered, unrecoverable ones are left at their defaults, and the
    planned networks fall back to whatever the committed products imply.
    The returned Stack never has ``stack.json`` rewritten — persistence is
    only through :meth:`Stack.repair`.
    """
    from faninsar import Pairs
    from faninsar.stack.catalog import SceneCatalog
    from faninsar.stack.identity import decode_value
    from faninsar.stack.repair import rescan

    report = rescan(root)
    mission = document.get("mission")
    if mission:
        recorded = _mission_class(str(mission))
        stack_cls = cls if cls is not Stack else recorded
    else:
        stack_cls = cls

    science = dict(report.science_recovered)
    science["work_dir"] = root
    science.update({n: v for n, v in runtime.items() if n != "scene_provider"})
    science["extra"] = {
        key: decode_value(value)
        for key, value in (document.get("science_extra") or {}).items()
    }
    config = StackConfig(**science)

    inputs = document.get("inputs", {})
    sources = inputs.get("sources") if isinstance(inputs, dict) else None
    paths: list[Path] = []
    if isinstance(sources, dict):
        for date in sorted(sources):
            paths.extend(
                Path(str(entry["path"]))
                for entry in sources[date]
                if isinstance(entry, dict) and "path" in entry
            )
    if not paths:
        try:
            from faninsar.io.storage.product import discover_products
            from faninsar.io.storage.scene_store import SCENE_KIND

            paths = [
                product.path
                for product in discover_products(root / "coreg", kind=SCENE_KIND)
            ]
        except InvalidProcessingStateError:
            paths = []

    catalog = SceneCatalog.from_paths(paths)
    reference = document.get("reference") or report.inferred_reference
    if reference is None:
        dates = sorted(catalog.paths)
        reference = dates[0] if dates else ""
    stack = stack_cls(
        catalog=catalog,
        config=config,
        pairs=Pairs.from_names(document.get("pairs") or report.inferred_pairs),
        misreg_pairs=Pairs.from_names(
            document.get("misreg_pairs") or report.inferred_misreg_pairs
        ),
        reference=str(reference),
    )
    stack.scene_provider = (
        runtime.get("scene_provider") or stack_cls._default_scene_provider()
    )
    stack._restore_local_inputs()
    stack._prepared = True
    stack._refresh_products()
    return _RecoveredOpen(stack, report)


def _check_input(entry: object) -> Path:
    """Stat-check one recorded Stack input and return its path.

    The recorded size must match; the file is never re-hashed.

    Raises
    ------
    InvalidProcessingStateError
        If the input is missing or its size changed.

    """
    if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
        reject_invalid_state("stack.json input record is invalid")
    path = Path(str(entry["path"]))
    if not path.exists():
        message = (
            f"Stack input is missing: {path}; restore it or rebuild the work directory"
        )
        reject_invalid_state(message)
    recorded = entry.get("size")
    if isinstance(recorded, int) and path.stat().st_size != recorded:
        message = (
            f"Stack input changed on disk: {path} recorded {recorded} bytes, "
            f"found {path.stat().st_size}"
        )
        reject_invalid_state(message)
    return path


def _mission_class(mission: str) -> type[Stack]:
    """Return the Stack subclass recorded as the Stack mission.

    Raises
    ------
    InvalidProcessingStateError
        If the mission name does not name a known Stack subclass.

    """
    if mission == "Stack":
        return _RecoveredStack
    from faninsar.missions.base import get_mission_stack

    try:
        return get_mission_stack(mission)
    except KeyError:
        message = (
            f"stack.json mission {mission!r} is not a known Stack subclass; rebuild "
            "this work directory with the FanInSAR version that created it"
        )
        return reject(message, InvalidProcessingStateError, logger=logger)


class _RecoveredStack(Stack):
    """Local inspection of legacy base identities, without a source adapter."""

    def _prepare_inputs(self, _context: PreparationContext) -> PreparedInputs:
        reject_invalid_state(
            "legacy Stack identity has no mission source recipe; "
            "reconstruct through a concrete mission"
        )


def _merged_ifg_origins(
    window: tuple[int, int, int, int], az_l: int, rg_l: int, *, geo: bool
) -> tuple[int, int, tuple[int, int]]:
    """Placement of the merged-IFG first look block on its look canvas.

    The canvas transform carries the look-grid pitch with the base origin, so
    the recorded row/col_origin is the base canvas origin (0 for the geo
    global fine grid) and look_origin is the first full look block index.
    ifg_sample_placement adds them once; persisting the block's native
    offset in row/col_origin as well would double-count it.
    """
    first_i = (int(window[0]) + az_l - 1) // az_l
    first_j = (int(window[2]) + rg_l - 1) // rg_l
    look_origin = (int(first_i), int(first_j))
    if geo:
        return 0, 0, look_origin
    return int(first_i * az_l), int(first_j * rg_l), look_origin
