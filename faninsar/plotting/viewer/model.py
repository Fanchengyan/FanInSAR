"""Selection and scientific display state shared by dataset viewers."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from typing import Any, Literal

import numpy as np

from faninsar.core.variable_role import VariableRole, validate_variable_role
from faninsar.logging import setup_logger
from faninsar.processing.errors import InvalidProcessingStateError

logger = setup_logger(__name__)

Projection = Literal["amplitude", "phase", "real", "imag"]


def _title_observation(value: object) -> str:
    """Format date labels without exposing technical identifiers."""
    if isinstance(value, np.datetime64):
        return np.datetime_as_string(value, unit="D")
    text = str(value)
    dates = re.findall(r"(?<!\d)(\d{4})-?(\d{2})-?(\d{2})(?!\d)", text)
    if dates:
        return " to ".join("-".join(parts) for parts in dates)
    return text


def _title_variable(value: object, *, interferogram: bool = False) -> str:
    """Make a variable name readable while retaining common acronyms."""
    name = str(value)
    if name == "complex" and interferogram:
        return "Interferogram"
    acronyms = {"slc": "SLC", "los": "LOS", "ifg": "IFG", "dem": "DEM"}
    words = [acronyms.get(word.lower(), word) for word in name.split("_")]
    if words and words[0] not in acronyms.values():
        words[0] = words[0][:1].upper() + words[0][1:]
    return " ".join(words)


def _optional_support(array: Any, dataset: Any) -> Any:
    """Find optional boolean support on the array or its Dataset."""
    from faninsar.core.xarray_support import SUPPORT_REFERENCE
    from faninsar.interferograms.readers._indexed import InSARDataArray

    if array.name == "valid_region":
        return None
    if array.name == "valid_mask":
        return getattr(array, "_faninsar_support", None)
    reference = array.attrs.get(SUPPORT_REFERENCE)
    if reference is not None:
        if reference == "":
            return None
        if not isinstance(reference, str) or reference not in dataset:
            message = "valid mask reference must name an existing coordinate"
            logger.error("%s", message)
            raise ValueError(message)
        support = dataset[reference]
        if reference not in dataset.coords or support.dtype.kind != "b":
            message = "valid mask reference must name a boolean coordinate"
            logger.error("%s", message)
            raise ValueError(message)
        return support
    if isinstance(array, InSARDataArray):
        managed_support = getattr(array, "_faninsar_support", None)
        if managed_support is not None:
            return managed_support
    support = None
    if "valid_region" in dataset.coords:
        candidate = dataset.coords["valid_region"]
        if set(candidate.dims).issubset(array.dims):
            support = candidate
    if support is None and "valid_mask" in dataset:
        candidate = dataset["valid_mask"]
        from faninsar.core.dataset_reductions import _is_reduced_mask

        if set(candidate.dims).issubset(array.dims) and not (
            candidate.dtype.kind != "b" and _is_reduced_mask(dataset, "valid_mask")
        ):
            support = candidate
    if support is not None and support.dtype.kind != "b":
        message = "valid_mask must have boolean dtype"
        logger.error("%s", message)
        raise ValueError(message)
    return support


def _display_role(array: Any) -> VariableRole | None:
    """Resolve native declarations and the narrow external display heuristic."""
    import xarray as xr

    if type(array) is not xr.DataArray:
        return getattr(array, "role", None)
    declared = array.attrs.get("faninsar:role")
    if declared is not None:
        return validate_variable_role(array, declared)
    if (
        "faninsar:role" not in array.attrs
        and array.name == "wrapped_phase"
        and array.dtype.kind == "f"
        and array.attrs.get("units") in {"rad", "radian", "radians"}
    ):
        return VariableRole.CIRCULAR_PHASE
    return None


@dataclass(frozen=True, slots=True)
class Frame:
    """A selected, supported preview and its scientific display metadata."""

    values: np.ndarray
    valid_mask: np.ndarray
    extent: tuple[float, float, float, float] | None
    crs: str | None
    transform: tuple[float, float, float, float, float, float] | None
    variable: str
    role: VariableRole | None
    units: str | None
    observation_axis: str | None
    observation: object | None
    burst: object | None
    title: str
    vmin: float
    vmax: float
    reference_markers: tuple[np.ndarray, np.ndarray, np.ndarray] | None
    sampled: bool
    clipped_low: bool = False
    clipped_high: bool = False
    reference_status: str | None = None
    component: Literal["amplitude", "phase", "real", "imag"] | None = None


class FrameModel:
    """Own selection, reference and scale state for one scientific leaf."""

    def __init__(
        self,
        dataset: Any,
        *,
        variable: str | None = None,
        ref_points: object = "inherit",
        component: Literal[
            "amplitude_phase", "iq", "amplitude", "phase", "real", "imag"
        ]
        | None = None,
        full_resolution: bool = False,
        _defer_render: bool = False,
        _frame_coord: str | None = None,
    ) -> None:
        """Initialize selection, reference and scale state."""
        from faninsar.data.reference import resolve_ref_points_argument

        looks = getattr(dataset, "_faninsar_look_leaves", None)
        if looks is not None:
            if len(looks) > 1:
                message = "select one looks grid before opening the viewer"
                logger.error("%s", message)
                raise ValueError(message)
            if len(looks) == 1:
                dataset = dataset.sel(looks=next(iter(looks)))
        if "bursts" in dataset.dims:
            from faninsar.interferograms.readers._indexed import (
                _has_scientific_capability,
                _ProductDataset,
            )

            merge = getattr(type(dataset), "merge_bursts", None)
            if (
                isinstance(dataset, _ProductDataset)
                and callable(merge)
                and _has_scientific_capability(dataset, "merge_bursts")
            ):
                names = tuple(dataset.data_vars)
                dataset = merge(dataset)[list(names)]
        self.dataset = dataset
        self._frame_coord = _frame_coord
        self.full_resolution = bool(full_resolution)
        if component not in (
            None,
            "amplitude_phase",
            "iq",
            "amplitude",
            "phase",
            "real",
            "imag",
        ):
            logger.error("invalid complex component %r", component)
            msg = "unsupported complex component"
            raise ValueError(msg)
        self.component = component
        self.session = getattr(dataset, "_faninsar_session", None)
        source = getattr(dataset, "_faninsar_source", None)
        if self.session is None and source is not None:
            candidate = getattr(source, "_stack", None)
            if hasattr(candidate, "ref_points") and hasattr(candidate, "ref_policy"):
                self.session = candidate
        self.points, self.reference_policy = resolve_ref_points_argument(
            ref_points,
            getattr(self.session, "ref_points", None),
            getattr(self.session, "ref_policy", "common"),
        )
        self.reference_enabled = self.points is not None
        self.variables = tuple(
            str(name)
            for name, arr in dataset.data_vars.items()
            if "y" in arr.dims and "x" in arr.dims
        )
        self.variable = variable or self._default_variable()
        self.observation_axis: str | None = None
        self.observation_labels: tuple[object, ...] = ()
        self.observation_index: int | None = None
        self._availability: tuple[bool, ...] = ()
        self.observation: object | None = None
        self.burst_labels = self._labels("bursts")
        self.burst: object | None = self.burst_labels[0] if self.burst_labels else None
        self.scale_mode: Literal["locked", "per_frame"] = "locked"
        self._limits: dict[str, tuple[float, float]] = {}
        self._manual_limits: dict[str, tuple[float, float]] = {}
        self._component_limits: dict[tuple[str, str], tuple[float, float]] = {}
        self._component_modes: dict[
            tuple[str, str], Literal["locked", "per_frame"]
        ] = {}
        self._complex_cache: (
            tuple[object, np.ndarray, np.ndarray, object, str | None] | None
        ) = None
        self.frames: tuple[Frame, ...] = ()
        self.current: Frame | None = None
        self.error: str | None = None
        self._last_subset: dict[str, np.ndarray] = {}
        self._reference_status: str | None = None
        if self.variable:
            self._select_variable(self.variable)
            if not _defer_render:
                try:
                    self._render()
                except ValueError as error:
                    self.error = str(error)
        else:
            self.error = "No eligible spatial raster with y and x dimensions"

    def close(self) -> None:
        """Release the cached selected buffer and display frames."""
        self._complex_cache = None
        self.frames = ()
        self.current = None

    def _labels(self, axis: str) -> tuple[object, ...]:
        if axis not in self.dataset.coords:
            return ()
        return tuple(np.atleast_1d(self.dataset.coords[axis].values))

    def _default_variable(self) -> str:
        family = type(self.dataset).__name__.lower()
        preferred = (
            ("los_displacement", "cumulative_phase")
            if "timeseries" in family
            else (("wrapped_phase",) if "interferogram" in family else ("phase",))
        )
        for name in dict.fromkeys((*preferred, *self.variables)):
            if name not in self.variables:
                continue
            if getattr(self.dataset, "_faninsar_source", None) is not None:
                try:
                    if not np.any(self.dataset.available(name).values):
                        continue
                except (
                    KeyError,
                    ValueError,
                    AttributeError,
                    InvalidProcessingStateError,
                ):
                    pass
            return name
        return ""

    def _select_variable(self, name: str) -> None:
        if name not in self.variables:
            logger.error("Unknown gridded variable: %s", name)
            msg = f"Unknown gridded variable: {name}"
            logger.error("%s", msg)
            raise ValueError(msg)
        old_axis, old_observation = self.observation_axis, self.observation
        self.variable = name
        arr = self.dataset[name]
        frame_coord = self._frame_coord
        frame_dim = self.dataset.coords[frame_coord].dims[0] if frame_coord else None
        self.observation_axis = (
            (frame_dim if frame_dim in arr.dims else None)
            if frame_coord
            else next((axis for axis in ("dates", "pairs") if axis in arr.dims), None)
        )
        self.observation_labels = (
            self._labels(frame_coord or self.observation_axis)
            if self.observation_axis
            else ()
        )
        self.observation_index = 0 if self.observation_labels else None
        if old_axis == self.observation_axis and old_observation is not None:
            for index, label in enumerate(self.observation_labels):
                if label == old_observation:
                    self.observation_index = index
                    break
        self._select_available()
        self.observation = (
            self.observation_labels[self.observation_index]
            if self.observation_index is not None
            else None
        )

    def _select_available(self) -> None:
        self._availability = (True,) * len(self.observation_labels)
        if self.observation_index is None or not hasattr(self.dataset, "available"):
            return
        try:
            available = self.dataset.available(self.variable)
            if "bursts" in available.dims and self.burst is not None:
                available = available.sel(bursts=self.burst)
            values = np.asarray(available.values, dtype=bool).reshape(-1)
        except (KeyError, ValueError, AttributeError, InvalidProcessingStateError):
            return
        if len(values) == len(self.observation_labels):
            self._availability = tuple(bool(value) for value in values)
        if (
            len(values) == len(self.observation_labels)
            and not values[self.observation_index]
        ):
            self.observation_index = next(
                (i for i, valid in enumerate(values) if valid), None
            )

    def set_variable(self, name: str) -> Frame | None:
        """Select one variable and return its current frame.

        Parameters
        ----------
        name : str
            Name of the gridded variable.

        Returns
        -------
        Frame or None
            Updated frame, or None when no frame is available.

        Raises
        ------
        ValueError
            If the variable is unavailable or cannot be displayed.

        """
        self._complex_cache = None
        self._select_variable(name)
        return self._render()

    def set_display_selection(
        self,
        name: str,
        component: Literal[
            "amplitude_phase", "iq", "amplitude", "phase", "real", "imag"
        ]
        | None,
    ) -> Frame | None:
        """Select a variable and projection together with a single frame read.

        Parameters
        ----------
        name : str
            Name of the gridded variable.
        component : str or None
            Complex projection, or None for the automatic display.

        Returns
        -------
        Frame or None
            Updated frame, or None when no frame is available.

        """
        if name == self.variable:
            return self.set_component(component)
        self.component = component
        return self.set_variable(name)

    def set_observation_index(self, index: int) -> Frame | None:
        """Select one observation by position, preserving duplicate labels.

        Parameters
        ----------
        index : int
            Zero-based position; duplicate labels remain distinct.

        Returns
        -------
        Frame or None
            Updated frame, or None when no frame is available.

        Raises
        ------
        IndexError
            If the position is outside the observation inventory.

        """
        if not 0 <= index < len(self.observation_labels):
            msg = "observation index is out of range"
            logger.error("%s: %s (count %s)", msg, index, len(self.observation_labels))
            raise IndexError(msg)
        self._complex_cache = None
        self.observation_index = index
        self.observation = self.observation_labels[index]
        return self._render()

    def set_observation(self, label: object) -> Frame | None:
        """Select a unique observation label.

        Parameters
        ----------
        label : object
            Unique observation label.

        Returns
        -------
        Frame or None
            Updated frame, or None when no frame is available.

        Raises
        ------
        ValueError
            If the label is absent or ambiguous.

        """
        matches = [
            i for i, value in enumerate(self.observation_labels) if value == label
        ]
        if len(matches) != 1:
            msg = "observation label is missing or ambiguous; use its index"
            logger.error("%s", msg)
            raise ValueError(msg)
        return self.set_observation_index(matches[0])

    def set_burst(self, label: object) -> Frame | None:
        """Select the current burst.

        Parameters
        ----------
        label : object
            Available burst label.

        Returns
        -------
        Frame or None
            Updated frame, or None when no frame is available.

        Raises
        ------
        ValueError
            If the burst label is unknown.

        """
        if label not in self.burst_labels:
            msg = "unknown burst"
            logger.error("%s", msg)
            raise ValueError(msg)
        self._complex_cache = None
        self.burst = label
        self._select_available()
        self.observation = (
            self.observation_labels[self.observation_index]
            if self.observation_index is not None
            else None
        )
        return self._render()

    def set_full_resolution(self, value: bool) -> Frame | None:
        """Choose explicit full-resolution reads or a bounded preview.

        Parameters
        ----------
        value : bool
            Whether to read all selected pixels.

        Returns
        -------
        Frame or None
            Updated frame, or None when no frame is available.

        """
        self._complex_cache = None
        self.full_resolution = bool(value)
        return self._render()

    def set_component(
        self,
        component: Literal[
            "amplitude_phase", "iq", "amplitude", "phase", "real", "imag"
        ]
        | None,
    ) -> Frame | None:
        """Set the explicit complex projection for the current variable.

        Parameters
        ----------
        component : str or None
            One of "amplitude_phase", "iq", "amplitude", "phase", "real",
            or "imag". None selects the amplitude-phase pair.

        Returns
        -------
        Frame or None
            Updated frame, or None when no frame is available.

        Raises
        ------
        ValueError
            If the projection is unsupported.

        """
        if component not in (
            None,
            "amplitude_phase",
            "iq",
            "amplitude",
            "phase",
            "real",
            "imag",
        ):
            logger.error("invalid complex component %r", component)
            msg = "unsupported complex component"
            raise ValueError(msg)
        self.component = component
        return self._render()

    def set_reference_policy(
        self, policy: Literal["common", "per_image"]
    ) -> Frame | None:
        """Set a session-local reference subset policy.

        Parameters
        ----------
        policy : {"common", "per_image"}
            Reference subset policy.

        Returns
        -------
        Frame or None
            Updated frame, or None when no frame is available.

        Raises
        ------
        ValueError
            If the policy is unsupported.

        """
        if policy not in ("common", "per_image"):
            msg = "reference policy must be common or per_image"
            logger.error("%s", msg)
            raise ValueError(msg)
        self._complex_cache = None
        self.reference_policy = policy
        return self._render()

    def set_scale_mode(
        self,
        mode: Literal["locked", "per_frame"],
        *,
        component: Projection | None = None,
    ) -> Frame | None:
        """Select locked or per-frame scaling.

        Parameters
        ----------
        mode : {"locked", "per_frame"}
            Display scale policy.
        component : str or None, optional
            Projection to update; defaults to the first visible projection.

        Returns
        -------
        Frame or None
            Updated frame, or None when no frame is available.

        Raises
        ------
        ValueError
            If the scale mode is unsupported.

        """
        if mode not in ("locked", "per_frame"):
            msg = "scale mode must be locked or per_frame"
            logger.error("%s", msg)
            raise ValueError(msg)
        key = self._component_key(component)
        if key is None:
            self.scale_mode = mode
        else:
            self._component_modes[(self.variable, key)] = mode
        return self._render()

    def scale_mode_for(
        self, component: Projection | None = None
    ) -> Literal["locked", "per_frame"]:
        """Return the saved scale mode for a projection.

        Parameters
        ----------
        component : {"amplitude", "phase", "real", "imag"} or None
            Projection to query, defaulting to the first visible frame.

        Returns
        -------
        {"locked", "per_frame"}
            Saved scale mode; I and Q share the same mode.

        """
        key = self._component_key(component)
        return (
            self._component_modes.get((self.variable, key), "locked")
            if key
            else self.scale_mode
        )

    def _component_key(self, component: str | None) -> str | None:
        if component is None and self.current is not None:
            component = self.current.component
        return "iq" if component in {"real", "imag", "iq"} else component

    def set_limits(
        self,
        vmin: float | None,
        vmax: float | None,
        *,
        component: Projection | None = None,
    ) -> Frame | None:
        """Set explicit display limits.

        Parameters
        ----------
        vmin, vmax : float
            Finite, strictly increasing display limits.
        component : str or None, optional
            Projection to update; defaults to the first visible projection.

        Returns
        -------
        Frame or None
            Updated frame, or None when no frame is available.

        Raises
        ------
        ValueError
            If the limits are missing, nonfinite, or not increasing.

        """
        if (
            vmin is None
            or vmax is None
            or not np.isfinite(vmin)
            or not np.isfinite(vmax)
            or vmin >= vmax
        ):
            msg = "provide increasing finite display limits"
            logger.error("%s", msg)
            raise ValueError(msg)
        key = self._component_key(component)
        if key is None:
            self._manual_limits[self.variable] = (float(vmin), float(vmax))
        else:
            if key == "iq":
                bound = max(abs(float(vmin)), abs(float(vmax)))
                vmin, vmax = -bound, bound
            self._component_limits[(self.variable, key)] = (float(vmin), float(vmax))
        return self._render()

    def reset_limits(self, *, component: Projection | None = None) -> Frame | None:
        """Reset the current variable's automatic scale.

        Parameters
        ----------
        component : str or None, optional
            Projection to reset; defaults to the first visible projection.

        Returns
        -------
        Frame or None
            Updated frame, or None when no frame is available.

        """
        key = self._component_key(component)
        if key is None:
            self._manual_limits.pop(self.variable, None)
            self._limits.pop(self.variable, None)
        else:
            self._component_limits.pop((self.variable, key), None)
            self._limits.pop(f"{self.variable}:{key}", None)
        return self._render()

    @staticmethod
    def _view_transform(dataset: Any, frame: Any, transform: Any) -> Any:
        """Translate a source affine onto a selected view's first pixel."""
        if transform is None or frame is not None:
            return transform
        if not all(
            axis in dataset.coords and dataset.sizes.get(axis, 0) for axis in ("y", "x")
        ):
            return transform
        from affine import Affine

        affine = Affine(*transform[:6])
        x = float(dataset.coords["x"].values[0])
        y = float(dataset.coords["y"].values[0])
        if affine.b == 0 and affine.d == 0:
            col, row = (~affine) * (x, y)
            col, row = col - 0.5, row - 0.5
        else:
            col, row = x, y
        sx = sy = 1.0
        if dataset.sizes["x"] > 1:
            next_x = float(dataset.coords["x"].values[1])
            sx = (
                (next_x - x) / affine.a
                if affine.b == 0 and affine.d == 0
                else next_x - x
            )
        if dataset.sizes["y"] > 1:
            next_y = float(dataset.coords["y"].values[1])
            sy = (
                (next_y - y) / affine.e
                if affine.b == 0 and affine.d == 0
                else next_y - y
            )
        return tuple(
            affine
            * Affine.translation(col + (1 - sx) / 2, row + (1 - sy) / 2)
            * Affine.scale(sx, sy)
        )[:6]

    @staticmethod
    def _radar_source_origin(source: Any, frame: Any) -> tuple[int, int]:
        """Recover the common frame origin from qualified product layers."""
        from faninsar.stack.reference import origin_from_layer

        origins = set()
        for observations in getattr(source, "_sources", {}).values():
            for observation in observations.values():
                if observation is None:
                    continue
                layer = observation.layer or observation.base
                if layer is None:
                    continue
                row, col = origin_from_layer(layer)
                unit_row, unit_col = observation.origin
                range_looks, azimuth_looks = frame.multilook
                origins.add(
                    (row - unit_row * azimuth_looks, col - unit_col * range_looks)
                )
        if len(origins) != 1:
            msg = "radar source does not provide one consistent authoritative origin"
            logger.error("%s", msg)
            raise ValueError(msg)
        return origins.pop()

    def _timeseries_radar_frame(self, full_view: Any) -> Any:
        """Resolve exactly one live source grid matching a radar time series."""
        grid_id = full_view.attrs.get("grid_identity")
        if (
            full_view.attrs.get("domain") != "radar"
            or not grid_id
            or self.session is None
        ):
            msg = "radar reference needs a bound Stack and authoritative grid identity"
            logger.error("%s", msg)
            raise ValueError(msg)
        inventory = self.session.interferograms.default
        looks = inventory.available_looks
        matches = []
        for look in looks:
            leaf = inventory.sel(looks=look)
            source = getattr(leaf, "_faninsar_source", None)
            frame = getattr(source, "_frame", None)
            if (
                frame is None
                or frame.domain != "radar"
                or frame.grid_identity != grid_id
            ):
                continue
            physical = frame.pixel_coords()
            if all(
                axis in full_view.coords
                and np.isin(full_view.coords[axis].values, physical[axis]).all()
                for axis in ("y", "x")
            ):
                matches.append((frame, source))
        if len(matches) != 1:
            msg = "radar time-series grid does not uniquely match a Stack looks grid"
            logger.error("%s", msg)
            raise ValueError(msg)
        frame, source = matches[0]
        return frame, self._radar_source_origin(source, frame)

    def _reference(
        self, original: Any, values: np.ndarray, role: VariableRole | None
    ) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Sample authoritative pixels and apply a temporary linear datum."""
        from faninsar.data.reference import (
            coordinates_in_crs,
            map_geographic_points,
            select_valid_subsets,
        )
        from faninsar.plotting.viewer.accessor import trusted_full_view

        full_view = trusted_full_view(self.dataset)
        source = getattr(full_view, "_faninsar_source", None)
        frame = getattr(source, "_frame", None)
        radar_origin = None
        if frame is None and full_view.attrs.get("domain") == "radar":
            frame, radar_origin = self._timeseries_radar_frame(full_view)
        elif frame is not None and frame.domain == "radar":
            radar_origin = self._radar_source_origin(source, frame)
        if full_view is not self.dataset and self.variable in full_view.data_vars:
            original = full_view[self.variable]
            for coord_name, label in getattr(self, "_panel_coordinates", {}).items():
                if coord_name == "looks" or coord_name not in full_view.coords:
                    continue
                coord = full_view.coords[coord_name]
                if coord.ndim != 1 or coord.dims[0] not in original.dims:
                    continue
                matches = np.flatnonzero(np.asarray(coord.values) == label)
                if len(matches) != 1:
                    msg = f"reference coordinate {coord_name!r} is missing or ambiguous"
                    logger.error("%s", msg)
                    raise ValueError(msg)
                original = original.isel({coord.dims[0]: int(matches[0])})
            if self.observation_axis and self.observation_axis in original.dims:
                original = original.sel(
                    {self.observation_axis: list(self.observation_labels)}
                )
            for axis in ("dates", "pairs", "bursts"):
                if axis in original.dims and axis not in self.dataset.dims:
                    if axis not in self.dataset.coords:
                        msg = (
                            f"selected {axis} identity is unavailable "
                            "for reference sampling"
                        )
                        logger.error("%s", msg)
                        raise ValueError(msg)
                    original = original.sel(
                        {axis: self.dataset.coords[axis].values[()]}
                    )
        transform = getattr(frame, "transform", None) or full_view.attrs.get(
            "transform"
        )
        transform = self._view_transform(full_view, frame, transform)
        crs = getattr(frame, "crs", None) or full_view.attrs.get("crs")
        shape = getattr(frame, "shape", (original.sizes["y"], original.sizes["x"]))
        if crs is not None and transform is not None:
            mapping = map_geographic_points(
                self.points, transform=transform, shape=shape, crs=crs
            )
            marker_x, marker_y = coordinates_in_crs(self.points, crs)
        else:
            mapper = getattr(self.session, "map_reference_points_to_radar", None)
            if mapper is None or frame is None:
                msg = (
                    "reference mapping requires authoritative geographic "
                    "or radar geometry"
                )
                logger.error("%s", msg)
                raise ValueError(msg)
            mapping = mapper(
                self.points, origin=radar_origin, looks=frame.multilook, shape=shape
            )
            marker_x, marker_y = mapping.col_frac, mapping.row_frac
        # Translate full-grid indices to positions in the selected view. A crop
        # cannot silently substitute a different datum if source data is absent.
        if frame is not None:
            full = frame.pixel_coords()
            local_y = np.asarray(original.coords["y"].values)
            local_x = np.asarray(original.coords["x"].values)
            lookup_y = {value: index for index, value in enumerate(local_y)}
            lookup_x = {value: index for index, value in enumerate(local_x)}
            rows = [
                lookup_y.get(full["y"][r]) if ok else None
                for r, ok in zip(mapping.rows, mapping.mapped, strict=True)
            ]
            cols = [
                lookup_x.get(full["x"][c]) if ok else None
                for c, ok in zip(mapping.cols, mapping.mapped, strict=True)
            ]
        else:
            rows = [
                int(r) if ok else None
                for r, ok in zip(mapping.rows, mapping.mapped, strict=True)
            ]
            cols = [
                int(c) if ok else None
                for c, ok in zip(mapping.cols, mapping.mapped, strict=True)
            ]
        if any(
            ok and (r is None or c is None)
            for r, c, ok in zip(rows, cols, mapping.mapped, strict=True)
        ):
            msg = (
                "reference point lies outside selected crop; "
                "uncropped source is unavailable"
            )
            logger.error("%s", msg)
            raise ValueError(msg)
        linear = role in {
            VariableRole.LINEAR_PHASE,
            VariableRole.CUMULATIVE_PHASE,
            VariableRole.DISPLACEMENT,
        }
        indices = (
            (i for i, available in enumerate(self._availability) if available)
            if linear and self.reference_policy == "common" and self.observation_axis
            else [self.observation_index]
        )
        samples = {}
        for index in indices:
            arr = original
            support = _optional_support(original, full_view)
            if self.observation_axis and index is not None:
                arr = arr.isel({self.observation_axis: index})
                if support is not None and self.observation_axis in support.dims:
                    support = support.isel({self.observation_axis: index})
            if "bursts" in arr.dims and self.burst is not None:
                arr = arr.sel(bursts=self.burst)
                if support is not None and "bursts" in support.dims:
                    support = support.sel(bursts=self.burst)
            if support is not None:
                support = support.broadcast_like(arr).transpose(*arr.dims)
            sample = np.full(len(rows), np.nan)
            for i, (row, col) in enumerate(zip(rows, cols, strict=True)):
                if row is None or col is None:
                    continue
                value = np.asarray(arr.isel(y=row, x=col).values).item()
                good = np.isfinite(value)
                if support is not None:
                    good = good and bool(
                        np.asarray(support.isel(y=row, x=col).values).item()
                    )
                if good:
                    sample[i] = np.real(value)
            samples[str(index)] = sample
        current = samples[str(self.observation_index)]
        valid = np.isfinite(current)
        if linear:
            selected = select_valid_subsets(
                {key: np.isfinite(sample) for key, sample in samples.items()},
                self.reference_policy,
            )
            subset = selected[str(self.observation_index)]
            changed = False
            if self.reference_policy == "per_image":
                previous = self._last_subset.get(self.variable)
                changed = previous is not None and not np.array_equal(previous, subset)
                if changed:
                    logger.warning("Reference-point per-image valid subset changed")
                self._last_subset[self.variable] = subset.copy()
            count = int(np.count_nonzero(subset))
            self._reference_status = (
                f"{self.reference_policy} reference: {count} valid, "
                f"{len(subset) - count} excluded"
            )
            if changed:
                self._reference_status += "; subset changed"
            offset = float(np.mean(current[subset]))
            values = values - offset
        if not linear:
            count = int(np.count_nonzero(valid))
            self._reference_status = (
                f"reference markers: {count} valid, {len(valid) - count} excluded"
            )
        return values, (np.asarray(marker_x), np.asarray(marker_y), valid)

    def _render(self) -> Frame | None:
        self.current = None
        self.frames = ()
        self.error = None
        self._reference_status = None
        if not self.variable or (
            self.observation_axis and self.observation_index is None
        ):
            return None
        if (
            self.observation_index is not None
            and self._availability
            and not self._availability[self.observation_index]
        ):
            self.error = "No data is available for this observation"
            return None
        original = self.dataset[self.variable]
        role = _display_role(original)
        support = _optional_support(original, self.dataset)
        arr = original
        if self.observation_axis:
            arr = arr.isel({self.observation_axis: self.observation_index})
            if support is not None and self.observation_axis in support.dims:
                support = support.isel({self.observation_axis: self.observation_index})
        if "bursts" in arr.dims and self.burst is not None:
            arr = arr.sel(bursts=self.burst)
            if support is not None and "bursts" in support.dims:
                support = support.sel(bursts=self.burst)
        if set(arr.dims) != {"y", "x"}:
            msg = "select a single grid and burst before plotting"
            logger.error("%s", msg)
            raise ValueError(msg)
        arr = arr.transpose("y", "x")
        if support is not None:
            if not set(support.dims).issubset(arr.dims):
                message = (
                    "valid_mask dimensions must be a subset of the raster dimensions"
                )
                logger.error("%s", message)
                raise ValueError(message)
            import xarray as xr

            _, support = xr.align(arr, support, join="exact", copy=False)
            support = support.broadcast_like(arr).transpose("y", "x")
        is_complex = np.issubdtype(arr.dtype, np.complexfloating)
        height, width = arr.sizes["y"], arr.sizes["x"]
        if height == 0 or width == 0:
            self.error = "No data is available for this spatial selection"
            return None
        step = max(
            1,
            int(np.ceil(np.sqrt(height * width / 1048576))),
            (height + 1048575) // 1048576,
            (width + 1048575) // 1048576,
        )
        while ((height + step - 1) // step) * ((width + step - 1) // step) > 1048576:
            step += 1
        if self.full_resolution:
            step = 1
        rows = np.arange(0, height, step)
        cols = np.arange(0, width, step)
        categorical = arr.dtype.kind in "biu" or role in {
            VariableRole.LABELS,
            VariableRole.MASK,
        }
        value_dtype = (
            arr.dtype if categorical else np.result_type(arr.dtype, np.float32)
        )
        cache_key = (
            self.variable,
            self.observation_index,
            self.burst,
            self.full_resolution,
            self.reference_policy,
            self.reference_enabled,
        )
        cache_values = is_complex or getattr(self, "_comparison_cache_enabled", False)
        cached = self._complex_cache if cache_values else None
        if cached is not None and cached[0] == cache_key:
            _, values, valid, markers, self._reference_status = cached
        else:
            overview = None
            if not self.full_resolution and step > 1:
                from faninsar.plotting.viewer.overview import read_qualified_preview

                overview = read_qualified_preview(
                    self.dataset,
                    self.variable,
                    observation_axis=self.observation_axis,
                    observation_index=self.observation_index,
                    burst=self.burst,
                    height=height,
                    width=width,
                    step=step,
                    full_resolution=self.full_resolution,
                )
            if overview is not None:
                values = np.asarray(overview.values)
                valid = np.asarray(overview.valid_mask, dtype=bool)
                if (
                    values.shape != (len(rows), len(cols))
                    or valid.shape != values.shape
                ):
                    msg = "qualified overview shape does not match preview geometry"
                    logger.error("%s", msg)
                    raise ValueError(msg)
                valid = valid & np.isfinite(values)
                if not categorical:
                    values = np.where(valid, values, np.nan)
            else:
                values = np.empty((len(rows), len(cols)), dtype=value_dtype)
                valid = np.zeros(values.shape, dtype=bool)
                # One source window is computed at a time. A nearest preview never
                # averages angular or categorical data.
                for row_block in np.unique(rows // 512):
                    row0 = int(row_block) * 512
                    row_positions = np.arange(
                        np.searchsorted(rows, row0), np.searchsorted(rows, row0 + 512)
                    )
                    if not row_positions.size:
                        continue
                    for col_block in np.unique(cols // 512):
                        col0 = int(col_block) * 512
                        col_positions = np.arange(
                            np.searchsorted(cols, col0),
                            np.searchsorted(cols, col0 + 512),
                        )
                        if not col_positions.size:
                            continue
                        window = {
                            "y": slice(row0, min(row0 + 512, height)),
                            "x": slice(col0, min(col0 + 512, width)),
                        }
                        block = np.asarray(arr.isel(window).values)
                        local_rows = rows[row_positions] - row0
                        local_cols = cols[col_positions] - col0
                        sampled = block[np.ix_(local_rows, local_cols)]
                        block_valid = np.isfinite(sampled)
                        if support is not None:
                            mask = np.asarray(support.isel(window).values, dtype=bool)
                            block_valid &= mask[np.ix_(local_rows, local_cols)]
                        target = np.ix_(row_positions, col_positions)
                        valid[target] = block_valid
                        values[target] = (
                            sampled
                            if categorical
                            else np.where(block_valid, sampled, np.nan)
                        )
            markers = None
            if (
                self.reference_enabled
                and "scene" not in type(self.dataset).__name__.lower()
            ):
                try:
                    values, markers = self._reference(
                        original, values, None if is_complex else role
                    )
                except ValueError as error:
                    self.error = str(error)
                    raise
            if cache_values:
                self._complex_cache = (
                    cache_key,
                    values,
                    valid,
                    markers,
                    self._reference_status,
                )
        source = getattr(self.dataset, "_faninsar_source", None)
        frame = getattr(source, "_frame", None)
        crs = getattr(frame, "crs", None) or self.dataset.attrs.get("crs")
        transform = getattr(frame, "transform", None) or self.dataset.attrs.get(
            "transform"
        )
        transform = self._view_transform(self.dataset, frame, transform)
        extent = None
        if transform is not None:
            from affine import Affine

            row0 = col0 = 0
            sx = sy = 1
            if frame is not None:
                pixels = frame.pixel_coords()
                row0 = int(np.flatnonzero(pixels["y"] == arr.coords["y"].values[0])[0])
                col0 = int(np.flatnonzero(pixels["x"] == arr.coords["x"].values[0])[0])
                if height > 1:
                    sy = (
                        int(np.flatnonzero(pixels["y"] == arr.coords["y"].values[1])[0])
                        - row0
                    )
                if width > 1:
                    sx = (
                        int(np.flatnonzero(pixels["x"] == arr.coords["x"].values[1])[0])
                        - col0
                    )
            t = (
                Affine(*transform[:6])
                * Affine.translation(
                    col0 + (1 - step * sx) / 2, row0 + (1 - step * sy) / 2
                )
                * Affine.scale(step * sx, step * sy)
            )
            transform = tuple(t)[:6]
            if t.b == 0 and t.d == 0:
                extent = (
                    float(t.c),
                    float(t.c + t.a * values.shape[1]),
                    float(t.f + t.e * values.shape[0]),
                    float(t.f),
                )
            else:
                # Rotated or sheared grids need the true affine, not a bbox.
                extent = None
        else:

            def coordinate_spacing(axis: str, size: int) -> tuple[float, float]:
                if axis not in arr.coords:
                    return 0.0, 1.0
                coord = arr.coords[axis]
                first = float(coord.isel({axis: 0}).values)
                spacing = (
                    float(coord.isel({axis: 1}).values) - first if size > 1 else 1.0
                )
                for offset in range(0, max(0, size - 1), 65536):
                    block = np.asarray(
                        coord.isel(
                            {axis: slice(offset, min(size, offset + 65537))}
                        ).values,
                        dtype=float,
                    )
                    if not np.allclose(np.diff(block), spacing):
                        msg = (
                            "nonuniform spatial coordinates cannot be "
                            "represented by an affine"
                        )
                        logger.error("%s", msg)
                        raise ValueError(msg)
                return first, spacing

            x0, dx = coordinate_spacing("x", width)
            y0, dy = coordinate_spacing("y", height)
            dx, dy = dx * step, dy * step
            transform = (dx, 0.0, x0 - dx / 2, 0.0, dy, y0 - dy / 2)
            extent = (
                x0 - dx / 2,
                x0 + (len(cols) - 0.5) * dx,
                y0 + (len(rows) - 0.5) * dy,
                y0 - dy / 2,
            )
        display_name = self.dataset.attrs.get("_faninsar_display_name", self.variable)
        title = _title_variable(
            display_name,
            interferogram=(
                "pairs" in self.dataset.dims or "pairs" in self.dataset.coords
            ),
        )
        observation = self.observation
        if observation is None:
            for axis in ("dates", "pairs"):
                coord = self.dataset.coords.get(axis)
                if coord is not None and coord.ndim == 0:
                    observation = coord.values[()]
                    break
        if observation is not None:
            title = f"{title} | {_title_observation(observation)}"
        raw_values = values
        if is_complex:
            selected = self.component or "amplitude_phase"
            projections = {
                "amplitude_phase": ("amplitude", "phase"),
                "iq": ("real", "imag"),
            }.get(selected, (selected,))
        else:
            projections = (None,)
        frames = []
        for projection in projections:
            if projection == "amplitude":
                values, role = np.abs(raw_values), VariableRole.AMPLITUDE
            elif projection == "phase":
                values, role = np.angle(raw_values), VariableRole.CIRCULAR_PHASE
            elif projection == "real":
                values, role = raw_values.real, None
            elif projection == "imag":
                values, role = raw_values.imag, None
            else:
                values = raw_values
            key = self._component_key(projection) if projection else None
            scale_key = f"{self.variable}:{key}" if key else self.variable
            mode = (
                self._component_modes.get((self.variable, key), "locked")
                if key
                else self.scale_mode
            )
            finite = values[valid & np.isfinite(values)]
            if finite.dtype.kind == "b":
                finite = finite.astype(np.uint8)
            if role == VariableRole.CIRCULAR_PHASE:
                limits = (-np.pi, np.pi)
            elif role == VariableRole.COHERENCE:
                limits = (0.0, 1.0)
            elif finite.size:
                if projection in {"real", "imag"} or role in {
                    VariableRole.LINEAR_PHASE,
                    VariableRole.CUMULATIVE_PHASE,
                    VariableRole.DISPLACEMENT,
                    VariableRole.RESIDUAL_PHASE,
                }:
                    absolute = (
                        np.abs(
                            np.concatenate(
                                (raw_values.real[valid], raw_values.imag[valid])
                            )
                        )
                        if projection in {"real", "imag"}
                        else np.abs(finite)
                    )
                    limit = float(np.percentile(absolute, 98))
                    if limit == 0:
                        limit = float(np.max(absolute))
                    limits = (-limit, limit) if limit else (-1.0, 1.0)
                    if mode == "locked":
                        if (
                            float(
                                np.ptp(
                                    np.concatenate(
                                        (raw_values.real[valid], raw_values.imag[valid])
                                    )
                                    if projection in {"real", "imag"}
                                    else finite
                                )
                            )
                            > 0
                        ):
                            self._limits.setdefault(scale_key, limits)
                        limits = self._limits.get(scale_key, limits)
                else:
                    if role in {VariableRole.MASK, VariableRole.LABELS}:
                        low, high = (
                            float(np.min(finite)) - 0.5,
                            float(np.max(finite)) + 0.5,
                        )
                    else:
                        low, high = (
                            float(value) for value in np.percentile(finite, (2, 98))
                        )
                        if low == high:
                            low, high = float(np.min(finite)), float(np.max(finite))
                    limits = (low, high) if low < high else (low - 0.5, high + 0.5)
                    if (
                        role not in {VariableRole.MASK, VariableRole.LABELS}
                        and mode == "locked"
                    ):
                        if float(np.ptp(finite)) > 0:
                            self._limits.setdefault(scale_key, limits)
                        limits = self._limits.get(scale_key, limits)
            else:
                fallback = (-1.0, 1.0) if projection in {"real", "imag"} else (0.0, 1.0)
                limits = (
                    self._limits.get(scale_key, fallback)
                    if mode == "locked"
                    else fallback
                )
            manual = (
                self._component_limits.get((self.variable, key))
                if key
                else self._manual_limits.get(self.variable)
            )
            if manual is not None:
                limits = manual
            frame_result = Frame(
                values,
                valid,
                extent,
                crs,
                tuple(transform) if transform else None,
                self.variable,
                role,
                arr.attrs.get("units"),
                self.observation_axis,
                self.observation,
                self.burst,
                title,
                *limits,
                markers,
                step > 1,
                bool(np.any(finite < limits[0])),
                bool(np.any(finite > limits[1])),
                self._reference_status,
                projection,
            )
            if projection:
                frame_result = replace(
                    frame_result,
                    title=f"{title} | {projection}",
                    units="rad" if projection == "phase" else arr.attrs.get("units"),
                )
            frames.append(frame_result)
        self.frames = tuple(frames)
        self.current = self.frames[0]
        return self.current


@dataclass(slots=True)
class _PanelScaleState:
    """Scale state for one panel and one display selection."""

    mode: Literal["locked", "per_frame"] = "locked"
    automatic: tuple[float, float] | None = None
    manual: tuple[float, float] | None = None


@dataclass(slots=True)
class PanelSelection:
    """One comparison panel's selected projection and current result."""

    variable: str
    component: Projection | None
    frame: Frame | None = None
    error: str | None = None
    frames: tuple[Frame, ...] = ()
    _scales: dict[tuple[str, Projection | None], _PanelScaleState] = field(
        default_factory=dict
    )


class ComparisonModel:
    """Coordinate independent panel selections over one scientific frame model."""

    def __init__(self, model: FrameModel) -> None:
        """Initialize a comparison with the model's first visible projection."""
        self.model = model
        current = getattr(model, "current", None)
        component = getattr(current, "component", None)
        if current is None and model.variable and hasattr(model, "dataset"):
            arr = model.dataset[model.variable]
            if np.issubdtype(arr.dtype, np.complexfloating):
                selected = getattr(model, "component", None)
                component = {
                    None: "amplitude",
                    "amplitude_phase": "amplitude",
                    "iq": "real",
                }.get(selected, selected)
        self.panels = [
            PanelSelection(
                model.variable, component, current, getattr(model, "error", None)
            )
        ]
        self.observation_axis = getattr(model, "observation_axis", None)
        self.observation_labels = getattr(model, "observation_labels", ())
        self.observation_index = getattr(model, "observation_index", None)
        if self.observation_index is None and self.observation_labels:
            self.observation_index = 0
        self.observation = (
            self.observation_labels[self.observation_index]
            if self.observation_index is not None
            else None
        )
        self._cache: dict[object, Any] = {}
        model._comparison_cache_enabled = True
        existing_cache = getattr(model, "_complex_cache", None)
        if (
            existing_cache is None
            and current is not None
            and component is None
            and hasattr(model, "dataset")
        ):
            key = (
                model.variable,
                model.observation_index,
                model.burst,
                model.full_resolution,
                model.reference_policy,
                model.reference_enabled,
            )
            existing_cache = (
                key,
                current.values,
                current.valid_mask,
                current.reference_markers,
                current.reference_status,
            )
        if existing_cache is not None:
            self._cache[existing_cache[0]] = existing_cache

    def close(self) -> None:
        """Release comparison buffers and close the underlying model."""
        self._cache.clear()
        for panel in self.panels:
            panel.frame = None
        self.model._comparison_cache_enabled = False
        self.model.close()

    def _axis(self, variable: str) -> str | None:
        if not variable:
            return None
        if variable not in self.model.variables:
            msg = f"Unknown gridded variable: {variable}"
            logger.error("%s", msg)
            raise ValueError(msg)
        dims = self.model.dataset[variable].dims
        return next((axis for axis in ("dates", "pairs") if axis in dims), None)

    def _check_selection(self, index: int | None, variable: str) -> None:
        axis = self._axis(variable)
        other_axes = {
            self._axis(panel.variable)
            for position, panel in enumerate(self.panels)
            if position != index
        } - {None}
        if axis is not None and other_axes and axis not in other_axes:
            msg = "dates and pairs cannot share an observation selector"
            logger.error("%s", msg)
            raise ValueError(msg)

    def _sync_axis(self) -> None:
        axis = next(
            (
                self._axis(panel.variable)
                for panel in self.panels
                if self._axis(panel.variable) is not None
            ),
            None,
        )
        if axis != self.observation_axis:
            self.observation_axis = axis
            self.observation_labels = self.model._labels(axis) if axis else ()
            self.observation_index = 0 if self.observation_labels else None
            if axis and self.observation_index is not None:
                variable = next(
                    panel.variable
                    for panel in self.panels
                    if self._axis(panel.variable) == axis
                )
                self.model._select_variable(variable)
                self.observation_index = self.model.observation_index
                if self.observation_index is None:
                    self.observation_index = 0
        self.observation = (
            self.observation_labels[self.observation_index]
            if self.observation_index is not None
            else None
        )

    def refresh(
        self, *, skip_static: bool = False, indices: set[int] | None = None
    ) -> None:
        """Refresh selected panels at the shared observation and reference state."""
        previous_axis = self.observation_axis
        self._sync_axis()
        if previous_axis != self.observation_axis:
            indices = None
        active_variables = {panel.variable for panel in self.panels}
        self._cache = {
            key: value
            for key, value in self._cache.items()
            if key[0] in active_variables
            and (key[1] is None or key[1] == self.observation_index)
            and key[2:]
            == (
                self.model.burst,
                self.model.full_resolution,
                self.model.reference_policy,
                self.model.reference_enabled,
            )
        }
        for position, panel in enumerate(self.panels):
            if indices is not None and position not in indices:
                continue
            if not panel.variable:
                continue
            if (
                skip_static
                and self._axis(panel.variable) is None
                and panel.frame is not None
            ):
                continue
            self.model._select_variable(panel.variable)
            self.model.component = panel.component
            self._load_scale(panel)
            if self.model.observation_axis:
                self.model.observation_index = self.observation_index
                self.model.observation = self.observation
            key = (
                panel.variable,
                self.model.observation_index,
                self.model.burst,
                self.model.full_resolution,
                self.model.reference_policy,
                self.model.reference_enabled,
            )
            self.model._complex_cache = self._cache.get(key)
            try:
                panel.frame = self.model._render()
                panel.error = self.model.error
            except ValueError as error:
                panel.frame = None
                panel.error = str(error)
            self._save_scale(panel)
            if self.model._complex_cache is not None:
                self._cache[key] = self.model._complex_cache

    def add_panel(
        self,
        variable: str = "",
        component: Projection | None = None,
        *,
        index: int | None = None,
    ) -> None:
        """Insert a selection or an empty panel.

        Parameters
        ----------
        variable : str, optional
            Spatial variable, or an empty string for a pending panel.
        component : Projection or None, optional
            Projection of the variable.
        index : int or None, optional
            Insertion position. None appends the panel.

        """
        self._check_selection(None, variable)
        if index is None:
            index = len(self.panels)
        if not 0 <= index <= len(self.panels):
            msg = "panel insertion index is out of range"
            logger.error("%s: %s", msg, index)
            raise IndexError(msg)
        self.panels.insert(index, PanelSelection(variable, component))
        if variable:
            self.refresh(indices={index})

    def remove_panel(self, index: int) -> None:
        """Remove a panel while retaining at least one panel."""
        if len(self.panels) == 1:
            msg = "at least one comparison panel is required"
            logger.error("%s", msg)
            raise ValueError(msg)
        panel = self.panels.pop(index)
        if panel.variable:
            self.refresh(indices=set())

    def set_selection(
        self, index: int, variable: str, component: Projection | None
    ) -> None:
        """Update one panel's variable and projection."""
        self._check_selection(index, variable)
        panel = self.panels[index]
        panel.variable, panel.component = variable, component
        panel.frame, panel.error = None, None
        self.refresh(indices={index})

    def set_pair(
        self,
        index: int,
        variable: str,
        first: Projection,
        second: Projection,
    ) -> None:
        """Fill a panel and insert a second projection beside it.

        Parameters
        ----------
        index : int
            Position of the panel to replace.
        variable : str
            Spatial variable shared by both projections.
        first, second : Projection
            Projections displayed in the existing and new panels respectively.

        """
        self._check_selection(index, variable)
        panel = self.panels[index]
        panel.variable, panel.component = variable, first
        panel.frame, panel.error = None, None
        self.panels.insert(index + 1, PanelSelection(variable, second))
        self.refresh(indices={index, index + 1})

    def set_observation_index(self, index: int) -> None:
        """Select the shared observation by position, preserving duplicates."""
        if not 0 <= index < len(self.observation_labels):
            msg = "observation index is out of range"
            logger.error("%s: %s", msg, index)
            raise IndexError(msg)
        self.observation_index = index
        self.observation = self.observation_labels[index]
        self.refresh(skip_static=True)

    def set_burst(self, label: object) -> None:
        """Select the burst shared by comparison panels."""
        if label not in self.model.burst_labels:
            msg = "unknown burst"
            logger.error("%s: %s", msg, label)
            raise ValueError(msg)
        self.model.burst = label
        self.model._complex_cache = None
        self.refresh()

    def set_reference_policy(self, policy: Literal["common", "per_image"]) -> None:
        """Set the reference policy shared by comparison panels."""
        if policy not in ("common", "per_image"):
            msg = "reference policy must be common or per_image"
            logger.error("%s", msg)
            raise ValueError(msg)
        self.model.reference_policy = policy
        self.model._complex_cache = None
        self.refresh()

    def _state(self, panel: PanelSelection) -> _PanelScaleState:
        return panel._scales.setdefault(
            (panel.variable, panel.component), _PanelScaleState()
        )

    def _load_scale(self, panel: PanelSelection) -> None:
        if panel.component in {"real", "imag"}:
            return
        state = self._state(panel)
        key = panel.component
        scale_key = f"{panel.variable}:{key}" if key else panel.variable
        if state.automatic is None:
            self.model._limits.pop(scale_key, None)
        else:
            self.model._limits[scale_key] = state.automatic
        if key is None:
            self.model.scale_mode = state.mode
            target, manual_key = self.model._manual_limits, panel.variable
        else:
            self.model._component_modes[(panel.variable, key)] = state.mode
            target, manual_key = self.model._component_limits, (panel.variable, key)
        if state.manual is None:
            target.pop(manual_key, None)
        else:
            target[manual_key] = state.manual

    def _save_scale(self, panel: PanelSelection) -> None:
        if panel.component in {"real", "imag"}:
            return
        state = self._state(panel)
        key = panel.component
        scale_key = f"{panel.variable}:{key}" if key else panel.variable
        state.automatic = self.model._limits.get(scale_key)

    def _matching(self, index: int) -> set[int]:
        panel = self.panels[index]
        if panel.component not in {"real", "imag"}:
            return {index}
        return {
            position
            for position, candidate in enumerate(self.panels)
            if candidate.variable == panel.variable
            and candidate.component in {"real", "imag"}
        }

    def scale_mode_for(self, index: int) -> Literal["locked", "per_frame"]:
        """Return the selected panel's saved scale policy."""
        panel = self.panels[index]
        if panel.component in {"real", "imag"}:
            return self.model._component_modes.get((panel.variable, "iq"), "locked")
        return self._state(panel).mode

    def set_scale_mode(self, index: int, mode: Literal["locked", "per_frame"]) -> None:
        """Update the scale policy of a panel's projection."""
        if mode not in ("locked", "per_frame"):
            msg = "scale mode must be locked or per_frame"
            logger.error("%s", msg)
            raise ValueError(msg)
        panel = self.panels[index]
        if panel.component in {"real", "imag"}:
            self.model._component_modes[(panel.variable, "iq")] = mode
        else:
            self._state(panel).mode = mode
        self.refresh(indices=self._matching(index))

    def set_limits(self, index: int, vmin: float, vmax: float) -> None:
        """Update the display limits of a panel's projection."""
        if (
            vmin is None
            or vmax is None
            or not np.isfinite(vmin)
            or not np.isfinite(vmax)
            or vmin >= vmax
        ):
            msg = "provide increasing finite display limits"
            logger.error("%s", msg)
            raise ValueError(msg)
        panel = self.panels[index]
        if panel.component in {"real", "imag"}:
            bound = max(abs(float(vmin)), abs(float(vmax)))
            self.model._component_limits[(panel.variable, "iq")] = (-bound, bound)
        else:
            self._state(panel).manual = (float(vmin), float(vmax))
        self.refresh(indices=self._matching(index))

    def reset_limits(self, index: int) -> None:
        """Reset the display limits of a panel's projection."""
        panel = self.panels[index]
        if panel.component in {"real", "imag"}:
            self.model._component_limits.pop((panel.variable, "iq"), None)
            self.model._limits.pop(f"{panel.variable}:iq", None)
        else:
            state = self._state(panel)
            state.manual = state.automatic = None
        self.refresh(indices=self._matching(index))


def resolve_looks_selection(
    dataset: Any, variable: str | None, component: Any
) -> tuple[Any, Any, tuple[str, Any] | None]:
    """Resolve the first scoped look and an initially unavailable selection."""
    leaves = getattr(dataset, "_faninsar_look_leaves", None)
    if leaves is None or len(leaves) <= 1:
        return dataset, None, None
    inventory = dataset
    dataset = inventory.sel(looks=next(iter(leaves)))
    unavailable = None
    if variable is not None and variable not in dataset:
        for look in leaves:
            leaf = inventory.sel(looks=look)
            if variable in leaf and {"y", "x"}.issubset(leaf[variable].dims):
                unavailable = (variable, component)
                break
    return dataset, inventory, unavailable


class MultiLookComparison(ComparisonModel):
    """Coordinate one scalar-grid frame model per comparison panel."""

    def __init__(
        self, model: FrameModel, inventory: Any, options: dict[str, Any]
    ) -> None:
        """Initialize independent panel models for the selected inventory."""
        super().__init__(model)
        self.inventory = inventory
        self.looks = tuple(inventory._faninsar_look_leaves)
        self.panel_looks = [self.looks[0]]
        self.models = [model]
        self.options = options
        self._grid_cache: dict[object, Any] = {}
        if model._complex_cache is not None:
            self._grid_cache[(self.looks[0], *model._complex_cache[0])] = (
                model._complex_cache
            )
        if "pairs" in inventory.coords:
            labels = tuple(inventory.coords["pairs"].values)
            current = self.observation
            self.observation_labels = labels
            self.observation_index = next(
                (i for i, label in enumerate(labels) if label == current),
                0 if labels else None,
            )
            self.observation = (
                labels[self.observation_index]
                if self.observation_index is not None
                else None
            )

    def panel_model(self, index: int) -> FrameModel:
        """Return the scalar-grid model for a panel."""
        return self.models[index]

    def _new_model(self, look: object) -> FrameModel:
        model = FrameModel(
            self.inventory.sel(looks=look), _defer_render=True, **self.options
        )
        model._comparison_cache_enabled = True
        for candidate_look, candidate in zip(
            self.panel_looks, self.models, strict=True
        ):
            if candidate_look == look:
                model._component_limits = candidate._component_limits
                model._component_modes = candidate._component_modes
                break
        return model

    def add_panel(
        self, variable: str = "", component: Any = None, *, index: int | None = None
    ) -> None:
        """Add a pending or configured panel."""
        if index is None:
            index = len(self.panels)
        model = self._new_model(self.looks[0])
        self.panels.insert(index, PanelSelection(variable, component))
        self.panel_looks.insert(index, self.looks[0])
        model.reference_policy = self.model.reference_policy
        model.reference_enabled = self.model.reference_enabled
        self.models.insert(index, model)
        if variable:
            self.refresh(indices={index})

    def remove_panel(self, index: int) -> None:
        """Remove a panel and release its model."""
        if len(self.panels) == 1:
            msg = "at least one comparison panel is required"
            logger.error("%s", msg)
            raise ValueError(msg)
        model = self.models.pop(index)
        if model is not self.model:
            model.close()
        self.panel_looks.pop(index)
        self.panels.pop(index)

    def set_looks(self, index: int, look: object) -> None:
        """Change one panel's native look grid without affecting other panels."""
        if look not in self.looks:
            msg = f"Unknown looks grid: {look}"
            logger.error("%s", msg)
            raise ValueError(msg)
        if self.panel_looks[index] == look:
            return
        old = self.models[index]
        replacement = self._new_model(look)
        replacement.reference_policy = old.reference_policy
        replacement.reference_enabled = old.reference_enabled
        if old is not self.model:
            old.close()
        self.models[index] = replacement
        self.panel_looks[index] = look
        self.panels[index].frame = None
        self.panels[index].error = None
        if self.panels[index].variable:
            self.refresh(indices={index})

    def set_selection(self, index: int, variable: str, component: Any) -> None:
        """Select a panel variable and projection."""
        if variable not in self.models[index].variables:
            msg = f"Unknown gridded variable: {variable}"
            logger.error("%s", msg)
            raise ValueError(msg)
        panel = self.panels[index]
        panel.variable, panel.component = variable, component
        panel.frame, panel.error = None, None
        self.refresh(indices={index})

    def set_pair(self, index: int, variable: str, first: Any, second: Any) -> None:
        """Display two projections on the same look."""
        self.set_selection(index, variable, first)
        self.add_panel(index=index + 1)
        self.set_looks(index + 1, self.panel_looks[index])
        self.set_selection(index + 1, variable, second)

    def refresh(
        self, *, skip_static: bool = False, indices: set[int] | None = None
    ) -> None:
        """Render selected panels using their own native grid."""
        for index, (panel, model) in enumerate(
            zip(self.panels, self.models, strict=True)
        ):
            if (indices is not None and index not in indices) or not panel.variable:
                continue
            if panel.variable not in model.variables:
                panel.frame, panel.error = (
                    None,
                    f"{panel.variable} is unavailable on this looks grid",
                )
                continue
            model._select_variable(panel.variable)
            model.component = panel.component
            if (
                skip_static
                and model.observation_axis is None
                and panel.frame is not None
            ):
                continue
            if model.observation_axis:
                # Resolve the nth occurrence, not just the label, for duplicate pairs.
                occurrence = sum(
                    label == self.observation
                    for label in self.observation_labels[: self.observation_index or 0]
                )
                matches = [
                    i
                    for i, label in enumerate(model.observation_labels)
                    if label == self.observation
                ]
                if (
                    occurrence >= len(matches)
                    or not model._availability[matches[occurrence]]
                ):
                    panel.frame, panel.error = (
                        None,
                        "Selected observation is unavailable on this looks grid",
                    )
                    continue
                model.observation_index = matches[occurrence]
                model.observation = self.observation
            original = self.model
            self.model = model
            try:
                self._load_scale(panel)
                cache_key = (
                    self.panel_looks[index],
                    panel.variable,
                    model.observation_index,
                    model.burst,
                    model.full_resolution,
                    model.reference_policy,
                    model.reference_enabled,
                )
                model._complex_cache = self._grid_cache.get(cache_key)
                panel.frame = model._render()
                panel.error = model.error
                if model._complex_cache is not None:
                    self._grid_cache[cache_key] = model._complex_cache
                self._save_scale(panel)
            except ValueError as error:
                panel.frame, panel.error = None, str(error)
            finally:
                self.model = original

    def set_observation_index(self, index: int) -> None:
        """Navigate by position while bounding cached frames."""
        if index != self.observation_index:
            self._grid_cache.clear()
        super().set_observation_index(index)

    def set_reference_policy(self, policy: Any) -> None:
        """Set the shared reference policy on every grid."""
        if policy not in ("common", "per_image"):
            msg = "reference policy must be common or per_image"
            logger.error("%s", msg)
            raise ValueError(msg)
        self.model.reference_policy = policy
        for model in self.models:
            model.reference_policy = policy
            model._complex_cache = None
        self.refresh()

    def _matching(self, index: int) -> set[int]:
        """Link I/Q controls only on the same native grid."""
        return {
            i
            for i in super()._matching(index)
            if self.panel_looks[i] == self.panel_looks[index]
        }

    def _with_model(self, index: int, method: str, *args: Any) -> Any:
        original = self.model
        self.model = self.models[index]
        try:
            return getattr(super(), method)(index, *args)
        finally:
            self.model = original

    def scale_mode_for(self, index: int) -> Any:
        """Return the scale policy of a panel."""
        return self._with_model(index, "scale_mode_for")

    def set_scale_mode(self, index: int, mode: Any) -> None:
        """Set the scale policy of a panel."""
        self._with_model(index, "set_scale_mode", mode)

    def set_limits(self, index: int, vmin: float, vmax: float) -> None:
        """Set the display limits of a panel."""
        self._with_model(index, "set_limits", vmin, vmax)

    def reset_limits(self, index: int) -> None:
        """Reset the display limits of a panel."""
        self._with_model(index, "reset_limits")

    def close(self) -> None:
        """Release all panel models."""
        for model in self.models:
            model.close()
        if self.model not in self.models:
            self.model.close()
        self._cache.clear()
        self._grid_cache.clear()
        for panel in self.panels:
            panel.frame = None


def build_comparison(
    dataset: Any,
    *,
    variables: str | list[str] | None = None,
    compare_coords: str | list[str] | None = None,
    frame_coord: str | None = None,
    ref_points: object = "inherit",
    full_resolution: bool = False,
) -> ComparisonModel:
    """Build a shared comparison from a scoped scientific dataset.

    Coordinates are interpreted in the order of the supplied dataset. A
    comparison coordinate selects one underlying dimension independently for
    each panel; the frame coordinate is shared and addressed by position.
    """
    return _CoordinateComparison(
        dataset,
        variables=variables,
        compare_coords=compare_coords,
        frame_coord=frame_coord,
        ref_points=ref_points,
        full_resolution=full_resolution,
    )


class _CoordinateComparison(ComparisonModel):
    """Extend comparison state with independent scientific coordinate selections."""

    def __init__(
        self,
        dataset: Any,
        *,
        variables: str | list[str] | None,
        compare_coords: str | list[str] | None,
        frame_coord: str | None,
        ref_points: object,
        full_resolution: bool,
    ) -> None:
        import pandas as pd

        from faninsar.plotting.viewer.accessor import DatasetViewerMixin

        self.inventory = (
            dataset if getattr(dataset, "_faninsar_look_leaves", None) else None
        )
        if compare_coords is None:
            compare_coords = ["looks"] if self.inventory is not None else []
        elif isinstance(compare_coords, str):
            compare_coords = [compare_coords]
        elif not isinstance(compare_coords, list) or not compare_coords:
            msg = "compare_coords must be a nonempty string or list"
            logger.error("%s", msg)
            raise ValueError(msg)
        self.compare_coords = tuple(compare_coords)
        if len(set(self.compare_coords)) != len(self.compare_coords):
            msg = "comparison coordinates must be distinct"
            logger.error("%s", msg)
            raise ValueError(msg)
        spatial_names = {"x", "y", "lat", "lon", "latitude", "longitude"}
        self._spatial_dims = set(dataset.dims) & spatial_names
        for name in spatial_names & set(dataset.coords):
            coord = dataset.coords[name]
            if coord.ndim == 1:
                self._spatial_dims.add(coord.dims[0])
        self._coordinate_dims: dict[str, str] = {}
        self._coordinates: dict[str, tuple[object, ...]] = {}
        used_dims: set[str] = set()
        for name in self.compare_coords:
            if name == "looks" and self.inventory is not None:
                self._coordinate_dims[name] = name
                self._coordinates[name] = tuple(dataset._faninsar_look_leaves)
                used_dims.add(name)
                continue
            if name not in dataset.coords or dataset.coords[name].ndim != 1:
                msg = f"comparison coordinate {name!r} must be one-dimensional"
                logger.error("%s", msg)
                raise ValueError(msg)
            coord = dataset.coords[name]
            dim = coord.dims[0]
            if dim in self._spatial_dims or dim in used_dims:
                msg = f"invalid or repeated comparison dimension {dim!r}"
                logger.error("%s", msg)
                raise ValueError(msg)
            labels = tuple(coord.values)
            index = pd.Index(labels)
            if not labels or not index.is_unique or index.hasnans:
                msg = f"comparison coordinate {name!r} must have unique nonempty labels"
                logger.error("%s", msg)
                raise ValueError(msg)
            used_dims.add(dim)
            self._coordinate_dims[name] = dim
            self._coordinates[name] = labels
        if frame_coord is None and isinstance(dataset, DatasetViewerMixin):
            frame_coord = next(
                (
                    name
                    for name in ("pairs", "dates")
                    if name in dataset.coords and dataset.coords[name].ndim == 1
                ),
                None,
            )
        self.frame_coord = frame_coord
        if frame_coord is not None:
            if (
                frame_coord not in dataset.coords
                or dataset.coords[frame_coord].ndim != 1
            ):
                msg = f"frame coordinate {frame_coord!r} must be one-dimensional"
                logger.error("%s", msg)
                raise ValueError(msg)
            frame_dim = dataset.coords[frame_coord].dims[0]
            if frame_dim in used_dims or frame_dim in self._spatial_dims:
                msg = "frame and comparison dimensions must be distinct and non-spatial"
                logger.error("%s", msg)
                raise ValueError(msg)
            labels = tuple(dataset.coords[frame_coord].values)
            if not labels or pd.Index(labels).hasnans:
                msg = "frame coordinate must not be empty or contain null labels"
                logger.error("%s", msg)
                raise ValueError(msg)
        else:
            frame_dim, labels = None, ()
        self._frame_dim = frame_dim
        self._dataset = dataset
        self.options = {"ref_points": ref_points, "full_resolution": full_resolution}
        self.panel_coordinates: list[dict[str, object]] = []
        self.models: list[FrameModel] = []
        self.panels: list[PanelSelection] = []
        self.observation_axis = frame_dim
        self.observation_labels = labels
        self.observation_index = 0 if labels else None
        self.observation = labels[0] if labels else None
        self._cache: dict[object, Any] = {}
        self._grid_cache: dict[object, Any] = {}
        if self.inventory is not None:
            self.looks = tuple(dataset._faninsar_look_leaves)
            self.panel_looks: list[object] = []
        default_coords = {name: values[0] for name, values in self._coordinates.items()}
        sample = self._slice(default_coords)
        self._all_variables = self._eligible_variables()
        if variables is None:
            if not self._all_variables:
                if isinstance(dataset, DatasetViewerMixin):
                    self.add_panel()
                    self.panels[0].error = self.model.error
                    return
                msg = "no eligible spatial variables; dimensions may be unresolved"
                logger.error("%s", msg)
                raise ValueError(msg)
            first = self._all_variables[0]
            if isinstance(dataset, DatasetViewerMixin):
                prepared = self._prepare(sample, first)
                initial = FrameModel(
                    prepared,
                    _defer_render=True,
                    _frame_coord=frame_coord,
                    **self.options,
                )
                if initial.variable in self._all_variables:
                    first = initial.variable
                initial.close()
            names = [first]
        elif isinstance(variables, str) and variables:
            names = [variables]
        elif (
            isinstance(variables, list)
            and variables
            and all(isinstance(name, str) and name for name in variables)
        ):
            names = list(variables)
        else:
            msg = "variables must be a nonempty string or list of names"
            logger.error("%s", msg)
            raise ValueError(msg)
        for name in names:
            if name not in self._all_variables:
                msg = (
                    f"Unknown gridded variable or unresolved or ambiguous "
                    f"raster dimensions: {name!r}"
                )
                logger.error("%s", msg)
                raise ValueError(msg)
            self.add_panel(name)
        if not self.panels:
            msg = "no eligible spatial variables"
            logger.error("%s", msg)
            raise ValueError(msg)
        self.model = self.models[0]

    def _eligible_variables(self) -> tuple[str, ...]:
        """Find numeric variables with two displayable spatial dimensions."""
        leaves = (
            (self.inventory.sel(looks=look) for look in self.looks)
            if self.inventory is not None
            else (self._dataset,)
        )
        selected_dims = set(self._coordinate_dims.values())
        names: dict[str, None] = {}
        for leaf in leaves:
            for name, arr in leaf.data_vars.items():
                if arr.dtype.kind not in "biufc":
                    continue
                remaining = [
                    dim
                    for dim in arr.dims
                    if dim not in selected_dims
                    and dim not in (self._frame_dim, "bursts")
                ]
                named = next(
                    (
                        pair
                        for pair in (
                            ("y", "x"),
                            ("latitude", "longitude"),
                            ("lat", "lon"),
                        )
                        if set(pair) <= set(remaining)
                    ),
                    None,
                )
                if named is not None:
                    unresolved = [dim for dim in remaining if dim not in named]
                    eligible = all(arr.sizes[dim] == 1 for dim in unresolved)
                elif self._spatial_dims:
                    spatial = [dim for dim in remaining if dim in self._spatial_dims]
                    eligible = len(spatial) == 2 and all(
                        arr.sizes[dim] == 1 for dim in remaining if dim not in spatial
                    )
                else:
                    eligible = len(remaining) == 2 or (
                        len(remaining) > 2
                        and sum(arr.sizes[dim] > 1 for dim in remaining) == 2
                    )
                if eligible:
                    names[str(name)] = None
        return tuple(names)

    def _slice(self, coordinates: dict[str, object]) -> Any:
        dataset = self._dataset
        if self.inventory is not None:
            dataset = self.inventory.sel(looks=coordinates.get("looks", self.looks[0]))
        selections = {}
        for name, value in coordinates.items():
            if name == "looks" and self.inventory is not None:
                continue
            selections[self._coordinate_dims[name]] = self._coordinates[name].index(
                value
            )
        if selections:
            dataset = dataset.isel(selections)
        return dataset

    def _prepare(self, dataset: Any, variable: str) -> Any:
        from faninsar.plotting.viewer.accessor import DatasetViewerMixin

        if variable not in dataset:
            return dataset
        arr = dataset[variable]
        spatial = [dim for dim in ("y", "x") if dim in arr.dims]
        if len(spatial) != 2:
            spatial = [dim for dim in ("latitude", "longitude") if dim in arr.dims]
        if len(spatial) != 2:
            spatial = [dim for dim in ("lat", "lon") if dim in arr.dims]
        if len(spatial) != 2:
            remaining = [dim for dim in arr.dims if dim != self._frame_dim]
            if len(remaining) > 2:
                remaining = [dim for dim in remaining if arr.sizes[dim] > 1]
            if len(remaining) != 2:
                msg = f"variable {variable!r} has no unambiguous spatial dimensions"
                logger.error("%s", msg)
                raise ValueError(msg)
            spatial = remaining
        implicit_burst = (
            "bursts" in arr.dims
            and isinstance(dataset, DatasetViewerMixin)
            and "bursts" not in self._coordinate_dims.values()
        )
        unresolved = [
            dim
            for dim in arr.dims
            if dim not in spatial
            and dim != self._frame_dim
            and not (implicit_burst and dim == "bursts")
        ]
        if any(arr.sizes[dim] != 1 for dim in unresolved):
            msg = f"variable {variable!r} has unresolved dimensions: {unresolved}"
            logger.error("%s", msg)
            raise ValueError(msg)
        if unresolved:
            dataset = dataset.isel(dict.fromkeys(unresolved, 0))
        rename = {
            dim: target
            for dim, target in zip(spatial, ("y", "x"), strict=True)
            if dim != target
        }
        if rename:
            dataset = dataset.rename(rename)
        return dataset

    def coordinate_options(self, name: str) -> tuple[object, ...]:
        """Return ordered labels in the scoped coordinate inventory."""
        return self._coordinates[name]

    def panel_model(self, index: int) -> FrameModel:
        """Return the selected panel's frame model."""
        return self.models[index]

    def _validate_component(self, variable: str, component: Any) -> None:
        """Validate legacy scalar projections without changing panel state."""
        if component is None:
            return
        if not isinstance(component, str) or component not in {
            "amplitude",
            "phase",
            "real",
            "imag",
        }:
            msg = (
                "component must be a scalar projection: amplitude, phase, real or imag"
            )
            logger.error("%s", msg)
            raise ValueError(msg)
        leaves = (
            (self.inventory.sel(looks=look) for look in self.looks)
            if self.inventory is not None
            else (self._dataset,)
        )
        if not any(
            variable in leaf and np.issubdtype(leaf[variable].dtype, np.complexfloating)
            for leaf in leaves
        ):
            msg = f"component {component!r} requires a complex variable: {variable!r}"
            logger.error("%s", msg)
            raise ValueError(msg)

    def add_panel(
        self, variable: str = "", component: Any = None, *, index: int | None = None
    ) -> None:
        """Add a logical panel with first-position coordinate selections."""
        if variable:
            self._validate_component(variable, component)
        elif component is not None:
            msg = "a component requires a variable"
            logger.error("%s", msg)
            raise ValueError(msg)
        if index is None:
            index = len(self.panels)
        coords = {name: values[0] for name, values in self._coordinates.items()}
        dataset = self._prepare(self._slice(coords), variable)
        chosen = variable if variable in dataset else None
        model = FrameModel(
            dataset,
            variable=chosen,
            component="iq",
            _defer_render=True,
            _frame_coord=self.frame_coord,
            **self.options,
        )
        model.variables = tuple(
            name for name in model.variables if name in self._all_variables
        )
        model._panel_coordinates = dict(coords)
        self.panels.insert(index, PanelSelection(variable, component))
        self.panel_coordinates.insert(index, coords)
        self.models.insert(index, model)
        if self.inventory is not None:
            self.panel_looks.insert(index, coords.get("looks", self.looks[0]))
        if len(self.panels) == 1:
            self.model = model
        if variable:
            self.refresh(indices={index})

    def remove_panel(self, index: int) -> None:
        """Remove a logical panel."""
        if len(self.panels) == 1:
            msg = "at least one comparison panel is required"
            logger.error("%s", msg)
            raise ValueError(msg)
        self.models.pop(index).close()
        self.panels.pop(index)
        self.panel_coordinates.pop(index)
        if self.inventory is not None:
            self.panel_looks.pop(index)
        self.model = self.models[0]

    def set_panel(self, index: int, **coordinates: object) -> None:
        """Update panel-local coordinate labels without changing dataset scope."""
        coords = dict(self.panel_coordinates[index])
        for name, label in coordinates.items():
            if name not in self._coordinates or label not in self._coordinates[name]:
                msg = f"unknown comparison coordinate or label: {name}={label!r}"
                logger.error("%s", msg)
                raise ValueError(msg)
            coords[name] = label
        if coords == self.panel_coordinates[index]:
            return
        panel = self.panels[index]
        dataset = self._prepare(self._slice(coords), panel.variable)
        model = FrameModel(
            dataset,
            variable=panel.variable if panel.variable in dataset else None,
            component="iq",
            _defer_render=True,
            _frame_coord=self.frame_coord,
            **self.options,
        )
        model.variables = tuple(
            name for name in model.variables if name in self._all_variables
        )
        model._panel_coordinates = dict(coords)
        previous = self.models[index]
        model.reference_policy = previous.reference_policy
        model.reference_enabled = previous.reference_enabled
        model.scale_mode = previous.scale_mode
        model._limits = previous._limits
        model._manual_limits = previous._manual_limits
        model._component_limits = previous._component_limits
        model._component_modes = previous._component_modes
        previous.close()
        self.models[index] = model
        self.panel_coordinates[index] = coords
        if self.inventory is not None:
            self.panel_looks[index] = coords.get("looks", self.looks[0])
        self.model = self.models[0]
        if panel.variable:
            self.refresh(indices={index})

    def set_looks(self, index: int, look: object) -> None:
        """Select a native looks grid for a panel."""
        self.set_panel(index, looks=look)

    def set_selection(self, index: int, variable: str, component: Any = None) -> None:
        """Select an actual variable on one panel."""
        if variable not in self._all_variables:
            msg = f"Unknown or unresolved gridded variable: {variable}"
            logger.error("%s", msg)
            raise ValueError(msg)
        self._validate_component(variable, component)
        coords = self.panel_coordinates[index]
        dataset = self._prepare(self._slice(coords), variable)
        model = FrameModel(
            dataset,
            variable=variable if variable in dataset else None,
            component="iq",
            _defer_render=True,
            _frame_coord=self.frame_coord,
            **self.options,
        )
        model.variables = tuple(
            name for name in model.variables if name in self._all_variables
        )
        model._panel_coordinates = dict(coords)
        previous = self.models[index]
        panel = self.panels[index]
        if panel.variable:
            panel._scales.setdefault(
                (panel.variable, None), _PanelScaleState()
            ).mode = previous.scale_mode
        model.reference_policy = previous.reference_policy
        model.reference_enabled = previous.reference_enabled
        model._limits = previous._limits
        model._manual_limits = previous._manual_limits
        model._component_limits = previous._component_limits
        model._component_modes = previous._component_modes
        model.scale_mode = panel._scales.setdefault(
            (variable, None), _PanelScaleState()
        ).mode
        previous.close()
        self.models[index] = model
        self.panels[index].variable = variable
        self.panels[index].component = component
        self.model = self.models[0]
        self.refresh(indices={index})

    def refresh(
        self, *, skip_static: bool = False, indices: set[int] | None = None
    ) -> None:
        """Render logical panels on their selected native grids."""
        for i, (panel, model) in enumerate(zip(self.panels, self.models, strict=True)):
            if (indices is not None and i not in indices) or not panel.variable:
                continue
            if panel.variable not in model.variables:
                panel.frame, panel.frames = None, ()
                panel.error = f"{panel.variable} is unavailable on this looks grid"
                continue
            model._select_variable(panel.variable)
            if skip_static and not model.observation_axis and panel.frame is not None:
                continue
            if model.observation_axis and self.observation_index is not None:
                if self.inventory is not None:
                    occurrence = sum(
                        label == self.observation
                        for label in self.observation_labels[: self.observation_index]
                    )
                    matches = [
                        j
                        for j, label in enumerate(model.observation_labels)
                        if label == self.observation
                    ]
                    if (
                        occurrence >= len(matches)
                        or not model._availability[matches[occurrence]]
                    ):
                        panel.frame, panel.frames, panel.error = (
                            None,
                            (),
                            "Selected observation is unavailable on this looks grid",
                        )
                        continue
                    model.observation_index = matches[occurrence]
                else:
                    model.observation_index = self.observation_index
                model.observation = self.observation
            model.component = (
                panel.component or "iq"
                if np.issubdtype(
                    model.dataset[panel.variable].dtype, np.complexfloating
                )
                else None
            )
            try:
                panel.frame = model._render()
                panel.frames = model.frames
                panel.error = model.error
            except ValueError as error:
                panel.frame, panel.frames, panel.error = None, (), str(error)

    def scale_mode_for(self, index: int) -> Literal["locked", "per_frame"]:
        """Return the selected logical panel's scale policy."""
        return self.models[index].scale_mode_for()

    def set_scale_mode(self, index: int, mode: Literal["locked", "per_frame"]) -> None:
        """Set a panel's independent scale policy."""
        model = self.models[index]
        model.set_scale_mode(mode)
        panel = self.panels[index]
        panel.frame, panel.frames, panel.error = (
            model.current,
            model.frames,
            model.error,
        )

    def set_limits(self, index: int, vmin: float, vmax: float) -> None:
        """Set panel-local limits, with a shared symmetric I/Q scale."""
        model = self.models[index]
        model.set_limits(vmin, vmax)
        panel = self.panels[index]
        panel.frame, panel.frames, panel.error = (
            model.current,
            model.frames,
            model.error,
        )

    def reset_limits(self, index: int) -> None:
        """Reset one panel's limits."""
        model = self.models[index]
        model.reset_limits()
        panel = self.panels[index]
        panel.frame, panel.frames, panel.error = (
            model.current,
            model.frames,
            model.error,
        )

    def set_burst(self, label: object) -> None:
        """Set the shared burst on every compatible panel."""
        for model in self.models:
            if model.burst_labels and label not in model.burst_labels:
                msg = "unknown burst"
                logger.error("%s: %s", msg, label)
                raise ValueError(msg)
        for model in self.models:
            if model.burst_labels:
                model.burst = label
                model._complex_cache = None
                model._select_available()
        self.refresh()

    def set_full_resolution(self, value: bool) -> None:
        """Set source resolution across all panels and future selections."""
        self.options["full_resolution"] = bool(value)
        for model in self.models:
            model.full_resolution = bool(value)
            model._complex_cache = None
        self.refresh()

    def set_reference_policy(self, policy: Literal["common", "per_image"]) -> None:
        """Update reference policy across all logical panels."""
        if policy not in ("common", "per_image"):
            msg = "reference policy must be common or per_image"
            logger.error("%s", msg)
            raise ValueError(msg)
        for model in self.models:
            model.reference_policy = policy
            model._complex_cache = None
        self.refresh()

    def close(self) -> None:
        """Release all panel models and buffers."""
        for model in self.models:
            model.close()
        for panel in self.panels:
            panel.frame, panel.frames = None, ()
