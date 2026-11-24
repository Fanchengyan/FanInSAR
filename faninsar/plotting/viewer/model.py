"""Selection and scientific display state shared by dataset viewers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from faninsar.core.variable_role import VariableRole, validate_variable_role
from faninsar.logging import setup_logger
from faninsar.processing.errors import InvalidProcessingStateError

logger = setup_logger(__name__)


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


class FrameModel:
    """Own selection, reference and scale state for one scientific leaf."""

    def __init__(
        self,
        dataset: Any,
        *,
        variable: str | None = None,
        ref_points: object = "inherit",
        component: Literal["amplitude", "phase"] | None = None,
        full_resolution: bool = False,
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
        self.dataset = dataset
        self.full_resolution = bool(full_resolution)
        if component not in (None, "amplitude", "phase"):
            logger.error("invalid complex component %r", component)
            msg = "component must be amplitude or phase"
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
        self._manual_limits: tuple[float, float] | None = None
        self.current: Frame | None = None
        self.error: str | None = None
        self._last_subset: dict[str, np.ndarray] = {}
        self._reference_status: str | None = None
        if self.variable:
            self._select_variable(self.variable)
            try:
                self._render()
            except ValueError as error:
                self.error = str(error)
        else:
            self.error = "No eligible spatial raster with y and x dimensions"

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
        self.observation_axis = next(
            (axis for axis in ("dates", "pairs") if axis in arr.dims), None
        )
        self.observation_labels = (
            self._labels(self.observation_axis) if self.observation_axis else ()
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
        self._select_variable(name)
        self._manual_limits = None
        return self._render()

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
        self.full_resolution = bool(value)
        return self._render()

    def set_component(
        self, component: Literal["amplitude", "phase"] | None
    ) -> Frame | None:
        """Set the explicit complex projection for the current variable.

        Parameters
        ----------
        component : {"amplitude", "phase"} or None
            Complex-value projection.

        Returns
        -------
        Frame or None
            Updated frame, or None when no frame is available.

        Raises
        ------
        ValueError
            If the projection is unsupported.

        """
        if component not in (None, "amplitude", "phase"):
            logger.error("invalid complex component %r", component)
            msg = "component must be amplitude or phase"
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
        self.reference_policy = policy
        return self._render()

    def set_scale_mode(self, mode: Literal["locked", "per_frame"]) -> Frame | None:
        """Select locked or per-frame scaling.

        Parameters
        ----------
        mode : {"locked", "per_frame"}
            Display scale policy.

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
        self.scale_mode = mode
        return self._render()

    def set_limits(self, vmin: float | None, vmax: float | None) -> Frame | None:
        """Set explicit display limits.

        Parameters
        ----------
        vmin, vmax : float
            Finite, strictly increasing display limits.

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
        self._manual_limits = (float(vmin), float(vmax))
        return self._render()

    def reset_limits(self) -> Frame | None:
        """Reset the current variable's automatic scale.

        Returns
        -------
        Frame or None
            Updated frame, or None when no frame is available.

        """
        self._manual_limits = None
        self._limits.pop(self.variable, None)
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
            VariableRole.UNWRAPPED_PHASE,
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
            try:
                support = original.valid_mask
            except (AttributeError, ValueError, InvalidProcessingStateError):
                support = full_view.coords.get("valid_mask")
            if self.observation_axis and index is not None:
                arr = arr.isel({self.observation_axis: index})
                if support is not None and self.observation_axis in support.dims:
                    support = support.isel({self.observation_axis: index})
            if "bursts" in arr.dims and self.burst is not None:
                arr = arr.sel(bursts=self.burst)
                if support is not None and "bursts" in support.dims:
                    support = support.sel(bursts=self.burst)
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
        role = getattr(original, "role", None)
        try:
            support = original.valid_mask
        except (AttributeError, ValueError, InvalidProcessingStateError):
            support = self.dataset.coords.get("valid_mask")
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
            support = support.transpose("y", "x")
        if role is None and type(self.dataset).__name__ == "TimeSeriesDataset":
            role_names = {
                "los_displacement": VariableRole.DISPLACEMENT,
                "cumulative_phase": VariableRole.CUMULATIVE_PHASE,
                "residual_phase": VariableRole.RESIDUAL_PHASE,
            }
            if self.variable in role_names:
                role = validate_variable_role(arr, role_names[self.variable])
        is_complex = np.issubdtype(arr.dtype, np.complexfloating)
        if is_complex and self.component is None:
            msg = "complex values require explicit amplitude or phase projection"
            logger.error("%s", msg)
            raise ValueError(msg)
        if is_complex:
            role = (
                VariableRole.AMPLITUDE
                if self.component == "amplitude"
                else VariableRole.PHASE
            )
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
            if values.shape != (len(rows), len(cols)) or valid.shape != values.shape:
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
                        np.searchsorted(cols, col0), np.searchsorted(cols, col0 + 512)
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
        if is_complex:
            values = (
                np.abs(values) if self.component == "amplitude" else np.angle(values)
            )
        markers = None
        if (
            self.reference_enabled
            and "scene" not in type(self.dataset).__name__.lower()
        ):
            try:
                values, markers = self._reference(original, values, role)
            except ValueError as error:
                self.error = str(error)
                raise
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
        finite = values[valid & np.isfinite(values)]
        if role == VariableRole.PHASE:
            limits = (-np.pi, np.pi)
        elif role == VariableRole.COHERENCE:
            limits = (0.0, 1.0)
        elif finite.size:
            if role in {
                VariableRole.UNWRAPPED_PHASE,
                VariableRole.CUMULATIVE_PHASE,
                VariableRole.DISPLACEMENT,
                VariableRole.RESIDUAL_PHASE,
            }:
                absolute = np.abs(finite)
                limit = float(np.percentile(absolute, 98))
                if limit == 0:
                    limit = float(np.max(absolute))
                limits = (-limit, limit) if limit else (-1.0, 1.0)
                if self.scale_mode == "locked":
                    if float(np.ptp(finite)) > 0:
                        self._limits.setdefault(self.variable, limits)
                    limits = self._limits.get(self.variable, limits)
            else:
                if role in {VariableRole.MASK, VariableRole.LABELS}:
                    low, high = float(np.min(finite)) - 0.5, float(np.max(finite)) + 0.5
                else:
                    low, high = (
                        float(value) for value in np.percentile(finite, (2, 98))
                    )
                    if low == high:
                        low, high = float(np.min(finite)), float(np.max(finite))
                limits = (low, high) if low < high else (low - 0.5, high + 0.5)
                if (
                    role not in {VariableRole.MASK, VariableRole.LABELS}
                    and self.scale_mode == "locked"
                ):
                    if float(np.ptp(finite)) > 0:
                        self._limits.setdefault(self.variable, limits)
                    limits = self._limits.get(self.variable, limits)
        else:
            limits = (0.0, 1.0)
        if self._manual_limits is not None:
            limits = self._manual_limits
        title = " ".join(
            str(x)
            for x in (self.variable, self.observation, self.burst)
            if x is not None
        )
        look_coord = self.dataset.coords.get("looks")
        looks = self.dataset.attrs.get("looks")
        if look_coord is not None:
            looks = look_coord.item() if look_coord.ndim == 0 else None
        if looks is not None:
            from faninsar.core.sar_tools import Look

            if isinstance(looks, Look):
                looks = tuple(looks)
            if (
                isinstance(looks, (tuple, list))
                and len(looks) == 2
                and all(
                    isinstance(value, (int, np.integer))
                    and not isinstance(value, (bool, np.bool_))
                    and value > 0
                    for value in looks
                )
            ):
                title += f" | looks=({looks[0]}, {looks[1]})"
        grid_identity = self.dataset.attrs.get("grid_identity")
        if isinstance(grid_identity, str) and grid_identity:
            title += f" | grid={grid_identity[:12]}"
        if self.dataset.attrs.get("reference") is not None:
            title += " | stored spatial datum"
        temporal = self.dataset.attrs.get("temporal_reference")
        if temporal is not None:
            title += f" | temporal reference {temporal}"
        if self._reference_status:
            title += f" | {self._reference_status}"
        self.current = Frame(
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
        )
        return self.current
