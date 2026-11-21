"""FanInSAR display entry points for xarray-based scientific views."""

from __future__ import annotations

from contextlib import AbstractContextManager, nullcontext
from html import escape
from typing import TYPE_CHECKING, TypeAlias, cast

import xarray as xr

from ._metadata import DisplayModel, DisplaySettings, display_settings, project_display
from .formatting import render_text
from .formatting_html import render_html

if TYPE_CHECKING:
    from collections.abc import Iterable

XarrayView: TypeAlias = xr.Dataset | xr.DataArray | xr.DataTree


def owner_title(owner: object) -> str:
    """Return the runtime title shared by the display formats."""
    return f"faninsar.{type(owner).__name__}"


def display_model(
    owner: object,
    view: XarrayView,
    *,
    suffix: str = "",
    sections: tuple[tuple[str, str], ...] = (),
) -> tuple[DisplayModel, DisplaySettings]:
    """Project one view and its display settings together."""
    settings = display_settings()
    return project_display(
        view,
        title=owner_title(owner),
        suffix=suffix,
        sections=sections,
        settings=settings,
    ), settings


def html_from_model(model: DisplayModel, settings: DisplaySettings) -> str:
    """Render a model using the public xarray display-style option."""
    if xr.get_options()["display_style"] == "text":
        return f"<pre>{escape(render_text(model, settings))}</pre>"
    return render_html(model, settings)


class FanInSARDisplayMixin:
    """Render xarray-based views using owned metadata and formatting."""

    __slots__ = ()

    def _faninsar_display_view(self) -> XarrayView:
        """Return the object supplying public metadata."""
        return cast("XarrayView", self)

    def _faninsar_display_context(self) -> AbstractContextManager[None]:
        """Return the context in which a coherent view can be projected."""
        return nullcontext()

    def _faninsar_display_sections(self) -> tuple[tuple[str, str], ...]:
        """Return additive section titles and plain text for subclasses."""
        return ()

    def _faninsar_display_model(self) -> tuple[DisplayModel, DisplaySettings]:
        """Project the current view once."""
        return display_model(
            self,
            self._faninsar_display_view(),
            sections=self._faninsar_display_sections(),
        )

    def __repr__(self) -> str:
        """Return an owned text representation."""
        with self._faninsar_display_context():
            model, settings = self._faninsar_display_model()
            return render_text(model, settings)

    def _repr_html_(self) -> str:
        """Return an owned notebook representation."""
        with self._faninsar_display_context():
            model, settings = self._faninsar_display_model()
            return html_from_model(model, settings)

    def _repr_mimebundle_(
        self, include: Iterable[str] | None = None, exclude: Iterable[str] | None = None
    ) -> dict[str, str]:
        """Return requested formats from one coherent projected snapshot."""
        requested = set(("text/plain", "text/html") if include is None else include)
        requested.intersection_update(("text/plain", "text/html"))
        if exclude is not None:
            requested.difference_update(exclude)
        if not requested:
            return {}
        with self._faninsar_display_context():
            model, settings = self._faninsar_display_model()
            result = {}
            if "text/plain" in requested:
                result["text/plain"] = render_text(model, settings)
            if "text/html" in requested:
                result["text/html"] = html_from_model(model, settings)
            return result
