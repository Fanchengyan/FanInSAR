"""Exercise owned display through public scientific objects."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import xarray as xr

from faninsar.network import InSARDataArray
from faninsar.timeseries import TimeSeriesDataset

if TYPE_CHECKING:
    import pytest


def test_runtime_subclass_sections_and_native_independence() -> None:
    """Subclasses extend both displays without altering native xarray."""

    class CustomArray(InSARDataArray):
        __slots__ = ()

        def _faninsar_display_sections(self) -> tuple[tuple[str, str], ...]:
            return (("HyP3", "value <unsafe>"), ("LiCSAR", "baseline"))

    view = CustomArray([1, 2], dims="x", attrs={"source": "example"})
    for rendered in (repr(view), view._repr_html_()):
        assert "faninsar.CustomArray" in rendered
        assert "HyP3" in rendered
        assert "LiCSAR" in rendered
    assert "&lt;unsafe&gt;" in view._repr_html_()
    assert repr(xr.DataArray([1])).startswith("<xarray.DataArray")
    assert "xarray.Dataset" in xr.Dataset()._repr_html_()


def test_mimebundle_projects_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Plain text and HTML share one immutable metadata snapshot."""
    from faninsar.plotting.render import _xarray_display

    calls: list[int] = []
    original = _xarray_display.project_display

    def project(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(_xarray_display, "project_display", project)
    view = TimeSeriesDataset({"phase": ("x", [1, 2])})
    bundle = view._repr_mimebundle_()
    assert calls == [1]
    assert "faninsar.TimeSeriesDataset" in bundle["text/plain"]
    assert "faninsar.TimeSeriesDataset" in bundle["text/html"]
