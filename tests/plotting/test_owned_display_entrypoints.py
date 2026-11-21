"""Exercise owned display through public scientific objects."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import xarray as xr

from faninsar.network import InSARDataArray
from faninsar.timeseries import TimeSeriesDataset

if TYPE_CHECKING:
    from pathlib import Path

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


def test_real_owned_displays_do_not_use_native_renderers_or_compute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Display public lazy products without native formatting or sample reads."""
    import dask.array as da
    import numpy as np
    import xarray.core.formatting as native_text
    import xarray.core.formatting_html as native_html
    from dask import delayed
    from dask.callbacks import Callback

    from faninsar.network.layers import ProductLayer
    from faninsar.network.readers import _indexed
    from tests.network.test_indexed_collections import _stack_with_bursts

    view = _stack_with_bursts(tmp_path).scenes
    lazy = TimeSeriesDataset(
        {
            "value": (
                "x",
                da.from_delayed(
                    delayed(lambda: np.array([1]))(), shape=(1,), dtype=int
                ),
            )
        }
    )

    def forbidden(*_args: Any, **_kwargs: Any) -> Any:
        message = "display invoked a native renderer or read lazy data"
        raise AssertionError(message)

    for module, names in (
        (native_text, ("array_repr", "dataset_repr", "datatree_repr")),
        (
            native_html,
            ("array_repr", "dataset_repr", "datatree_repr", "_load_static_files"),
        ),
    ):
        for name in names:
            monkeypatch.setattr(module, name, forbidden)
    monkeypatch.setattr(ProductLayer, "read", forbidden)
    monkeypatch.setattr(_indexed, "_array_support", forbidden)
    with Callback(pretask=forbidden):
        for obj in (view, lazy):
            assert "faninsar." in repr(obj)
            assert "faninsar." in obj._repr_html_()
