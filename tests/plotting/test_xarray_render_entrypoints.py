"""Exercise explicit render entry points and notebook display together."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import xarray as xr

from faninsar import Pairs
from faninsar.core.dates import DaySpan
from faninsar.interferograms import InSARDataArray
from faninsar.plotting.render import formatting_html
from faninsar.timeseries import TimeSeriesDataset
from tests.interferograms.test_indexed_collections import _stack_with_bursts

if TYPE_CHECKING:
    from pathlib import Path


def _normalized(html: str) -> str:
    """Remove xarray's nondeterministic element identifiers."""
    return re.sub(
        r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
        "UUID",
        html,
    )


@pytest.mark.parametrize("style", ["html", "text"])
def test_xarray_render_entry_points_follow_notebook_display(
    tmp_path: Path, style: str
) -> None:
    """Render native and owned arrays, datasets, and trees by their own hooks."""
    stack = _stack_with_bursts(tmp_path)
    objects = (
        (
            formatting_html.array_repr,
            InSARDataArray([1], dims="x"),
            "faninsar.InSARDataArray",
        ),
        (formatting_html.array_repr, xr.DataArray([1], dims="x"), "xarray.DataArray"),
        (
            formatting_html.dataset_repr,
            TimeSeriesDataset({"a": ("x", [1])}),
            "faninsar.TimeSeriesDataset",
        ),
        (formatting_html.dataset_repr, stack.scenes.default, "faninsar.BurstRadarSceneDataset"),
        (formatting_html.dataset_repr, xr.Dataset({"a": ("x", [1])}), "xarray.Dataset"),
        (formatting_html.datatree_repr, stack, "faninsar._S1LocalStack"),
        (formatting_html.datatree_repr, xr.DataTree(), "xarray.DataTree"),
    )
    with xr.set_options(display_style=style):
        for render, obj, title in objects:
            html = render(obj)
            assert _normalized(html) == _normalized(obj._repr_html_())
            assert title in html


def test_domain_value_renderers_keep_their_sections() -> None:
    """Domain values retain their specialized layouts and runtime title."""
    days = DaySpan([12, 24])
    assert "faninsar.DaySpan" in formatting_html.array_repr(days)
    assert "<th>total</th>" in formatting_html.array_repr(days)

    class CustomPairs(Pairs):
        """Pair subclasses retain their identity in the domain renderer."""

    pairs = CustomPairs([["2024-01-01", "2024-01-13"]])
    html = formatting_html.pairs_repr(pairs)
    assert "faninsar.CustomPairs" in html
    assert "faninsar.CustomPairs&lt;pairs=1,dates=2&gt;" in html
    assert "faninsar.Pairs" not in html
    assert "Pairs" in html


def test_xarray_subclasses_can_delegate_to_render_entry_points() -> None:
    """Explicit base dispatch avoids recursion through subclass HTML hooks."""

    class DelegatingArray(xr.DataArray):
        __slots__ = ()
        _repr_html_ = formatting_html.array_repr

    class DelegatingDataset(xr.Dataset):
        __slots__ = ()
        _repr_html_ = formatting_html.dataset_repr

    class DelegatingTree(xr.DataTree):
        __slots__ = ()
        _repr_html_ = formatting_html.datatree_repr

    class OwnedDelegatingArray(InSARDataArray):
        __slots__ = ()
        _repr_html_ = formatting_html.array_repr

    for obj, title in (
        (DelegatingArray([1]), "xarray.DelegatingArray"),
        (DelegatingDataset(), "xarray.DelegatingDataset"),
        (DelegatingTree(), "xarray.DelegatingTree"),
        (OwnedDelegatingArray([1]), "faninsar.OwnedDelegatingArray"),
    ):
        assert title in obj._repr_html_()
