"""Exercise Stack product display through the public notebook entry point."""

# ruff: noqa: INP001

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import numpy as np
import pytest
import xarray as xr

from tests.stack.test_indexed_stack import _stack_with_ifg
from tests.stack.test_reference_points import _stack, _write_geo_unwrapped

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("family", ["scenes", "interferograms", "timeseries"])
def test_product_tree_display_collapses_only_sole_default(
    tmp_path: Path, family: str
) -> None:
    """Show the default at its family until a named sibling is published."""
    if family == "timeseries":
        stack = _stack(tmp_path, dates=("20240101", "20240113"))
        _write_geo_unwrapped(stack, {"20240101_20240113": np.ones((1, 1))})
        stack.invert_timeseries()
        variable, coordinate = "cumulative_phase", "dates"
    else:
        stack = _stack_with_ifg(tmp_path)
        variable, coordinate = (
            ("slc", "dates") if family == "scenes" else ("wrapped_phase", "pairs")
        )

    default = getattr(stack, family).default
    assert variable in default
    assert coordinate in default.coords
    assert stack[f"/{family}/default"].dataset.identical(default)

    def check_display(named: bool) -> None:
        with xr.set_options(display_style="html"):
            bundle = stack._repr_mimebundle_()
        text, html = bundle["text/plain"], bundle["text/html"]
        text_headers = set(re.findall(r"(?:Group|\w+Dataset): /[\w/]*", text))
        html_headers = set(re.findall(r"class=['\"]xr-group-name['\"]>([^<]+)", html))
        assert "xr-sections" in html
        for product_family in ("scenes", "interferograms", "timeseries"):
            path = f"/{product_family}"
            dataset_type = {
                "scenes": "SceneDataset",
                "interferograms": "InterferogramDataset",
                "timeseries": "TimeSeriesDataset",
            }[product_family]
            if product_family == family:
                label = "Group" if named else dataset_type
                assert f"{label}: {path}" in text_headers
                assert f"{label}: {path}" in html_headers
            expanded = named and product_family == family
            for child in ("default", "example"):
                group = f"{path}/{child}"
                header = f"{dataset_type}: {group}"
                assert (
                    any(item.endswith(f": {group}") for item in text_headers)
                    == expanded
                )
                assert (
                    any(item.endswith(f": {group}") for item in html_headers)
                    == expanded
                )
                if expanded:
                    assert header in text_headers
                    assert header in html_headers
        assert variable in text
        assert variable in html
        assert coordinate in text
        assert coordinate in html

    check_display(named=False)
    getattr(stack, f"add_{family}")("example", default)
    assert getattr(stack, family).default.identical(default)
    assert stack[f"/{family}/default"].dataset.identical(default)
    assert stack[f"/{family}/example"].dataset.identical(getattr(stack, family).example)
    check_display(named=True)
