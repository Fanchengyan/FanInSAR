"""Owned notebook markup preserves safe, interactive xarray-style sections."""

from __future__ import annotations

import re
from html.parser import HTMLParser

import xarray as xr

from faninsar.plotting.render._metadata import project_display
from faninsar.plotting.render.formatting_html import render_html


class _Elements(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.ids: list[str] = []
        self.controls: list[str] = []
        self.labels: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if values.get("id"):
            self.ids.append(values["id"])
        if tag == "input" and values.get("id"):
            self.controls.append(values["id"])
        if tag == "label" and values.get("for"):
            self.labels.append(values["for"])


def test_sections_escaping_and_independent_controls() -> None:
    """Repeated displays have unique IDs and never interpret metadata as markup."""
    dataset = xr.Dataset(
        {"<bad>": ("x", [1, 2], {"note": "<script>alert(1)</script>"})},
        coords={"x": [0, 1]},
        attrs={"title": "<img src=x>"},
    )
    model = project_display(dataset, title="faninsar.Test")
    html = render_html(model) + render_html(model)
    elements = _Elements()
    elements.feed(html)
    assert len(elements.ids) == len(set(elements.ids))
    assert set(elements.controls) == set(elements.labels)
    assert "<script>" not in html
    assert "<img src=x>" not in html
    assert "&lt;script&gt;" in html
    assert "&lt;bad&gt;" in html
    assert all(
        section in html
        for section in ("Dimensions", "Coordinates", "Data variables", "Attributes")
    )
    assert ".faninsar-display .xr-section-summary-in:checked" in html
    assert "<svg aria-hidden='true'" in html


def test_tree_sections_nested_and_text_fallback() -> None:
    """Nested groups retain connecting lines and a projected text fallback."""
    tree = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(),
            "/child": xr.Dataset({"v": ("x", [1])}),
            "/child/grand": xr.Dataset(),
        }
    )
    model = project_display(tree, title="faninsar.Tree")
    html = render_html(model)
    assert "child" in html
    assert "grand" in html
    assert html.split("</style>", 1)[1].count("border-right: 0.2em solid;") == 2
    assert "xr-text-repr-fallback" in html
    with xr.set_options(display_style="text"):
        plain = render_html(model)
    assert plain.startswith("<pre>")
    assert "faninsar.Tree" in plain
    assert not re.search(r"<style", plain)
