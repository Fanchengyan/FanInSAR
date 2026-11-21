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
    assert "<span>title :</span>" in html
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


class _SemanticHTML(HTMLParser):
    """Extract visible section and variable hierarchy from a complete snapshot."""

    def __init__(self) -> None:
        super().__init__()
        self.depth = 0
        self.capture: list[tuple[int, str, list[str]]] = []
        self.entries: list[tuple[str, str]] = []
        self.controls: list[tuple[str, bool, bool]] = []
        self.in_wrapper = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.depth += 1
        a = dict(attrs)
        classes = (a.get("class") or "").split()
        if "xr-wrap" in classes:
            self.in_wrapper = True
        if not self.in_wrapper:
            return
        for cls in ("xr-section-summary", "xr-var-name", "xr-group-name", "xr-attrs"):
            if cls in classes and cls != "xr-attrs":
                self.capture.append((self.depth, cls, []))
        if tag == "input" and a.get("class"):
            self.controls.append((a["class"], "checked" in a, "disabled" in a))

    def handle_data(self, data: str) -> None:
        for _, _, parts in self.capture:
            parts.append(data)

    def handle_endtag(self, _tag: str) -> None:
        if self.capture and self.capture[-1][0] == self.depth:
            _, cls, parts = self.capture.pop()
            self.entries.append((cls, " ".join("".join(parts).split())))
        self.depth -= 1


def _semantic(html: str) -> _SemanticHTML:
    parser = _SemanticHTML()
    parser.feed(html)
    return parser


def test_frozen_native_semantic_layouts() -> None:
    """Compare complete ordered sections, variable names and controls to baselines."""
    from pathlib import Path

    fixtures = Path(__file__).parent / "fixtures"
    objects = {
        "array": xr.DataArray(
            [1, 2], dims="x", coords={"x": [3, 4]}, name="example", attrs={"unit": "m"}
        ),
        "dataset": xr.Dataset(
            {"v": ("x", [1, 2])}, coords={"x": [3, 4]}, attrs={"unit": "m"}
        ),
        "tree": xr.DataTree.from_dict(
            {
                "/": xr.Dataset({"a": ("x", [1])}),
                "/child": xr.Dataset({"b": ("y", [2])}),
                "/child/grand": xr.Dataset({"c": ("z", [3])}),
            }
        ),
    }
    for name, obj in objects.items():
        expected = _semantic((fixtures / f"native_{name}_html.txt").read_text())
        actual = _semantic(render_html(project_display(obj, title="faninsar.Test")))
        assert actual.entries == expected.entries
        assert actual.controls == expected.controls


def test_auto_thresholds_explicit_groups_and_empty_tree() -> None:
    """Automatic and explicit collapse states follow the native sections."""
    ds = xr.Dataset(
        {f"v{i}": ("x", [i]) for i in range(16)}, attrs={f"a{i}": i for i in range(11)}
    )
    model = project_display(ds, title="faninsar.Test")
    actual = _semantic(render_html(model))
    # Frozen semantic baseline from xarray 2025.12.0, independent of the
    # installed xarray version and unstable element identifiers.
    assert actual.entries == [
        ("xr-section-summary", "Dimensions:"),
        ("xr-section-summary", "Data variables: (16)"),
        *(("xr-var-name", f"v{i}") for i in range(16)),
        ("xr-section-summary", "Attributes: (11)"),
    ]
    assert actual.controls == [
        ("xr-section-summary-in", False, True),
        ("xr-section-summary-in", False, False),
        *[("xr-var-attrs-in", False, True), ("xr-var-data-in", False, False)] * 16,
        ("xr-section-summary-in", False, False),
    ]
    tree = xr.DataTree.from_dict(
        {"/": xr.Dataset(), "/a": xr.Dataset(), "/b": xr.Dataset()}
    )
    with xr.set_options(display_expand_groups=False):
        actual = _semantic(render_html(project_display(tree, title="faninsar.Tree")))
    assert actual.entries == [
        ("xr-section-summary", "Groups: (2)"),
        ("xr-group-name", "/a"),
        ("xr-group-name", "/b"),
    ]
    assert actual.controls == [("xr-section-summary-in", False, False)]
    assert "grid-template-columns: 100%; grid-column: 1 / -1" in render_html(
        project_display(tree, title="faninsar.Tree")
    )


def test_domain_text_mode_fallback() -> None:
    """Legacy values have informative owned fallbacks in both display modes."""
    from faninsar import Pairs
    from faninsar.core.dates import DaySpan
    from faninsar.plotting.render.formatting_html import array_repr, pairs_repr

    class CustomPairs(Pairs):
        pass

    values = [
        (
            pairs_repr,
            CustomPairs([["2024-01-01", "2024-01-13"]]),
            "CustomPairs",
            "2024-01-01",
        ),
        (array_repr, DaySpan([12, 24]), "DaySpan", "24"),
    ]
    for renderer, value, title, data in values:
        html = renderer(value)
        assert f"faninsar.{title}" in html
        fallback = html.split("xr-text-repr-fallback'>", 1)[1].split("</pre>", 1)[0]
        assert data in fallback
        with xr.set_options(display_style="text"):
            plain = renderer(value)
        assert plain.startswith("<pre>")
        assert f"faninsar.{title}" in plain
        assert data in plain
