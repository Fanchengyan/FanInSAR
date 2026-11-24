"""Owned notebook markup preserves safe, interactive xarray-style sections."""

from __future__ import annotations

import json

import re
from html.parser import HTMLParser
from typing import TYPE_CHECKING

import xarray as xr

from faninsar.plotting.render._metadata import project_display
from faninsar.plotting.render.formatting_html import render_html

if TYPE_CHECKING:
    from pathlib import Path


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
        if tag not in {"input", "br", "hr", "img", "meta", "link"}:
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
        if _tag in {"input", "br", "hr", "img", "meta", "link"}:
            return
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


class _FullLayout(HTMLParser):
    """Record the complete ordered content and structure of the display body."""

    _void = frozenset({"input", "br", "hr", "img", "meta", "link"})

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.events: list[tuple] = []
        self.inside = False
        self.depth = 0
        self.icon_depth = 0
        self.skip_depth = 0
        self.ids: list[str] = []
        self.labels: list[str] = []
        self.pairs: list[tuple[str, str]] = []
        self.last_control: str | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        a = dict(attrs)
        if not self.inside:
            if "xr-wrap" not in (a.get("class") or "").split():
                return
            self.inside = True
        if (
            self.skip_depth
            or tag == "style"
            or "xr-text-repr-fallback" in (a.get("class") or "").split()
        ):
            if tag not in self._void:
                self.skip_depth += 1
            return
        if self.icon_depth or tag == "svg":
            if tag not in self._void:
                self.icon_depth += 1
            return
        if tag == "input" and a.get("id"):
            self.ids.append(a["id"])
            self.last_control = a["id"]
        if tag == "label" and a.get("for"):
            self.labels.append(a["for"])
            self.pairs.append((self.last_control or "", a["for"]))
            self.last_control = None
        # IDs are random. Preserve their role, and verify linkage separately.
        kept = []
        for key, value in attrs:
            if key == "class" and value in {
                "faninsar-display",
                "xr-group-box",
                "xr-group-box-vline",
                "xr-group-box-hline",
                "xr-group-box-contents",
            }:
                continue
            if key in {"aria-label", "title", "style"}:
                continue
            if key in {"id", "for"}:
                kept.append((key, re.sub(r"-[0-9a-f-]{36}$", "-UUID", value or "")))
            else:
                kept.append((key, value))
        self.events.append(("start", tag, tuple(sorted(kept))))
        if tag not in self._void:
            self.depth += 1

    def handle_endtag(self, tag: str) -> None:
        if not self.inside:
            return
        if self.skip_depth:
            self.skip_depth -= 1
            return
        if self.icon_depth:
            self.icon_depth -= 1
            return
        if tag not in self._void:
            self.events.append(("end", tag))
            self.depth -= 1
            if not self.depth:
                self.inside = False

    def handle_data(self, data: str) -> None:
        if self.inside and not self.icon_depth and not self.skip_depth and data.strip():
            self.events.append(("text", data))


def _full_layout(html: str) -> _FullLayout:
    parser = _FullLayout()
    parser.feed(html)
    return parser


def test_frozen_complete_html_layouts() -> None:
    """Preserve every content node, row, panel, and control in frozen HTML."""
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
        expected_html = (fixtures / f"native_{name}_html.txt").read_text()
        expected = _full_layout(
            expected_html.replace(
                f"<div class='xr-obj-type'>xarray.{type(obj).__name__}</div>",
                f"<div class='xr-obj-type'>faninsar.{type(obj).__name__}</div>",
                1,
            )
        )
        actual = _full_layout(
            render_html(project_display(obj, title=f"faninsar.{type(obj).__name__}"))
        )
        assert len(actual.ids) == len(set(actual.ids))
        assert sorted(actual.ids) == sorted(actual.labels)
        assert all(control == label for control, label in actual.pairs)
        assert actual.events == expected.events


def test_original_typed_empty_and_inherited_snapshots() -> None:
    """Check original typed, empty, tree and inherited subtree representations."""
    from pathlib import Path

    from faninsar.interferograms import InSARDataArray
    from faninsar.plotting.render.formatting import render_text
    from faninsar.timeseries import TimeSeriesDataset

    tree = xr.DataTree.from_dict(
        {
            "/": xr.Dataset(coords={"x": [3, 4]}),
            "/child": xr.Dataset({"v": ("x", [1, 2])}),
        }
    )
    objects = {
        "typed_array": InSARDataArray(
            [1, 2], dims="x", coords={"x": [3, 4]}, name="example", attrs={"unit": "m"}
        ),
        "typed_dataset": TimeSeriesDataset(
            {"v": ("x", [1, 2])}, coords={"x": [3, 4]}, attrs={"unit": "m"}
        ),
        "empty": xr.Dataset(),
        "inherited_tree": tree,
        "subtree": tree["child"],
    }
    fixtures = Path(__file__).parent / "fixtures"
    for name, obj in objects.items():
        old_title = f"xarray.{type(obj).__name__}"
        title = f"faninsar.{type(obj).__name__}"
        model = project_display(obj, title=title)
        original_text = (fixtures / f"original_{name}_text.txt").read_text()
        assert render_text(model) == original_text.replace(old_title, title, 1)
        original_html = (fixtures / f"original_{name}_html.txt").read_text()
        expected = _full_layout(original_html.replace(old_title, title, 1))
        actual = _full_layout(render_html(model))
        assert len(actual.ids) == len(set(actual.ids))
        assert sorted(actual.ids) == sorted(actual.labels)
        assert all(control == label for control, label in actual.pairs)
        assert actual.events == expected.events


def test_original_dayspan_and_additive_section() -> None:
    """Keep the legacy DaySpan display and append custom sections to the baseline."""
    from pathlib import Path

    from faninsar.core.dates import DaySpan
    from faninsar.plotting.render.formatting import render_text

    fixtures = Path(__file__).parent / "fixtures"
    value = DaySpan([12, 24])
    assert repr(value) == (fixtures / "original_dayspan_text.txt").read_text()
    assert (
        _full_layout(value._repr_html_()).events
        == _full_layout((fixtures / "original_dayspan_html.txt").read_text()).events
    )

    view = xr.Dataset({"v": ("x", [1, 2])}, coords={"x": [3, 4]}, attrs={"unit": "m"})
    base = project_display(view, title="faninsar.Dataset")
    extended = project_display(
        view, title="faninsar.Dataset", sections=(("Quality", "verified"),)
    )
    assert render_text(extended) == render_text(base) + "\nQuality:\nverified"
    original = _full_layout(render_html(base)).events
    extra = _full_layout(render_html(extended)).events
    assert extra[: len(original) - 2] == original[:-2]
    assert ("text", "Quality: ") in extra
    assert ("text", "verified") in extra


def test_original_indexed_and_pairs_layouts() -> None:
    """Keep collection identity and complete expandable legacy pair details."""
    from pathlib import Path

    from faninsar import Pairs
    from faninsar.interferograms.readers._indexed import IndexedCollection

    fixtures = Path(__file__).parent / "fixtures"
    collection = IndexedCollection(
        xr.Dataset({"v": ("x", [1, 2])}, coords={"x": [3, 4]}, attrs={"unit": "m"}),
        family="scene",
        obs_dims=(),
        obs_keys=[],
        sources={},
        specs={},
        frame=None,
        attrs={},
    )
    old_text = (fixtures / "original_indexed_text.txt").read_text()
    assert repr(collection) == old_text.replace(
        "FanInSAR SceneCollection", "faninsar.IndexedCollection", 1
    )
    old_html = (fixtures / "original_indexed_html.txt").read_text()
    expected = _full_layout(
        old_html.replace("FanInSAR SceneCollection", "faninsar.IndexedCollection", 1)
    )
    actual = _full_layout(collection._repr_html_())
    assert actual.events == expected.events
    assert sorted(actual.ids) == sorted(actual.labels)
    assert all(control == label for control, label in actual.pairs)

    pairs = Pairs([["2024-01-01", "2024-01-13"]])
    assert repr(pairs) == json.loads(
        (fixtures / "original_pairs_text.json").read_text()
    )
    old_html = (
        (fixtures / "original_pairs_html.txt")
        .read_text()
        .replace(
            "faninsar.Pairs<pairs=1,dates=2>", "faninsar.Pairs&lt;pairs=1,dates=2&gt;"
        )
    )
    expected = _full_layout(old_html)
    actual = _full_layout(pairs._repr_html_())
    assert actual.events == expected.events
    assert len(actual.ids) == len(set(actual.ids))
    assert sorted(actual.ids) == sorted(actual.labels)
    assert all(control == label for control, label in actual.pairs)


def test_original_scene_layers_layout(tmp_path: Path) -> None:
    """Preserve a real scene's complete metadata and expandable controls."""
    from pathlib import Path

    from tests.io.storage.test_scene_naming import _scene

    fixtures = Path(__file__).parent / "fixtures"
    store = _scene(tmp_path)
    view = store.layers
    text = repr(view).replace(store.write_id, "WRITE_ID")
    html = view._repr_html_().replace(store.write_id, "WRITE_ID")
    assert text == (fixtures / "original_scene_layers_text.txt").read_text()
    expected = _full_layout((fixtures / "original_scene_layers_html.txt").read_text())
    actual = _full_layout(html)
    assert actual.events == expected.events
    assert len(actual.ids) == len(set(actual.ids))
    assert sorted(actual.ids) == sorted(actual.labels)
    assert all(control == label for control, label in actual.pairs)
