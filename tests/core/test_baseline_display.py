"""Public Baselines display and provenance contracts."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from IPython.core.formatters import DisplayFormatter

from faninsar import Baselines, Pairs


def test_provenance_survives_binding_without_reference_acquisition() -> None:
    """A selected graph retains its original scientific reference and values."""
    dates = pd.date_range("2020-01-01", periods=3)
    original = Baselines(
        dates, [0, 3, np.nan], kind="perpendicular", units="m", reference_date=dates[0]
    )
    selected = original.sel(pairs=Pairs.from_names(["20200102_20200103"]))

    assert selected.kind == "perpendicular"
    assert selected.units == "m"
    assert selected.reference_date == pd.Timestamp("2020-01-01")
    assert selected.reference_date not in selected.dates
    np.testing.assert_allclose(selected.values, [3, np.nan], equal_nan=True)
    for name in ("kind", "units", "reference_date"):
        with pytest.raises(AttributeError):
            setattr(selected, name, None)
    unknown = Baselines(dates, [0, 3, 4])
    assert (unknown.kind, unknown.units, unknown.reference_date) == (None, None, None)
    assert Baselines([], [], reference_date=pd.NaT).reference_date is None


def test_text_and_ipython_html_show_values_and_metadata() -> None:
    """Standard IPython formatting exposes the same meaningful acquisition data."""
    pairs = Pairs.from_names(["20200101_20200102", "20200102_20200103"])
    baseline = Baselines(
        pairs.dates,
        [0, np.nan, -2.5],
        pairs,
        kind="perpendicular",
        units="m",
        reference_date="2020-01-01",
    )
    with xr.set_options(
        display_style="html", display_default_indexes=True, display_width=200
    ):
        bundle, _ = DisplayFormatter().format(baseline)
    plain = bundle["text/plain"]
    html = bundle["text/html"]
    for content in (plain, html):
        assert "Baselines" in content
        assert "baseline" in content
        assert "dates" in content
        assert "perpendicular" in content
        assert "-2.5" in content
        assert "nan" in content.lower()
        assert "Coordinates" in content
        assert "Attributes" in content
    assert "pairs" in html
    assert "Indexes" in html
    assert "valid_count" not in plain
    assert "value_range" not in plain
    assert "<svg" in html
    assert "<svg" not in plain
    assert "Data variables" not in plain
    assert "Data variables" not in html
    assert html.index("<svg") < html.index("Values:")
    assert "dates: 3" in plain
    assert "(pairs)" in plain
    for content in (plain, html):
        coordinates = content.split("Coordinates:", 1)[1].split("Attributes:", 1)[0]
        assert "2020-01-01" in coordinates
        assert "2020-01-03" in coordinates


def test_display_bounds_and_text_style() -> None:
    """Large eager value previews honor the xarray display row limit."""
    dates = pd.date_range("2020-01-01", periods=20)
    baseline = Baselines(dates, np.arange(20))
    with xr.set_options(display_max_rows=4, display_style="text"):
        plain = repr(baseline)
        bundle, _ = DisplayFormatter().format(baseline)
    assert "dates: 20" in plain
    assert "Coordinates:" in plain
    assert "<pre>" in bundle["text/html"]
    assert "<svg" not in bundle["text/html"]
    assert "<svg" not in plain


def test_empty_unknown_and_runtime_subclass_display() -> None:
    """Empty and unknown inputs remain truthful and preserve runtime identity."""

    class NamedBaselines(Baselines):
        pass

    baseline = NamedBaselines([], [])
    for content in (repr(baseline), baseline._repr_html_()):
        assert "NamedBaselines" in content
        assert "perpendicular" not in content
    assert "<th scope='row'>Reference</th><td>—</td><td>—</td>" in (
        baseline._repr_html_()
    )


@pytest.mark.parametrize(
    ("pairs", "count"),
    [(None, "None"), (Pairs([]), "0"), (Pairs.from_names(["20200101_20200102"]), "1")],
)
def test_summary_header_reports_pair_binding(pairs: Pairs | None, count: str) -> None:
    """The title distinguishes unbound, empty and populated pair coordinates."""
    dates = pd.date_range("2020-01-01", periods=2)
    baseline = Baselines(dates, [1, 2], pairs)
    for content in (repr(baseline), baseline._repr_html_()):
        assert f"dates: 2, pairs: {count}" in content


def test_summary_and_values_preview() -> None:
    """Show extrema, reference and bounded head and tail in a collapsed table."""
    dates = pd.date_range("2020-01-01", periods=10)
    baseline = Baselines(
        dates, [0, 4, 3, 2, 1, 6, 7, 8, 9, -5], units="m", reference_date=dates[1]
    )
    with xr.set_options(display_max_rows=4):
        html = baseline._repr_html_()
    summary = html.split("<div class='baseline-summary'>", 1)[1].split(
        "<div class='baseline-graph'>", 1
    )[0]
    assert "<th scope='row'>Minimum</th><td>-5 m</td><td>2020-01-10</td>" in summary
    assert "<th scope='row'>Maximum</th><td>9 m</td><td>2020-01-09</td>" in summary
    assert "<th scope='row'>Reference</th><td>4 m</td><td>2020-01-02</td>" in summary
    assert html.index("baseline-summary'>") < html.index("baseline-graph'>")
    graph_position = html.index("<svg")
    assert (
        graph_position
        < html.index("Values:")
        < html.index("Coordinates:", graph_position)
    )
    values = html.split("<table class='baseline-values'>", 1)[1].split("</table>", 1)[0]
    for date in ("2020-01-01", "2020-01-02", "2020-01-09", "2020-01-10"):
        assert date in values
    assert "2020-01-05" not in values
    assert "…" in values
    section = html.split("Values:", 1)[0].rsplit("<input", 1)[1]
    assert "checked" not in section
    assert "<div class='xr-section-inline-details'>float32</div>" in html


@pytest.mark.parametrize("reference_date", [None, "2020-01-02", "2019-12-31"])
def test_summary_unavailable_reference(reference_date: str | None) -> None:
    """Unknown, nonfinite and absent reference values are not invented."""
    baseline = Baselines(
        pd.date_range("2020-01-01", periods=2),
        [1, np.nan],
        reference_date=reference_date,
    )
    html = baseline._repr_html_()
    date = reference_date if reference_date is not None else "—"
    assert f"<th scope='row'>Reference</th><td>—</td><td>{date}</td>" in html


def test_nisar_temporal_baselines_carry_first_acquisition_reference() -> None:
    """The NISAR parser describes its derived temporal baseline in days."""
    from faninsar.missions.nisar.gunw import NISAR

    pairs = Pairs.from_names(["20200101_20200113", "20200113_20200125"])
    baseline = NISAR.parse_baselines(None, pairs=pairs)
    assert (baseline.kind, baseline.units) == ("temporal", "days")
    assert baseline.reference_date == pd.Timestamp("2020-01-01")
    assert baseline.pairs.names.tolist() == pairs.names.tolist()
    np.testing.assert_allclose(baseline.values, [0, 12, 24])


def test_html_sections_and_metadata_are_safe() -> None:
    """Shared sections expose their controls and escape metadata."""
    from html.parser import HTMLParser

    class Sections(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.inputs = {}
            self.labels = {}
            self.current_label = None

        def handle_starttag(
            self, tag: str, attrs: list[tuple[str, str | None]]
        ) -> None:
            attributes = dict(attrs)
            if tag == "input" and attributes.get("class") == "xr-section-summary-in":
                self.inputs[attributes["id"]] = "checked" in attributes
            if tag == "label" and attributes.get("class") == "xr-section-summary":
                self.current_label = attributes["for"]

        def handle_data(self, data: str) -> None:
            if self.current_label and data.strip():
                self.labels[data.strip().rstrip(":")] = self.current_label

        def handle_endtag(self, tag: str) -> None:
            if tag == "label":
                self.current_label = None

    pairs = Pairs.from_names(["20200101_20200102"])
    baseline = Baselines(pairs.dates, [1, 2], pairs, units="<unsafe>")
    html = baseline._repr_html_()
    parsed = Sections()
    parsed.feed(html)
    assert parsed.inputs[parsed.labels["Attributes"]]
    assert "Pairs" not in parsed.labels
    assert "&lt;unsafe&gt;" in html
    assert "<unsafe>" not in html


def test_nisar_empty_pairs_have_no_reference() -> None:
    """An empty temporal graph has no first acquisition reference."""
    from faninsar.missions.nisar.gunw import NISAR

    baseline = NISAR.parse_baselines(None, pairs=Pairs([]))
    assert len(baseline) == 0
    assert baseline.pairs is not None
    assert len(baseline.pairs) == 0
    assert baseline.reference_date is None
    assert (baseline.kind, baseline.units) == ("temporal", "days")


def test_legacy_pinned_baseline_without_metadata_reopens() -> None:
    """Old physical evidence keeps measured values and unknown provenance."""
    from faninsar.interferograms.readers._pinned_physical import restore

    dataset = xr.Dataset(
        {"phase": (("pairs", "y", "x"), np.zeros((1, 1, 1)))},
        coords={"pairs": ["20200101_20200102"], "y": [0], "x": [0]},
    )
    evidence = {
        "family": "interferogram",
        "obs_dims": ["pairs"],
        "obs_keys": [["20200101_20200102"]],
        "shape": [1, 1],
        "domain": "radar",
        "crs": None,
        "transform": None,
        "grid_identity": None,
        "multilook": [1, 1],
        "spatial_origin": [0, 0],
        "baseline": {"dates": ["2020-01-01", "2020-01-02"], "values": [0, None]},
    }
    source = restore(dataset, dataset, evidence)
    baseline = source._provider.baseline
    assert (baseline.kind, baseline.units, baseline.reference_date) == (
        None,
        None,
        None,
    )
    np.testing.assert_allclose(baseline.values, [0, np.nan], equal_nan=True)
    selected = baseline.sel(pairs=Pairs.from_names(["20200101_20200102"]))
    np.testing.assert_allclose(selected.values, [0, np.nan], equal_nan=True)
    assert selected.pairs.names.tolist() == ["20200101_20200102"]


def test_nonfinite_values_and_unsorted_duplicate_dates_are_preserved() -> None:
    """Display avoids synthetic summaries and retains measured values."""
    baseline = Baselines(
        pd.to_datetime(["2020-01-05", "2020-01-01", "2020-01-05"]),
        [np.nan, np.inf, -np.inf],
    )
    plain = repr(baseline)
    assert "value_range" not in plain
    assert "valid_count" not in plain
    np.testing.assert_array_equal(baseline.values, [np.nan, np.inf, -np.inf])


def test_bound_pair_html_preview_is_bounded() -> None:
    """Pair details do not eagerly render an unbounded label list."""
    dates = pd.date_range("2020-01-01", periods=31)
    names = [
        f"{a:%Y%m%d}_{b:%Y%m%d}" for a, b in zip(dates[:-1], dates[1:], strict=True)
    ]
    pairs = Pairs.from_names(names)
    baseline = Baselines(pairs.dates, np.arange(len(pairs.dates)), pairs)
    with xr.set_options(display_max_rows=4):
        html = baseline._repr_html_()
    assert names[0] in html
    assert names[15] not in html
    assert "..." in html


def test_graph_uses_finite_values_and_only_bound_pairs() -> None:
    """Node positions show signed values; missing endpoints have no edge."""
    from xml.etree import ElementTree as ET

    from faninsar.plotting.render._baseline_svg import baseline_svg

    dates = pd.date_range("2020-01-01", periods=4)
    pairs = Pairs.from_names(["20200101_20200103", "20200102_20200104"])
    bound = Baselines(dates, [-2, np.nan, 4, 1], pairs)
    graph = ET.fromstring(baseline_svg(bound))
    ns = {"svg": "http://www.w3.org/2000/svg"}
    nodes = graph.findall(".//svg:circle", ns)
    edges = graph.findall(".//svg:line", ns)
    assert len(nodes) == 3
    assert len(edges) == 0
    x = [float(node.attrib["cx"]) for node in nodes]
    y = [float(node.attrib["cy"]) for node in nodes]
    assert x[0] < x[1] < x[2]
    assert y[1] < y[2] < y[0]
    unbound = ET.fromstring(baseline_svg(Baselines(dates, [-2, np.nan, 4, 1])))
    assert not unbound.findall(".//svg:line", ns)


def test_graph_large_inputs_are_omitted_and_native_xarray_unchanged() -> None:
    """Large datasets do not render a misleading sampled graph."""
    dates = pd.date_range("2020-01-01", periods=501)
    baseline = Baselines(dates, np.arange(501))
    html = baseline._repr_html_()
    assert 'role="img"' not in html
    assert "sampled" not in html.lower()
    native = xr.DataArray([1, 2], dims="dates", name="baseline")
    assert "faninsar-display" not in native._repr_html_()


def test_graph_draws_only_consecutive_available_bound_edges() -> None:
    """Long edges and edges crossing missing measurements are omitted."""
    from xml.etree import ElementTree as ET

    from faninsar.plotting.render._baseline_svg import baseline_svg

    dates = pd.date_range("2020-01-01", periods=4)
    pairs = Pairs.from_names(
        ["20200101_20200102", "20200101_20200103", "20200103_20200104"]
    )
    graph = ET.fromstring(baseline_svg(Baselines(dates, [0, 1, np.nan, 3], pairs)))
    ns = {"svg": "http://www.w3.org/2000/svg"}
    assert len(graph.findall(".//svg:line", ns)) == 1


def test_empty_graph_and_xarray_section_parity() -> None:
    """Empty arrays omit the graph; nonempty arrays retain normal xarray sections."""
    empty = Baselines([], [])
    assert 'role="img"' not in empty._repr_html_()
    dates = pd.date_range("2020-01-01", periods=2)
    owned = Baselines(dates, [0, 1], units="m")
    native = xr.DataArray(
        [0, 1], dims="dates", coords={"dates": dates}, attrs={"units": "m"}
    )
    with xr.set_options(display_style="html", display_default_indexes=True):
        for array in (owned, native):
            plain = repr(array)
            html = array._repr_html_()
            for section in ("Coordinates", "Attributes"):
                assert section in plain
                assert section in html
            assert "Indexes" in html
            assert "Show/Hide data repr" in html


def test_timezone_aware_coordinate_preview_keeps_local_offset() -> None:
    """The date coordinate preview retains the actual timezone-aware labels."""
    dates = pd.date_range("2020-01-01", periods=2, tz="Australia/Sydney")
    baseline = Baselines(dates, [0, 1])
    with xr.set_options(display_width=200):
        for content in (repr(baseline), baseline._repr_html_()):
            coordinates = content.split("Coordinates:", 1)[1].split("Attributes:", 1)[0]
            assert "2020-01-01" in coordinates
            assert "+11:00" in coordinates


def test_coordinate_contract_and_snapshots_are_isolated() -> None:
    """Public coordinates describe both graph states without sharing storage."""
    dates = pd.date_range("2020-01-01", periods=2)
    pairs = Pairs.from_names(["20200101_20200102"])
    values = np.array([3, 8], dtype=np.float32)
    baseline = Baselines(dates, values, pairs, reference_date=dates[0])
    values[0] = -1
    assert dict(baseline.sizes) == {"dates": 2, "pairs": 1}
    assert baseline.coords["dates"].dims == ("dates",)
    assert baseline.coords["pairs"].dims == ("pairs",)
    assert baseline.coords["reference_date"].dims == ()
    assert baseline.coords["reference_date"].values == np.datetime64("2020-01-01")
    pair_coordinate = baseline.coords["pairs"]
    try:
        pair_coordinate.values[0] = "changed"
    except ValueError:
        pass  # A read-only snapshot is also isolated.
    assert baseline.coords["pairs"].values.tolist() == ["20200101_20200102"]
    np.testing.assert_allclose(baseline.values, [3, 8])
    unbound = Baselines(dates, [3, 8])
    assert unbound.coords["pairs"].dims == ()
    assert unbound.coords["pairs"].item() is None
    assert unbound.coords["reference_date"].item() is None
    empty = Baselines(dates, [3, 8], Pairs([]))
    assert empty.coords["pairs"].dims == ("pairs",)
    assert empty.sizes["pairs"] == 0


def test_pairs_snapshot_rebuilds_labels_from_mutated_input_values() -> None:
    """Input Pairs' stale label cache cannot disagree with its actual graph."""
    pairs = Pairs.from_names(["20200101_20200102"])
    pairs.values[0] = ["2020-01-02", "2020-01-03"]
    baseline = Baselines(pd.date_range("2020-01-01", periods=3), [1, 2, 3], pairs)
    assert baseline.pairs.names.tolist() == ["20200102_20200103"]
    assert baseline.coords["pairs"].values.tolist() == ["20200102_20200103"]
    selected = baseline.sel(pairs=["20200102_20200103"])
    np.testing.assert_allclose(selected.values, [2, 3])


@pytest.mark.parametrize("copy_method", ["deepcopy", "pickle"])
def test_copy_and_pickle_preserve_protected_bound_coordinates(copy_method: str) -> None:
    """Serialization preserves values, graph and defensive coordinate snapshots."""
    import copy
    import pickle

    pairs = Pairs.from_names(["20200101_20200102"])
    baseline = Baselines(pairs.dates, [1, 2], pairs, reference_date="2020-01-01")
    repr(baseline)
    restored = (
        copy.deepcopy(baseline)
        if copy_method == "deepcopy"
        else pickle.loads(pickle.dumps(baseline))
    )
    np.testing.assert_allclose(restored.values, [1, 2])
    assert restored.pairs.names.tolist() == pairs.names.tolist()
    assert restored.reference_date == pd.Timestamp("2020-01-01")
    for array in (restored.dates.values, restored.pairs.values):
        with pytest.raises(ValueError):
            array.flat[0] = array.flat[-1]
    assert restored.coords["pairs"].values.tolist() == pairs.names.tolist()


def test_coordinate_edits_do_not_corrupt_cached_display() -> None:
    """Coordinate snapshots are isolated while current data remain mutable."""
    pairs = Pairs.from_names(["20200101_20200102"])
    baseline = Baselines(pairs.dates, [1, 2], pairs, reference_date="2020-01-01")
    initial = repr(baseline)
    coords = baseline.coords
    try:
        coords["pairs"].values[0] = "changed"
    except ValueError:
        pass
    coords["reference_date"] = np.datetime64("2001-01-01")
    assert repr(baseline) == initial
    assert baseline.coords["pairs"].values.tolist() == pairs.names.tolist()
    assert baseline.coords["reference_date"].values == np.datetime64("2020-01-01")
    baseline.values[1] = 33
    assert "33." in repr(baseline)
    assert "33." in baseline._repr_html_()


def test_date_selection_accepts_public_coordinate_arrays() -> None:
    """Date and scalar reference coordinates can be passed directly to sel."""
    dates = pd.to_datetime(["2020-01-01 12:30", "2020-01-02 12:30"])
    baseline = Baselines(dates, [3, 7], reference_date=dates[0])
    all_dates = baseline.sel(dates=baseline.coords["dates"])
    np.testing.assert_allclose(all_dates.values, [3, 7])
    assert all_dates.dates.equals(dates)
    reference = baseline.sel(dates=baseline.coords["reference_date"])
    np.testing.assert_allclose(reference.values, [3])
    assert reference.dates.equals(dates[:1])
    assert reference.reference_date == dates[0]
