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
    selected = original.bind(Pairs.from_names(["20200102_20200103"]))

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
    with xr.set_options(display_style="html"):
        bundle, _ = DisplayFormatter().format(baseline)
    plain = bundle["text/plain"]
    html = bundle["text/html"]
    for content in (plain, html):
        assert "Baselines" in content
        assert "2020-01-01" in content
        assert "2020-01-03" in content
        assert "perpendicular" in content
        assert "-2.5" in content
        assert "nan" in content.lower()
        assert "Values" in content
    assert "Pairs" in html
    assert "2 / 3" in plain
    assert "-2.5 to 0.0 m" in plain
    assert "Baseline (m)" in plain


def test_display_bounds_and_text_style() -> None:
    """Large eager value previews honor the xarray display row limit."""
    dates = pd.date_range("2020-01-01", periods=20)
    baseline = Baselines(dates, np.arange(20))
    with xr.set_options(display_max_rows=4, display_style="text"):
        plain = repr(baseline)
        bundle, _ = DisplayFormatter().format(baseline)
    assert "2020-01-01" in plain
    assert "2020-01-20" in plain
    assert "2020-01-10" not in plain
    assert "..." in plain or "…" in plain
    assert "<pre>" in bundle["text/html"]


def test_empty_unknown_and_runtime_subclass_display() -> None:
    """Empty and unknown inputs remain truthful and preserve runtime identity."""

    class NamedBaselines(Baselines):
        pass

    baseline = NamedBaselines([], [])
    for content in (repr(baseline), baseline._repr_html_()):
        assert "NamedBaselines" in content
        assert "Reference" not in content
        assert "perpendicular" not in content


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
    """The value table starts open, pair details closed, and metadata is escaped."""
    from html.parser import HTMLParser

    class Sections(HTMLParser):
        def __init__(self) -> None:
            super().__init__()
            self.inputs = {}
            self.labels = {}
            self.current_label = None

        def handle_starttag(self, tag, attrs) -> None:
            attributes = dict(attrs)
            if tag == "input" and attributes.get("class") == "xr-section-summary-in":
                self.inputs[attributes["id"]] = "checked" in attributes
            if tag == "label" and attributes.get("class") == "xr-section-summary":
                self.current_label = attributes["for"]

        def handle_data(self, data) -> None:
            if self.current_label and data.strip():
                self.labels[data.strip().rstrip(":")] = self.current_label

        def handle_endtag(self, tag) -> None:
            if tag == "label":
                self.current_label = None

    pairs = Pairs.from_names(["20200101_20200102"])
    baseline = Baselines(pairs.dates, [1, 2], pairs, units="<unsafe>")
    html = baseline._repr_html_()
    parsed = Sections()
    parsed.feed(html)
    assert parsed.inputs[parsed.labels["Values"]]
    assert not parsed.inputs[parsed.labels["Pairs"]]
    assert "&lt;unsafe&gt;" in html
    assert "<unsafe>" not in html


def test_nisar_empty_pairs_have_no_reference() -> None:
    """An empty temporal graph has no first acquisition reference."""
    from faninsar.missions.nisar.gunw import NISAR

    baseline = NISAR.parse_baselines(None, pairs=Pairs([]))
    assert len(baseline) == 0
    assert baseline.pairs is not None and len(baseline.pairs) == 0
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


def test_summary_handles_nonfinite_values_and_unsorted_duplicate_dates() -> None:
    """Date bounds and finite extrema do not depend on acquisition ordering."""
    baseline = Baselines(
        pd.to_datetime(["2020-01-05", "2020-01-01", "2020-01-05"]),
        [np.nan, np.inf, -np.inf],
    )
    plain = repr(baseline)
    assert "2020-01-01 to 2020-01-05" in plain
    assert "0 / 3" in plain
    assert "Range:" in plain
    assert "inf to" not in plain.lower()


def test_bound_pair_html_preview_is_bounded() -> None:
    """Pair details retain head and tail rows under the display limit."""
    names = [f"202001{i:02d}_202001{i + 1:02d}" for i in range(1, 11)]
    pairs = Pairs.from_names(names)
    baseline = Baselines(pairs.dates, np.arange(len(pairs.dates)), pairs)
    with xr.set_options(display_max_rows=4):
        html = baseline._repr_html_()
    assert names[0] in html and names[-1] in html
    assert names[5] not in html
    assert "..." in html
