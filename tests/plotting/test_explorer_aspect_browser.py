"""Browser checks for the explorer's spatial geometry."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("panel")
playwright = pytest.importorskip("playwright.sync_api")


def test_explorer_browser_spatial_aspect(tmp_path):
    """Equal coordinate units occupy equal screen distances after resizing."""
    from bokeh.embed import file_html
    from bokeh.resources import INLINE

    from faninsar.timeseries.dataset import TimeSeriesDataset

    data = np.ones((2, 40, 40), dtype=complex)
    dataset = TimeSeriesDataset(
        {"signal": (("dates", "y", "x"), data)},
        coords={"dates": [1, 2], "x": np.arange(40), "y": np.arange(40) * 2},
    )
    viewer = dataset.explore(
        variable="signal",
        component="amplitude_phase",
        ref_points=None,
        width=650,
        height=500,
    )
    try:
        html = tmp_path / "explorer.html"
        html.write_text(file_html(viewer.panel.get_root(), INLINE, "explorer"))
        with playwright.sync_playwright() as manager:
            try:
                browser = manager.chromium.launch(headless=True, channel="chrome")
            except Exception as exc:
                pytest.skip(f"Chrome unavailable: {exc}")
            try:
                page = browser.new_page(viewport={"width": 1600, "height": 1200})
                page.goto(html.as_uri())
                page.wait_for_timeout(500)
                js = """() => Array.from(Object.values(Bokeh.index)[0].model.references())
                    .filter(p => p.match_aspect && p.x_range && p.inner_width)
                    .map(p => ({width:p.inner_width, height:p.inner_height,
                        x:[p.x_range.start,p.x_range.end],
                        y:[p.y_range.start,p.y_range.end]}))"""

                def check():
                    plots = page.evaluate(js)
                    assert len(plots) == 2
                    for plot in plots:
                        dx = plot["x"][1] - plot["x"][0]
                        dy = plot["y"][1] - plot["y"][0]
                        assert plot["width"] / plot[
                            "height"
                        ] * dy / dx == pytest.approx(1, rel=0.005)
                    return plots[0]

                initial = check()
                page.evaluate("""() => {
                    const p = Array.from(Object.values(Bokeh.index)[0].model.references())
                        .filter(m => m.match_aspect && m.x_range);
                    for (const plot of p) { plot.width = 450; plot.height = 650; }
                }""")
                page.wait_for_timeout(500)
                check()
                page.evaluate("""() => {
                    const p = Array.from(Object.values(Bokeh.index)[0].model.references())
                        .filter(m => m.match_aspect && m.x_range);
                    for (const plot of p) { plot.width = 650; plot.height = 500; }
                }""")
                page.wait_for_timeout(500)
                restored = check()
                assert restored["x"] == pytest.approx(initial["x"])
                assert restored["y"] == pytest.approx(initial["y"])
            finally:
                browser.close()
    finally:
        viewer.close()
